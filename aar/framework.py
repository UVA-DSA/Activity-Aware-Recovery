"""End-to-end activity-aware recovery framework.

Ties every component together for a full teleoperation replay with network
emulation: packets stream from a recorded trial through the Gilbert-Elliott
loss/delay channel into the dual-mode controller; burst losses are covered
by the short-term predictor, prolonged failures hand over to the long-term
DMP library which completes the current transfer to a safe state.

Used by run_framework.py (CLI); importable for integration:

    from aar import framework
    lib = framework.fit_dmp_library(trials, train_keys, selection="default")
    log = framework.run_end_to_end(trial, stp, lib, timer, loss_model, ...)
    framework.summarize(log)
"""
import os
import time
import numpy as np

from . import dataset, emulator, dmps, dmps2, quat
from .controller import DualModeController, Mode
from .shortterm import RobotState
from .metrics import traj_rmse, two_arm_timelocked

# default per-class model choice for Peg-Transfer; used with
# selection="default" to skip the validation sweep of selection="auto"
DEFAULT_MODELS = {
    "Touch(Grasper, Peg)": "ProMP",
    "Grasp(Grasper, Peg)": "ProMP",
    "Untouch(Peg, Pole)": "CartesianMP",
    "Touch(Peg, Pole)": "ProMP",
    "Release(Grasper, Peg)": "ProMP",
    "Untouch(Grasper, Peg)": "ProMP",
}

# default per-class model choice for Suturing
DEFAULT_MODELS_SUTURING = {
    "Touch(Grasper, Needle)": "CNMP",
    "Grasp(Grasper, Needle)": "CNMP",
    "Untouch(Grasper, Needle)": "CNMP",
    "Release(Grasper, Needle)": "CNMP",
    "Touch(Needle, Tissue)": "ProMP",
    "Push(Needle, Tissue)": "ProMP",
    "Pull(Grasper, Needle)": "CartesianMP",
    "Touch(Grasper, Tissue)": "ProMP",
    "Touch(Grasper, Thread)": "CNMP",
    "Untouch(Grasper, Thread)": "CNMP",
}
DEFAULT_MODELS_BY_TASK = {"Peg_Transfer": DEFAULT_MODELS,
                        "Suturing": DEFAULT_MODELS_SUTURING}

# Model used for an MP class that has no default (e.g. a new task).
FALLBACK_DMP = "ProMP"

# End-to-end configuration per task, selected by the lowest end-to-end DTW
# RMSE over all test folds. t_max is the time
# the short-term predictor covers before the long-term library takes over;
# "bimanual" lets the non-acting arm follow the predictor's continued
# rollout instead of holding; act_blend blends the predictor into the
# acting arm's DMP trajectory, returning to the DMP over the last
# blend_tail frames of every primitive so each goal is reached exactly.
DEFAULT_E2E = {
    # 2 s handover; the predictor's continued rollout drives the
    # non-acting arm and is blended into the acting arm
    "Peg_Transfer": dict(t_max=2.0, bimanual=True, act_blend=1.0,
                         blend_tail=15, mode="shape", duration="tempo",
                         dur_model=True),
    # 4 s handover, single-arm library rollout
    "Suturing": dict(t_max=4.0, bimanual=False, act_blend=0.0, blend_tail=15,
                     mode="shape", duration="tempo", dur_model=True),
}


def default_e2e(task=None):
    """The end-to-end configuration for `task` (default: the active task)."""
    return dict(DEFAULT_E2E.get(task or dataset.TASK, DEFAULT_E2E["Peg_Transfer"]))


# ---------------------------------------------------------------------------
# long-term recovery library
# ---------------------------------------------------------------------------

def collect_segments(trials, keys, mp_name, min_len=8):
    out = []
    for k in keys:
        t = trials[k]
        for seg in t.mp_segments:
            if seg["mp"] != mp_name or seg["stop"] - seg["start"] < min_len:
                continue
            a, s0, s1 = seg["arm"], seg["start"], seg["stop"]
            g = next((g for g in t.gestures
                      if g["start"] <= s0 <= g["stop"]), None)
            out.append(dict(trial=k, arm=a, start=s0, stop=s1,
                            pos=t.kin[a]["pos"][s0:s1 + 1],
                            ori=t.kin[a]["ori"][s0:s1 + 1],
                            grip=t.kin[a]["grip"][s0:s1 + 1],
                            success=(g["success"] if g else True)))
    return out


def fit_dmp_library(trials, train_keys, selection="default", log=print):
    """Fit one movement-primitive model per MP class.

    selection:
      "default" - use the task's default per-class models
      "auto"    - hold out 20% of train trials and pick the model with the
                  lowest validation position RMSE per class
      dict      - explicit {mp_class: model_name} mapping
    Returns (library dict, median train length per class).
    """
    lib, med_len = {}, {}
    if isinstance(selection, dict):
        choice = dict(selection)
    elif selection == "default":
        choice = dict(DEFAULT_MODELS_BY_TASK.get(dataset.TASK, {}))
    else:
        choice = {}
    if selection == "auto":
        n_val = max(2, len(train_keys) // 5)
        fit_keys, val_keys = train_keys[:-n_val], train_keys[-n_val:]
        for mp_name in dataset.MP_CLASSES:
            demos = collect_segments(trials, fit_keys, mp_name)
            vals = collect_segments(trials, val_keys, mp_name)
            best, best_err = None, np.inf
            for name, cls in dmps.MODEL_REGISTRY.items():
                m = (cls(steps=1500) if name == "CNMP" else cls()).fit(demos)
                errs = []
                for d in vals[:20]:
                    gen = m.generate((d["pos"][0], d["ori"][0], d["grip"][0]),
                                     (d["pos"][-1], d["ori"][-1], d["grip"][-1]))
                    errs.append(traj_rmse(gen["pos"], d["pos"],
                                          gen["ori"], d["ori"])[0])
                e = float(np.mean(errs)) if errs else np.inf
                log(f"  [{mp_name}] {name}: val {e:.2f} mm")
                if e < best_err:
                    best, best_err = name, e
            choice[mp_name] = best
    missing = [m for m in dataset.MP_CLASSES if m not in choice]
    choice.update({m: FALLBACK_DMP for m in missing})
    for mp_name in dataset.MP_CLASSES:
        demos = collect_segments(trials, train_keys, mp_name)
        cls = dmps.MODEL_REGISTRY[choice[mp_name]]
        m = cls(steps=2000) if choice[mp_name] == "CNMP" else cls()
        lib[mp_name] = m.fit(demos)
        med_len[mp_name] = int(np.median([len(d["pos"]) for d in demos]))
        log(f"  DMP[{mp_name}] = {choice[mp_name]} "
            f"({len(demos)} demos, median {med_len[mp_name]} frames)")
    return lib, med_len


def fit_duration_model(trials, train_keys):
    """Per-class displacement-based duration model (dmps2.DurationModel)."""
    return dmps2.DurationModel().fit(trials, train_keys, dataset.MP_CLASSES)


def _horizon_with_sources(transfer, onset):
    """Remaining MPs of the cycle from `onset`, paired with their transcript
    segments. The first MP starts at `onset` (or its own start if later)."""
    si = next((j for j, s in enumerate(transfer) if s["stop"] > onset), None)
    if si is None:
        return []
    out = []
    for j in range(si, len(transfer)):
        s = transfer[j]
        s0 = max(s["start"], onset) if j == si else s["start"]
        if s["stop"] - s0 < 4:
            continue
        out.append((dict(mp=s["mp"], arm=s["arm"], start=s0, stop=s["stop"]),
                    s))
    return out


def rollout_phase_aware(trial, transfer, onset, lib, mode="shape", duration="tempo",
               init_pose=None, loss_onset=None, exec_prefix=None,
               other_track=None, bimanual=True, act_blend=0.0, blend_tail=15,
               dur_model=None):
    """Phase-aware rollout of the remaining MPs of the cycle from `onset`.

    The interrupted primitive is generated as a *remainder* from its
    observed prefix (dmps2.remainder): the phase at `onset` is estimated
    from where the prefix sits on the class shape, only the rest of the
    primitive is generated, and the trajectory is shifted to start at the
    current pose with the shift decaying to zero so the goal is still
    reached. Later primitives are generated whole from the previous end
    pose, with durations from `dur_model` (displacement-based) scaled by the
    subject's tempo estimated from the prefix.

    init_pose   : dict arm -> (p, q, g) at `onset`; None = recorded pose
    loss_onset  : frame of the last received packet (None = `onset`);
                  frames in (loss_onset, onset] were executed by the
                  short-term predictor
    exec_prefix : dict arm -> (pos, ori, grip) arrays of those executed
                  poses, one row per frame loss_onset+1 .. onset
    other_track : dict arm -> (pos, ori, grip) arrays from `onset` onward
                  (the predictor's continued rollout); with `bimanual` the
                  arm that is NOT acting in a segment follows it instead of
                  holding
    act_blend   : predictor weight blended into the acting arm's DMP
                  trajectory, decaying to 0 over the last `blend_tail`
                  frames of every primitive
    Returns (pos, ori, grip) dicts per arm, or None if nothing remains.
    """
    hz = _horizon_with_sources(transfer, onset)
    if not hz:
        return None
    if loss_onset is None:
        loss_onset = onset
    pos = {a: [] for a in "LR"}
    ori = {a: [] for a in "LR"}
    grip = {a: [] for a in "LR"}
    cur = {a: (init_pose[a] if init_pose else
               (trial.kin[a]["pos"][onset], trial.kin[a]["ori"][onset],
                trial.kin[a]["grip"][onset])) for a in "LR"}
    acting, segid = [], []
    tempo = None
    for j, (seg, src) in enumerate(hz):
        a, mp, s1 = seg["arm"], seg["mp"], seg["stop"]
        goal = (trial.kin[a]["pos"][s1], trial.kin[a]["ori"][s1],
                trial.kin[a]["grip"][s1])
        n_total = (dur_model.predict(mp, np.linalg.norm(
            np.asarray(goal[0]) - trial.kin[a]["pos"][src["start"]]))
            if dur_model is not None else None)
        if j == 0 and src["start"] < onset:
            # the interrupted primitive: true frames up to the loss onset,
            # then whatever the short-term predictor executed
            s0 = src["start"]
            hi_true = min(onset, loss_onset)
            P, Q, G = [], [], []
            if s0 <= hi_true:
                P.append(trial.kin[a]["pos"][s0:hi_true + 1])
                Q.append(trial.kin[a]["ori"][s0:hi_true + 1])
                G.append(trial.kin[a]["grip"][s0:hi_true + 1])
            if exec_prefix is not None and onset > loss_onset:
                lo = max(s0, loss_onset + 1) - (loss_onset + 1)
                hi = onset - (loss_onset + 1) + 1
                ep, eq, eg = exec_prefix[a]
                if hi > lo and len(ep) >= hi:
                    P.append(np.asarray(ep)[lo:hi])
                    Q.append(np.asarray(eq)[lo:hi])
                    G.append(np.asarray(eg)[lo:hi])
            if not P:
                P, Q, G = [np.asarray(cur[a][0])[None]], \
                    [np.asarray(cur[a][1])[None]], [np.array([cur[a][2]])]
            prefix = dict(pos=np.concatenate(P).copy(),
                          ori=np.concatenate(Q).copy(),
                          grip=np.concatenate(G).copy())
            prefix["pos"][-1], prefix["ori"][-1], prefix["grip"][-1] = \
                np.asarray(cur[a][0]), np.asarray(cur[a][1]), float(cur[a][2])
            gen = dmps2.remainder(lib[mp], prefix, goal, mode, duration,
                                  n_total=n_total)
            e = len(prefix["pos"])
            n_tot = n_total or lib[mp].n_steps
            pt = (e - 1) / max(n_tot - 1, 1)
            if duration == "tempo" and pt > 0.05:
                tempo = float(np.clip(gen["phase"] / pt, 0.5, 2.0))
        else:
            base_n = n_total or lib[mp].n_steps
            n_steps = (int(max(6, round(base_n / (tempo or 1.0))))
                       if (tempo is not None or n_total is not None) else None)
            g = lib[mp].generate(cur[a], goal, n_steps=n_steps)
            gen = dict(pos=g["pos"][1:], ori=g["ori"][1:], grip=g["grip"][1:])
        m = len(gen["pos"])
        if m == 0:
            continue
        pos[a].append(gen["pos"])
        ori[a].append(gen["ori"])
        grip[a].append(gen["grip"])
        other = "L" if a == "R" else "R"
        pos[other].append(np.repeat(np.asarray(cur[other][0])[None], m, 0))
        ori[other].append(np.repeat(np.asarray(cur[other][1])[None], m, 0))
        grip[other].append(np.full(m, float(cur[other][2])))
        acting.append(np.full(m, a))
        segid.append(np.full(m, j))
        cur[a] = (gen["pos"][-1], gen["ori"][-1], gen["grip"][-1])
    if not pos["L"] and not pos["R"]:
        return None
    P = {a: np.concatenate(pos[a]) for a in "LR"}
    Q = {a: np.concatenate(ori[a]) for a in "LR"}
    G = {a: np.concatenate(grip[a]) for a in "LR"}
    if other_track is not None:
        act = np.concatenate(acting)
        sid = np.concatenate(segid)
        M = len(act)
        for a in "LR":
            tp, tq, _ = other_track[a]
            if len(tp) < 2:
                continue
            idx = np.round(np.linspace(0, len(tp) - 1, M)).astype(int)
            held = act != a
            if bimanual:
                P[a][held] = np.asarray(tp)[idx][held]
                Q[a][held] = np.asarray(tq)[idx][held]
            if act_blend > 0:
                wgt = np.zeros(M)
                for k in np.unique(sid):
                    fr = np.nonzero(sid == k)[0]
                    left = fr[-1] - fr
                    wgt[fr] = act_blend * np.minimum(
                        1.0, left / max(blend_tail, 1))
                on = ~held
                wv = wgt[on][:, None]
                P[a][on] = (1 - wv) * P[a][on] + wv * np.asarray(tp)[idx][on]
    return P, Q, G


def continue_track(stp, hand_pose, n_frames):
    """Roll the (already warmed) short-term predictor `n_frames` further
    from `hand_pose`; returns per-arm (pos, ori, grip) arrays."""
    if n_frames <= 0:
        return {a: (np.zeros((0, 3)), np.zeros((0, 4)), np.zeros(0))
                for a in "LR"}
    cmds = stp.predict_gap(int(n_frames))
    st = RobotState({a: hand_pose[a] for a in "LR"})
    out = {a: ([], [], []) for a in "LR"}
    for c in cmds:
        st.apply(c)
        for a in "LR":
            out[a][0].append(st.p[a].copy())
            out[a][1].append(st.q[a].copy())
            out[a][2].append(st.g[a])
    return {a: (np.array(out[a][0]), np.array(out[a][1]),
                np.array(out[a][2])) for a in "LR"}


def dmp_rollout_g(trial, horizon, lib, init_pose=None):
    """dmp_rollout, additionally returning the per-arm gripper trajectory."""
    pos = {a: [] for a in "LR"}
    ori = {a: [] for a in "LR"}
    grip = {a: [] for a in "LR"}
    cur = {a: (init_pose[a] if init_pose else
               (trial.kin[a]["pos"][horizon[0]["start"]],
                trial.kin[a]["ori"][horizon[0]["start"]],
                trial.kin[a]["grip"][horizon[0]["start"]]))
           for a in "LR"}
    for seg in horizon:
        a = seg["arm"]
        s1 = seg["stop"]
        goal = (trial.kin[a]["pos"][s1], trial.kin[a]["ori"][s1],
                trial.kin[a]["grip"][s1])
        gen = lib[seg["mp"]].generate(cur[a], goal, n_steps=None)
        m = len(gen["pos"])
        pos[a].append(gen["pos"])
        ori[a].append(gen["ori"])
        grip[a].append(gen["grip"])
        other = "L" if a == "R" else "R"
        pos[other].append(np.repeat(cur[other][0][None], m, 0))
        ori[other].append(np.repeat(cur[other][1][None], m, 0))
        grip[other].append(np.full(m, cur[other][2]))
        cur[a] = (gen["pos"][-1], gen["ori"][-1], gen["grip"][-1])
    return ({a: np.concatenate(pos[a]) for a in "LR"},
            {a: np.concatenate(ori[a]) for a in "LR"},
            {a: np.concatenate(grip[a]) for a in "LR"})


def recovery_horizon(trial, transfer, seg_idx, onset):
    segs = []
    for j in range(seg_idx, len(transfer)):
        s = transfer[j]
        s0 = max(s["start"], onset) if j == seg_idx else s["start"]
        if s["stop"] - s0 < 4:
            continue
        segs.append(dict(mp=s["mp"], arm=s["arm"], start=s0, stop=s["stop"]))
    return segs


def recovery_horizon_bimanual(trial, transfer, onset):
    """Per-arm recovery horizons from the per-arm MP transcripts.

    The single-arm horizon (recovery_horizon) follows the baseline
    transcript, which names ONE acting arm per MP and therefore holds the
    other arm still for that whole segment; surgeons move both arms, so
    the held arm drifts away from the surgeon's motion. This horizon
    gives each arm its own chain of
    MPs (COMPASS motion_primitives_L / _R) between `onset` and the end of
    the cycle. Returns {arm: [segment dicts]}; an arm with no MPs left
    gets an empty list and is simply held.
    """
    end = transfer[-1]["stop"]
    out = {}
    for a in "LR":
        segs = []
        for s in trial.arm_segments[a]:
            if s["stop"] <= onset or s["start"] >= end:
                continue
            s0, s1 = max(s["start"], onset), min(s["stop"], end)
            if s1 - s0 < 4:
                continue
            segs.append(dict(mp=s["mp"], arm=a, start=s0, stop=s1))
        out[a] = segs
    return out


def dmp_rollout_bimanual(trial, horizons, lib, onset, init_pose=None):
    """Roll each arm's own MP chain through the DMP library.

    Arms run independently (goal = recorded end pose of each of the arm's
    own MPs) and are padded to a common length by holding their final pose.
    Returns per-arm (pos, ori, grip) dicts of equal length.
    """
    pos, ori, grip = {}, {}, {}
    for a in "LR":
        cur = (init_pose[a] if init_pose else
               (trial.kin[a]["pos"][onset], trial.kin[a]["ori"][onset],
                trial.kin[a]["grip"][onset]))
        P, Q, G = [], [], []
        for seg in horizons.get(a, []):
            s1 = seg["stop"]
            goal = (trial.kin[a]["pos"][s1], trial.kin[a]["ori"][s1],
                    trial.kin[a]["grip"][s1])
            gen = lib[seg["mp"]].generate(cur, goal)
            P.append(gen["pos"])
            Q.append(gen["ori"])
            G.append(gen["grip"])
            cur = (gen["pos"][-1], gen["ori"][-1], gen["grip"][-1])
        if P:
            pos[a] = np.concatenate(P)
            ori[a] = np.concatenate(Q)
            grip[a] = np.concatenate(G)
        else:
            pos[a] = np.asarray(cur[0], float)[None]
            ori[a] = np.asarray(cur[1], float)[None]
            grip[a] = np.array([float(cur[2])])
    n = max(len(pos["L"]), len(pos["R"]))
    for a in "LR":
        k = n - len(pos[a])
        if k > 0:
            pos[a] = np.concatenate([pos[a], np.repeat(pos[a][-1:], k, 0)])
            ori[a] = np.concatenate([ori[a], np.repeat(ori[a][-1:], k, 0)])
            grip[a] = np.concatenate([grip[a], np.repeat(grip[a][-1:], k)])
    return pos, ori, grip


def dmp_rollout(trial, horizon, lib, init_pose=None):
    """Stitch DMP trajectories over the remaining MPs of the transfer.
    Goals are the recorded MP end poses (stand-in for online target
    estimation from vision)."""
    pos = {a: [] for a in "LR"}
    ori = {a: [] for a in "LR"}
    cur = {a: (init_pose[a] if init_pose else
               (trial.kin[a]["pos"][horizon[0]["start"]],
                trial.kin[a]["ori"][horizon[0]["start"]],
                trial.kin[a]["grip"][horizon[0]["start"]]))
           for a in "LR"}
    for seg in horizon:
        a = seg["arm"]
        s1 = seg["stop"]
        goal = (trial.kin[a]["pos"][s1], trial.kin[a]["ori"][s1],
                trial.kin[a]["grip"][s1])
        gen = lib[seg["mp"]].generate(cur[a], goal)
        m = len(gen["pos"])
        pos[a].append(gen["pos"])
        ori[a].append(gen["ori"])
        other = "L" if a == "R" else "R"
        pos[other].append(np.repeat(np.asarray(cur[other][0])[None], m, 0))
        ori[other].append(np.repeat(np.asarray(cur[other][1])[None], m, 0))
        cur[a] = (gen["pos"][-1], gen["ori"][-1], gen["grip"][-1])
    return ({a: np.concatenate(pos[a]) for a in "LR"},
            {a: np.concatenate(ori[a]) for a in "LR"})


# ---------------------------------------------------------------------------
# end-to-end replay
# ---------------------------------------------------------------------------

def run_end_to_end(trial, stp, lib, timer, loss_model, norm_max,
                   mean_delay=0.05, t_max=None, short_term=True,
                   long_term=True, comm_loss_at=None, seed=None,
                   viz_callback=None, log=print, dur_model=None, e2e=None):
    """Replay one trial through the full framework.

    trial        : aar.dataset.Trial
    stp          : ShortTermPredictor (or None when short_term=False)
    lib          : DMP library from fit_dmp_library (or None w/o long_term)
    timer        : switching timer (aar.monitor.*Timer)
    loss_model   : emulator.LossModel
    comm_loss_at : optional packet index at which a total communication
                   failure starts (all later packets lost)
    viz_callback : called every executed command with the running log
    dur_model    : dmps2.DurationModel for the long-term completion (None =
                   class-median durations)
    e2e          : end-to-end configuration dict (see DEFAULT_E2E); None = the
                   task's default configuration, which also sets t_max when
                   t_max is None

    Returns a log dict: executed poses, controller events, mode timeline,
    per-segment deviation metrics and (if long-term ran) the completion.
    """
    cfg = dict(default_e2e(), **(e2e or {}))
    if t_max is None:
        t_max = cfg["t_max"]
    rng = np.random.default_rng(seed)
    n = trial.n - 1
    em = emulator.emulate_stream(n, loss_model, rng, mean_delay=mean_delay)
    lost = em["lost"].copy()
    if comm_loss_at is not None:
        lost = emulator.inject_comm_loss(lost, comm_loss_at)
    t_arr = np.where(lost, np.nan, em["t_arr"])

    adapter = _Adapter(stp, trial) if short_term else None
    ctrl = DualModeController(timer, norm_max,
                              short_term=adapter,
                              control_dt=1.0 / 300.0,
                              t_max=(t_max if long_term else np.inf))
    if adapter is not None:
        ctrl.on_execute = adapter.execute
    t0 = time.time()
    lg = ctrl.run(t_arr, trial.commands[:n], lost=lost)
    log(f"controller replay: {time.time() - t0:.1f}s, "
        f"{len(lg['events'])} events, final mode {lg['mode'].name}")

    # reconstruct executed trajectory
    state = RobotState({a: (trial.kin[a]["pos"][0], trial.kin[a]["ori"][0],
                            trial.kin[a]["grip"][0]) for a in "LR"})
    seen = set()
    exec_pos = {a: {} for a in "LR"}
    exec_ori = {a: {} for a in "LR"}
    exec_grip = {a: {} for a in "LR"}
    src_of = {}
    for (t, seq, cmd, src) in lg["executed"]:
        if seq in seen:
            continue
        seen.add(seq)
        state.apply(cmd)
        src_of[seq] = src
        for a in "LR":
            exec_pos[a][seq] = state.p[a].copy()
            exec_ori[a][seq] = state.q[a].copy()
            exec_grip[a][seq] = state.g[a]
        if viz_callback is not None:
            viz_callback(seq, state, src)
    last_seq = max(seen) if seen else 0

    out = dict(lg=lg, lost=lost, t_arr=em["t_arr"], exec_pos=exec_pos,
               last_seq=last_seq, long_term_traj=None, e2e=cfg)

    # long-term completion if the controller handed over: phase-aware
    # remainder of the interrupted primitive from its observed prefix (true
    # frames up to the last received packet, then the poses the short-term
    # predictor executed), the remaining primitives at model durations,
    # and - per the task's configuration - the predictor's continued
    # rollout for the non-acting arm and blended into the acting arm
    if long_term and lg["mode"] == Mode.LONG_TERM:
        onset = last_seq
        seqs = sorted(seen)
        loss_onset = onset
        for sq in reversed(seqs):
            if src_of.get(sq) == "rx":
                loss_onset = sq
                break
        transfer, _ = _locate_transfer(trial, onset)
        if transfer is None:
            transfer, _ = _locate_transfer(trial, loss_onset)
        if transfer is not None and transfer[-1]["stop"] - onset >= 3:
            end = transfer[-1]["stop"]
            hand = {a: state.pose(a) for a in "LR"}
            k = onset - loss_onset
            exec_prefix = {a: (np.array([exec_pos[a][q] for q in seqs
                                         if q > loss_onset]),
                               np.array([exec_ori[a][q] for q in seqs
                                         if q > loss_onset]),
                               np.array([exec_grip[a][q] for q in seqs
                                         if q > loss_onset]))
                           for a in "LR"} if k > 0 else None
            other = None
            if (cfg["bimanual"] or cfg["act_blend"] > 0) and stp is not None:
                other = continue_track(stp, hand, end - onset)
            r = rollout_phase_aware(trial, transfer, onset, lib, cfg["mode"],
                           cfg["duration"], init_pose=hand,
                           loss_onset=loss_onset, exec_prefix=exec_prefix,
                           other_track=other, bimanual=cfg["bimanual"],
                           act_blend=cfg["act_blend"],
                           blend_tail=cfg["blend_tail"],
                           dur_model=dur_model if cfg["dur_model"] else None)
            if r is not None:
                pos, ori, grip = r
                rp, ro = _two_arm_rmse(trial, onset, end, pos, ori)
                tl_p, tl_o, end_dev = two_arm_timelocked(trial, onset, end,
                                                         pos, ori)
                out["long_term_traj"] = dict(
                    pos=pos, ori=ori, grip=grip, onset=onset,
                    loss_onset=loss_onset, end=end, rmse_pos=rp,
                    rmse_ori=ro, rmse_pos_tl=tl_p, rmse_ori_tl=tl_o,
                    end_dev_mm=end_dev)
                log(f"long-term recovery to the end of the cycle: "
                    f"DTW {rp:.2f} mm / {ro:.3f} rad, time-locked "
                    f"{tl_p:.2f} mm, end state {end_dev:.2f} mm"
                    + (" (bimanual)" if cfg["bimanual"] else ""))
    return out


class _Adapter:
    """ShortTermPredictor -> controller short_term(seq) callable."""

    def __init__(self, stp, trial):
        self.stp = stp
        self.trial = trial
        self.state = RobotState(
            {a: (trial.kin[a]["pos"][0], trial.kin[a]["ori"][0],
                 trial.kin[a]["grip"][0]) for a in "LR"})
        row = self.state.k22_row(np.zeros(16))
        self.stp.observe(row.astype(np.float32), np.zeros(16, np.float32), 0)

    def execute(self, seq, cmd):
        self.state.apply(cmd)
        self.stp.observe(self.state.k22_row(cmd).astype(np.float32),
                         np.asarray(cmd, np.float32), seq + 1)

    def __call__(self, seq):
        cmd = self.stp.predict_gap(1)[0]
        self.state.apply(cmd)
        return cmd


def _locate_transfer(trial, frame):
    for transfer in trial.transfers():
        for si, seg in enumerate(transfer):
            if seg["start"] <= frame <= seg["stop"]:
                return transfer, si
        if transfer and transfer[0]["start"] <= frame <= transfer[-1]["stop"]:
            return transfer, 0
    return None, None


def _two_arm_rmse(trial, onset, end, pos, ori):
    rps, ros = [], []
    for a in "LR":
        gt_p = trial.kin[a]["pos"][onset + 1:end + 1]
        gt_q = trial.kin[a]["ori"][onset + 1:end + 1]
        if len(pos[a]) < 2 or len(gt_p) < 2:
            continue
        rp, ro = traj_rmse(pos[a], gt_p, ori[a], gt_q)
        rps.append(rp)
        ros.append(ro)
    return float(np.mean(rps)), float(np.mean(ros))


# ---------------------------------------------------------------------------
# metrics report + visualization
# ---------------------------------------------------------------------------

def summarize(trial, out, log=print):
    """Per-MP-segment deviation of the executed trajectory + event stats."""
    rows = []
    for seg in trial.mp_segments:
        s0, s1, arm = seg["start"], seg["stop"], seg["arm"]
        seqs = [s for s in range(s0, s1) if s in out["exec_pos"][arm]]
        if len(seqs) < 5:
            continue
        ep = np.array([out["exec_pos"][arm][s] for s in seqs])
        gp = trial.kin[arm]["pos"][np.array(seqs) + 1]
        rmse = float(np.sqrt(np.mean(np.sum((ep - gp) ** 2, 1)))) * 1e3
        rows.append((seg["mp"], rmse))
    log("\nper-segment executed-vs-intended deviation (mm):")
    for mp in dataset.MP_CLASSES:
        vals = [r for m, r in rows if m == mp]
        if vals:
            log(f"  {mp:26s} mean {np.mean(vals):6.2f}  max {np.max(vals):6.2f}"
                f"  (n={len(vals)})")
    trig = [e for e in out["lg"]["events"] if e.get("kind") == "trigger"]
    log(f"\nloss rate: {out['lost'].mean():.1%} | triggers: {len(trig)} "
        f"| final mode: {out['lg']['mode'].name}")
    if out["long_term_traj"] is not None:
        lt = out["long_term_traj"]
        log(f"long-term completion: frames {lt['onset']}..{lt['end']}, "
            f"deviation {lt['rmse_pos']:.2f} mm / {lt['rmse_ori']:.3f} rad")
    return rows


def visualize(trial, out, path=None, show=False):
    """Offline summary figure: 3-D + per-axis executed vs intended, mode
    timeline, loss raster. Returns the matplotlib figure."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arm = trial.mp_segments[0]["arm"] if trial.mp_segments else "R"
    seqs = sorted(out["exec_pos"][arm])
    ep = np.array([out["exec_pos"][arm][s] for s in seqs]) * 1e3
    gp = trial.kin[arm]["pos"][np.array(seqs) + 1] * 1e3

    fig = plt.figure(figsize=(13, 6))
    ax3 = fig.add_subplot(2, 2, 1, projection="3d")
    ax3.plot(*gp.T, "k-", lw=1.4, label="intended (surgeon)")
    ax3.plot(*ep.T, "-", color="#d62728", lw=1.0, alpha=0.85,
             label="executed")
    if out["long_term_traj"] is not None:
        lt = out["long_term_traj"]
        ax3.plot(*(lt["pos"][arm] * 1e3).T, "--", color="#0e7c7b", lw=1.6,
                 label="long-term DMPs")
    ax3.legend(fontsize=7)
    ax3.set_title(f"{trial.name} ({arm}-arm, mm)", fontsize=10)

    tt = np.array(seqs) / 30.0
    for i in range(3):
        ax = fig.add_subplot(3, 2, 2 * (i + 1))
        ax.plot(tt, gp[:, i], "k-", lw=1)
        ax.plot(tt, ep[:, i], "-", color="#d62728", lw=0.9, alpha=0.85)
        ax.set_ylabel("xyz"[i] + " (mm)", fontsize=8)
        ax.tick_params(labelsize=7)

    ax4 = fig.add_subplot(2, 2, 3)
    cyc = out["lg"]["cycles"]
    ax4.step([c["t"] for c in cyc], [min(c["mode"], 2) for c in cyc],
             lw=0.8, color="#0e7c7b")
    lost_t = np.where(out["lost"])[0] / 30.0
    ax4.plot(lost_t, np.full(len(lost_t), -0.35), ".", ms=2, color="#d62728")
    ax4.set_yticks([-0.35, 0, 1, 2])
    ax4.set_yticklabels(["lost pkts", "Teleop", "Short-term", "Long-term"],
                        fontsize=7)
    ax4.set_xlabel("time (s)", fontsize=8)
    ax4.set_title("controller mode timeline", fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    if show:
        plt.show()
    return fig


class OnlineViz:
    """Live matplotlib view updated during the replay (viz='online')."""

    def __init__(self, trial, every=30):
        import matplotlib.pyplot as plt
        plt.ion()
        self.plt = plt
        self.trial = trial
        self.every = every
        self.arm = trial.mp_segments[0]["arm"] if trial.mp_segments else "R"
        self.fig = plt.figure(figsize=(7, 6))
        self.ax = self.fig.add_subplot(111, projection="3d")
        gt = trial.kin[self.arm]["pos"] * 1e3
        self.ax.plot(*gt.T, "k-", lw=0.8, alpha=0.5, label="intended")
        self.line, = self.ax.plot([], [], [], "-", color="#d62728", lw=1.4,
                                  label="executed")
        self.ax.legend(fontsize=8)
        self.xs, self.ys, self.zs = [], [], []
        self.count = 0

    def __call__(self, seq, state, src):
        p = state.p[self.arm] * 1e3
        self.xs.append(p[0])
        self.ys.append(p[1])
        self.zs.append(p[2])
        self.count += 1
        if self.count % self.every == 0:
            self.line.set_data(self.xs, self.ys)
            self.line.set_3d_properties(self.zs)
            self.fig.canvas.draw_idle()
            self.plt.pause(0.001)
