"""Loss-burst banks, tangent-space pose offsets and batched burst scoring.

Everything that scores a short-term predictor goes through here so that every
variant - physics baselines and learned predictors - is
measured on identical loss bursts with identical context. The predictor's
training loop also uses eval_bank for early stopping.

  inner_split   one validation subject per outer fold (never the test trials)
  burst_bank    the loss model sampled once over the MP segments of a set
                of trials (every method is then scored on the same bursts)
  Packed        frames of a set of trials packed into flat arrays, with the
                1 s observation window, activity context (MP phase + goal) and
                tangent-space targets for every frame precomputed. The
                context is an ORACLE: phase from the ground-truth MP
                boundaries, goal = the recorded pose at the end of the MP
  eval_bank     batched burst evaluation: end-of-burst displacement and
                time-locked RMSE of the acting arm, orientation and gripper
  baselines     hold / damped velocity / UKF as predict functions
"""
import json
import os

import numpy as np
import pandas as pd

from . import dataset, emulator, quat
from .transformer import OBS_W, k22_to_state
from .dataset import N_CLASSES

RATES = ["0.05", "0.1", "0.25", "0.5"]
H = 60                       # horizons predicted directly (2 s)
OFF_DIM = 14                 # per arm: dp3, rotvec3, dg1
CTX_DIM = 16                 # phase, valid, goal offsets (14)


# ---------------------------------------------------------------------------
# tangent-space offsets
# ---------------------------------------------------------------------------

def state_offsets(fut, cur):
    """(..., 16) future and current pose states -> (..., 14) offsets:
    per arm [dp (3), log(q_f q_c^-1) (3), dg (1)]."""
    fut, cur = np.broadcast_arrays(np.asarray(fut, float),
                                   np.asarray(cur, float))
    out = []
    for i in range(2):
        f, c = fut[..., i * 8:i * 8 + 8], cur[..., i * 8:i * 8 + 8]
        rv = quat.log_map(quat.mul(quat.normalize(f[..., 3:7]),
                                   quat.conj(quat.normalize(c[..., 3:7]))))
        out += [f[..., :3] - c[..., :3], rv, f[..., 7:8] - c[..., 7:8]]
    return np.concatenate(out, axis=-1)


def offsets_to_states(off, cur):
    """Inverse of state_offsets: (..., 14) offsets + current state -> states."""
    off = np.asarray(off, float)
    cur = np.broadcast_to(np.asarray(cur, float), off.shape[:-1] + (16,))
    out = np.empty(off.shape[:-1] + (16,))
    for i in range(2):
        o, c = off[..., i * 7:(i + 1) * 7], cur[..., i * 8:i * 8 + 8]
        out[..., i * 8:i * 8 + 3] = c[..., :3] + o[..., :3]
        out[..., i * 8 + 3:i * 8 + 7] = quat.mul(quat.exp_map(o[..., 3:6]),
                                                 quat.normalize(c[..., 3:7]))
        out[..., i * 8 + 7] = c[..., 7] + o[..., 6]
    return out


def cmd_velocity(cmd):
    """(..., 16) delta commands -> (..., 14) per-frame tangent velocity."""
    cmd = np.asarray(cmd, float)
    out = []
    for i in range(2):
        c = cmd[..., i * 8:i * 8 + 8]
        out += [c[..., :3], quat.log_map(quat.normalize(c[..., 3:7])),
                c[..., 7:8]]
    return np.concatenate(out, axis=-1)


# ---------------------------------------------------------------------------
# splits, banks
# ---------------------------------------------------------------------------

def inner_split(trials, train_keys, fold):
    """Hold out one subject of the outer training set as validation."""
    subs = sorted({trials[k].subject for k in train_keys})
    val_sub = subs[fold % len(subs)]
    val = sorted(k for k in train_keys if trials[k].subject == val_sub)
    fit = sorted(k for k in train_keys if trials[k].subject != val_sub)
    return fit, val


def median_len(trials, keys):
    d = {mp: [] for mp in dataset.MP_CLASSES}
    for k in keys:
        for s in trials[k].mp_segments:
            d[s["mp"]].append(s["stop"] - s["start"] + 1)
    return {mp: (int(np.median(v)) if v else 60) for mp, v in d.items()}


def loss_models(log=print):
    """Loss models for RATES: read from the cache file, calibrated (and
    cached) on first use."""
    path = dataset.LOSS_MODELS
    lp = json.load(open(path)) if os.path.exists(path) else {}
    for r in [r for r in RATES if r not in lp]:
        log(f"calibrating the network loss model for {float(r):.0%} loss "
            "(one-time, a few minutes, cached) ...")
        m = emulator.calibrate(float(r))
        lp[r] = dict(p_init_gain=float(m.p_init_gain),
                     lam_scale=float(m.lam_scale))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(lp, open(path, "w"), indent=1)
    return {r: emulator.LossModel(float(r), p["p_init_gain"], p["lam_scale"])
            for r, p in lp.items()}


def burst_bank(trials, keys, seed=None, rates=RATES):
    """Loss bursts sampled inside the MP segments of `keys` (`seed` is
    optional and unset by default).

    Row: key, seg (index into mp_segments), mp, arm, rate, a (index of the
    first lost command = frame of the last executed pose), L (burst length),
    elapsed (frames since the MP started).
    """
    models = loss_models()
    rng = np.random.default_rng(seed)
    rows = []
    for key in keys:
        tr = trials[key]
        for si, seg in enumerate(tr.mp_segments):
            n = seg["stop"] - seg["start"]
            if n < 10 or seg["start"] < 2:
                continue
            for rk in rates:
                mask = models[rk].sample_mask(n, rng)
                if not mask.any():
                    continue
                i = 0
                while i < n:
                    if not mask[i]:
                        i += 1
                        continue
                    j = i
                    while j < n and mask[j]:
                        j += 1
                    a, L = seg["start"] + i, j - i
                    L = min(L, tr.n - 1 - a)
                    if L >= 1:
                        rows.append(dict(key=key, seg=si, mp=seg["mp"],
                                         arm=seg["arm"], rate=float(rk),
                                         a=a, L=L, elapsed=a - seg["start"]))
                    i = j
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# packed frames
# ---------------------------------------------------------------------------

class Packed:
    """Flat per-frame arrays for a set of trials.

    kin   (N, 22)  K22 rows                      cmd  (N, 16) command that
    vid   (N, D)   video features or None                     produced frame t
    mp    (N,)     ground-truth MP label          ctx  (N, 16) activity context
    state (N, 16)  pose state                     vel  (N, 14) tangent velocity
    off   (N, H, 14) targets for horizons 1..H    mask (N, H) future exists
    widx  (N, OBS_W) global indices of the observation window (clipped to
                     the trial), cpad (N, OBS_W) 1 where the command is real

    The activity context is an oracle: the phase uses the ground-truth MP
    boundaries and the goal is the recorded pose at the end of the current
    MP (the same recorded-goal oracle the long-term library uses).
    """

    def __init__(self, trials, keys, video=None, med_len=None, H=H):
        self.keys = list(keys)
        self.H = H
        med_len = med_len or median_len(trials, keys)
        self.med_len = med_len
        self.start, self.n = {}, {}
        kin, cmd, vid, mp, ctx, state, vel, off, mask, widx, cpad = \
            ([] for _ in range(11))
        g = 0
        vdim = None
        for k in keys:
            tr = trials[k]
            n = tr.n
            self.start[k], self.n[k] = g, n
            k22 = tr.k22().astype(np.float32)
            st = k22_to_state(k22).astype(np.float64)
            c = np.zeros((n, 16), np.float32)
            c[1:] = tr.commands
            kin.append(k22)
            cmd.append(c)
            mp.append(tr.frame_mp.astype(np.int64))
            state.append(st.astype(np.float32))
            vel.append(cmd_velocity(c).astype(np.float32))
            # targets at every horizon, never crossing the trial end
            o = np.zeros((n, H, OFF_DIM), np.float32)
            m = np.zeros((n, H), bool)
            for h in range(1, H + 1):
                if n - h <= 0:
                    break
                o[:n - h, h - 1] = state_offsets(st[h:], st[:-h])
                m[:n - h, h - 1] = True
            off.append(o)
            mask.append(m)
            # activity context: phase within the MP and goal (MP end pose)
            cx = np.zeros((n, CTX_DIM), np.float32)
            for seg in tr.mp_segments:
                s0, s1 = seg["start"], min(seg["stop"], n - 1)
                idx = np.arange(s0, s1 + 1)
                cx[idx, 0] = (idx - s0) / float(med_len.get(seg["mp"], 60))
                cx[idx, 1] = 1.0
                cx[idx, 2:] = state_offsets(st[s1][None], st[idx])
            ctx.append(cx)
            # observation windows
            t = np.arange(n)
            w = t[:, None] + np.arange(-OBS_W + 1, 1)[None, :]
            cp = (w >= 1).astype(np.float32)        # cmd[0] is zero anyway
            widx.append(np.clip(w, 0, n - 1) + g)
            cpad.append(cp)
            if video is not None and video.get(k) is not None:
                v = np.asarray(video[k], np.float32)
                vdim = v.shape[1]
                vid.append(v)
            else:
                vid.append(None)
            g += n
        self.N = g
        self.kin = np.concatenate(kin)
        self.cmd = np.concatenate(cmd)
        self.mp = np.concatenate(mp)
        self.ctx = np.concatenate(ctx)
        self.state = np.concatenate(state)
        self.vel = np.concatenate(vel)
        self.off = np.concatenate(off)
        self.mask = np.concatenate(mask)
        self.widx = np.concatenate(widx).astype(np.int64)
        self.cpad = np.concatenate(cpad)
        if vdim is not None:
            self.vid = np.concatenate([v if v is not None
                                       else np.zeros((self.n[k], vdim),
                                                     np.float32)
                                       for k, v in zip(keys, vid)])
        else:
            self.vid = None
        self.vdim = vdim

    def gidx(self, key, t):
        return self.start[key] + np.asarray(t)

    def window(self, gi):
        """Batched observation windows for global frame indices gi (B,)."""
        gi = np.asarray(gi)
        w = self.widx[gi]                                  # (B, OBS_W)
        out = dict(kin=self.kin[w], cmd=self.cmd[w] * self.cpad[gi][..., None],
                   mp=self.mp[w], ctx=self.ctx[gi], vel=self.vel[gi],
                   cur=self.state[gi])
        out["vid"] = self.vid[w] if self.vid is not None else None
        return out


# ---------------------------------------------------------------------------
# baselines as predict functions: window dict -> (B, steps, 16) states
# ---------------------------------------------------------------------------

def predict_hold(win, steps=H):
    return np.repeat(win["cur"][:, None, :], steps, axis=1)


def make_predict_cvd(tau=10.0, tau_r=8.0, tau_g=8.0):
    """Damped-velocity extrapolation of the last executed command."""
    def fn(win, steps=H):
        h = np.arange(1, steps + 1, dtype=float)
        v = win["vel"]                                     # (B, 14)
        gain = np.stack([tau * (1 - np.exp(-h / tau))] * 3
                        + [tau_r * (1 - np.exp(-h / tau_r))] * 3
                        + [tau_g * (1 - np.exp(-h / tau_g))], axis=1)  # (steps,7)
        gain = np.concatenate([gain, gain], axis=1)        # (steps, 14)
        off = v[:, None, :] * gain[None]
        return offsets_to_states(off, win["cur"][:, None, :])
    return fn


def predict_ukf(win, steps=H):
    """UKF baseline, warmed on the observation window."""
    from aar.ukf import DualArmUKF
    from aar.shortterm import RobotState
    B = len(win["cur"])
    out = np.zeros((B, steps, 16))
    for b in range(B):
        kin = win["kin"][b]
        pose = lambda r: {a: (r[i * 11:i * 11 + 3], r[i * 11 + 3:i * 11 + 7],
                              r[i * 11 + 7]) for i, a in enumerate("LR")}
        u = DualArmUKF(dataset.DT, pose(kin[0]))
        for r in kin[1:]:
            u.update_abs(pose(r))
        st = RobotState(pose(kin[-1]))
        for s in range(steps):
            st.apply(u.predict_command())
            out[b, s] = np.concatenate([np.concatenate(
                [st.p[a], st.q[a], [st.g[a]]]) for a in "LR"])
    return out


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def _advance_window(win, states, packed, gi, k, done):
    """Window after executing k more predicted states, `done` in total since
    the loss onset gi (for bursts longer than the horizon): kinematics from
    the predictions, commands by differencing, MP label and video feature
    held at their last value before the loss (nothing recorded after the
    onset is used), context re-anchored on the predicted state."""
    B = len(gi)
    new = {}
    st = np.concatenate([win["cur"][:, None, :], states[:, :k]], axis=1)
    off = state_offsets(st[:, 1:], st[:, :-1])           # (B, k, 14)
    cmd16 = np.zeros((B, k, 16), np.float32)
    for i in range(2):
        o = off[..., i * 7:(i + 1) * 7]
        cmd16[..., i * 8:i * 8 + 3] = o[..., :3]
        cmd16[..., i * 8 + 3:i * 8 + 7] = quat.exp_map(o[..., 3:6])
        cmd16[..., i * 8 + 7] = o[..., 6]
    rows = np.zeros((B, k, 22), np.float32)
    for i in range(2):
        rows[..., i * 11:i * 11 + 8] = st[:, 1:, i * 8:i * 8 + 8]
        rows[..., i * 11 + 8:i * 11 + 11] = cmd16[..., i * 8:i * 8 + 3] / dataset.DT
    new["kin"] = np.concatenate([win["kin"], rows], axis=1)[:, -OBS_W:]
    new["cmd"] = np.concatenate([win["cmd"], cmd16], axis=1)[:, -OBS_W:]
    new["mp"] = np.concatenate(
        [win["mp"], np.repeat(win["mp"][:, -1:], k, axis=1)],
        axis=1)[:, -OBS_W:]
    new["vid"] = (np.concatenate(
        [win["vid"], np.repeat(win["vid"][:, -1:], k, axis=1)],
        axis=1)[:, -OBS_W:] if win["vid"] is not None else None)
    new["cur"] = states[:, k - 1]
    new["vel"] = off[:, -1]
    cx = packed.ctx[gi].copy()
    valid = cx[:, 1] > 0
    goal_state = offsets_to_states(cx[:, 2:], packed.state[gi])
    cx[:, 0] += done / np.array([packed.med_len.get(
        dataset.MP_CLASSES[m] if m < len(dataset.MP_CLASSES) else "", 60)
        for m in packed.mp[gi]], float)
    cx[valid, 2:] = state_offsets(goal_state[valid], new["cur"][valid])
    new["ctx"] = cx
    return new


def eval_bank(bank, packed, predict_fn, batch=256, H=H, use_ctx=True,
              max_len=None):
    """Score predict_fn on every burst of `bank`.

    predict_fn(win, steps) -> (B, steps, 16) absolute pose states for the
    frames a+1..a+steps. Bursts longer than H are rolled out in chunks with
    the window advanced on the predictions, as the replay does.
    Returns the bank with per-burst metrics of the acting arm: end_mm,
    tl_mm (time-locked RMSE), ori_end (rad), grip_end (rad), hold_end_mm.
    """
    bank = bank.reset_index(drop=True)
    gi_all = np.array([packed.gidx(k, a) for k, a in zip(bank.key, bank.a)])
    L_all = bank.L.values.astype(int)
    if max_len:
        L_all = np.minimum(L_all, max_len)
    arm_i = (bank.arm.values == "R").astype(int)
    end = np.zeros(len(bank))
    tl = np.zeros(len(bank))
    oe = np.zeros(len(bank))
    ge = np.zeros(len(bank))
    hold = np.zeros(len(bank))
    order = np.argsort(L_all)             # group similar lengths per batch
    for s in range(0, len(bank), batch):
        sel = order[s:s + batch]
        gi = gi_all[sel]
        Lmax = int(L_all[sel].max())
        win = packed.window(gi)
        if not use_ctx:
            win["ctx"] = np.zeros_like(win["ctx"])
        preds = []
        done = 0
        w = win
        while done < Lmax:
            k = min(H, Lmax - done)
            st = predict_fn(w, k)
            preds.append(st)
            done += k
            if done < Lmax:
                w = _advance_window(w, st, packed, gi, k, done)
                if not use_ctx:
                    w["ctx"] = np.zeros_like(w["ctx"])
        pred = np.concatenate(preds, axis=1)               # (B, Lmax, 16)
        for j, b in enumerate(sel):
            L = L_all[b]
            i = arm_i[b]
            g = gi[j]
            gt = packed.state[g + 1:g + L + 1].astype(float)
            if len(gt) < L:
                L = len(gt)
                if L == 0:
                    end[b] = tl[b] = np.nan
                    continue
            p = pred[j, :L, i * 8:i * 8 + 3]
            d = np.linalg.norm(p - gt[:, i * 8:i * 8 + 3], axis=1)
            end[b] = d[-1] * 1e3
            tl[b] = np.sqrt(np.mean(d ** 2)) * 1e3
            oe[b] = quat.angle_between(pred[j, L - 1, i * 8 + 3:i * 8 + 7],
                                       gt[-1, i * 8 + 3:i * 8 + 7])
            ge[b] = abs(pred[j, L - 1, i * 8 + 7] - gt[-1, i * 8 + 7])
            hold[b] = np.linalg.norm(gt[-1, i * 8:i * 8 + 3]
                                     - packed.state[g, i * 8:i * 8 + 3]) * 1e3
    out = bank.copy()
    out["end_mm"], out["tl_mm"], out["ori_end"], out["grip_end"] = end, tl, oe, ge
    out["hold_end_mm"] = hold
    return out


def summarize(res, name=""):
    """Headline numbers of an eval_bank result."""
    r = res.dropna(subset=["end_mm"])
    bins = pd.cut(r.L, [0, 4, 10, 20, 60, 1e9],
                  labels=["<=4", "5-10", "11-20", "21-60", ">60"])
    by_len = r.groupby(bins, observed=True).end_mm.mean().round(2).to_dict()
    by_rate = r.groupby("rate").tl_mm.mean().round(2).to_dict()
    return dict(name=name, n=int(len(r)), end_mm=round(r.end_mm.mean(), 3),
                tl_mm=round(r.tl_mm.mean(), 3),
                ori_end=round(r.ori_end.mean(), 4),
                grip_end=round(r.grip_end.mean(), 4),
                hold_end_mm=round(r.hold_end_mm.mean(), 3),
                gain_vs_hold=round(100 * (1 - r.end_mm.mean()
                                          / r.hold_end_mm.mean()), 1),
                by_len=by_len, tl_by_rate=by_rate)


def fmt(s):
    return (f"{s['name']:>28s}  end {s['end_mm']:6.3f} mm "
            f"({s['gain_vs_hold']:+5.1f}% vs hold)  tl {s['tl_mm']:6.3f}  "
            f"ori {s['ori_end']:.4f}  grip {s['grip_end']:.4f}  "
            f"| by len {s['by_len']}")


# ---------------------------------------------------------------------------
# activity context for the replay predictor
# ---------------------------------------------------------------------------

def make_ctx_fn(trial, med_len):
    """ctx_fn(frame, cur_state) for ShortTermPredictor: phase within the MP
    active at `frame` and the MP goal (recorded end pose, the same oracle the
    DMP library uses) relative to the current state. Zeros outside MPs."""
    seg_of = np.full(trial.n, -1)
    for i, s in enumerate(trial.mp_segments):
        seg_of[s["start"]:min(s["stop"], trial.n - 1) + 1] = i
    states = k22_to_state(trial.k22())

    def fn(frame, cur):
        f = int(np.clip(frame, 0, trial.n - 1))
        i = seg_of[f]
        out = np.zeros(CTX_DIM, np.float32)
        if i < 0:
            return out
        s = trial.mp_segments[i]
        out[0] = (f - s["start"]) / float(med_len.get(s["mp"], 60))
        out[1] = 1.0
        out[2:] = state_offsets(states[min(s["stop"], trial.n - 1)], cur)
        return out
    return fn
