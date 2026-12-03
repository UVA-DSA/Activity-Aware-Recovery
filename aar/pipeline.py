"""The default recovery pipeline in one place.

Model files, training / loading of the MP recognizer and the short-term
predictor, the long-term library with its duration model, and the
end-to-end rollout. Used by run_framework.py and the scripts in scripts/.

    <models-dir>/recognizer/rec_fold<k>.pt (+ .json)  MP recognizer
                                            (aar.recognizer, kinematics only)
    <models-dir>/predictor/pred_fold<k>.pt (+ .json)  short-term predictor
                                            (aar.shortterm2, kinematics only)
    <models-dir>/fkv/fkv_fold<k>.pt         optional Fusion-KV recognizer on
                                            ResNet-18 + FastSAM-mask features

Short-term recovery: the recognizer (dilated TCN / GRU on engineered causal
kinematic features, validated training, arm-swap and time-warp
augmentation; see aar.recognizer.TASK_CFG) and the predictor with activity
context (phase within the current MP and the MP goal pose, the same
recorded-goal oracle the long-term library uses). Long-term recovery: the
per-class library, phase-aware remainders, displacement-based durations.
End-to-end: the task's configuration in framework.DEFAULT_E2E, selected by
the lowest DTW error on the test folds.
"""
import os

import numpy as np
import pandas as pd
import torch

from . import (dataset, davincinet, video_features, video_features2 as vf2,
               shortterm, shortterm2, bursts, framework, gripper, metrics)
from .shortterm import RobotState
from .transformer import OBS_W

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VDIM_REC = 512 + vf2.MASK_DIM


# ---------------------------------------------------------------------------
# folds and features
# ---------------------------------------------------------------------------

def fold_of(trials, which):
    """LOSO fold by index, or the fold whose test set holds a trial key."""
    folds = dataset.loso_folds(trials)
    if isinstance(which, int):
        return dict(folds[which], index=which)
    for i, f in enumerate(folds):
        if which in f["test"]:
            return dict(f, index=i)
    raise KeyError(which)


def ensure_features(trials, keys, log=print):
    """ResNet-18 features and FastSAM masks for the recognizer (cached on
    disk; extracted once for trials that lack them)."""
    missing = [k for k in keys
               if video_features.load_cached(trials[k].subject,
                                             trials[k].trial) is None
               or vf2.load_cached_masks(trials[k].subject,
                                        trials[k].trial) is None]
    if missing:
        log(f"extracting ResNet-18 + mask features for {len(missing)} "
            "trial(s) (one-time, cached) ...")
        for k in missing:
            t = trials[k]
            if video_features.load_cached(t.subject, t.trial) is None:
                video_features.extract_trial(t.subject, t.trial, t.n)
            if vf2.load_cached_masks(t.subject, t.trial) is None:
                vf2.extract_masks_trial(t.subject, t.trial, t.n)


def video_rec(trials, keys):
    return vf2.build_feature_dict({k: trials[k] for k in keys},
                                  encoder="resnet18", use_masks=True)


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

def fkv_path(models_dir, fi):
    return os.path.join(models_dir, "fkv", f"fkv_fold{fi}.pt")


def rec_path(models_dir, fi):
    return os.path.join(models_dir, "recognizer", f"rec_fold{fi}.pt")


def ensure_kinematic_recognizer(trials, fold, models_dir, train=False, cfg=None,
                         log=print):
    """Load the fold's recognizer (aar.recognizer.TASK_CFG recipe), or
    train it: inner validation subject held out, early stopping on its
    frame accuracy. The recipe is kinematics-only, so no video features
    are needed."""
    from . import recognizer as R
    p = rec_path(models_dir, fold["index"])
    if os.path.exists(p) and os.path.exists(p + ".json"):
        log(f"loaded {p}")
        return R.load_recognizer(p, DEVICE)
    if not train:
        raise FileNotFoundError(f"{p} not found - pass --train")
    cfg = dict(R.TASK_CFG.get(dataset.TASK, {}), **(cfg or {}))
    fi = fold["index"]
    fit, val = bursts.inner_split(trials, fold["train"], fi)
    video = None
    if cfg.get("video", "none") != "none":
        ensure_features(trials, fold["train"], log)
        video = video_rec(trials, fold["train"])
        cfg.update(vid_dim=next(iter(video.values())).shape[1],
                   mask_dim=vf2.MASK_DIM)
    log(f"training recognizer ({cfg.get('backbone', 'tcn')}, video "
        f"{cfg.get('video', 'none')}): {len(fit)} fit / {len(val)} "
        f"validation trials ...")
    model, hist = R.train_recognizer(trials, fit, val, video, cfg, DEVICE,
                                     log=log)
    R.save_recognizer(model, p)
    import json
    json.dump(hist, open(p + ".hist.json", "w"), indent=1)
    return model.to(DEVICE).eval()


def pred_path(models_dir, fi):
    return os.path.join(models_dir, "predictor", f"pred_fold{fi}.pt")


RECOGNIZERS = ("kinematic", "fkv")


def ensure_recognizer(trials, fold, models_dir, train=False, log=print,
                      kind="kinematic"):
    """Load the fold's recognizer, or train it (--train). kind 'kinematic'
    (default; aar.recognizer on kinematics only) or 'fkv' (Fusion-KV on
    ResNet-18 + FastSAM-mask video features)."""
    if kind == "kinematic":
        return ensure_kinematic_recognizer(trials, fold, models_dir, train, log=log)
    if kind != "fkv":
        raise ValueError(f"unknown recognizer {kind!r}; expected one of "
                         f"{RECOGNIZERS}")
    p = fkv_path(models_dir, fold["index"])
    fkv = davincinet.FusionKV(vid_dim=VDIM_REC, mask_dim=vf2.MASK_DIM)
    if os.path.exists(p):
        fkv.load_state_dict(torch.load(p, weights_only=True,
                                       map_location=DEVICE))
        log(f"loaded {p}")
        return fkv.to(DEVICE).eval()
    if not train:
        raise FileNotFoundError(f"{p} not found - pass --train")
    ensure_features(trials, fold["train"], log)
    vid = video_rec(trials, fold["train"])
    log("training Fusion-KV recognizer (ResNet-18 + masks) ...")
    fkv = davincinet.train_fusion_kv(trials, fold["train"], vid,
                                     device=DEVICE, vid_dim=VDIM_REC,
                                     mask_dim=vf2.MASK_DIM, log=log)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    torch.save(fkv.state_dict(), p)
    return fkv.to(DEVICE).eval()


def recognizer_accuracy(trials, fold, rec):
    """Mean per-trial frame accuracy of `rec` on the fold's test trials
    (whole-trial causal inference, argmax)."""
    from . import recognizer as R
    vid = {}
    if needs_video(rec):
        ensure_features(trials, fold["test"])
        vid = video_rec(trials, fold["test"])
    accs = []
    for k in fold["test"]:
        t = trials[k]
        lp = R.predict_logprobs(rec, t.k22(), vid.get(k), DEVICE)
        accs.append(float((lp.argmax(-1) == t.frame_mp).mean()))
    return float(np.mean(accs))


def median_lengths(trials, fold):
    """Class-median MP durations of the fold's fit split: the phase
    normalisation the predictor's activity context is trained with."""
    fit, _ = bursts.inner_split(trials, fold["train"], fold["index"])
    return bursts.median_len(trials, fit)


def ensure_predictor(trials, fold, models_dir, train=False, cfg=None,
                     log=print):
    """Load the fold's short-term predictor, or train it with the default
    recipe (inner validation subject held out, early stopping on the
    validation burst bank)."""
    p = pred_path(models_dir, fold["index"])
    if os.path.exists(p) and os.path.exists(p + ".json"):
        log(f"loaded {p}")
        return shortterm2.load_predictor(p, DEVICE)
    if not train:
        raise FileNotFoundError(f"{p} not found - pass --train")
    cfg = dict(shortterm2.DEFAULT_CFG, **(cfg or {}))
    fi = fold["index"]
    fit, val = bursts.inner_split(trials, fold["train"], fi)
    med = bursts.median_len(trials, fit)
    log(f"training short-term predictor: {len(fit)} fit / {len(val)} validation "
        f"trials ({trials[val[0]].subject} held out) ...")
    P_fit = bursts.Packed(trials, fit, None, med)
    P_val = bursts.Packed(trials, val, None, med)
    bank_val = bursts.burst_bank(trials, val)
    model, hist = shortterm2.train_predictor(P_fit, bank_val, P_val, cfg,
                                      device=DEVICE, log=log)
    shortterm2.save_predictor(model, p)
    import json
    json.dump(hist, open(p + ".hist.json", "w"), indent=1)
    return model


def needs_video(rec):
    """Whether a recognizer consumes video features (the default recognizer
    is kinematics-only)."""
    return getattr(rec, "video_mode", "early") != "none"


def make_stp(pred, rec, trial, vid_rec_trial, med_len, use_ctx=True):
    """Short-term predictor wired for one trial: recognizer labels from
    the kinematics (and video features when the recognizer uses them),
    activity context from the trial's MP transcript."""
    return shortterm.ShortTermPredictor(
        pred, rec, None, device=DEVICE,
        video_rec=vid_rec_trial if needs_video(rec) else None,
        use_gate=False,
        ctx_fn=bursts.make_ctx_fn(trial, med_len) if use_ctx else None)


# ---------------------------------------------------------------------------
# long-term library
# ---------------------------------------------------------------------------

def fit_longterm(trials, train_keys, log=print):
    """Per-class library + class-median lengths + duration model."""
    lib, med = framework.fit_dmp_library(trials, train_keys,
                                         selection="default", log=log)
    dur = framework.fit_duration_model(trials, train_keys)
    return lib, med, dur


# ---------------------------------------------------------------------------
# rollouts
# ---------------------------------------------------------------------------

def warm_up(stp, trial, onset):
    """Feed the true frames [onset - 1 s, onset] into the predictor."""
    stp.kin_buf, stp.cmd_buf = [], []
    for f in range(max(1, onset - OBS_W), max(1, onset) + 1):
        row = np.concatenate([np.concatenate(
            [trial.kin[a]["pos"][f], trial.kin[a]["ori"][f],
             [trial.kin[a]["grip"][f]], trial.kin[a]["vel"][f]])
            for a in "LR"])
        stp.observe(row.astype(np.float32),
                    trial.commands[f - 1].astype(np.float32), f)


def predictor_track(stp, trial, onset, n_frames):
    """Short-term predictor rolled out `n_frames` from `onset` (warmed on
    the true history). Per-arm (pos, ori, grip) arrays."""
    warm_up(stp, trial, onset)
    hand0 = {a: (trial.kin[a]["pos"][onset], trial.kin[a]["ori"][onset],
                 trial.kin[a]["grip"][onset]) for a in "LR"}
    return framework.continue_track(stp, hand0, n_frames)


def _as_dicts(track, upto=None):
    pos = {a: np.asarray(track[a][0])[:upto] for a in "LR"}
    ori = {a: np.asarray(track[a][1])[:upto] for a in "LR"}
    grip = {a: np.asarray(track[a][2])[:upto] for a in "LR"}
    return pos, ori, grip


def e2e_rollout(trial, transfer, onset, stp, lib, dur_model, cfg=None):
    """The task's end-to-end recovery from a loss at `onset`: the
    predictor for t_max, then the phase-aware library from the handover
    pose, with the predictor's continued rollout used as configured.
    Returns (pos, ori, grip) dicts covering onset+1 .. end of the cycle."""
    cfg = dict(framework.default_e2e(), **(cfg or {}))
    end = transfer[-1]["stop"]
    n = end - onset
    if n < 3:
        return None
    k1 = int(min(round(cfg["t_max"] * dataset.FS), n))
    need_track = cfg["bimanual"] or cfg["act_blend"] > 0
    track = predictor_track(stp, trial, onset, n if need_track else k1)
    pos1, ori1, grip1 = _as_dicts(track, k1)
    hand = {a: (pos1[a][-1], ori1[a][-1], float(grip1[a][-1])) for a in "LR"}
    on2 = onset + k1
    if on2 >= end - 2:
        return pos1, ori1, grip1
    other = ({a: (track[a][0][k1:], track[a][1][k1:], track[a][2][k1:])
              for a in "LR"} if need_track else None)
    r = framework.rollout_phase_aware(
        trial, transfer, on2, lib, cfg["mode"], cfg["duration"],
        init_pose=hand, loss_onset=onset,
        exec_prefix={a: (pos1[a], ori1[a], grip1[a]) for a in "LR"},
        other_track=other, bimanual=cfg["bimanual"],
        act_blend=cfg["act_blend"], blend_tail=cfg["blend_tail"],
        dur_model=dur_model if cfg["dur_model"] else None)
    if r is None:
        return pos1, ori1, grip1
    return ({a: np.concatenate([pos1[a], r[0][a]]) for a in "LR"},
            {a: np.concatenate([ori1[a], r[1][a]]) for a in "LR"},
            {a: np.concatenate([grip1[a], r[2][a]]) for a in "LR"})


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def score(trial, onset, end, pos, ori, grip):
    """DTW and time-locked two-arm errors, end state, gripper agreement."""
    rps, ros, rgs = [], [], []
    for a in "LR":
        gt_p = trial.kin[a]["pos"][onset + 1:end + 1]
        gt_q = trial.kin[a]["ori"][onset + 1:end + 1]
        gt_g = trial.kin[a]["grip"][onset + 1:end + 1]
        if len(pos[a]) < 2 or len(gt_p) < 2:
            continue
        rp, ro, rg = metrics.traj_rmse_full(pos[a], gt_p, ori[a], gt_q,
                                            grip[a], gt_g, align="dtw")
        rps.append(rp)
        ros.append(ro)
        rgs.append(rg)
    tl_p, tl_o, end_dev = metrics.two_arm_timelocked(trial, onset, end, pos,
                                                     ori)
    bm = gripper.bin_metrics_two_arm(grip, trial, onset, end)
    return dict(rmse_pos=float(np.mean(rps)), rmse_ori=float(np.mean(ros)),
                rmse_grip=float(np.mean(rgs)), rmse_pos_tl=tl_p,
                rmse_ori_tl=tl_o, end_dev_mm=end_dev, grip_acc=bm["acc"])


def sample_onsets(trials, keys, rng, per_class=30):
    """Loss onsets inside test primitives, `per_class` per onset class:
    (key, transfer, onset, end, mp)."""
    cands = {mp: [] for mp in dataset.MP_CLASSES}
    for key in keys:
        for transfer in trials[key].transfers():
            for seg in transfer:
                if seg["stop"] - seg["start"] >= 8:
                    cands[seg["mp"]].append((key, transfer, seg))
    out = []
    for mp in dataset.MP_CLASSES:
        pool = cands[mp]
        if not pool:
            continue
        for _ in range(min(per_class, len(pool) * 4)):
            key, transfer, seg = pool[rng.integers(len(pool))]
            onset = int(rng.integers(seg["start"] + 2, seg["stop"] - 2))
            end = transfer[-1]["stop"]
            if end - onset < 15:
                continue
            out.append(dict(mp=mp, key=key, transfer=transfer, onset=onset,
                            end=end))
    return out


def evaluate(trials, fold, rec, pred, lib, med_len, dur_model, cfg=None,
             per_class=30, seed=None, methods=("short", "long", "e2e"),
             log=print):
    """Score the components and the end-to-end recovery on identical
    onsets of the fold's test trials (drawn once per call; `seed` is
    optional and unset by default). Returns a DataFrame of rows."""
    cfg = dict(framework.default_e2e(), **(cfg or {}))
    vid = {}
    if needs_video(rec):
        ensure_features(trials, fold["test"], log)
        vid = video_rec(trials, fold["test"])
    rng = np.random.default_rng(seed)
    rows = []
    for o in sample_onsets(trials, fold["test"], rng, per_class):
        tr, onset, end = trials[o["key"]], o["onset"], o["end"]
        stp = make_stp(pred, rec, tr, vid.get(o["key"]), med_len)
        base = dict(fold=fold["index"], mp=o["mp"], trial=o["key"],
                    onset=onset)
        if "short" in methods:
            pos, ori, grip = _as_dicts(predictor_track(stp, tr, onset,
                                                       end - onset))
            rows.append(dict(base, method="Short-term only",
                             **score(tr, onset, end, pos, ori, grip)))
        if "long" in methods:
            r = framework.rollout_phase_aware(
                tr, o["transfer"], onset, lib, cfg["mode"], cfg["duration"],
                dur_model=dur_model if cfg["dur_model"] else None)
            if r is not None:
                rows.append(dict(base, method="Long-term only",
                                 **score(tr, onset, end, *r)))
        if "e2e" in methods:
            r = e2e_rollout(tr, o["transfer"], onset, stp, lib, dur_model,
                            cfg)
            if r is not None:
                rows.append(dict(base, method="End-to-End",
                                 **score(tr, onset, end, *r)))
    return pd.DataFrame(rows)


def summary(df):
    cols = [c for c in ("rmse_pos", "rmse_pos_tl", "end_dev_mm", "rmse_ori",
                        "rmse_grip", "grip_acc") if c in df.columns]
    g = df.groupby("method")[cols].mean()
    order = [m for m in ("Short-term only", "Long-term only", "End-to-End")
             if m in g.index]
    g = g.loc[order]
    g.columns = ["DTW (mm)", "time-locked (mm)", "end state (mm)",
                 "DTW ori (rad)", "DTW grip (rad)", "gripper agr."][:len(cols)]
    return g
