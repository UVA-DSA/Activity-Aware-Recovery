"""Physically-derived gripper-angle binarization and binary-state metrics.

Geometry
--------
Both tasks are executed with da Vinci EndoWrist large needle drivers
(jaw length L ~ 9 mm from pivot to tip). The recorded gripper angle is the
commanded jaw opening with a per-dataset calibration offset, so thresholds
are expressed as an opening ABOVE each dataset's fully-clamped baseline
(the 5th percentile of all recorded angles: squeeze-past-contact readings).
A jaw pair of length L holding / clearing an object of diameter d at the
tips satisfies  theta = 2*arcsin(d / (2*L)).

* Peg_Transfer - the training pegs/sleeves have a 5-7 mm graspable
  cross-section (d = 6 mm). Because the object is grasped at the jaw tips,
  first contact and guaranteed release coincide at
  2*arcsin(6/18) ~ 0.680 rad above the clamp: the jaws are "closed"
  (retaining-capable) below it and cannot retain the peg above it.
* Suturing - bench suture needles are 0.6-0.9 mm wire (with even thinner
  thread), and the contact angle varies from ~0.08 rad (tip grasp) to
  ~0.31 rad (proximal-quarter grasp) above the clamp depending on grasp
  depth and the driver's ratchet stop, so contact itself is not a stable
  threshold. The stable boundary is guaranteed release: a tip opening of
  7 mm (~10x the needle wire, and larger than any needle+thread+tissue
  bundle held in practice) = 2*arcsin(7/18) ~ 0.797 rad above the clamp.

Resulting thresholds (validated against the phase-conditional angle
distributions - grasp-hold frames sit below, approach/idle frames above):

    Peg_Transfer : -0.344 + 0.680 = +0.336 rad
    Suturing     : -1.015 + 0.797 = -0.218 rad

Binarization uses +-0.05 rad hysteresis around the threshold so borderline
ratchet flicker does not fabricate transitions.
"""
import numpy as np

from . import dataset

JAW_LEN_MM = 9.0            # EndoWrist large needle driver, pivot to tip

GEOM = {
    "Peg_Transfer": dict(obj_mm=6.0, clamp_rad=-0.344,
                         obj_note="5-7 mm training peg/sleeve at jaw tips"),
    "Suturing": dict(obj_mm=7.0, clamp_rad=-1.015,
                     obj_note="guaranteed-release tip opening, ~10x the "
                              "0.6-0.9 mm suture-needle wire"),
}

_G = GEOM[dataset.TASK]
DELTA_RAD = 2.0 * np.arcsin(_G["obj_mm"] / (2.0 * JAW_LEN_MM))
THRESHOLD = _G["clamp_rad"] + DELTA_RAD          # closed/grasping below this
HYST = 0.05                                      # rad
FS = dataset.FS


def binarize(g):
    """Gripper angle -> boolean state, True = closed/grasping.

    Hysteresis state machine: switch to closed below THRESHOLD - HYST,
    to open above THRESHOLD + HYST; hold state in between.
    """
    g = np.asarray(g, float)
    out = np.empty(len(g), bool)
    state = bool(g[0] < THRESHOLD) if len(g) else False
    lo, hi = THRESHOLD - HYST, THRESHOLD + HYST
    for i, v in enumerate(g):
        if v < lo:
            state = True
        elif v > hi:
            state = False
        out[i] = state
    return out


def transitions(b):
    """[(index, kind)] with kind 'close' (open->closed) / 'open'."""
    b = np.asarray(b, bool)
    out = []
    for i in range(1, len(b)):
        if b[i] and not b[i - 1]:
            out.append((i, "close"))
        elif b[i - 1] and not b[i]:
            out.append((i, "open"))
    return out


def bin_metrics(g_pred, g_gt, dur_s=None, max_match_s=2.0):
    """Binary gripper-state metrics between a predicted and a ground-truth
    gripper trajectory covering the same interval.

    The predicted sequence is mapped onto the ground-truth timeline by
    normalized time (nearest index) - deliberately TIME-LOCKED, because the
    binary state is exactly the timing-sensitive quantity DTW would hide.

    Returns dict:
      acc       fraction of frames with matching binary state
      dt_ms     mean |timing error| over matched state transitions (NaN if
                the ground truth has no transition in the interval)
      dt_signed mean signed timing error, + = prediction late (NaN as above)
      n_gt      number of ground-truth transitions
      miss      fraction of ground-truth transitions with no matching
                predicted transition of the same kind within max_match_s
    """
    g_gt = np.asarray(g_gt, float)
    g_pred = np.asarray(g_pred, float)
    n = len(g_gt)
    if n < 2 or len(g_pred) < 2:
        return dict(acc=np.nan, dt_ms=np.nan, dt_signed=np.nan,
                    n_gt=0, miss=np.nan)
    if dur_s is None:
        dur_s = (n - 1) / FS
    bp_raw = binarize(g_pred)
    bg = binarize(g_gt)
    idx = np.round(np.linspace(0, len(bp_raw) - 1, n)).astype(int)
    bp = bp_raw[idx]
    acc = float(np.mean(bp == bg))

    tg = [(i / (n - 1) * dur_s, k) for i, k in transitions(bg)]
    m = len(bp_raw)
    tp = [(i / (m - 1) * dur_s, k) for i, k in transitions(bp_raw)]
    dts, missed = [], 0
    used = set()
    for t_gt, kind in tg:
        cands = [(abs(t - t_gt), j, t) for j, (t, k) in enumerate(tp)
                 if k == kind and j not in used and abs(t - t_gt) <= max_match_s]
        if not cands:
            missed += 1
            continue
        _, j, t = min(cands)
        used.add(j)
        dts.append(t - t_gt)
    return dict(
        acc=acc,
        dt_ms=float(np.mean(np.abs(dts))) * 1e3 if dts else np.nan,
        dt_signed=float(np.mean(dts)) * 1e3 if dts else np.nan,
        n_gt=len(tg),
        miss=float(missed / len(tg)) if tg else np.nan)


def bin_metrics_two_arm(grip_pred, trial, onset, end):
    """Mean binary metrics over both arms for an end-to-end horizon.

    grip_pred: dict arm -> predicted gripper trajectory from `onset`.
    Ground truth is trial.kin[arm]["grip"][onset+1 : end+1].
    """
    accs, dts, sgs, ns, misses = [], [], [], 0, []
    dur = (end - onset) / FS
    for a in ("L", "R"):
        gt = trial.kin[a]["grip"][onset + 1:end + 1]
        if len(grip_pred[a]) < 2 or len(gt) < 2:
            continue
        r = bin_metrics(grip_pred[a], gt, dur_s=dur)
        accs.append(r["acc"])
        ns += r["n_gt"]
        if np.isfinite(r["dt_ms"]):
            dts.append(r["dt_ms"])
            sgs.append(r["dt_signed"])
        if np.isfinite(r["miss"]):
            misses.append(r["miss"])
    return dict(
        acc=float(np.mean(accs)) if accs else np.nan,
        dt_ms=float(np.mean(dts)) if dts else np.nan,
        dt_signed=float(np.mean(sgs)) if sgs else np.nan,
        n_gt=ns,
        miss=float(np.mean(misses)) if misses else np.nan)
