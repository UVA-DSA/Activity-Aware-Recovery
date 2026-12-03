"""Evaluation metrics: DTW-aligned and index-paired RMSE for position (mm),
orientation (rad) and gripper angle (rad)."""
import numpy as np

from . import quat


def _dtw_path(a, b):
    """Classic DTW path between two (n,d)/(m,d) trajectories (euclidean)."""
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    # pairwise distances
    dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    for i in range(1, n + 1):
        row = dist[i - 1]
        for j in range(1, m + 1):
            D[i, j] = row[j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    # backtrack
    path = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]])
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    return path[::-1]


def traj_rmse(p_pred, p_orig, q_pred=None, q_orig=None, align="dtw"):
    """RMSE between predicted and original trajectories (eqs. 9-10).

    Positions in meters -> returned in mm. Orientation RMSE in radians.
    align='dtw': DTW on positions aligns the pairs and the same
    correspondence is used for orientation. Any other value pairs the
    samples by index over the common length.
    """
    p_pred = np.asarray(p_pred, float)
    p_orig = np.asarray(p_orig, float)
    if align == "dtw":
        path = _dtw_path(p_pred, p_orig)
        ii = np.array([i for i, _ in path])
        jj = np.array([j for _, j in path])
    else:
        k = min(len(p_pred), len(p_orig))
        ii = jj = np.arange(k)

    dp = np.linalg.norm(p_pred[ii] - p_orig[jj], axis=1)
    rmse_pos = float(np.sqrt(np.mean(dp ** 2))) * 1000.0

    rmse_ori = None
    if q_pred is not None and q_orig is not None:
        ang = quat.angle_between(np.asarray(q_pred)[ii], np.asarray(q_orig)[jj])
        rmse_ori = float(np.sqrt(np.mean(ang ** 2)))
    return rmse_pos, rmse_ori


def traj_rmse_full(p_pred, p_orig, q_pred=None, q_orig=None,
                   g_pred=None, g_orig=None, align="dtw"):
    """traj_rmse extended with a gripper-angle RMSE term (rad).

    RMSE_g = sqrt(1/n sum (g_pred - g_orig)^2), evaluated on the same
    position-based correspondence (DTW path or time-locked pairing) used for
    the position/orientation terms, so all three metrics describe the same
    alignment. Returns (rmse_pos_mm, rmse_ori_rad, rmse_grip_rad).
    """
    p_pred = np.asarray(p_pred, float)
    p_orig = np.asarray(p_orig, float)
    if align == "dtw":
        path = _dtw_path(p_pred, p_orig)
        ii = np.array([i for i, _ in path])
        jj = np.array([j for _, j in path])
    else:
        k = min(len(p_pred), len(p_orig))
        ii = jj = np.arange(k)
    dp = np.linalg.norm(p_pred[ii] - p_orig[jj], axis=1)
    rmse_pos = float(np.sqrt(np.mean(dp ** 2))) * 1000.0
    rmse_ori = None
    if q_pred is not None and q_orig is not None:
        ang = quat.angle_between(np.asarray(q_pred)[ii], np.asarray(q_orig)[jj])
        rmse_ori = float(np.sqrt(np.mean(ang ** 2)))
    rmse_grip = None
    if g_pred is not None and g_orig is not None:
        dg = np.asarray(g_pred, float)[ii] - np.asarray(g_orig, float)[jj]
        rmse_grip = float(np.sqrt(np.mean(dg ** 2)))
    return rmse_pos, rmse_ori, rmse_grip


def two_arm_timelocked(trial, onset, end, pos, ori):
    """Time-locked counterpart of the two-arm DTW RMSE, plus the end-state
    deviation. The recovery is resampled onto the surgeon's timeline by
    normalised time (a recovery of a different total length is stretched or
    compressed to the surgeon's; no local warping is allowed). Returns
    (rmse_pos_mm, rmse_ori_rad, end_dev_mm) averaged over the arms."""
    rps, ros, ends = [], [], []
    for a in ("L", "R"):
        gt_p = trial.kin[a]["pos"][onset + 1:end + 1]
        gt_q = trial.kin[a]["ori"][onset + 1:end + 1]
        P, Q = np.asarray(pos[a]), np.asarray(ori[a])
        if len(P) < 2 or len(gt_p) < 2:
            continue
        idx = np.round(np.linspace(0, len(P) - 1, len(gt_p))).astype(int)
        rp, ro = traj_rmse(P[idx], gt_p, Q[idx], gt_q, align="none")
        rps.append(rp)
        ros.append(ro)
        ends.append(float(np.linalg.norm(P[-1] - gt_p[-1])) * 1e3)
    if not rps:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(rps)), float(np.mean(ros)), float(np.mean(ends))
