"""Quaternion utilities (w-last convention: [x, y, z, w], matching DESK CSVs)."""
import numpy as np


def normalize(q, axis=-1):
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q, axis=axis, keepdims=True)
    n = np.where(n < 1e-12, 1.0, n)
    return q / n


def conj(q):
    q = np.asarray(q, dtype=float)
    out = q.copy()
    out[..., :3] *= -1.0
    return out


def mul(q1, q2):
    """Hamilton product q1*q2 for [x,y,z,w] arrays (broadcastable)."""
    q1 = np.asarray(q1, dtype=float)
    q2 = np.asarray(q2, dtype=float)
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], axis=-1)


def delta(q_next, q_prev):
    """Incremental rotation dq such that q_next = dq * q_prev.

    Sign-fixed so that dq has positive scalar part (shortest rotation).
    """
    dq = mul(q_next, conj(q_prev))
    dq = normalize(dq)
    flip = dq[..., 3:4] < 0
    return np.where(flip, -dq, dq)


def apply_delta(dq, q):
    return normalize(mul(dq, q))


def angle_between(q1, q2):
    """Geodesic angle 2*arccos(|<q1,q2>|) in radians."""
    d = np.abs(np.sum(np.asarray(q1) * np.asarray(q2), axis=-1))
    d = np.clip(d, -1.0, 1.0)
    return 2.0 * np.arccos(d)


def log_map(q):
    """Quaternion logarithm -> rotation vector (3,). q must be normalized."""
    q = normalize(q)
    v, w = q[..., :3], q[..., 3]
    n = np.linalg.norm(v, axis=-1)
    angle = 2.0 * np.arctan2(n, w)
    # wrap to [-pi, pi] for shortest path
    angle = np.where(angle > np.pi, angle - 2 * np.pi, angle)
    scale = np.where(n < 1e-12, 0.0, angle / np.where(n < 1e-12, 1.0, n))
    return v * scale[..., None]


def exp_map(r):
    """Rotation vector -> quaternion [x,y,z,w]."""
    r = np.asarray(r, dtype=float)
    angle = np.linalg.norm(r, axis=-1)
    half = angle / 2.0
    scale = np.where(angle < 1e-12, 0.5, np.sin(half) / np.where(angle < 1e-12, 1.0, angle))
    xyz = r * scale[..., None]
    w = np.cos(half)
    return normalize(np.concatenate([xyz, w[..., None]], axis=-1))


def slerp(q0, q1, t):
    q0, q1 = normalize(q0), normalize(q1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    d = min(d, 1.0)
    theta = np.arccos(d)
    if theta < 1e-8:
        return normalize(q0 + t * (q1 - q0))
    return (np.sin((1 - t) * theta) * q0 + np.sin(t * theta) * q1) / np.sin(theta)


def resample_quat(qs, n_out):
    """Resample a quaternion trajectory (n_in, 4) to n_out samples via slerp."""
    qs = np.asarray(qs, dtype=float)
    n_in = len(qs)
    if n_in == n_out:
        return qs.copy()
    out = np.zeros((n_out, 4))
    src_t = np.linspace(0, n_in - 1, n_out)
    for i, t in enumerate(src_t):
        lo = int(np.floor(t))
        hi = min(lo + 1, n_in - 1)
        out[i] = slerp(qs[lo], qs[hi], t - lo)
    return out
