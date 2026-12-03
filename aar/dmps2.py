"""Phase-aware, prefix-conditioned long-term recovery.

A library model generates a whole primitive: generate(start, goal) returns
the class's mean shape at the class's median duration. When communication is
lost mid-primitive that re-executes the part already done, at the wrong
tempo. This module adds, for any fitted model of the library,

    remainder(model, prefix, goal, ...)

the trajectory from the current pose to the goal that covers only the part
of the primitive still to be done, at the remaining duration. The phase at
the loss onset is estimated either from elapsed time ("time") or from where
on the class shape the observed prefix has got to ("shape"); the remaining
duration follows the class median or the subject's tempo estimated from the
prefix. ProMPPrefix additionally conditions the ProMP weight posterior on the
observed prefix frames, so the remainder follows this instance of the
primitive rather than the class mean and is velocity-continuous at handover.
"""
import numpy as np

from . import quat
from .dmps import ProMP, decode_traj, goal_vector, GRIP_RELATIVE


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _resample_rows(y, n_out):
    n = len(y)
    if n == n_out:
        return np.asarray(y, float).copy()
    idx = np.linspace(0, n - 1, n_out)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (idx - lo)[:, None] if np.ndim(y) == 2 else (idx - lo)
    return np.asarray(y, float)[lo] * (1 - w) + np.asarray(y, float)[hi] * w


def resample_traj(tr, n_out):
    return dict(pos=_resample_rows(tr["pos"], n_out),
                ori=quat.resample_quat(tr["ori"], n_out),
                grip=_resample_rows(tr["grip"], n_out))


def prefix_relative(prefix):
    """Observed frames of the current MP (first = MP start) -> start-relative
    y (e, 7) in the library's encoding, and the start pose."""
    p, q, g = (np.asarray(prefix["pos"], float), np.asarray(prefix["ori"], float),
               np.asarray(prefix["grip"], float))
    q0 = q[0]
    rv = quat.log_map(quat.mul(q, quat.conj(q0)[None]))
    gy = g - g[0] if GRIP_RELATIVE else g
    y = np.concatenate([p - p[0], rv, gy[:, None]], axis=1)
    return y, (p[0], q0, float(g[0]))


def estimate_phase(full_pos, cur_pos, elapsed, n_total, mode="shape",
                   lam_mm=10.0, max_phase=0.98):
    """Phase in [0, 1) of the current pose along the class trajectory.

    time : elapsed frames / expected duration
    shape: nearest point of the (start -> goal) class trajectory to the
           current pose, regularised toward the time estimate so that a
           0.25 phase deviation costs lam_mm mm.
    """
    n = len(full_pos)
    t = np.arange(n) / max(n - 1, 1)
    pt = min(elapsed / max(n_total - 1, 1), max_phase)
    if mode == "time":
        return float(pt)
    d = np.linalg.norm(full_pos - cur_pos[None], axis=1) * 1e3
    cost = d + lam_mm * np.abs(t - pt) / 0.25
    k = int(np.argmin(cost[:-1]))
    return float(min(t[k], max_phase))


def _blend(tail, cur):
    """Shift `tail` so it starts at the current pose; the shift decays
    linearly to zero so the goal is still reached exactly."""
    n = len(tail["pos"])
    s = np.linspace(0, 1, n)[:, None]
    pos = tail["pos"] + (np.asarray(cur[0]) - tail["pos"][0])[None] * (1 - s)
    dq = quat.mul(quat.normalize(cur[1]), quat.conj(tail["ori"][0]))
    rv = quat.log_map(dq)
    ori = quat.normalize(quat.mul(quat.exp_map(rv[None] * (1 - s)), tail["ori"]))
    grip = tail["grip"] + (float(cur[2]) - tail["grip"][0]) * (1 - s[:, 0])
    return dict(pos=pos, ori=ori, grip=grip)


# ---------------------------------------------------------------------------
# generic remainder for any library model
# ---------------------------------------------------------------------------

def remainder(model, prefix, goal, mode="shape", duration="median",
              n_total=None, min_rem=3, blend=True, tempo_clip=(0.5, 2.0)):
    """Trajectory for the frames after the loss onset, up to the goal.

    prefix : dict pos (e,3) ori (e,4) grip (e,) - frames of the current MP
             from its start to the current frame (e >= 1)
    goal   : (p, q, g) of the MP end
    mode   : phase estimator, "time" | "shape"
    duration: "median" (class median remaining) | "tempo" (scaled by the
             subject's tempo = shape phase / time phase)
    Returns dict(pos, ori, grip, phase, n_rem) with n_rem frames (excluding
    the current one).
    """
    e = len(prefix["pos"])
    n_total = n_total or model.n_steps
    _, start = prefix_relative(prefix)
    full = model.generate(start, goal, n_steps=n_total)
    cur = (np.asarray(prefix["pos"][-1]), np.asarray(prefix["ori"][-1]),
           float(prefix["grip"][-1]))
    phase = estimate_phase(full["pos"], cur[0], e - 1, n_total, mode)
    pt = min((e - 1) / max(n_total - 1, 1), 0.98)
    n_rem = (1 - phase) * (n_total - 1)
    if duration == "tempo" and pt > 0.05:
        tempo = float(np.clip(phase / pt, *tempo_clip))
        n_rem = n_rem / tempo
    n_rem = int(max(round(n_rem), min_rem))
    k = min(int(round(phase * (n_total - 1))), n_total - 2)
    tail = dict(pos=full["pos"][k:], ori=full["ori"][k:], grip=full["grip"][k:])
    tail = resample_traj(tail, n_rem + 1)
    out = _blend(tail, cur) if blend else tail
    return dict(pos=out["pos"][1:], ori=out["ori"][1:], grip=out["grip"][1:],
                phase=phase, n_rem=n_rem)


# ---------------------------------------------------------------------------
# ProMP with prefix conditioning
# ---------------------------------------------------------------------------

class ProMPPrefix:
    """A fitted ProMP whose weight posterior is conditioned on the observed
    prefix of the current primitive (plus the goal), then read out over the
    remaining phase."""

    def __init__(self, promp, noise_pos=1e-3, noise_rot=0.03, noise_grip=0.03,
                 n_obs=8, goal_noise=1e-10):
        assert isinstance(promp, ProMP)
        self.m = promp
        self.n_steps = promp.n_steps
        self.noise = np.array([noise_pos ** 2] * 3 + [noise_rot ** 2] * 3
                              + [noise_grip ** 2])
        self.goal_noise = goal_noise
        self.n_obs = n_obs

    def _phi_t(self, t):
        t = np.asarray(t, float)
        nb = self.m.n_basis
        c = np.linspace(0, 1, nb)
        h = 0.5 * (1.0 / (nb - 1)) ** 2 * 4
        phi = np.exp(-(t[:, None] - c[None, :]) ** 2 / (2 * h))
        return phi / phi.sum(axis=1, keepdims=True)

    def _H(self, ts):
        phi = self._phi_t(ts)
        nb, D = self.m.n_basis, self.m.dims
        H = np.zeros((len(ts) * D, D * nb))
        for r in range(len(ts)):
            for d in range(D):
                H[r * D + d, d * nb:(d + 1) * nb] = phi[r]
        return H

    def generate(self, start, goal, n_steps=None):
        return self.m.generate(start, goal, n_steps)

    def remainder(self, prefix, goal, phase, n_rem, blend=True):
        y_pref, start = prefix_relative(prefix)
        e = len(y_pref)
        ph = np.linspace(0.0, phase, e)
        sel = np.unique(np.round(np.linspace(0, e - 1,
                                             min(e, self.n_obs))).astype(int))
        obs_t = np.concatenate([ph[sel], [1.0]])
        obs_y = np.concatenate([y_pref[sel], goal_vector(start, goal)[None]])
        R = np.concatenate([np.tile(self.noise, len(sel)),
                            np.full(self.m.dims, self.goal_noise)])
        Hm = self._H(obs_t)
        z = obs_y.reshape(-1)
        S = Hm @ self.m.Sigma @ Hm.T + np.diag(R)
        K = self.m.Sigma @ Hm.T @ np.linalg.solve(S, np.eye(len(z)))
        mu_c = self.m.mu + K @ (z - Hm @ self.m.mu)
        q_t = np.linspace(phase, 1.0, n_rem + 1)
        phi = self._phi_t(q_t)
        nb = self.m.n_basis
        y = np.stack([phi @ mu_c[d * nb:(d + 1) * nb]
                      for d in range(self.m.dims)], axis=1)
        tr = decode_traj(y, start)
        cur = (np.asarray(prefix["pos"][-1]), np.asarray(prefix["ori"][-1]),
               float(prefix["grip"][-1]))
        out = _blend(tr, cur) if blend else tr
        return dict(pos=out["pos"][1:], ori=out["ori"][1:],
                    grip=out["grip"][1:], phase=phase, n_rem=n_rem)


def remainder_promp(pp, prefix, goal, mode="shape", duration="median",
                    n_total=None, min_rem=3, tempo_clip=(0.5, 2.0)):
    """remainder() using ProMPPrefix conditioning for the read-out."""
    e = len(prefix["pos"])
    n_total = n_total or pp.n_steps
    _, start = prefix_relative(prefix)
    full = pp.generate(start, goal, n_steps=n_total)
    cur_p = np.asarray(prefix["pos"][-1])
    phase = estimate_phase(full["pos"], cur_p, e - 1, n_total, mode)
    pt = min((e - 1) / max(n_total - 1, 1), 0.98)
    n_rem = (1 - phase) * (n_total - 1)
    if duration == "tempo" and pt > 0.05:
        n_rem = n_rem / float(np.clip(phase / pt, *tempo_clip))
    n_rem = int(max(round(n_rem), min_rem))
    return pp.remainder(prefix, goal, phase, n_rem)


# ---------------------------------------------------------------------------
# duration model
# ---------------------------------------------------------------------------

class DurationModel:
    """Per-class log-linear model of a primitive's duration on the
    start-to-goal displacement, fitted on training segments.

    Time-locked scoring of a multi-primitive recovery is sensitive to when
    each primitive ends; the class median ignores that a 40 mm transport
    takes longer than a 10 mm one. The subject's tempo is estimated
    separately by the rollout, from the observed prefix.
    """

    def __init__(self, min_n=12, ridge=2.0, clip=(0.4, 2.5)):
        self.min_n, self.ridge, self.clip = min_n, ridge, clip
        self.params = {}

    @staticmethod
    def _ld(disp_m):
        return np.log(np.asarray(disp_m, float) * 1e3 + 0.5)

    def fit(self, trials, keys, mp_classes):
        for mp in mp_classes:
            n, d = [], []
            for k in keys:
                tr = trials[k]
                for s in tr.mp_segments:
                    if s["mp"] != mp or s["stop"] - s["start"] < 3:
                        continue
                    a = s["arm"]
                    n.append(s["stop"] - s["start"] + 1)
                    d.append(np.linalg.norm(tr.kin[a]["pos"][s["stop"]]
                                            - tr.kin[a]["pos"][s["start"]]))
            if not n:
                self.params[mp] = (np.log(60.0), 0.0, 0.0, 60)
                continue
            ln, ld = np.log(n), self._ld(d)
            med = int(np.median(n))
            if len(n) < self.min_n:
                self.params[mp] = (np.log(med), 0.0, float(ld.mean()), med)
                continue
            ldc = ld - ld.mean()
            b = float((ldc * (ln - ln.mean())).sum() / ((ldc ** 2).sum() + self.ridge))
            self.params[mp] = (float(ln.mean()), b, float(ld.mean()), med)
        return self

    def predict(self, mp, disp_m):
        a, b, ldm, med = self.params[mp]
        n = np.exp(a + b * (float(self._ld(disp_m)) - ldm))
        return int(round(float(np.clip(n, self.clip[0] * med,
                                       self.clip[1] * med))))
