"""Kalman-filter trajectory-prediction baseline (Sec. IV-C.2).

Enhanced version of Ishida et al. (IROS'23) filtering: an Unscented Kalman
Filter per instrument arm with
  * position: constant-acceleration model, state [p, v, a] (9)
  * orientation: quaternion UKF in the style of Kraft (2003) with state
    [rotation-vector error (3), angular velocity (3)] alongside a reference
    quaternion
  * gripper: constant-velocity scalar filter.

While packets arrive the filters are updated with the reconstructed absolute
pose; once packet loss is detected the filters run predict-only rollouts and
the emitted commands are the deltas of consecutive predicted states.
"""
import numpy as np
from filterpy.kalman import UnscentedKalmanFilter, MerweScaledSigmaPoints

from . import quat


def _fx_ca(x, dt):
    """Constant-acceleration transition for [p(3), v(3), a(3)]."""
    p, v, a = x[:3], x[3:6], x[6:9]
    return np.concatenate([p + v * dt + 0.5 * a * dt * dt, v + a * dt, a])


def _hx_pos(x):
    return x[:3]


class QuaternionUKF:
    """Compact Kraft-style quaternion UKF: error-state [dtheta(3), omega(3)]."""

    def __init__(self, dt, q0=None, q_proc=1e-4, r_meas=1e-5, r_omega=2.0):
        self.dt = dt
        self.q_ref = np.array([0, 0, 0, 1.0]) if q0 is None else np.asarray(q0, float)
        self.omega = np.zeros(3)
        self.P = np.eye(6) * 1e-3
        self.Q = np.diag([q_proc] * 3 + [q_proc * 10] * 3)
        self.R = np.diag([r_meas] * 3 + [r_omega] * 3)
        self.q_meas_prev = self.q_ref.copy()
        self.pts = MerweScaledSigmaPoints(6, alpha=0.3, beta=2.0, kappa=0.0)

    def predict(self):
        # propagate sigma points of [dtheta, omega]
        x = np.concatenate([np.zeros(3), self.omega])
        sig = self.pts.sigma_points(x, self.P)
        prop = []
        for s in sig:
            dth, om = s[:3], s[3:]
            q_i = quat.mul(quat.exp_map(dth), self.q_ref)
            q_i = quat.mul(quat.exp_map(om * self.dt), q_i)
            # error relative to propagated reference
            prop.append(np.concatenate([q_i, om]))
        # new reference: propagate mean
        q_new = quat.mul(quat.exp_map(self.omega * self.dt), self.q_ref)
        # convert sigma quaternions to error vectors w.r.t. q_new
        errs = np.array([np.concatenate([
            quat.log_map(quat.mul(p[:4], quat.conj(q_new))), p[4:]]) for p in prop])
        mean = np.sum(self.pts.Wm[:, None] * errs, axis=0)
        diff = errs - mean
        P = np.einsum("i,ij,ik->jk", self.pts.Wc, diff, diff) + self.Q
        # fold mean error into reference
        self.q_ref = quat.mul(quat.exp_map(mean[:3]), q_new)
        self.omega = mean[3:]
        self.P = P

    def update(self, q_meas):
        q_meas = np.asarray(q_meas, float)
        # measurement 1: rotation-vector residual of q_meas wrt reference
        z_th = quat.log_map(quat.mul(q_meas, quat.conj(self.q_ref)))
        # measurement 2: finite-difference angular velocity, with outlier
        # gating against quaternion-noise spikes in the recorded data
        z_om = quat.log_map(quat.delta(q_meas, self.q_meas_prev)) / self.dt
        if np.linalg.norm(z_om) > 4.0:
            z_om = self.omega            # reject spike -> zero innovation
        z = np.concatenate([z_th, z_om - self.omega])
        H = np.eye(6)
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ z
        self.q_ref = quat.mul(quat.exp_map(dx[:3]), self.q_ref)
        self.omega = self.omega + dx[3:]
        self.P = (np.eye(6) - K @ H) @ self.P
        self.q_meas_prev = q_meas.copy()

    @property
    def q(self):
        return quat.normalize(self.q_ref)


class ArmUKF:
    """Position + orientation + gripper filter for one instrument arm."""

    def __init__(self, dt=1.0 / 30.0, p0=None, q0=None, g0=0.0):
        self.dt = dt
        pts = MerweScaledSigmaPoints(9, alpha=0.3, beta=2.0, kappa=0.0)
        self.kf = UnscentedKalmanFilter(dim_x=9, dim_z=3, dt=dt,
                                        fx=_fx_ca, hx=_hx_pos, points=pts)
        self.kf.x = np.zeros(9)
        if p0 is not None:
            self.kf.x[:3] = p0
        self.kf.P = np.eye(9) * 1e-4
        qp = 1e-8
        self.kf.Q = np.diag([qp] * 3 + [qp * 100] * 3 + [qp * 1000] * 3)
        self.kf.R = np.eye(3) * 1e-8
        self.quf = QuaternionUKF(dt, q0=q0)
        self.g = float(g0)
        self.dg = 0.0

    def update(self, p, q, g):
        self.kf.predict()
        self.kf.update(np.asarray(p, float))
        self.quf.predict()
        self.quf.update(q)
        self.dg = 0.7 * self.dg + 0.3 * (g - self.g)
        self.g = float(g)

    def predict_step(self):
        """Predict-only rollout step; returns (p, q, g) after the step.

        Velocity/acceleration decay keeps multi-second rollouts bounded
        (surgeon motions do not extrapolate ballistically)."""
        self.kf.predict()
        self.kf.x[3:6] *= 0.98
        self.kf.x[6:9] *= 0.90
        self.quf.omega *= 0.97
        self.quf.predict()
        self.dg *= 0.93
        self.g = self.g + self.dg
        return self.kf.x[:3].copy(), self.quf.q.copy(), self.g


class DualArmUKF:
    """Convenience wrapper matching the 16-dim command layout (L8+R8)."""

    def __init__(self, dt, pose0):
        # pose0: dict arm -> (p, q, g)
        self.arms = {a: ArmUKF(dt, *pose0[a]) for a in ("L", "R")}
        self.last = {a: (np.array(pose0[a][0], float),
                         np.array(pose0[a][1], float),
                         float(pose0[a][2])) for a in ("L", "R")}

    def update_abs(self, poses):
        for a in ("L", "R"):
            p, q, g = poses[a]
            self.arms[a].update(p, q, g)
            self.last[a] = (np.asarray(p, float), np.asarray(q, float), float(g))

    def predict_command(self):
        """One predict step -> 16-dim delta command."""
        cmd = np.zeros(16)
        for i, a in enumerate(("L", "R")):
            p_prev, q_prev, g_prev = self.last[a]
            p, q, g = self.arms[a].predict_step()
            cmd[i * 8:i * 8 + 3] = p - p_prev
            cmd[i * 8 + 3:i * 8 + 7] = quat.delta(q, q_prev)
            cmd[i * 8 + 7] = g - g_prev
            self.last[a] = (p, q, g)
        return cmd
