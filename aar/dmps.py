"""Library of movement-primitive models for long-term recovery (Sec. III-E).

Four models share one interface:
    fit(demos)                       demos: list of dicts with pos (n,3),
                                     ori (n,4), grip (n,)
    generate(start, goal, n_steps)   start/goal: (p, q, g) tuples
                                     -> dict(pos (n,3), ori (n,4), grip (n,))

Internal representation: trajectories are encoded relative to their start,
  y(t) = [ p(t)-p0 (3), log(q(t) x q0^-1) (3), g(t) (1) ]  in R^7,
resampled to the median length of the MP class. Generation conditions on
y(0)=0 and y(1)=goal-relative pose, then reconstructs absolute poses. The
Cartesian DMP additionally integrates the true quaternion DMP (eq. 3).

Models:
  * CartesianDMP  - eq. (2)-(5), 100 Gaussian basis, K=alpha*beta=3000,
                    canonical alpha_theta=4 (Ginesi et al. formulation)
  * ProMP         - probabilistic MP, 7 basis per dimension, Gaussian over
                    weights, conditioned on endpoints (Paraschos et al.)
  * CNMP          - conditional neural MP (Seker et al.): CNP conditioned on
                    (t, y) context points, trained per MP class
  * TLFSD         - learning from successful & failed demos (Hertel &
                    Ahmadzadeh): GMM/GMR encodings of both sets, quadratic
                    trajectory optimization attracted to the success model
                    and repelled from the failure model, endpoint-constrained
"""
import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.mixture import GaussianMixture

from . import quat

# Gripper encoding. The position and orientation dimensions of y(t) are
# start-relative, and every model conditions y(0) = 0 at generation. The
# gripper dimension is start-relative too by default (g - g0, restored on
# decode). AAR_GRIP_ENCODING=absolute encodes it absolutely instead, which
# pins every generated gripper trajectory to zero at the segment start
# regardless of the true aperture.
GRIP_RELATIVE = os.environ.get("AAR_GRIP_ENCODING", "relative") != "absolute"


# ---------------------------------------------------------------------------
# common utilities
# ---------------------------------------------------------------------------

def encode_demo(pos, ori, grip, n_steps):
    """Resample to n_steps and convert to start-relative y(t) in R^7."""
    n = len(pos)
    idx = np.linspace(0, n - 1, n_steps)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (idx - lo)[:, None]
    p = pos[lo] * (1 - w) + pos[hi] * w
    g = (grip[lo] * (1 - w[:, 0]) + grip[hi] * w[:, 0])
    q = quat.resample_quat(ori, n_steps)
    q0 = q[0]
    rv = quat.log_map(quat.mul(q, quat.conj(q0)[None]))
    gy = g - g[0] if GRIP_RELATIVE else g
    y = np.concatenate([p - p[0], rv, gy[:, None]], axis=1)
    return y, q0


def decode_traj(y, start):
    """start-relative y (n,7) + absolute start pose -> absolute trajectory."""
    p0, q0, g0 = start
    pos = y[:, :3] + np.asarray(p0)[None]
    ori = quat.mul(quat.exp_map(y[:, 3:6]), np.asarray(q0)[None])
    grip = y[:, 6] + float(g0) if GRIP_RELATIVE else y[:, 6]
    return dict(pos=pos, ori=quat.normalize(ori), grip=grip)


def goal_vector(start, goal):
    p0, q0, g0 = start
    pg, qg, gg = goal
    rv = quat.log_map(quat.mul(np.asarray(qg, float), quat.conj(np.asarray(q0, float))))
    gy = float(gg) - float(g0) if GRIP_RELATIVE else float(gg)
    return np.concatenate([np.asarray(pg) - np.asarray(p0), rv, [gy]])


class MPModelBase:
    dims = 7

    def fit(self, demos):
        raise NotImplementedError

    def generate(self, start, goal, n_steps=None):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1) Cartesian DMP (eq. 2-5) with quaternion orientation DMP (eq. 3)
# ---------------------------------------------------------------------------

class CartesianDMP(MPModelBase):
    name = "CartesianMP"

    def __init__(self, n_bfs=100, K=3000.0, alpha_s=4.0):
        self.n_bfs = n_bfs
        self.K = K                      # alpha*beta product
        self.D = 2.0 * np.sqrt(K)       # critically damped
        self.alpha_s = alpha_s

    MIN_DISP = 1e-3   # m; below this, no rotodilatation (near-static MPs)

    @staticmethod
    def _rotodilatation(g_pos):
        """Rotation+scale matrix mapping g_pos -> unit x-axis. The scale is
        floored at MIN_DISP so near-zero test goals stay in the canonical
        frame (raw-space fallback with canonical weights diverges)."""
        norm = np.linalg.norm(g_pos)
        if norm < 1e-9:
            return None
        norm = max(norm, CartesianDMP.MIN_DISP)
        u = g_pos / norm
        e = np.array([1.0, 0.0, 0.0])
        v = np.cross(u, e)
        c = float(np.dot(u, e))
        if np.linalg.norm(v) < 1e-9:
            R = np.eye(3) if c > 0 else np.diag([-1.0, -1.0, 1.0])
        else:
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R = np.eye(3) + vx + vx @ vx / (1.0 + c)
        return R / norm            # rotate then scale to unit length

    def _to_canonical(self, y):
        M = self._rotodilatation(y[-1, :3])
        if M is None:
            return y
        out = y.copy()
        out[:, :3] = y[:, :3] @ M.T
        return out

    def _theta(self, n):
        t = np.linspace(0, 1, n)
        return np.exp(-self.alpha_s * t)

    def _psi(self, theta):
        c = np.exp(-self.alpha_s * np.linspace(0, 1, self.n_bfs))
        h = 1.0 / (np.diff(c, append=c[-1] * 0.9) ** 2 + 1e-12)
        return np.exp(-h[None, :] * (theta[:, None] - c[None, :]) ** 2)

    def fit(self, demos):
        self.n_steps = int(np.median([len(d["pos"]) for d in demos]))
        n = self.n_steps
        dt = 1.0 / (n - 1)
        theta = self._theta(n)
        Psi = self._psi(theta)                      # (n, n_bfs)
        A = Psi / Psi.sum(axis=1, keepdims=True) * theta[:, None]
        from scipy.ndimage import gaussian_filter1d
        # roto-dilatation invariance [43] only for classes with substantial
        # translation; near-static MPs (Grasp/Release) are learned raw
        disps = [np.linalg.norm(d["pos"][-1] - d["pos"][0]) for d in demos]
        self.use_canonical = float(np.median(disps)) > 0.010
        W = []
        for d, disp in zip(demos, disps):
            if self.use_canonical and disp < self.MIN_DISP:
                continue                  # degenerate for a large-motion class
            y, _ = encode_demo(d["pos"], d["ori"], d["grip"], n)
            if self.use_canonical:
                y = self._to_canonical(y)
            g = y[-1]
            ys = gaussian_filter1d(y, sigma=1.5, axis=0, mode="nearest")
            dy = np.gradient(ys, dt, axis=0)
            ddy = np.gradient(dy, dt, axis=0)
            # f_target = ddy - K(g - y) + D dy   (tau=1 on normalized time)
            f_t = ddy - self.K * (g[None] - y) + self.D * dy
            # per-dimension ridge regression on A w = f_t
            w, *_ = np.linalg.lstsq(
                A.T @ A + 1e-6 * np.eye(self.n_bfs), A.T @ f_t, rcond=None)
            W.append(w)
        self.w = np.mean(W, axis=0)                 # (n_bfs, 7)
        return self

    def generate(self, start, goal, n_steps=None, obstacles=None, substeps=10):
        n = n_steps or self.n_steps
        dt = 1.0 / (n - 1) / substeps        # sub-stepped for stability
        g = goal_vector(start, goal)
        # generate positions in the canonical frame, map back afterwards
        M = self._rotodilatation(g[:3]) if getattr(self, "use_canonical", False) else None
        Minv = np.linalg.inv(M) if M is not None else None
        if M is not None:
            g = g.copy()
            g[:3] = M @ g[:3]
        theta = 1.0
        y = np.zeros(self.dims)
        dy = np.zeros(self.dims)
        out = [y.copy()]
        c = np.exp(-self.alpha_s * np.linspace(0, 1, self.n_bfs))
        h = 1.0 / (np.diff(c, append=c[-1] * 0.9) ** 2 + 1e-12)
        for i in range((n - 1) * substeps):
            psi = np.exp(-h * (theta - c) ** 2)
            f = (psi @ self.w) / (psi.sum() + 1e-12) * theta
            if obstacles and Minv is not None:
                yw = y.copy()
                yw[:3] = Minv @ y[:3]
                rep = self._obstacle_force(yw, dy, start, obstacles)
                rep[:3] = (M @ rep[:3])
            else:
                rep = self._obstacle_force(y, dy, start, obstacles)
            ddy = self.K * (g - y) - self.D * dy + f + rep
            dy = dy + ddy * dt                # semi-implicit Euler
            y = y + dy * dt
            theta += -self.alpha_s * theta * dt
            if (i + 1) % substeps == 0:
                out.append(y.copy())
        out = np.array(out)
        if Minv is not None:
            out[:, :3] = out[:, :3] @ Minv.T
        return decode_traj(out, start)

    def _obstacle_force(self, y, dy, start, obstacles):
        """Point-obstacle repulsion (Ginesi et al. potential field), applied
        on the position dimensions only."""
        if not obstacles:
            return np.zeros(self.dims)
        p = y[:3] + np.asarray(start[0])
        v = dy[:3]
        force = np.zeros(3)
        for ob in obstacles:
            r = p - np.asarray(ob)
            d = np.linalg.norm(r)
            if d < 1e-9:
                continue
            # velocity-scaled exponential repulsion
            force += 1e-3 * (r / d) * np.exp(-80.0 * d) * (1.0 + np.linalg.norm(v))
        out = np.zeros(self.dims)
        out[:3] = force
        return out


# ---------------------------------------------------------------------------
# 2) ProMP
# ---------------------------------------------------------------------------

class ProMP(MPModelBase):
    name = "ProMP"

    def __init__(self, n_basis=7, reg=1e-6):
        self.n_basis = n_basis
        self.reg = reg

    def _phi(self, n):
        t = np.linspace(0, 1, n)
        c = np.linspace(0, 1, self.n_basis)
        h = 0.5 * (1.0 / (self.n_basis - 1)) ** 2 * 4
        phi = np.exp(-(t[:, None] - c[None, :]) ** 2 / (2 * h))
        return phi / phi.sum(axis=1, keepdims=True)

    def fit(self, demos):
        self.n_steps = int(np.median([len(d["pos"]) for d in demos]))
        Phi = self._phi(self.n_steps)               # (n, nb)
        Ws = []
        for d in demos:
            y, _ = encode_demo(d["pos"], d["ori"], d["grip"], self.n_steps)
            w, *_ = np.linalg.lstsq(
                Phi.T @ Phi + self.reg * np.eye(self.n_basis), Phi.T @ y,
                rcond=None)                          # (nb, 7)
            Ws.append(w.T.ravel())                   # stack dims
        Ws = np.array(Ws)                            # (n_demos, 7*nb)
        self.mu = Ws.mean(axis=0)
        self.Sigma = np.cov(Ws.T) + 1e-8 * np.eye(len(self.mu))
        return self

    def _obs_matrix(self, n, idx):
        """Observation matrix mapping stacked weights to y at time indices."""
        Phi = self._phi(n)
        nb, D = self.n_basis, self.dims
        H = np.zeros((len(idx) * D, D * nb))
        for r, i in enumerate(idx):
            for d in range(D):
                H[r * D + d, d * nb:(d + 1) * nb] = Phi[i]
        return H

    def generate(self, start, goal, n_steps=None):
        n = n_steps or self.n_steps
        g = goal_vector(start, goal)
        H = self._obs_matrix(self.n_steps, [0, self.n_steps - 1])
        z = np.concatenate([np.zeros(self.dims), g])
        R = 1e-8 * np.eye(len(z))
        S = H @ self.Sigma @ H.T + R
        K = self.Sigma @ H.T @ np.linalg.inv(S)
        mu_c = self.mu + K @ (z - H @ self.mu)
        Phi = self._phi(n)
        nb = self.n_basis
        y = np.stack([Phi @ mu_c[d * nb:(d + 1) * nb]
                      for d in range(self.dims)], axis=1)
        return decode_traj(y, start)


# ---------------------------------------------------------------------------
# 3) CNMP
# ---------------------------------------------------------------------------

class _CNP(nn.Module):
    def __init__(self, dims=7, hid=128, r=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(1 + dims, hid), nn.ReLU(),
                                 nn.Linear(hid, hid), nn.ReLU(),
                                 nn.Linear(hid, r))
        self.dec = nn.Sequential(nn.Linear(r + 1, hid), nn.ReLU(),
                                 nn.Linear(hid, hid), nn.ReLU(),
                                 nn.Linear(hid, 2 * dims))

    def forward(self, ctx_t, ctx_y, q_t):
        # ctx_t (B,C,1) ctx_y (B,C,D) q_t (B,Q,1)
        r = self.enc(torch.cat([ctx_t, ctx_y], -1)).mean(dim=1, keepdim=True)
        r = r.expand(-1, q_t.size(1), -1)
        out = self.dec(torch.cat([r, q_t], -1))
        mu, logs = out.chunk(2, dim=-1)
        return mu, 0.01 + 0.99 * torch.nn.functional.softplus(logs)


class CNMP(MPModelBase):
    name = "CNMP"

    def __init__(self, steps=3000, lr=1e-3, device="cuda",
                 endpoint_correction=True):
        self.steps = steps
        self.lr = lr
        self.device = device if torch.cuda.is_available() else "cpu"
        # A CNP's mean at its context points only approximates the context
        # values, so the raw output misses the conditioned goal. The correction
        # removes the start/end residual with a phase ramp, leaving the
        # interior shape untouched.
        self.endpoint_correction = endpoint_correction

    def fit(self, demos):
        self.n_steps = int(np.median([len(d["pos"]) for d in demos]))
        Y = np.stack([encode_demo(d["pos"], d["ori"], d["grip"],
                                  self.n_steps)[0] for d in demos])
        self.y_scale = Y.reshape(-1, self.dims).std(axis=0) + 1e-6
        Y = Y / self.y_scale[None, None]
        T = np.linspace(0, 1, self.n_steps)
        Yt = torch.tensor(Y, dtype=torch.float32, device=self.device)
        Tt = torch.tensor(T, dtype=torch.float32, device=self.device)
        net = _CNP(self.dims).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        B = min(32, len(demos))
        n = self.n_steps
        for it in range(self.steps):
            di = torch.randint(0, len(demos), (B,), device=self.device)
            # context: endpoints always + up to 3 random interior points
            n_extra = int(torch.randint(0, 4, (1,)))
            idx = torch.cat([
                torch.zeros(B, 1, dtype=torch.long, device=self.device),
                torch.full((B, 1), n - 1, dtype=torch.long, device=self.device),
                torch.randint(0, n, (B, n_extra), device=self.device)], dim=1)
            ctx_t = Tt[idx].unsqueeze(-1)
            ctx_y = Yt[di.unsqueeze(1), idx]
            qi = torch.randint(0, n, (B, 32), device=self.device)
            q_t = Tt[qi].unsqueeze(-1)
            q_y = Yt[di.unsqueeze(1), qi]
            mu, sd = net(ctx_t, ctx_y, q_t)
            loss = (0.5 * ((q_y - mu) / sd) ** 2 + torch.log(sd)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.net = net.eval()
        return self

    def generate(self, start, goal, n_steps=None):
        n = n_steps or self.n_steps
        g = goal_vector(start, goal) / self.y_scale
        with torch.no_grad():
            ctx_t = torch.tensor([[[0.0], [1.0]]], device=self.device)
            ctx_y = torch.tensor(np.stack([np.zeros(self.dims), g])[None],
                                 dtype=torch.float32, device=self.device)
            q_t = torch.linspace(0, 1, n, device=self.device)[None, :, None]
            mu, _ = self.net(ctx_t, ctx_y, q_t)
        y = mu[0].cpu().numpy() * self.y_scale[None]
        if getattr(self, "endpoint_correction", False):
            gv = goal_vector(start, goal)
            t = np.linspace(0.0, 1.0, n)[:, None]
            y = y - y[:1] * (1.0 - t) + (gv[None] - y[-1:]) * t
        return decode_traj(y, start)


# ---------------------------------------------------------------------------
# 4) TLFSD
# ---------------------------------------------------------------------------

class TLFSD(MPModelBase):
    name = "TLFSD"

    def __init__(self, n_states=6, beta_fail=0.25, smooth=1e-4):
        self.n_states = n_states
        self.beta_fail = beta_fail
        self.smooth = smooth

    def _gmr(self, demos_y, n):
        """GMM over (t, y) -> GMR mean and per-time covariance diag."""
        t = np.tile(np.linspace(0, 1, n), len(demos_y))[:, None]
        X = np.concatenate([t, np.concatenate(demos_y, axis=0)], axis=1)
        k = min(self.n_states, max(2, len(demos_y)))
        gmm = GaussianMixture(k, covariance_type="full",
                              reg_covar=1e-8).fit(X)
        tq = np.linspace(0, 1, n)
        mu = np.zeros((n, self.dims))
        var = np.zeros((n, self.dims))
        for i, tv in enumerate(tq):
            h = np.array([w * np.exp(-0.5 * (tv - m[0]) ** 2 / c[0, 0]) /
                          np.sqrt(c[0, 0])
                          for w, m, c in zip(gmm.weights_, gmm.means_,
                                             gmm.covariances_)])
            h = h / (h.sum() + 1e-12)
            for j in range(len(h)):
                m, c = gmm.means_[j], gmm.covariances_[j]
                cond_mu = m[1:] + c[1:, 0] / c[0, 0] * (tv - m[0])
                cond_var = np.diag(c[1:, 1:] - np.outer(c[1:, 0], c[0, 1:]) / c[0, 0])
                mu[i] += h[j] * cond_mu
                var[i] += h[j] * (cond_var + cond_mu ** 2)
            var[i] -= mu[i] ** 2
        return mu, np.maximum(var, 1e-10)

    def fit(self, demos):
        self.n_steps = int(np.median([len(d["pos"]) for d in demos]))
        n = self.n_steps
        succ = [encode_demo(d["pos"], d["ori"], d["grip"], n)[0]
                for d in demos if d.get("success", True)]
        fail = [encode_demo(d["pos"], d["ori"], d["grip"], n)[0]
                for d in demos if not d.get("success", True)]
        if not succ:
            succ = fail
            fail = []
        self.mu_s, var_s = self._gmr(succ, n)
        self.w_s = 1.0 / var_s
        # normalize weights per-dim to keep the QP well-scaled
        self.w_s = self.w_s / self.w_s.mean(axis=0, keepdims=True)
        if len(fail) >= 2:
            self.mu_f, var_f = self._gmr(fail, n)
            self.w_f = 1.0 / var_f
            self.w_f = self.w_f / self.w_f.mean(axis=0, keepdims=True)
        else:
            self.mu_f = None
        return self

    def generate(self, start, goal, n_steps=None):
        n = self.n_steps
        g = goal_vector(start, goal)
        y = np.zeros((n, self.dims))
        # finite-difference curvature penalty matrix
        D2 = np.zeros((n - 2, n))
        for i in range(n - 2):
            D2[i, i:i + 3] = [1.0, -2.0, 1.0]
        S = self.smooth * (n ** 3) * (D2.T @ D2)
        for d in range(self.dims):
            W = np.diag(self.w_s[:, d])
            A = W + S
            b = W @ self.mu_s[:, d]
            if self.mu_f is not None:
                Wf = self.beta_fail * np.diag(self.w_f[:, d])
                A = A - Wf
                b = b - Wf @ self.mu_f[:, d]
                # keep positive definite
                lmin = np.linalg.eigvalsh(A).min()
                if lmin < 1e-6:
                    A = A + (1e-6 - lmin) * np.eye(n)
            # endpoint equality constraints via KKT
            C = np.zeros((2, n))
            C[0, 0] = 1.0
            C[1, -1] = 1.0
            rhs = np.array([0.0, g[d]])
            KKT = np.block([[A, C.T], [C, np.zeros((2, 2))]])
            sol = np.linalg.solve(KKT, np.concatenate([b, rhs]))
            y[:, d] = sol[:n]
        if n_steps and n_steps != n:
            idx = np.linspace(0, n - 1, n_steps)
            lo = np.floor(idx).astype(int)
            hi = np.minimum(lo + 1, n - 1)
            w = (idx - lo)[:, None]
            y = y[lo] * (1 - w) + y[hi] * w
        return decode_traj(y, start)


MODEL_REGISTRY = dict(CNMP=CNMP, CartesianMP=CartesianDMP, ProMP=ProMP,
                      TLFSD=TLFSD)
