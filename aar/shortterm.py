"""Short-term recovery predictor (Sec. III-D) and replay harness.

Wraps a recognizer and a predictor behind a per-frame API used by the
replay: the robot-side state (pose reconstructed from
executed commands), recorded video features (available on the patient side
even during network loss) and recognized MP labels form the observation
window; during a loss gap the predictor is rolled out in chunks of up to
PRED_W frames.
"""
import numpy as np
import torch

from . import quat
from .transformer import (OBS_W, PRED_W, VID_DIM, one_hot_mp, k22_to_state)
from .dataset import N_CLASSES, DT


class RobotState:
    """Patient-side robot state advanced by executed 16-dim delta commands."""

    def __init__(self, pose0):
        # pose0: dict arm -> (p, q, g)
        self.p = {a: np.array(pose0[a][0], float) for a in ("L", "R")}
        self.q = {a: np.array(pose0[a][1], float) for a in ("L", "R")}
        self.g = {a: float(pose0[a][2]) for a in ("L", "R")}

    def apply(self, cmd):
        for i, a in enumerate(("L", "R")):
            c = cmd[i * 8:(i + 1) * 8]
            self.p[a] = self.p[a] + c[:3]
            dq = np.asarray(c[3:7], float)
            if np.linalg.norm(dq) > 0.5:      # degenerate deltas -> identity
                self.q[a] = quat.apply_delta(quat.normalize(dq), self.q[a])
            self.g[a] = self.g[a] + c[7]

    def k22_row(self, cmd_prev):
        row = []
        for i, a in enumerate(("L", "R")):
            v = cmd_prev[i * 8:i * 8 + 3] / DT
            row.append(np.concatenate([self.p[a], self.q[a], [self.g[a]], v]))
        return np.concatenate(row)

    def pose(self, arm):
        return self.p[arm].copy(), self.q[arm].copy(), self.g[arm]


class ShortTermPredictor:
    """Rolling-buffer wrapper around a recognizer and a predictor."""

    def __init__(self, pred_model, rec_model=None, video=None, device="cuda",
                 use_gt_mp=None, use_gate=True, video_rec=None, ctx_fn=None):
        self.pred = pred_model.to(device).eval()
        self.rec = rec_model.to(device).eval() if rec_model is not None else None
        self.video = video          # (n, D_pred) features for the predictor
        self.video_rec = video_rec  # optional separate features for the
                                    # recognizer
        self.device = device
        self.use_gt_mp = use_gt_mp  # (n,) GT MP labels; used if rec is None
        self.use_gate = use_gate    # motion-adaptive shrinkage
        # activity context for predictors that take one (bursts.make_ctx_fn builds it from
        # the trial's MP transcript - an oracle): ctx_fn(frame, cur_state16) ->
        # (16,) [phase, valid, goal offsets]; None = no context
        self.ctx_fn = ctx_fn
        self.kin_buf = []           # per-frame 22-dim robot state rows
        self.cmd_buf = []           # per-frame executed 16-dim commands
        self.frame = 0              # current frame index (for video/GT lookup)

    def observe(self, kin_row, cmd, frame_idx):
        self.kin_buf.append(np.asarray(kin_row, np.float32))
        self.cmd_buf.append(np.asarray(cmd, np.float32))
        self.frame = frame_idx
        keep = max(2 * OBS_W, self._rec_window())
        if len(self.kin_buf) > 2 * keep:
            self.kin_buf = self.kin_buf[-keep:]
            self.cmd_buf = self.cmd_buf[-keep:]

    def _rec_window(self):
        """Frames the recognizer wants to see: its rec_window (causal
        receptive field) when it exposes one, else the 1 s observation
        window."""
        return int(getattr(self.rec, "rec_window", OBS_W)) if self.rec is not None else OBS_W

    def _window(self):
        kin = np.stack(self.kin_buf[-OBS_W:])
        cmd = np.stack(self.cmd_buf[-OBS_W:])
        if len(kin) < OBS_W:   # left-pad with first row
            pad = OBS_W - len(kin)
            kin = np.concatenate([np.repeat(kin[:1], pad, 0), kin])
            cmd = np.concatenate([np.zeros((pad, cmd.shape[1]), np.float32), cmd])
        f0 = self.frame
        if self.video is not None:
            idx = np.clip(np.arange(f0 - OBS_W + 1, f0 + 1), 0, len(self.video) - 1)
            vid = np.asarray(self.video[idx], dtype=np.float32)
        else:
            vdim = getattr(self.pred, "vid_dim", VID_DIM)
            vid = np.zeros((OBS_W, vdim), np.float32)
        return kin, cmd, vid

    def _mp_labels(self, kin, vid):
        if self.rec is not None:
            W = self._rec_window()
            if W > OBS_W:
                # long-context recognizer: feed everything buffered up to W
                # frames (left-padded), keep the labels of the last OBS_W
                kin = np.stack(self.kin_buf[-W:])
                if len(kin) < W:
                    kin = np.concatenate([np.repeat(kin[:1], W - len(kin), 0),
                                          kin])
            if self.video_rec is not None:
                f0 = self.frame
                idx = np.clip(np.arange(f0 - len(kin) + 1, f0 + 1), 0,
                              len(self.video_rec) - 1)
                vid = np.asarray(self.video_rec[idx], dtype=np.float32)
            else:
                # the recognizer may expect a different feature width than
                # the predictor (mixed-encoder stacks); zero-fill to ITS dim
                rdim = getattr(self.rec, "vid_dim", None)
                if rdim is not None and vid.shape[-1] != rdim:
                    vid = np.zeros((len(kin), rdim), np.float32)
            with torch.no_grad():
                kt = torch.tensor(kin[None], device=self.device)
                vt = torch.tensor(vid[None], device=self.device)
                logits = self.rec(kt, vt)
                return logits.argmax(-1)[0].cpu().numpy()[-OBS_W:]
        if self.use_gt_mp is not None:
            f0 = self.frame
            idx = np.clip(np.arange(f0 - OBS_W + 1, f0 + 1), 0,
                          len(self.use_gt_mp) - 1)
            return self.use_gt_mp[idx]
        return np.full(OBS_W, N_CLASSES - 1)

    def current_mp(self):
        kin, cmd, vid = self._window()
        return int(self._mp_labels(kin, vid)[-1])

    @torch.no_grad()
    def predict_gap(self, n_missing, state=None):
        """Generate n_missing replacement commands, rolling out in chunks.

        The prediction transformer outputs future pose STATES; replacement
        commands are recovered by differencing consecutive states. Buffers
        are updated as if the predicted commands were executed.
        Returns (n_missing, 16) commands.
        """
        out = []
        remaining = n_missing
        horizon = int(getattr(self.pred, "horizon", PRED_W))
        while remaining > 0:
            k = min(horizon, remaining)
            kin, cmd, vid = self._window()
            mp = self._mp_labels(kin, vid)
            kt = torch.tensor(kin[None], device=self.device)
            ct = torch.tensor(cmd[None], device=self.device)
            vt = torch.tensor(vid[None], device=self.device)
            mt = one_hot_mp(torch.tensor(mp[None], dtype=torch.long)).to(self.device)
            cur = torch.tensor(k22_to_state(kin[-1])[None].astype(np.float32),
                               device=self.device)
            if getattr(self.pred, "uses_ctx", False):
                c = (self.ctx_fn(self.frame, k22_to_state(kin[-1]))
                     if self.ctx_fn is not None else np.zeros(16, np.float32))
                ctx = torch.tensor(np.asarray(c, np.float32)[None],
                                   device=self.device)
                states = self.pred.generate(kt, ct, vt, mt, cur, steps=k,
                                            ctx=ctx)[0].cpu().numpy()
            else:
                states = self.pred.generate(kt, ct, vt, mt, cur,
                                            steps=k)[0].cpu().numpy()
            cur_np = k22_to_state(kin[-1])
            # motion-adaptive shrinkage: if the surgeon was (near-)stationary
            # over the recent window, damp predicted offsets so model noise
            # does not move the robot during pauses (positions, gripper AND
            # orientation)
            for i in range(2 if self.use_gate else 0):
                sl = slice(i * 8, i * 8 + 3)
                recent = np.abs(cmd[-10:, i * 8:i * 8 + 3]).sum()
                gate = float(np.clip(recent / 0.004, 0.05, 1.0))
                states[:, sl] = cur_np[sl] + gate * (states[:, sl] - cur_np[sl])
                gsl = i * 8 + 7
                states[:, gsl] = cur_np[gsl] + gate * (states[:, gsl] - cur_np[gsl])
                # orientation: gate the rotation from the current quaternion
                qsl = slice(i * 8 + 3, i * 8 + 7)
                q_cur = quat.normalize(cur_np[qsl])
                recent_rot = np.abs(cmd[-10:, i * 8 + 3:i * 8 + 6]).sum()
                qgate = float(np.clip(recent_rot / 0.02, 0.05, 1.0))
                for j in range(len(states)):
                    q_pred = quat.normalize(states[j, qsl])
                    rv = quat.log_map(quat.mul(q_pred, quat.conj(q_cur)))
                    ang = np.linalg.norm(rv)
                    if ang > 1e-9:
                        rv = rv / ang * min(ang * qgate, 0.5)  # cap 0.5 rad
                    states[j, qsl] = quat.mul(quat.exp_map(rv), q_cur)
            prev = cur_np
            for j in range(k):
                s = states[j]
                c = _states_to_command(prev, s)
                out.append(c)
                row = _row_from_state(s, c)
                self.observe(row, c, self.frame + 1)
                prev = s
            remaining -= k
        return np.array(out)


def _states_to_command(prev_state, next_state):
    """16-dim pose states (p3 q4 g1 per arm) -> 16-dim delta command."""
    cmd = np.zeros(16)
    for i in range(2):
        p0, p1 = prev_state[i * 8:i * 8 + 3], next_state[i * 8:i * 8 + 3]
        q0 = quat.normalize(prev_state[i * 8 + 3:i * 8 + 7])
        q1 = quat.normalize(next_state[i * 8 + 3:i * 8 + 7])
        cmd[i * 8:i * 8 + 3] = p1 - p0
        cmd[i * 8 + 3:i * 8 + 7] = quat.delta(q1, q0)
        cmd[i * 8 + 7] = next_state[i * 8 + 7] - prev_state[i * 8 + 7]
    return cmd


def _row_from_state(state, cmd):
    """Build a 22-dim K22 row from a 16-dim pose state + its command."""
    row = np.zeros(22, dtype=np.float32)
    for i in range(2):
        row[i * 11:i * 11 + 3] = state[i * 8:i * 8 + 3]
        row[i * 11 + 3:i * 11 + 7] = quat.normalize(state[i * 8 + 3:i * 8 + 7])
        row[i * 11 + 7] = state[i * 8 + 7]
        row[i * 11 + 8:i * 11 + 11] = cmd[i * 8:i * 8 + 3] / DT
    return row


def _advance_row(kin_row, cmd):
    """Advance a 22-dim K22 row by a 16-dim delta command."""
    out = kin_row.copy()
    for i in range(2):
        p = kin_row[i * 11:i * 11 + 3]
        q = kin_row[i * 11 + 3:i * 11 + 7]
        g = kin_row[i * 11 + 7]
        c = cmd[i * 8:(i + 1) * 8]
        out[i * 11:i * 11 + 3] = p + c[:3]
        dq = np.asarray(c[3:7], float)
        if np.linalg.norm(dq) > 0.5:
            out[i * 11 + 3:i * 11 + 7] = quat.apply_delta(quat.normalize(dq), q)
        out[i * 11 + 7] = g + c[7]
        out[i * 11 + 8:i * 11 + 11] = c[:3] / DT
    return out
