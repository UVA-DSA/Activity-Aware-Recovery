"""Network Monitor and switching timers (Sec. III-A, III-B.3).

The monitor tracks reception times of surgeon command packets, maintains the
inter-arrival set I(k) over an observation window, and exposes median/std
statistics. After loss or out-of-order events the window is adjusted so that
one long gap spanning m missing sequence numbers contributes m+1 equal
inter-arrival estimates instead of a single huge one.
"""
import numpy as np
from collections import deque


class NetworkMonitor:
    def __init__(self, w_obs=20, nominal_dt=1.0 / 30.0):
        self.w_obs = w_obs
        self.nominal_dt = nominal_dt
        self.inter = deque(maxlen=w_obs - 1)
        self.s_last = -1
        self.t_last = None

    def prime(self, dt=None):
        """Fill the window with the nominal inter-arrival before streaming."""
        dt = dt or self.nominal_dt
        for _ in range(self.inter.maxlen):
            self.inter.append(dt)

    def on_packet(self, seq, t_recv):
        """Register reception of packet `seq` at time t_recv."""
        if self.t_last is not None and t_recv > self.t_last:
            gap = seq - self.s_last          # 1 = in order, >1 = seq gap
            dt = (t_recv - self.t_last) / max(gap, 1)
            for _ in range(max(gap, 1)):
                self.inter.append(dt)
        if seq > self.s_last:
            self.s_last = seq
            self.t_last = t_recv

    def stats(self):
        arr = np.fromiter(self.inter, dtype=float)
        if len(arr) == 0:
            return self.nominal_dt, 0.0, self.nominal_dt
        return float(np.median(arr)), float(arr.std()), float(arr.mean())


# ---------------------------------------------------------------------------
# Switching timers
# ---------------------------------------------------------------------------

class BaseTimer:
    name = "base"

    def t_switch(self, median, std, mean, d_prev):
        raise NotImplementedError

    def t_expected(self, median, std, mean):
        return median


class MeanTimer(BaseTimer):
    name = "Mean"

    def t_switch(self, median, std, mean, d_prev):
        return mean

    def t_expected(self, median, std, mean):
        return mean


class MedianTimer(BaseTimer):
    name = "Median"

    def t_switch(self, median, std, mean, d_prev):
        return median


class MedianStdTimer(BaseTimer):
    name = "Median+Std Dev"

    def t_switch(self, median, std, mean, d_prev):
        return median + std


class AdaptiveTimer(BaseTimer):
    """T_switch(k) = M(k) + c1 * c2(u_{k-1}) * sigma(k)
    c2 = gamma + (1-gamma) * tanh(delta * (1 - d_{k-1}))
    d_{k-1} = max_i |u^i_{k-1}| / |u^i|_max (eq. 1)."""
    name = "Adaptive"

    def __init__(self, c1=1.0, gamma=0.3, delta=2.0):
        self.c1, self.gamma, self.delta = c1, gamma, delta

    def t_switch(self, median, std, mean, d_prev):
        c2 = self.gamma + (1 - self.gamma) * np.tanh(self.delta * (1.0 - d_prev))
        return median + self.c1 * c2 * std


class QuantileTimer(BaseTimer):
    """Quantile-based adaptive timer.

    Maintains the empirical upper quantile q of the observation window's
    inter-arrival times; under heavy-tailed delay this directly targets a
    desired false-positive rate instead of assuming a symmetric std margin.
    The quantile level is modulated by the last command magnitude d_{k-1}:
    large motions lower the level (quicker detection), mirroring the
    adaptive timer's c2 mechanism.

    T_switch(k) = kappa * Q_level(d_{k-1})[I(k)],
    level(d) = q_hi - (q_hi - q_lo) * d
    """
    name = "Quantile-EWMA"

    def __init__(self, q_hi=0.995, q_lo=0.85, kappa=1.15):
        self.q_hi, self.q_lo, self.kappa = q_hi, q_lo, kappa
        self._inter = None

    def observe_window(self, inter):
        self._inter = np.asarray(inter, dtype=float)

    def t_switch(self, median, std, mean, d_prev):
        if self._inter is None or len(self._inter) == 0:
            return median + std
        level = self.q_hi - (self.q_hi - self.q_lo) * min(max(d_prev, 0.0), 1.0)
        return self.kappa * float(np.quantile(self._inter, level))


# no-motion command: zero translation, identity rotation, zero gripper delta
NEUTRAL_CMD = np.array([0, 0, 0, 0, 0, 0, 1, 0] * 2, dtype=float)


def normalized_magnitude(cmd, norm_max):
    """d_k of eq. (1): largest normalized axis magnitude of a command,
    measured relative to the neutral (no-motion) command."""
    return float(np.min([np.max(np.abs(cmd - NEUTRAL_CMD) / norm_max), 1.5]))
