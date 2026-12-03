"""Dual-Mode Adaptive Recovery Controller (Sec. III-B).

Event-driven simulation of the patient-side controller over a replayed
packet stream. Operates at a fixed control rate; at each iteration it either
forwards received surgeon commands, generates short-term predictions during
burst loss, or hands off to long-term (DMP) recovery after Tmax.

The controller is model-agnostic: short-term and long-term generators are
callables supplied by the caller, so the same machinery serves timer
evaluation, short-term recovery with oracle detection (timer disabled) and
end-to-end recovery.
"""
import numpy as np
from enum import Enum

from .monitor import NetworkMonitor, normalized_magnitude, NEUTRAL_CMD


class Mode(Enum):
    TELEOP = 0
    SHORT_TERM = 1
    LONG_TERM = 2
    ESTOP = 3


class DualModeController:
    """Replay controller.

    Parameters
    ----------
    timer        : BaseTimer instance for T_switch.
    norm_max     : (16,) per-axis normalization maxima for d_k.
    short_term   : callable(s_missing:int) -> (16,) predicted command for the
                   next missing sequence number (or None to hold pose).
    control_dt   : control loop period (s). Packet period is 1/30 s.
    t_max        : maximum time in short-term recovery before long-term.
    w_obs        : monitor observation window (packets).
    """

    def __init__(self, timer, norm_max, short_term=None, control_dt=1.0 / 300.0,
                 t_max=2.0, w_obs=20):
        self.timer = timer
        self.norm_max = norm_max
        self.short_term = short_term
        self.control_dt = control_dt
        self.t_max = t_max
        self.monitor = NetworkMonitor(w_obs=w_obs)
        self.monitor.prime()

    def run(self, t_arr, commands, t_end=None, lost=None):
        """Simulate the control loop over one stream.

        t_arr    : (n,) arrival time of each packet (np.nan = lost)
        commands : (n, 16) surgeon commands carried by each packet
        t_end    : simulation end time (default: last send slot + 0.5 s)
        lost     : optional (n,) ground-truth loss mask; when given, the
                   detection bookkeeping (TP/FP/FN) is scored against actual
                   loss - a trigger on a merely *delayed* packet counts as a
                   false positive (Sec. IV-E.2 semantics).

        Returns a log dict with executed commands, modes, trigger events and
        per-cycle detection bookkeeping.
        """
        n = len(t_arr)
        nominal = self.monitor.nominal_dt
        t_send = np.arange(n) * nominal
        if t_end is None:
            t_end = t_send[-1] + 0.5

        # pending receive queue ordered by arrival time
        order = np.argsort(np.where(np.isnan(t_arr), np.inf, t_arr))
        order = [i for i in order if not np.isnan(t_arr[i])]
        qi = 0

        mon = self.monitor
        mode = Mode.TELEOP
        executed = []          # (time, seq, cmd, source) source: 'rx'|'pred'
        events = []            # trigger events dicts
        cycles = []            # per-cycle detection bookkeeping
        d_prev = 0.0
        t = 0.0
        st_started = None      # time short-term recovery started
        last_pred_t = None
        pred_seq = mon.s_last  # highest seq covered (received or predicted)

        while t <= t_end:
            median, std, mean = mon.stats()
            if hasattr(self.timer, "observe_window"):
                self.timer.observe_window(mon.inter)
            t_expected = self.timer.t_expected(median, std, mean)
            t_switch = self.timer.t_switch(median, std, mean, d_prev)

            # -- deliver every packet that has arrived by time t
            arrived = False
            while qi < len(order) and t_arr[order[qi]] <= t:
                s = order[qi]
                qi += 1
                if s <= pred_seq:
                    # stale (already predicted or older): discard the payload
                    # but treat it as a reconnect signal - the surgeon stream
                    # is alive (Fig. 3 Reconnect()) - and feed the monitor
                    if s > mon.s_last:
                        mon.on_packet(s, t_arr[s])
                    arrived = True
                    continue
                if s > pred_seq + 1:
                    # out-of-order: generate the missing ones first
                    for miss in range(pred_seq + 1, s):
                        cmd = self._predict(miss)
                        executed.append((t, miss, cmd, "pred"))
                        d_prev = normalized_magnitude(cmd, self.norm_max)
                    events.append(dict(t=t, kind="out_of_order", seq=s))
                mon.on_packet(s, t_arr[s])
                executed.append((t, s, commands[s].copy(), "rx"))
                if getattr(self, "on_execute", None):
                    self.on_execute(s, commands[s])
                d_prev = normalized_magnitude(commands[s], self.norm_max)
                pred_seq = s
                arrived = True

            if arrived and mode == Mode.SHORT_TERM:
                mode = Mode.TELEOP        # reconnect
                st_started = None

            dt_k = t - (mon.t_last if mon.t_last is not None else 0.0)

            # -- ground truth for detection bookkeeping
            nxt = pred_seq + 1
            missing = False
            if nxt < n:
                exp_arrival = (mon.t_last or 0.0) + t_expected
                if t > exp_arrival:
                    if lost is not None:
                        missing = bool(lost[nxt])
                    elif np.isnan(t_arr[nxt]) or t_arr[nxt] > t:
                        missing = True

            trig = False
            if mode == Mode.TELEOP and dt_k > t_switch:
                trig = True
                mode = Mode.SHORT_TERM
                st_started = t
                last_pred_t = t
                latency = t - ((mon.t_last or 0.0) + t_expected)
                events.append(dict(t=t, kind="trigger", missing=missing,
                                   dt=dt_k, t_switch=t_switch,
                                   latency=latency))
                # generate first replacement command immediately
                if nxt < n:
                    cmd = self._predict(nxt)
                    executed.append((t, nxt, cmd, "pred"))
                    d_prev = normalized_magnitude(cmd, self.norm_max)
                    pred_seq = nxt

            elif mode == Mode.SHORT_TERM:
                if st_started is not None and (t - st_started) > self.t_max:
                    mode = Mode.LONG_TERM
                    events.append(dict(t=t, kind="long_term"))
                    break     # long-term handled by caller from this point
                if last_pred_t is not None and (t - last_pred_t) >= t_expected:
                    if pred_seq + 1 < n:
                        cmd = self._predict(pred_seq + 1)
                        executed.append((t, pred_seq + 1, cmd, "pred"))
                        d_prev = normalized_magnitude(cmd, self.norm_max)
                        pred_seq += 1
                        last_pred_t = t

            cycles.append(dict(t=t, mode=mode.value, missing=missing, trig=trig))
            t += self.control_dt

        return dict(executed=executed, events=events, cycles=cycles,
                    mode=mode, t_final=t, pred_seq=pred_seq)

    def _predict(self, seq):
        if self.short_term is None:
            return NEUTRAL_CMD.copy()          # hold: the no-motion command
        return self.short_term(seq)
