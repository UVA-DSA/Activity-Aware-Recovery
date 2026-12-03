"""Packet / communication loss emulation (Sec. IV-B of the paper).

Four-state Gilbert-Elliott Markov chain (S0 Good, S1 Bad, S2/S3 intermediate)
governs the network QoS. In each state, loss bursts start with a per-state
initiation probability and their length (in packets) follows a heavy-tailed
Pareto type II (Lomax) distribution sampled by inverse transform (eq. 8).
Lomax scale parameters are calibrated with Monte-Carlo simulation and
differential evolution to hit target average loss rates (5%..50%).

Delays: exponential innovations (mean configurable) filtered by an AR(1)
process (consecutive packets share queueing state) are added to the nominal
30 Hz transmission times; the channel is order-preserving (FIFO) by default.

Communication loss: a complete interruption of >= 2 s.
"""
import numpy as np
from scipy.optimize import differential_evolution

FS = 30.0
DT = 1.0 / FS

# Sticky 4-state chain: S0 good, S2 light, S3 heavy, S1 bad.
# Structure adapted from Gilbert-Elliott-style WLAN models (da Silva & Pedroso
# 2022); exact per-state loss behaviour is calibrated by DE below, as in the
# paper.
P_TRANS = np.array([
    #  S0     S1     S2     S3
    [0.965, 0.005, 0.025, 0.005],   # from S0 (Good)
    [0.020, 0.900, 0.030, 0.050],   # from S1 (Bad)
    [0.060, 0.010, 0.900, 0.030],   # from S2
    [0.020, 0.060, 0.040, 0.880],   # from S3
])

# Per-state burst-initiation probability multipliers (relative severity) and
# Lomax tail parameters nu (tail heaviness). Scale lambda_i and a global
# initiation gain are fitted by DE per target loss rate.
STATE_SEVERITY = np.array([0.05, 1.0, 0.25, 0.55])
NU = np.array([2.5, 1.5, 2.2, 1.8])          # heavier tail in worse states


def lomax_sample(rng, nu, lam):
    """Inverse-transform sample of Pareto II (eq. 8): X = lam*((1-U)^(-1/nu)-1)."""
    u = rng.uniform()
    return lam * ((1.0 - u) ** (-1.0 / nu) - 1.0)


_P_CUM = np.cumsum(P_TRANS, axis=1)


def simulate_loss_mask(n_packets, p_init_gain, lam_scale, rng):
    """Return boolean mask (True = packet lost) for a stream of n_packets."""
    lost = np.zeros(n_packets, dtype=bool)
    state = 0
    i = 0
    u = rng.uniform(size=3 * n_packets + 8)   # pre-drawn uniforms
    ui = 0
    while i < n_packets:
        if ui + 3 > len(u):
            u = rng.uniform(size=3 * n_packets)
            ui = 0
        # burst initiation in current state
        p_start = p_init_gain * STATE_SEVERITY[state]
        if u[ui] < p_start:
            bll = max(1, int(np.ceil(
                lam_scale * ((1.0 - u[ui + 1]) ** (-1.0 / NU[state]) - 1.0))))
            lost[i:i + bll] = True
            i += bll
        else:
            i += 1
        # Markov transition (per packet/burst event)
        state = int(np.searchsorted(_P_CUM[state], u[ui + 2]))
        ui += 3
    return lost


class LossModel:
    """Calibrated loss model for a target average loss rate."""

    def __init__(self, target_rate, p_init_gain, lam_scale):
        self.target_rate = target_rate
        self.p_init_gain = p_init_gain
        self.lam_scale = lam_scale

    def sample_mask(self, n_packets, rng):
        return simulate_loss_mask(n_packets, self.p_init_gain, self.lam_scale, rng)


def calibrate(target_rate, n_mc=40, n_packets=3000, seed=None, maxiter=25, verbose=False):
    """Differential-evolution calibration of (p_init_gain, lam_scale).

    The Monte-Carlo streams are drawn once per calibration and reused for
    every candidate (common random numbers), so the objective is
    deterministic within one call. `seed` is optional and unset by default.
    """
    stream = int(np.random.SeedSequence(seed).generate_state(1)[0])

    def objective(x):
        p_gain, lam = x
        rng = np.random.default_rng(stream)
        rates = [simulate_loss_mask(n_packets, p_gain, lam, rng).mean()
                 for _ in range(n_mc)]
        return abs(np.mean(rates) - target_rate)

    res = differential_evolution(
        objective,
        bounds=[(1e-4, 0.6), (0.2, 12.0)],
        seed=seed, maxiter=maxiter, tol=1e-4, polish=False, popsize=12,
        updating="deferred", workers=1,
    )
    if verbose:
        print(f"target {target_rate:.2f}: gain={res.x[0]:.4f} lam={res.x[1]:.3f} "
              f"err={res.fun:.4f}")
    return LossModel(target_rate, *res.x)


def packet_arrival_times(n_packets, mean_delay=0.0, rng=None, jitter=True,
                         fifo=True, rho=0.7):
    """Arrival timestamps for packets sent at 30 Hz with exponential delay.

    Delays are exponential innovations (mean `mean_delay`) filtered by an
    AR(1) process (rho): consecutive packets share queueing state, so the
    mean delay is `mean_delay` while the per-packet jitter is a fraction of
    it. fifo=True models an order-preserving channel: sequence gaps at the
    receiver then only stem from actual loss (s > s_last + 1)."""
    send = np.arange(n_packets) * DT
    if mean_delay <= 0 or rng is None:
        return send.copy()
    if jitter:
        e = rng.exponential(mean_delay, size=n_packets)
        d = np.empty(n_packets)
        d[0] = e[0]
        for i in range(1, n_packets):
            d[i] = rho * d[i - 1] + (1.0 - rho) * e[i]
    else:
        d = np.full(n_packets, mean_delay)
    t = send + d
    if fifo:
        t = np.maximum.accumulate(t)
    return t


def emulate_stream(n_packets, loss_model, rng, mean_delay=0.0):
    """Emulate one teleoperation stream.

    Returns dict with:
      lost   : bool (n,) lost packets
      t_send : nominal send times
      t_arr  : arrival times for received packets (np.nan where lost)
    """
    lost = loss_model.sample_mask(n_packets, rng)
    t_arr = packet_arrival_times(n_packets, mean_delay, rng)
    t_arr = np.where(lost, np.nan, t_arr)
    return dict(lost=lost, t_send=np.arange(n_packets) * DT, t_arr=t_arr)


def inject_comm_loss(mask_or_n, start_idx, duration_packets=None):
    """Total communication failure: all packets lost from start_idx onward
    (or for duration_packets if given). Returns a boolean mask."""
    if np.isscalar(mask_or_n):
        mask = np.zeros(int(mask_or_n), dtype=bool)
    else:
        mask = np.asarray(mask_or_n, dtype=bool).copy()
    end = len(mask) if duration_packets is None else min(len(mask), start_idx + duration_packets)
    mask[start_idx:end] = True
    return mask
