"""Short-term predictor.

A direct multi-horizon transformer: the 1 s observation window is encoded
once, and H learned horizon queries cross-attend to it to produce the pose
offsets for frames t+1 .. t+H in one pass (no autoregressive decoding, no
compounding). The output is parameterised as a physics prior plus a learned
residual,

    offset(h) = v_last * tau * (1 - exp(-h / tau)) + residual(h),

where v_last is the tangent-space velocity of the last executed command and
tau (per position / rotation / gripper) is learned; the network learns the
correction to this damped-velocity extrapolation. Optional activity context -
the phase within the current MP and the MP goal pose relative to the current
pose (oracle inputs when built by aar.bursts: ground-truth MP boundaries and
the recorded MP end pose) - is broadcast to every token, with context dropout so a single model
serves both the plain and the activity-aware regime.

Offsets live in tangent space (per arm: dp3, rotation vector 3, dg1) and the
loss is in metric units (mm, rad) weighted by how often each horizon is
exposed under the loss model (burst survival P(L >= h)).

generate() matches PredictionTransformer.generate(), plus an optional ctx
argument, so it drops into ShortTermPredictor.
"""
import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from .dataset import N_CLASSES
from .transformer import (OBS_W, KIN_DIM, CMD_DIM, VID_DIM, VisProj,
                          PositionalEncoding)

H = 60
OFF_DIM = 14
CTX_DIM = 16


class HorizonPredictor(nn.Module):
    horizon = H
    uses_ctx = True

    def __init__(self, use_video=True, vid_dim=VID_DIM, mask_dim=0,
                 use_mp=True, use_ctx=True, prior=True, d_model=128, nhead=4,
                 enc_layers=3, dec_layers=2, ff=256, dropout=0.1, H=H,
                 grip_prior=True):
        super().__init__()
        self.use_video, self.use_mp, self.use_ctx = use_video, use_mp, use_ctx
        self.grip_prior = grip_prior
        self.prior, self.H, self.vid_dim = prior, H, vid_dim
        self.vid_proj = (VisProj(vid_dim, mask_dim, out_feat=64, out_mask=32)
                         if use_video else None)
        in_dim = KIN_DIM + CMD_DIM + (self.vid_proj.out_dim if use_video else 0) \
            + (N_CLASSES if use_mp else 0) + (CTX_DIM if use_ctx else 0)
        self.inp = nn.Linear(in_dim, d_model)
        self.pos_e = PositionalEncoding(d_model, dropout=dropout)
        enc = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout,
                                         batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, enc_layers)
        self.queries = nn.Parameter(torch.randn(H, d_model) * 0.02)
        self.pos_q = PositionalEncoding(d_model, max_len=H + 1, dropout=dropout)
        dec = nn.TransformerDecoderLayer(d_model, nhead, ff, dropout,
                                         batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, dec_layers)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                  nn.Linear(d_model, OFF_DIM))
        # zero-initialised output layer: at initialisation the model IS the
        # physics prior, and training only ever adds a correction to it
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        # prior time constants (frames): position, rotation, gripper
        self.log_tau = nn.Parameter(torch.log(torch.tensor([10.0, 8.0, 8.0])))
        for name, dim in (("kin_mean", KIN_DIM), ("kin_std", KIN_DIM),
                          ("cmd_mean", CMD_DIM), ("cmd_scale", CMD_DIM),
                          ("off_std", OFF_DIM), ("ctx_scale", CTX_DIM)):
            self.register_buffer(name, torch.ones(dim) if "std" in name
                                 or "scale" in name else torch.zeros(dim))

    # ---- inputs -------------------------------------------------------
    def _feats(self, kin, cmd, vid, mp1h, ctx):
        parts = [(kin - self.kin_mean) / self.kin_std,
                 (cmd - self.cmd_mean) * self.cmd_scale]
        if self.use_video:
            parts.append(self.vid_proj(vid))
        if self.use_mp:
            parts.append(mp1h)
        if self.use_ctx:
            T = kin.size(1)
            parts.append((ctx / self.ctx_scale)[:, None, :].expand(-1, T, -1))
        return torch.cat(parts, dim=-1)

    def prior_offsets(self, vel, steps=None):
        """(B, 14) last tangent velocity -> (B, steps, 14) damped extrapolation."""
        steps = steps or self.H
        h = torch.arange(1, steps + 1, device=vel.device, dtype=vel.dtype)
        tau = torch.exp(self.log_tau)
        gains = [tau[i] * (1 - torch.exp(-h / tau[i])) for i in range(3)]
        if not self.grip_prior:
            gains[2] = gains[2] * 0.0
        g = torch.stack([gains[0]] * 3 + [gains[1]] * 3 + [gains[2]], dim=1)
        g = torch.cat([g, g], dim=1)                        # (steps, 14)
        return vel[:, None, :] * g[None]

    def forward(self, kin, cmd, vid, mp1h, ctx, vel):
        """-> (B, H, 14) raw offsets (m, rad) for horizons 1..H."""
        mem = self.enc(self.pos_e(self.inp(self._feats(kin, cmd, vid, mp1h,
                                                          ctx))))
        q = self.pos_q(self.queries[None].expand(kin.size(0), -1, -1))
        res = self.head(self.dec(q, mem)) * self.off_std
        if self.prior:
            res = res + self.prior_offsets(vel)
        return res

    # context ramp (frames): the context-conditioned prediction is blended
    # in linearly over the first `ctx_ramp` horizons, since the goal context
    # helps long bursts but slightly hurts the very first frames; 0 = off
    ctx_ramp = 0

    @torch.no_grad()
    def offsets(self, kin, cmd, vid, mp1h, ctx, vel, steps=None):
        """Inference offsets (B, steps, 14) with the context ramp applied."""
        self.eval()
        steps = min(steps or self.H, self.H)
        off1 = self(kin, cmd, vid, mp1h, ctx, vel)[:, :steps]
        if (not self.use_ctx or self.ctx_ramp <= 0
                or not bool((ctx != 0).any())):
            return off1
        off0 = self(kin, cmd, vid, mp1h, torch.zeros_like(ctx), vel)[:, :steps]
        h = torch.arange(1, steps + 1, device=kin.device, dtype=off1.dtype)
        w = ((h - 1) / max(self.ctx_ramp - 1, 1)).clamp(0, 1)[None, :, None]
        return (1 - w) * off0 + w * off1

    @torch.no_grad()
    def generate(self, kin, cmd, vid, mp_onehot, cur_state, steps=H, ctx=None):
        """Absolute future pose states (B, steps, 16), replay interface."""
        from .bursts import cmd_velocity, offsets_to_states
        B = kin.size(0)
        if ctx is None:
            ctx = torch.zeros(B, CTX_DIM, device=kin.device)
        if vid is None or not self.use_video:
            vid = torch.zeros(B, kin.size(1), max(self.vid_dim, 1),
                              device=kin.device)
        vel = torch.tensor(cmd_velocity(cmd[:, -1].cpu().numpy()),
                           dtype=torch.float32, device=kin.device)
        off = self.offsets(kin, cmd, vid, mp_onehot, ctx, vel, steps).cpu().numpy()
        st = offsets_to_states(off, cur_state.cpu().numpy()[:, None, :])
        return torch.tensor(st, dtype=torch.float32, device=kin.device)


class EnsemblePredictor(nn.Module):
    """Average of several HorizonPredictors' offsets; same inference
    interface (offsets / generate) so it drops into the replay unchanged."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)
        m = members[0]
        self.H, self.horizon = m.H, m.horizon
        self.uses_ctx, self.use_ctx = True, m.use_ctx
        self.use_video, self.vid_dim = m.use_video, m.vid_dim
        self.ctx_ramp = m.ctx_ramp

    @torch.no_grad()
    def offsets(self, kin, cmd, vid, mp1h, ctx, vel, steps=None):
        for m in self.members:
            m.ctx_ramp = self.ctx_ramp
        return torch.stack([m.offsets(kin, cmd, vid, mp1h, ctx, vel, steps)
                            for m in self.members]).mean(0)

    generate = HorizonPredictor.generate
    prior_offsets = HorizonPredictor.prior_offsets

    @property
    def log_tau(self):
        return torch.stack([m.log_tau for m in self.members]).mean(0)


# ---------------------------------------------------------------------------
# loss
# ---------------------------------------------------------------------------

def _huber(x, d):
    a = x.abs()
    return torch.where(a < d, 0.5 * x * x / d, a - 0.5 * d)


def predictor_loss(pred, tgt, mask, wh, lam_r=20.0, lam_g=10.0, delta=3.0):
    """Metric-space loss: mm on position, rad on rotation / gripper scaled to
    mm-equivalents, Huber with knee `delta` mm, weighted per horizon by wh."""
    d = pred - tgt
    pos = torch.cat([d[..., 0:3], d[..., 7:10]], -1) * 1e3
    rot = torch.cat([d[..., 3:6], d[..., 10:13]], -1)
    grip = torch.cat([d[..., 6:7], d[..., 13:14]], -1)
    per = (_huber(pos, delta).sum(-1)
           + lam_r * _huber(rot, delta / lam_r).sum(-1)
           + lam_g * _huber(grip, delta / lam_g).sum(-1))
    w = wh[None, :] * mask
    return (per * w).sum() / w.sum().clamp_min(1.0)


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

# Default recipe, selected on inner validation: kinematics only, lr 1e-3,
# Huber knee 1 mm, dropout 0.2, weight decay 0.05, stride-2 windows, no
# gripper prior, 8-frame context ramp.
DEFAULT_CFG = dict(use_video=False, use_ctx=True, prior=True, use_mp=True,
                   d_model=128, enc_layers=3, dec_layers=2, ff=256,
                   dropout=0.2, epochs=30, lr=1e-3, wd=0.05, bs=256, stride=2,
                   ctx_drop=0.3, noise=3e-4, seed=None, patience=8, ema=0.999,
                   lam_r=20.0, lam_g=10.0, delta=1.0, warmup=300,
                   grip_prior=False, ctx_ramp=8)


def horizon_weights(bank, H=H, floor=0.05):
    """Burst survival P(L >= h) from a burst bank, floored, mean-normalised."""
    L = bank.L.values
    w = np.array([(L >= h).mean() for h in range(1, H + 1)])
    w = np.maximum(w, floor)
    return w / w.mean()


def _to_dev(packed, device):
    T = lambda a, dt=torch.float32: torch.tensor(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa
    d = dict(kin=T(packed.kin), cmd=T(packed.cmd), mp=T(packed.mp, torch.long),
             ctx=T(packed.ctx), vel=T(packed.vel), off=T(packed.off),
             mask=T(packed.mask, torch.bool), widx=T(packed.widx, torch.long),
             cpad=T(packed.cpad))
    d["vid"] = T(packed.vid) if packed.vid is not None else None
    return d


def model_predict_fn(model, device):
    """Wrap a HorizonPredictor as a harness predict function."""
    from .bursts import offsets_to_states

    def fn(win, steps):
        kin = torch.tensor(win["kin"], dtype=torch.float32, device=device)
        cmd = torch.tensor(win["cmd"], dtype=torch.float32, device=device)
        B, T = kin.shape[:2]
        if model.use_video and win.get("vid") is not None:
            vid = torch.tensor(win["vid"], dtype=torch.float32, device=device)
        else:
            vid = torch.zeros(B, T, max(model.vid_dim, 1), device=device)
        mp1h = nn.functional.one_hot(
            torch.tensor(win["mp"], dtype=torch.long, device=device),
            N_CLASSES).float()
        ctx = torch.tensor(win["ctx"], dtype=torch.float32, device=device)
        vel = torch.tensor(win["vel"], dtype=torch.float32, device=device)
        off = model.offsets(kin, cmd, vid, mp1h, ctx, vel, steps).cpu().numpy()
        return offsets_to_states(off, win["cur"][:, None, :])
    return fn


def train_predictor(packed_fit, val_bank, packed_val, cfg=None, device="cuda",
             log=print, vid_dim=None, mask_dim=0):
    """Train on packed_fit, early-stop on the validation burst metric.

    Returns (best EMA model, history)."""
    from . import bursts as harness
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    if cfg["seed"] is not None:           # optional; unset by default
        torch.manual_seed(cfg["seed"])
        np.random.seed(cfg["seed"])
    D = _to_dev(packed_fit, device)
    vdim = vid_dim or (packed_fit.vdim or VID_DIM)
    model = HorizonPredictor(use_video=cfg["use_video"] and D["vid"] is not None,
                             vid_dim=vdim, mask_dim=mask_dim,
                             use_mp=cfg["use_mp"], use_ctx=cfg["use_ctx"],
                             prior=cfg["prior"], d_model=cfg["d_model"],
                             enc_layers=cfg["enc_layers"],
                             dec_layers=cfg["dec_layers"], ff=cfg["ff"],
                             dropout=cfg["dropout"],
                             grip_prior=cfg["grip_prior"]).to(device)
    # normalisation statistics from the fit set
    model.kin_mean = D["kin"].mean(0)
    model.kin_std = D["kin"].std(0) + 1e-6
    sd = D["cmd"].std(0)
    sd = torch.maximum(sd, 0.1 * sd.mean())
    model.cmd_mean = D["cmd"].mean(0)
    model.cmd_scale = 1.0 / sd
    m = D["mask"]
    off = D["off"][m]
    model.off_std = off.std(0) + 1e-6
    cs = torch.ones(CTX_DIM, device=device)
    valid = D["ctx"][:, 1] > 0
    if valid.any():
        cs[2:] = D["ctx"][valid][:, 2:].std(0) + 1e-6
        cs[0] = max(float(D["ctx"][valid][:, 0].std()), 1e-3)
    model.ctx_scale = cs
    wh = torch.tensor(horizon_weights(val_bank, model.H), dtype=torch.float32,
                      device=device)

    idx = torch.nonzero(D["mask"][:, 0]).squeeze(1)[::cfg["stride"]]
    n_batches = max(1, len(idx) // cfg["bs"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["wd"])
    total = cfg["epochs"] * n_batches
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / cfg["warmup"]) * 0.5
        * (1 + math.cos(math.pi * min(s, total) / total)))
    model.ctx_ramp = cfg["ctx_ramp"]
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    pf = model_predict_fn(ema, device)
    best, best_state, bad, hist = np.inf, None, 0, []
    log(f"  predictor: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, "
        f"{len(idx)} windows, {n_batches} batches/epoch, video={model.use_video}"
        f" ctx={model.use_ctx} prior={model.prior}")
    for ep in range(cfg["epochs"]):
        model.train()
        t0 = time.time()
        perm = idx[torch.randperm(len(idx), device=device)]
        tot = 0.0
        for b in range(n_batches):
            gi = perm[b * cfg["bs"]:(b + 1) * cfg["bs"]]
            w = D["widx"][gi]
            kin = D["kin"][w]
            if cfg["noise"] > 0:
                kin = kin + torch.cumsum(
                    torch.randn_like(kin) * cfg["noise"], dim=1)
            cmd = D["cmd"][w] * D["cpad"][gi][..., None]
            vid = D["vid"][w] if D["vid"] is not None else torch.zeros(
                len(gi), OBS_W, max(vdim, 1), device=device)
            mp1h = nn.functional.one_hot(D["mp"][w], N_CLASSES).float()
            ctx = D["ctx"][gi]
            if cfg["ctx_drop"] > 0:
                keep = (torch.rand(len(gi), 1, device=device)
                        >= cfg["ctx_drop"]).float()
                ctx = ctx * keep
            pred = model(kin, cmd, vid, mp1h, ctx, D["vel"][gi])
            loss = predictor_loss(pred, D["off"][gi], D["mask"][gi].float(), wh,
                           cfg["lam_r"], cfg["lam_g"], cfg["delta"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(cfg["ema"]).add_(pm.detach(), alpha=1 - cfg["ema"])
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            tot += loss.item()
        # validation on the fixed burst bank with the EMA weights
        res = harness.eval_bank(val_bank, packed_val, pf,
                                use_ctx=model.use_ctx)
        s = harness.summarize(res, f"ep{ep + 1}")
        metric = s["end_mm"]
        tau = torch.exp(ema.log_tau).detach().cpu().numpy().round(1)
        hist.append(dict(ep=ep + 1, loss=tot / n_batches, val_end=metric,
                         val_tl=s["tl_mm"], tau=tau.tolist()))
        log(f"  ep{ep + 1:02d} loss {tot / n_batches:.3f}  val end "
            f"{metric:.3f} mm ({s['gain_vs_hold']:+.1f}% vs hold)  tl "
            f"{s['tl_mm']:.3f}  tau {tau}  {time.time() - t0:.0f}s")
        if metric < best - 1e-4:
            best, bad = metric, 0
            best_state = copy.deepcopy(ema.state_dict())
        else:
            bad += 1
            if bad >= cfg["patience"]:
                log(f"  early stop at epoch {ep + 1} (best {best:.3f})")
                break
    ema.load_state_dict(best_state)
    ema.cfg = cfg
    return ema, hist


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------

def save_predictor(model, path):
    """state_dict + sidecar <path>.json so the model can be rebuilt blindly."""
    import json
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)
    cfg = dict(getattr(model, "cfg", {}) or {})
    cfg.update(vid_dim=int(model.vid_dim),
               mask_dim=int(model.vid_proj.mask_dim
                            if model.vid_proj is not None else 0),
               use_video=bool(model.use_video), use_mp=bool(model.use_mp),
               use_ctx=bool(model.use_ctx), prior=bool(model.prior),
               grip_prior=bool(model.grip_prior),
               ctx_ramp=int(model.ctx_ramp),
               d_model=int(model.inp.out_features),
               enc_layers=len(model.enc.layers),
               dec_layers=len(model.dec.layers),
               ff=int(model.enc.layers[0].linear1.out_features))
    json.dump(cfg, open(path + ".json", "w"), indent=1)


def load_predictor(path, device="cuda"):
    import json
    c = json.load(open(path + ".json"))
    m = HorizonPredictor(use_video=c["use_video"],
                         vid_dim=max(int(c["vid_dim"]), 1),
                         mask_dim=c["mask_dim"], use_mp=c["use_mp"],
                         use_ctx=c["use_ctx"], prior=c["prior"],
                         d_model=c["d_model"], enc_layers=c["enc_layers"],
                         dec_layers=c["dec_layers"], ff=c["ff"],
                         grip_prior=c.get("grip_prior", True))
    m.load_state_dict(torch.load(path, weights_only=True,
                                 map_location=device))
    m.ctx_ramp = int(c.get("ctx_ramp", 8))
    m.cfg = c
    return m.to(device).eval()
