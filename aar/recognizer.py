"""Online motion-primitive recognizer.

``forward(kin, vid)`` returns per-frame log-probabilities ``(B, T, C)``
from causal computation only (the contract FusionKV and
RecognitionTransformer share), so any of them drops into
ShortTermPredictor and pipeline.py. Components:

* engineered causal kinematic features (K22 + multi-lag backward
  differences + inter-arm geometry + gripper velocity + speeds), computed
  inside the model so any window length works;
* backbones with a long causal receptive field: dilated residual TCN
  (optionally with a refinement stage, MS-TCN style), GRU, or a causal
  Transformer;
* video fused early (projected frame features concatenated to the
  kinematic features, with modality dropout) or late (a separate vision
  backbone whose log-probabilities are combined with learned weights);
* training with an inner validation split, early stopping, cosine LR,
  label smoothing, truncated-MSE smoothing loss, arm-swap / time-warp /
  random-walk augmentation;
* online decoders that turn per-frame posteriors into labels: argmax,
  causal mode filter, hysteresis, HMM forward filtering with a transition
  matrix estimated from the training transcripts.
"""
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from .dataset import N_CLASSES
from .transformer import KIN_DIM, VID_DIM, VisProj

LAGS = (5, 15, 30)                     # backward-difference lags (frames)
_POS_L, _POS_R = slice(0, 3), slice(11, 14)
_VEL_L, _VEL_R = slice(8, 11), slice(19, 22)
_GRIP_L, _GRIP_R = 7, 18


# ---------------------------------------------------------------------------
# kinematic features
# ---------------------------------------------------------------------------

def _shift_back(x, lag):
    """x[t - lag] with the first frame repeated (causal padding)."""
    if lag <= 0:
        return x
    pad = x[:, :1].expand(-1, lag, -1)
    return torch.cat([pad, x[:, :-lag]], dim=1)


def engineered_features(kin):
    """(B, T, 22) raw K22 -> (B, T, 96) causal features (unnormalised)."""
    outs = [kin]
    for lag in LAGS:
        outs.append(kin - _shift_back(kin, lag))
    rel = kin[..., _POS_L] - kin[..., _POS_R]
    outs.append(rel)
    outs.append(rel.norm(dim=-1, keepdim=True))
    g = kin[..., [_GRIP_L, _GRIP_R]]
    outs.append(g - _shift_back(g, 1))
    outs.append(torch.stack([kin[..., _VEL_L].norm(dim=-1),
                             kin[..., _VEL_R].norm(dim=-1)], dim=-1))
    return torch.cat(outs, dim=-1)


FEAT_DIM = KIN_DIM * (1 + len(LAGS)) + 3 + 1 + 2 + 2      # 96


def swap_arms(kin):
    """L/R swap of a K22 array (numpy or torch, last dim 22)."""
    if isinstance(kin, np.ndarray):
        return np.concatenate([kin[..., 11:], kin[..., :11]], axis=-1)
    return torch.cat([kin[..., 11:], kin[..., :11]], dim=-1)


# ---------------------------------------------------------------------------
# backbones (all causal, (B, T, D) -> (B, T, H))
# ---------------------------------------------------------------------------

class _CausalConv(nn.Module):
    def __init__(self, cin, cout, k, dil=1):
        super().__init__()
        self.pad = (k - 1) * dil
        self.conv = nn.Conv1d(cin, cout, k, dilation=dil)

    def forward(self, x):                     # (B, C, T)
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class DilatedTCN(nn.Module):
    """Single-stage dilated residual TCN (MS-TCN block), causal."""

    def __init__(self, in_dim, hidden=128, layers=8, k=3, dropout=0.3):
        super().__init__()
        self.inp = nn.Conv1d(in_dim, hidden, 1)
        self.blocks = nn.ModuleList()
        for i in range(layers):
            self.blocks.append(nn.ModuleDict(dict(
                conv=_CausalConv(hidden, hidden, k, 2 ** i),
                out=nn.Conv1d(hidden, hidden, 1),
                drop=nn.Dropout(dropout))))
        self.receptive_field = 1 + (k - 1) * (2 ** layers - 1)
        self.out_dim = hidden

    def forward(self, x):                     # (B, T, D)
        h = self.inp(x.transpose(1, 2))
        for b in self.blocks:
            r = b["drop"](b["out"](torch.relu(b["conv"](h))))
            h = h + r
        return h.transpose(1, 2)


class GRUBackbone(nn.Module):
    def __init__(self, in_dim, hidden=256, layers=2, dropout=0.3):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.receptive_field = 10 ** 6         # streaming: whole history
        self.out_dim = hidden

    def forward(self, x):
        h, _ = self.gru(torch.relu(self.inp(x)))
        return self.drop(h)


class CausalTransformer(nn.Module):
    """Causal Transformer encoder over a local window (attention limited to
    the last `window` frames), with a causal conv stem."""

    def __init__(self, in_dim, d_model=128, nhead=4, layers=3, ff=256,
                 dropout=0.2, window=256):
        super().__init__()
        self.stem = _CausalConv(in_dim, d_model, 5)
        self.window = window
        pe = torch.zeros(4096, d_model)
        pos = torch.arange(4096).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(1e4) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        layer = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.drop = nn.Dropout(dropout)
        self.receptive_field = window + 4
        self.out_dim = d_model

    def forward(self, x):
        h = torch.relu(self.stem(x.transpose(1, 2))).transpose(1, 2)
        T = h.size(1)
        h = self.drop(h + self.pe[:T])
        i = torch.arange(T, device=x.device)
        d = i[:, None] - i[None, :]                # query - key
        mask = (d < 0) | (d >= self.window)         # True = blocked
        return self.enc(h, mask=mask)


def make_backbone(name, in_dim, hidden, dropout, layers=None):
    if name == "tcn":
        return DilatedTCN(in_dim, hidden, layers or 8, dropout=dropout)
    if name == "gru":
        return GRUBackbone(in_dim, hidden, layers or 2, dropout=dropout)
    if name == "xfmr":
        return CausalTransformer(in_dim, hidden, layers=layers or 3,
                                 dropout=dropout)
    raise ValueError(name)


# ---------------------------------------------------------------------------
# the recognizer
# ---------------------------------------------------------------------------

DEFAULT_CFG = dict(
    backbone="tcn", hidden=128, layers=None, stages=1, dropout=0.3,
    engineered=True,
    video="none",            # none | early | late | only
    vid_dim=0, mask_dim=0, vid_emb=64, mask_emb=32, vid_drop=0.3,
    # training
    seq_len=512, stride=128, bs=16, lr=1e-3, wd=1e-2, max_epochs=60,
    patience=10, warmup=1, class_weight="none", label_smooth=0.05,
    smooth_loss=0.15, noise=3e-4, aug_swap=False, aug_warp=False,
    seed=None,                    # optional; unset = non-deterministic
)


# default recipe per task (chosen on the inner validation subjects). Video
# settings name the feature dictionary the caller must supply.
TASK_CFG = {
    # peg: GRU on engineered kinematics with arm-swap / time-warp augmentation
    # (top kinematics-only configuration on validation)
    "Peg_Transfer": dict(backbone="gru", hidden=256, aug_swap=True,
                         aug_warp=True, video="none"),
    # suturing: dilated TCN, dropout 0.5, same augmentation (validation top)
    "Suturing": dict(backbone="tcn", dropout=0.5, aug_swap=True,
                     aug_warp=True, video="none"),
}


class Recognizer(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        c = dict(DEFAULT_CFG, **cfg)
        self.cfg = c
        self.vid_dim = c["vid_dim"] or VID_DIM      # ShortTermPredictor API
        self.video_mode = c["video"]
        self.engineered = c["engineered"]
        fdim = FEAT_DIM if self.engineered else KIN_DIM
        self.register_buffer("kin_mean", torch.zeros(KIN_DIM))
        self.register_buffer("kin_std", torch.ones(KIN_DIM))
        self.register_buffer("feat_mean", torch.zeros(fdim))
        self.register_buffer("feat_std", torch.ones(fdim))
        self.vid_proj = None
        if self.video_mode != "none":
            self.vid_proj = VisProj(c["vid_dim"], c["mask_dim"],
                                    out_feat=c["vid_emb"],
                                    out_mask=c["mask_emb"])
        in_dim = fdim
        if self.video_mode == "early":
            in_dim = fdim + self.vid_proj.out_dim
        elif self.video_mode == "only":
            in_dim = self.vid_proj.out_dim
        self.stages = nn.ModuleList()
        self.heads = nn.ModuleList()
        for s in range(c["stages"]):
            bb = make_backbone(c["backbone"], in_dim if s == 0 else N_CLASSES,
                               c["hidden"], c["dropout"], c["layers"])
            self.stages.append(bb)
            self.heads.append(nn.Linear(bb.out_dim, N_CLASSES))
        self.vis_stages = None
        if self.video_mode == "late":
            vb = make_backbone(c["backbone"], self.vid_proj.out_dim,
                               c["hidden"], c["dropout"], c["layers"])
            self.vis_stages = nn.ModuleList([vb])
            self.vis_head = nn.Linear(vb.out_dim, N_CLASSES)
            self.fuse_w = nn.Parameter(torch.zeros(2, N_CLASSES))
        rf = max(s.receptive_field for s in self.stages) * c["stages"]
        self.receptive_field = min(rf, 4096)
        # frames the online wrapper should feed (ShortTermPredictor)
        self.rec_window = int(min(self.receptive_field, 512))

    # -- features ----------------------------------------------------------
    def features(self, kin):
        x = (kin - self.kin_mean) / self.kin_std
        if self.engineered:
            x = engineered_features(x)
        return (x - self.feat_mean) / self.feat_std

    @torch.no_grad()
    def fit_stats(self, kin_arrays, device):
        allk = torch.tensor(np.concatenate(kin_arrays), dtype=torch.float32,
                            device=device)
        self.kin_mean = allk.mean(0)
        self.kin_std = allk.std(0) + 1e-6
        fs = []
        for a in kin_arrays:
            x = torch.tensor(a, dtype=torch.float32, device=device)[None]
            x = (x - self.kin_mean) / self.kin_std
            fs.append(engineered_features(x)[0] if self.engineered else x[0])
        f = torch.cat(fs)
        self.feat_mean = f.mean(0)
        self.feat_std = f.std(0) + 1e-6

    def _vid(self, vid, T, B, device):
        if vid is None:
            vid = torch.zeros(B, T, self.cfg["vid_dim"], device=device)
        v = self.vid_proj(vid)
        if self.training and self.cfg["vid_drop"] > 0:      # modality dropout
            keep = (torch.rand(B, 1, 1, device=device) > self.cfg["vid_drop"])
            v = v * keep
        return v

    # -- forward -----------------------------------------------------------
    def forward_all(self, kin, vid=None):
        """List of per-stage log-probs (last = final), plus vision-branch
        log-probs for late fusion (None otherwise)."""
        B, T, _ = kin.shape
        x = self.features(kin)
        if self.video_mode == "early":
            x = torch.cat([x, self._vid(vid, T, B, kin.device)], dim=-1)
        elif self.video_mode == "only":
            x = self._vid(vid, T, B, kin.device)
        outs = []
        h = x
        for s, (bb, head) in enumerate(zip(self.stages, self.heads)):
            if s > 0:
                h = torch.softmax(outs[-1], dim=-1)
            outs.append(head(bb(h)))
        outs = [torch.log_softmax(o, dim=-1) for o in outs]
        vis = None
        if self.video_mode == "late":
            v = self._vid(vid, T, B, kin.device)
            vis = torch.log_softmax(self.vis_head(self.vis_stages[0](v)), -1)
            w = torch.softmax(self.fuse_w, dim=0)          # (2, C)
            fused = w[0] * outs[-1] + w[1] * vis
            outs.append(torch.log_softmax(fused, dim=-1))
        return outs, vis

    def forward(self, kin, vid=None):
        return self.forward_all(kin, vid)[0][-1]


def save_recognizer(model, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)
    json.dump(model.cfg, open(path + ".json", "w"), indent=1)


def load_recognizer(path, device="cpu"):
    cfg = json.load(open(path + ".json"))
    m = Recognizer(**cfg)
    m.load_state_dict(torch.load(path, map_location=device,
                                 weights_only=True))
    return m.to(device).eval()


# ---------------------------------------------------------------------------
# inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_logprobs(model, kin, vid=None, device="cuda", chunk=2048):
    """Whole-trial causal log-probs (n, C). Chunked with a causal margin of
    the model's receptive field so results equal a single streaming pass."""
    model.eval()
    n = len(kin)
    k = torch.tensor(np.asarray(kin), dtype=torch.float32, device=device)
    v = None
    if hasattr(model, "cfg"):
        vd, needs = model.cfg["vid_dim"], model.video_mode != "none"
    else:                                        # FusionKV / transformer
        vd, needs = getattr(model, "vid_dim", VID_DIM), True
    if vid is not None and len(vid) == n:
        v = torch.tensor(np.asarray(vid), dtype=torch.float32, device=device)
    elif needs:
        v = torch.zeros(n, vd, device=device)
    margin = int(min(getattr(model, "receptive_field", 4096), 4096))
    if margin >= n or n <= chunk:
        out = model(k[None], None if v is None else v[None])[0]
        return out.float().cpu().numpy()
    outs = []
    for i in range(0, n, chunk):
        lo, hi = max(0, i - margin), min(n, i + chunk)
        o = model(k[None, lo:hi], None if v is None else v[None, lo:hi])[0]
        outs.append(o[i - lo:].float().cpu().numpy())
    return np.concatenate(outs)[:n]


@torch.no_grad()
def predict_windowed(model, kin, vid=None, W=30, device="cuda", bs=512):
    """Labels obtained from sliding windows of only the last W frames (the
    deployment protocol of ShortTermPredictor._mp_labels). (n,) labels."""
    model.eval()
    n = len(kin)
    k = torch.tensor(np.asarray(kin), dtype=torch.float32, device=device)
    vd = (model.cfg["vid_dim"] if hasattr(model, "cfg")
          else getattr(model, "vid_dim", VID_DIM)) or VID_DIM
    if vid is not None and len(vid) == n:
        v = torch.tensor(np.asarray(vid), dtype=torch.float32, device=device)
    else:
        v = torch.zeros(n, vd, device=device)
    pad_k = torch.cat([k[:1].expand(W - 1, -1), k])
    pad_v = torch.cat([v[:1].expand(W - 1, -1), v])
    labs = []
    for i in range(0, n, bs):
        idx = torch.arange(i, min(n, i + bs), device=device)
        wi = idx[:, None] + torch.arange(W, device=device)[None, :]
        o = model(pad_k[wi], pad_v[wi])                  # (b, W, C)
        labs.append(o[:, -1].argmax(-1).cpu().numpy())
    return np.concatenate(labs)


# ---------------------------------------------------------------------------
# online decoders: (n, C) log-probs -> (n,) labels
# ---------------------------------------------------------------------------

def decode_argmax(lp):
    return lp.argmax(-1)


def decode_mode(lp, w=7):
    from .davincinet import smooth_labels_causal
    return smooth_labels_causal(lp.argmax(-1), w)


def decode_hysteresis(lp, m=5):
    """Switch to a new label only after it has been the argmax m frames in
    a row."""
    a = lp.argmax(-1)
    out = a.copy()
    cur, cand, run = a[0], a[0], 0
    for t in range(len(a)):
        if a[t] == cur:
            cand, run = cur, 0
        elif a[t] == cand:
            run += 1
            if run >= m:
                cur, run = cand, 0
        else:
            cand, run = a[t], 1
        out[t] = cur
    return out


def fit_transitions(trials, keys, alpha=1.0):
    """Frame-level transition matrix A[i, j] = P(y_t = j | y_{t-1} = i) and
    class prior from the training transcripts (add-alpha smoothing)."""
    C = N_CLASSES
    A = np.full((C, C), alpha)
    prior = np.full(C, alpha)
    for k in keys:
        y = trials[k].frame_mp
        np.add.at(A, (y[:-1], y[1:]), 1)
        np.add.at(prior, y, 1)
    A = A / A.sum(1, keepdims=True)
    return A, prior / prior.sum()


def decode_hmm(lp, A, prior, beta=1.0, gamma=0.0):
    """Online forward filtering: belief_t ~ (belief_{t-1} A) * (p(y|x)^beta
    / prior^gamma). Returns the per-frame MAP of the filtered belief."""
    C = lp.shape[1]
    em = np.exp(beta * (lp - lp.max(1, keepdims=True)))
    if gamma:
        em = em / prior[None] ** gamma
    b = prior.copy()
    out = np.empty(len(lp), int)
    for t in range(len(lp)):
        b = (b @ A) * em[t]
        s = b.sum()
        b = b / s if s > 0 else prior.copy()
        out[t] = b.argmax()
    return out


DECODERS = {
    "argmax": lambda lp, **kw: decode_argmax(lp),
    "mode7": lambda lp, **kw: decode_mode(lp, 7),
    "mode15": lambda lp, **kw: decode_mode(lp, 15),
    "hyst3": lambda lp, **kw: decode_hysteresis(lp, 3),
    "hyst5": lambda lp, **kw: decode_hysteresis(lp, 5),
    "hyst10": lambda lp, **kw: decode_hysteresis(lp, 10),
}
for _b in (0.5, 1.0, 2.0):
    for _g in (0.0, 0.5, 1.0):
        DECODERS[f"hmm_b{_b}_g{_g}"] = (
            lambda lp, A, prior, _b=_b, _g=_g, **kw:
            decode_hmm(lp, A, prior, _b, _g))


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def _resample(x, n_out, nearest=False):
    idx = np.linspace(0, len(x) - 1, n_out)
    if nearest:
        return x[np.round(idx).astype(int)]
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(x) - 1)
    w = (idx - lo).reshape(-1, *([1] * (x.ndim - 1)))
    return x[lo] * (1 - w) + x[hi] * w


class ChunkSet(torch.utils.data.Dataset):
    """Random chunks of training trials with augmentation."""

    def __init__(self, data, cfg, rng):
        self.data, self.cfg, self.rng = data, cfg, rng
        self.items = []
        for k, d in data.items():
            n = len(d["mp"])
            for _ in range(max(1, n // cfg["stride"])):
                self.items.append(k)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c, rng = self.cfg, self.rng
        d = self.data[self.items[i]]
        n, L = len(d["mp"]), c["seq_len"]
        warp = float(rng.uniform(0.8, 1.25)) if c["aug_warp"] else 1.0
        src_len = min(n, int(round(L * warp)))
        t0 = int(rng.integers(0, max(1, n - src_len + 1)))
        kin = d["kin"][t0:t0 + src_len]
        mp = d["mp"][t0:t0 + src_len]
        vid = d["vid"][t0:t0 + src_len] if d["vid"] is not None else None
        out_len = min(L, int(round(src_len / warp)))
        if out_len != src_len:                     # speed change
            kin = _resample(kin, out_len)
            mp = _resample(mp, out_len, nearest=True)
            if vid is not None:
                vid = _resample(vid, out_len)
        if c["aug_swap"] and rng.random() < 0.5:
            kin = swap_arms(kin)
        if c["noise"] > 0:
            kin = kin + np.cumsum(rng.normal(0, c["noise"], kin.shape), 0)
        T = len(mp)
        pad = L - T
        kin = np.concatenate([kin, np.repeat(kin[-1:], pad, 0)]) if pad else kin
        mp = np.concatenate([mp, np.full(pad, -100)]) if pad else mp
        out = dict(kin=kin.astype(np.float32), mp=mp.astype(np.int64))
        if vid is not None:
            vid = np.concatenate([vid, np.repeat(vid[-1:], pad, 0)]) if pad else vid
            out["vid"] = vid.astype(np.float32)
        return out


def _class_weights(data, mode, device):
    counts = np.bincount(np.concatenate([d["mp"] for d in data.values()]),
                         minlength=N_CLASSES).astype(float)
    if mode == "none":
        return None
    w = counts.sum() / (counts + 1.0)
    if mode == "sqrt":
        w = np.sqrt(w)
    return torch.tensor(w / w.mean(), dtype=torch.float32, device=device)


def pack_trials(trials, keys, video, vid_dim):
    out = {}
    for k in keys:
        t = trials[k]
        v = video.get(k) if video else None
        if v is not None and len(v) != t.n:
            v = None
        out[k] = dict(kin=t.k22().astype(np.float32),
                      mp=t.frame_mp.astype(np.int64),
                      vid=(np.asarray(v, np.float32) if v is not None else
                           (np.zeros((t.n, vid_dim), np.float32)
                            if vid_dim else None)))
    return out


def evaluate(model, data, device, decoder=decode_argmax):
    accs = []
    for d in data.values():
        lp = predict_logprobs(model, d["kin"], d["vid"], device)
        accs.append((decoder(lp) == d["mp"]).mean())
    return float(np.mean(accs))


def train_recognizer(trials, fit_keys, val_keys, video=None, cfg=None,
                     device="cuda", log=print, fixed_epochs=None):
    """Train on fit_keys, early-stop on val_keys frame accuracy. Returns
    (model, history). With fixed_epochs the model is trained for exactly
    that many epochs (refit on fit+val after selection) and the last state
    is kept."""
    c = dict(DEFAULT_CFG, **(cfg or {}))
    if c["seed"] is not None:
        torch.manual_seed(c["seed"])
    rng = np.random.default_rng(c["seed"])
    model = Recognizer(**c).to(device)
    fit = pack_trials(trials, fit_keys, video, c["vid_dim"])
    val = pack_trials(trials, val_keys, video, c["vid_dim"]) if val_keys else {}
    model.fit_stats([d["kin"] for d in fit.values()], device)
    wts = _class_weights(fit, c["class_weight"], device)
    ce = nn.CrossEntropyLoss(weight=wts, ignore_index=-100,
                             label_smoothing=c["label_smooth"])
    ds = ChunkSet(fit, c, rng)
    dl = torch.utils.data.DataLoader(ds, batch_size=c["bs"], shuffle=True,
                                     drop_last=True, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"],
                            weight_decay=c["wd"])
    n_ep = fixed_epochs or c["max_epochs"]
    total = n_ep * len(dl)
    warm = c["warmup"] * len(dl)

    def lr_at(step):
        if step < warm:
            return (step + 1) / warm
        p = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    best, best_state, best_ep, bad = -1.0, None, 0, 0
    hist = []
    t0 = time.time()
    for ep in range(n_ep):
        model.train()
        tot = n = 0
        for b in dl:
            kin, mp = b["kin"].to(device), b["mp"].to(device)
            vid = b["vid"].to(device) if "vid" in b else None
            outs, vis = model.forward_all(kin, vid)
            loss = 0.0
            for o in outs + ([vis] if vis is not None else []):
                loss = loss + ce(o.reshape(-1, N_CLASSES), mp.reshape(-1))
                if c["smooth_loss"] > 0:
                    d = (o[:, 1:] - o[:, :-1]) ** 2
                    m = (mp[:, 1:] >= 0).float()[..., None]
                    loss = loss + c["smooth_loss"] * (
                        torch.clamp(d, max=16.0) * m).sum() / (m.sum() * N_CLASSES + 1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            n += 1
        row = dict(epoch=ep + 1, loss=tot / max(1, n))
        if val:
            va = evaluate(model, val, device)
            row["val_acc"] = va
            if va > best:
                best, best_ep, bad = va, ep + 1, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
        hist.append(row)
        log(f"  ep{ep + 1}/{n_ep} loss {row['loss']:.4f}"
            + (f" val {row['val_acc']:.3f} (best {best:.3f} @ep{best_ep})"
               if val else "") + f" [{time.time() - t0:.0f}s]")
        if val and fixed_epochs is None and bad >= c["patience"]:
            break
    if best_state is not None and fixed_epochs is None:
        model.load_state_dict(best_state)
    model.eval()
    return model, dict(history=hist, best_epoch=best_ep or n_ep,
                       best_val=best, epochs_run=len(hist),
                       train_time=time.time() - t0)
