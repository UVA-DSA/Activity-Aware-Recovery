"""Multimodal Transformer for MP recognition and short-term command
prediction (Sec. III-C, III-D), following the MTRSAP architecture
(Weerasinghe et al., ICRA 2024): a Transformer encoder for real-time MP
recognition and an encoder-decoder Transformer for trajectory prediction.

Inputs per frame: K22 kinematics (11 per arm), optionally ResNet-18 video
features (projected to a small embedding), plus (for prediction) the
recognized MP label one-hot. Prediction outputs per future frame the 16-dim
delta command (dp3 dq4 dg1 per arm) and an auxiliary MP class.

Training tricks from MTRSAP:
  * random-walk Gaussian noise N(0, sigma=3e-4) added to kinematic inputs
  * curriculum learning: novices -> intermediates -> experts
"""
import math
import numpy as np
import torch
import torch.nn as nn

from .dataset import N_CLASSES

OBS_W = 30      # 1 s observation window
PRED_W = 30     # 1 s prediction window
KIN_DIM = 22    # K11 x 2 arms
CMD_DIM = 16    # (dp3 dq4 dg1) x 2 arms
STATE_DIM = 16  # (p3 q4 g1) x 2 arms - prediction target (MTRSAP predicts
                # future kinematic states; commands are recovered by
                # differencing, avoiding autoregressive delta drift)
VID_DIM = 512
VID_EMB = 32

# indices of the pose state inside a 22-dim K22 row
_STATE_IDX = np.array([0, 1, 2, 3, 4, 5, 6, 7,          # L: p3 q4 g1
                       11, 12, 13, 14, 15, 16, 17, 18])  # R: p3 q4 g1


def k22_to_state(k22_rows):
    """(…, 22) K22 rows -> (…, 16) pose states."""
    return np.asarray(k22_rows)[..., _STATE_IDX]


class VisProj(nn.Module):
    """Learned projection of per-frame visual features, with an optional
    dedicated branch for appended segmentation-mask dims (a pooled 16x16x3
    raster, see video_features2.py). Output dim = out_feat (+ out_mask)."""

    def __init__(self, vid_dim, mask_dim=0, out_feat=VID_EMB, out_mask=32):
        super().__init__()
        self.vid_dim = vid_dim
        self.mask_dim = mask_dim
        self.feat = nn.Linear(vid_dim - mask_dim, out_feat)
        self.out_dim = out_feat
        if mask_dim > 0:
            self.mask = nn.Sequential(nn.Linear(mask_dim, 128), nn.ReLU(),
                                      nn.Linear(128, out_mask))
            self.out_dim += out_mask

    def forward(self, vid):
        if self.mask_dim > 0:
            return torch.cat([self.feat(vid[..., :-self.mask_dim]),
                              self.mask(vid[..., -self.mask_dim:])], dim=-1)
        return self.feat(vid)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(1e4) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: (d_model + 1) // 2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):          # x: (B, T, D)
        return self.dropout(x + self.pe[:, : x.size(1)])


class RecognitionTransformer(nn.Module):
    """Encoder-only transformer: current MP from the observation window."""

    def __init__(self, use_video=True, d_model=64, nhead=4, layers=2, ff=256,
                 dropout=0.1, vid_dim=VID_DIM, mask_dim=0):
        super().__init__()
        self.use_video = use_video
        self.vid_dim = vid_dim
        self.vid_proj = VisProj(vid_dim, mask_dim) if use_video else None
        in_dim = KIN_DIM + (self.vid_proj.out_dim if use_video else 0)
        self.inp = nn.Linear(in_dim, d_model)
        self.pos = PositionalEncoding(d_model, dropout=dropout)
        enc = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout,
                                         batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d_model, N_CLASSES)
        self.register_buffer("kin_mean", torch.zeros(KIN_DIM))
        self.register_buffer("kin_std", torch.ones(KIN_DIM))

    def forward(self, kin, vid=None):
        x = (kin - self.kin_mean) / self.kin_std
        if self.use_video:
            x = torch.cat([x, self.vid_proj(vid)], dim=-1)
        h = self.enc(self.pos(self.inp(x)))
        return self.head(h)        # (B, T, C) per-frame logits


class PredictionTransformer(nn.Module):
    """Encoder-decoder transformer predicting future 16-dim delta commands."""

    def __init__(self, use_video=True, use_mp=True, d_model=64, nhead=4,
                 enc_layers=2, dec_layers=2, ff=256, dropout=0.1,
                 vid_dim=VID_DIM, mask_dim=0):
        super().__init__()
        self.use_video = use_video
        self.use_mp = use_mp
        self.vid_dim = vid_dim
        self.vid_proj = VisProj(vid_dim, mask_dim) if use_video else None
        in_dim = KIN_DIM + CMD_DIM + \
            (self.vid_proj.out_dim if use_video else 0) + \
            (N_CLASSES if use_mp else 0)
        self.inp = nn.Linear(in_dim, d_model)
        self.pos_e = PositionalEncoding(d_model, dropout=dropout)
        self.pos_d = PositionalEncoding(d_model, dropout=dropout)
        self.dec_inp = nn.Linear(STATE_DIM, d_model)
        self.tr = nn.Transformer(d_model, nhead, enc_layers, dec_layers, ff,
                                 dropout, batch_first=True, norm_first=True)
        self.head_state = nn.Linear(d_model, STATE_DIM)
        self.head_mp = nn.Linear(d_model, N_CLASSES)
        self.register_buffer("kin_mean", torch.zeros(KIN_DIM))
        self.register_buffer("kin_std", torch.ones(KIN_DIM))
        self.register_buffer("cmd_mean", torch.zeros(CMD_DIM))
        self.register_buffer("cmd_scale", torch.ones(CMD_DIM))
        self.register_buffer("state_mean", torch.zeros(STATE_DIM))
        self.register_buffer("state_std", torch.ones(STATE_DIM))

    def _scale_cmd(self, cmd):
        return (cmd - self.cmd_mean) * self.cmd_scale

    def _scale_state(self, s):
        return (s - self.state_mean) / self.state_std

    def _unscale_state(self, s):
        return s * self.state_std + self.state_mean

    def _enc_feats(self, kin, cmd, vid, mp_onehot):
        parts = [(kin - self.kin_mean) / self.kin_std, self._scale_cmd(cmd)]
        if self.use_video:
            parts.append(self.vid_proj(vid))
        if self.use_mp:
            parts.append(mp_onehot)
        return torch.cat(parts, dim=-1)

    def forward(self, kin, cmd, vid, mp_onehot, tgt_off_in):
        """Teacher-forced training pass. The decoder predicts SCALED pose
        OFFSETS relative to the current (t0) state - anchored at zero for the
        first step, no chained-delta drift for long horizons.
        tgt_off_in: (B, PRED_W, STATE_DIM) raw offsets, shifted right by one
        (first token = zeros)."""
        src = self.pos_e(self.inp(self._enc_feats(kin, cmd, vid, mp_onehot)))
        tgt = self.pos_d(self.dec_inp(self._scale_state(tgt_off_in)))
        mask = nn.Transformer.generate_square_subsequent_mask(
            tgt.size(1), device=tgt.device)
        out = self.tr(src, tgt, tgt_mask=mask)
        return self.head_state(out), self.head_mp(out)

    @torch.no_grad()
    def generate(self, kin, cmd, vid, mp_onehot, cur_state, steps=PRED_W):
        """Autoregressive generation of `steps` future raw pose states.
        cur_state: (B, STATE_DIM) current pose state (frame t0)."""
        self.eval()
        src = self.pos_e(self.inp(self._enc_feats(kin, cmd, vid, mp_onehot)))
        memory = self.tr.encoder(src)
        ys = torch.zeros_like(cur_state[:, None, :])    # zero offset token
        outs = []
        for _ in range(steps):
            tgt = self.pos_d(self.dec_inp(ys))
            mask = nn.Transformer.generate_square_subsequent_mask(
                tgt.size(1), device=tgt.device)
            h = self.tr.decoder(tgt, memory, tgt_mask=mask)
            nxt = self.head_state(h[:, -1:])            # scaled offset
            outs.append(nxt)
            ys = torch.cat([ys, nxt], dim=1)
        off = self._unscale_state(torch.cat(outs, dim=1))
        return cur_state[:, None, :] + off              # absolute raw states


# ---------------------------------------------------------------------------
# Window datasets
# ---------------------------------------------------------------------------

class WindowSet(torch.utils.data.Dataset):
    """Sliding windows over trials for recognition + prediction training."""

    def __init__(self, trials, keys, video=None, step=2, noise_sigma=3e-4,
                 rw_noise=True, for_prediction=True):
        self.samples = []       # (key, t0)
        self.trials = trials
        self.video = video or {}
        self.noise_sigma = noise_sigma
        self.rw_noise = rw_noise
        self.for_prediction = for_prediction
        for k in keys:
            n = trials[k].n - 1          # commands defined for n-1 frames
            hi = (n - PRED_W + 1) if for_prediction else n
            for t0 in range(OBS_W, hi, step):
                self.samples.append((k, t0))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        """Incoming pairing: kin row j (state at frame j) is paired with
        commands[j-1] (the command that produced it), matching the replay-
        time observation stream. t0 = current frame."""
        k, t0 = self.samples[i]
        tr = self.trials[k]
        kin = tr.k22()[t0 - OBS_W + 1:t0 + 1].astype(np.float32)
        cmd = tr.commands[t0 - OBS_W:t0].astype(np.float32)
        mp = tr.frame_mp[t0 - OBS_W + 1:t0 + 1]
        if self.rw_noise and self.noise_sigma > 0:
            # random-walk noise on kinematic features (Sanchez-Gonzalez'20)
            steps = np.random.normal(0, self.noise_sigma,
                                     kin.shape).astype(np.float32)
            kin = kin + np.cumsum(steps, axis=0)
        vid = self.video.get(k)
        vdim = next((v.shape[1] for v in self.video.values()), VID_DIM) \
            if self.video else VID_DIM
        vidw = (vid[t0 - OBS_W + 1:t0 + 1].astype(np.float32) if vid is not None
                else np.zeros((OBS_W, vdim), np.float32))
        out = dict(kin=kin, cmd=cmd, vid=vidw,
                   mp=mp.astype(np.int64))
        if self.for_prediction:
            k22 = tr.k22()
            out["cur_state"] = k22_to_state(k22[t0]).astype(np.float32)
            out["fut_state"] = k22_to_state(
                k22[t0 + 1:t0 + PRED_W + 1]).astype(np.float32)
            fut_mp = tr.frame_mp[t0 + 1:t0 + PRED_W + 1]
            if len(fut_mp) < PRED_W:
                fut_mp = np.concatenate([fut_mp,
                                         np.repeat(fut_mp[-1:], PRED_W - len(fut_mp))])
            out["fut_mp"] = fut_mp.astype(np.int64)
        return out


def one_hot_mp(mp, n=N_CLASSES):
    return torch.nn.functional.one_hot(mp, n).float()


# ---------------------------------------------------------------------------
# Training loops
# ---------------------------------------------------------------------------

def curriculum_keys(trials, train_keys):
    """Order train keys novice -> intermediate -> expert (paper Sec. III-D)."""
    from .dataset import expertise_ranking
    groups = expertise_ranking(trials)
    order = {"novice": 0, "intermediate": 1, "expert": 2}
    return sorted(train_keys, key=lambda k: order[groups[trials[k].subject]])


def _kin_stats(trials, train_keys, device):
    allk = np.concatenate([trials[k].k22() for k in train_keys], axis=0)
    return (torch.tensor(allk.mean(0), dtype=torch.float32, device=device),
            torch.tensor(allk.std(0) + 1e-6, dtype=torch.float32, device=device))


def train_recognition(trials, train_keys, video=None, device="cuda",
                      epochs=10, bs=256, lr=3e-4, use_video=True, log=print,
                      vid_dim=VID_DIM, mask_dim=0):
    model = RecognitionTransformer(use_video=use_video, vid_dim=vid_dim,
                                   mask_dim=mask_dim).to(device)
    model.kin_mean, model.kin_std = _kin_stats(trials, train_keys, device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ds = WindowSet(trials, train_keys, video, for_prediction=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True,
                                     num_workers=0, drop_last=True)
    # inverse-frequency class weights (Idle dominates otherwise)
    counts = np.bincount(np.concatenate(
        [trials[k].frame_mp for k in train_keys]), minlength=N_CLASSES)
    w = counts.sum() / (counts + 1.0)
    w = w / w.mean()
    ce = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32,
                                                 device=device))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(dl))
    for ep in range(epochs):
        model.train()
        tot = n = acc = 0
        for b in dl:
            kin = b["kin"].to(device)
            vid = b["vid"].to(device)
            mp = b["mp"].to(device)
            logits = model(kin, vid)
            loss = ce(logits.reshape(-1, N_CLASSES), mp.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * mp.numel()
            acc += (logits.argmax(-1) == mp).float().sum().item()
            n += mp.numel()
        log(f"  rec ep{ep + 1}/{epochs} loss {tot / n:.4f} acc {acc / n:.3f}")
    return model


def train_prediction(trials, train_keys, video=None, device="cuda",
                     epochs_per_stage=(3, 3, 4), bs=192, lr=3e-4,
                     use_video=True, use_mp=True, log=print,
                     vid_dim=VID_DIM, mask_dim=0):
    """Curriculum training: stage 1 novices, stage 2 +intermediates,
    stage 3 +experts (all)."""
    from .dataset import expertise_ranking
    groups = expertise_ranking(trials)
    nov = [k for k in train_keys if groups[trials[k].subject] == "novice"]
    inter = [k for k in train_keys if groups[trials[k].subject] == "intermediate"]
    expp = [k for k in train_keys if groups[trials[k].subject] == "expert"]
    stages = [nov, nov + inter, nov + inter + expp]

    model = PredictionTransformer(use_video=use_video, use_mp=use_mp,
                                  vid_dim=vid_dim, mask_dim=mask_dim).to(device)
    model.kin_mean, model.kin_std = _kin_stats(trials, train_keys, device)
    # per-axis command standardization; std floored at 10% of the axis-mean
    # std so near-constant axes (e.g. dq_w ~= 1) don't amplify noise
    allc = np.concatenate([trials[k].commands for k in train_keys], axis=0)
    mu = allc.mean(axis=0)
    sd = allc.std(axis=0)
    sd = np.maximum(sd, 0.1 * sd.mean())
    model.cmd_mean = torch.tensor(mu, dtype=torch.float32, device=device)
    model.cmd_scale = torch.tensor(1.0 / sd, dtype=torch.float32, device=device)
    # offset standardization for the decoder targets: pooled std of state
    # differences at several lags spanning the prediction horizon
    offs = []
    for k in train_keys:
        s = k22_to_state(trials[k].k22())
        for lag in (5, 15, 30):
            offs.append(s[lag:] - s[:-lag])
    offs = np.concatenate(offs, axis=0)
    model.state_mean = torch.zeros(STATE_DIM, dtype=torch.float32,
                                   device=device)
    model.state_std = torch.tensor(offs.std(0) + 1e-6, dtype=torch.float32,
                                   device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    for si, (keys, eps) in enumerate(zip(stages, epochs_per_stage)):
        if not keys:
            continue
        ds = WindowSet(trials, keys, video, for_prediction=True)
        dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True,
                                         num_workers=0, drop_last=True)
        for ep in range(eps):
            model.train()
            tot = n = 0
            for b in dl:
                kin = b["kin"].to(device)
                cmd = b["cmd"].to(device)
                vid = b["vid"].to(device)
                mp1h = one_hot_mp(b["mp"]).to(device)
                fut = b["fut_state"].to(device)
                cur = b["cur_state"].to(device)
                fut_mp = b["fut_mp"].to(device)
                off = fut - cur[:, None, :]
                # decoder input: zero offset then shifted future offsets
                dec_in = torch.cat([torch.zeros_like(off[:, :1]),
                                    off[:, :-1]], dim=1)
                out_off, out_mp = model(kin, cmd, vid, mp1h, dec_in)
                loss = nn.functional.mse_loss(out_off, model._scale_state(off)) + \
                    0.1 * ce(out_mp.reshape(-1, N_CLASSES), fut_mp.reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item() * kin.size(0)
                n += kin.size(0)
            log(f"  pred stage{si + 1} ep{ep + 1}/{eps} ({len(keys)} trials) "
                f"loss {tot / n:.4f}")
    return model
