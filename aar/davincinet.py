"""Fusion-KV (Qin et al., ICRA 2020) and daVinciNet (Qin et al., IROS 2020)
adapted to the COMPASS tasks: a video-fused recognition + prediction
pipeline that can be selected instead of the default one.

Fusion-KV (the events stream does not exist in this dataset, matching
Qin et al.'s own JIGSAWS configuration):
  * vision:      CNN-feature -> causal encoder-decoder TCN   (Fig. 3)
  * kinematics:  forward LSTM                                 (Sec. 2.2)
  * kinematics:  causal encoder-decoder TCN
  * fusion:      per-(model,state) diagnostic-odds-ratio weighted voting
                 (eqs. 3-5), weights fitted on training data

daVinciNet:
  * scene LSTM encoder over per-frame CNN features            (eq. 1)
  * kinematics LSTM encoder with DA-RNN input attention       (eqs. 2-3)
  * feature tensor Q = concatenated encoder hidden states
  * two LSTM decoders with temporal attention + target embedding
    (eqs. 4-6): trajectory decoder and state decoder; the state decoder
    additionally consumes the historic state sequence estimated by
    Fusion-KV (never ground truth), as in Qin et al.
  * trained end-to-end with cumulative L2 + cross-entropy loss

Differences to Qin et al.: the RoI stream requires a silhouette-based
instrument tracker that is not available offline, so the model uses the
{H_scene, H_kin} configuration; per-frame CNN features
are ResNet-18 (512-d) instead of VGG-16 (1024-d); the trajectory decoder
predicts full 16-dim pose-state offsets (p3 q4 g1 per arm) anchored at the
current pose rather than 3-D positions only, so the recovery framework can
execute orientation/gripper commands. Interfaces match the transformer
models, so both drop into ShortTermPredictor.
"""
import numpy as np
import torch
import torch.nn as nn

from .dataset import N_CLASSES
from .transformer import (OBS_W, PRED_W, KIN_DIM, VID_DIM, STATE_DIM,
                          k22_to_state, WindowSet, _kin_stats, VisProj)


# ---------------------------------------------------------------------------
# Fusion-KV
# ---------------------------------------------------------------------------

class _CausalTCN(nn.Module):
    """Causal encoder-decoder TCN (Fusion-KVE Fig. 3) with max-normalization."""

    def __init__(self, in_dim, filters=(32, 64, 96), k=45):
        super().__init__()
        self.k = k
        enc, dec = [], []
        prev = in_dim
        for f in filters:
            enc.append(nn.Conv1d(prev, f, k))
            prev = f
        for f in reversed(filters):
            dec.append(nn.Conv1d(prev, f, k))
            prev = f
        self.enc = nn.ModuleList(enc)
        self.dec = nn.ModuleList(dec)
        self.pool = nn.MaxPool1d(2)
        self.up = nn.Upsample(scale_factor=2)
        self.head = nn.Conv1d(prev, N_CLASSES, 1)

    @staticmethod
    def _maxnorm(x):
        return x / (x.amax(dim=1, keepdim=True) + 1e-5)

    def forward(self, x):                     # x: (B, T, D)
        h = x.transpose(1, 2)                 # (B, D, T)
        T = h.size(-1)
        for conv in self.enc:
            h = torch.relu(conv(nn.functional.pad(h, (self.k - 1, 0))))
            h = self._maxnorm(self.pool(h))
        for conv in self.dec:
            h = self.up(h)
            h = torch.relu(conv(nn.functional.pad(h, (self.k - 1, 0))))
            h = self._maxnorm(h)
        h = self.head(h)[..., :T]
        if h.size(-1) < T:                    # pooling rounding: repeat the
            h = nn.functional.pad(            # last frame's logits (zeros would
                h, (0, T - h.size(-1)),       # blank the most recent frames)
                mode="replicate")
        return h.transpose(1, 2)              # (B, T, C) logits


class _KinLSTM(nn.Module):
    """Forward LSTM state estimator (Fusion-KVE Sec. 2.2)."""

    def __init__(self, in_dim, hidden=512, dropout=0.5):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, N_CLASSES)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(self.drop(h))        # (B, T, C)


class FusionKV(nn.Module):
    """Weighted-voting fusion of vision-TCN, kin-LSTM and kin-TCN.

    forward(kin, vid) returns fused per-frame log-probabilities with the
    same signature as RecognitionTransformer, so it drops into
    ShortTermPredictor unchanged.
    """

    def __init__(self, vid_dim=VID_DIM, mask_dim=0):
        super().__init__()
        self.vid_dim = vid_dim
        self.vid_proj = VisProj(vid_dim, mask_dim, out_feat=64, out_mask=32)
        self.vis_tcn = _CausalTCN(self.vid_proj.out_dim,
                                  filters=(32, 64, 96), k=25)
        self.kin_lstm = _KinLSTM(KIN_DIM)
        self.kin_tcn = _CausalTCN(KIN_DIM, filters=(64, 96), k=25)
        self.register_buffer("kin_mean", torch.zeros(KIN_DIM))
        self.register_buffer("kin_std", torch.ones(KIN_DIM))
        # diagnostic-odds-ratio weights alpha (n_models, n_states), eq. (4)
        self.register_buffer("alpha", torch.ones(3, N_CLASSES) / 3.0)

    def _norm(self, kin):
        return (kin - self.kin_mean) / self.kin_std

    def submodel_logits(self, kin, vid):
        kn = self._norm(kin)
        v = self.vid_proj(vid)
        return (self.vis_tcn(v), self.kin_lstm(kn), self.kin_tcn(kn))

    def forward(self, kin, vid):
        outs = self.submodel_logits(kin, vid)
        p = torch.zeros_like(outs[0])
        for i, o in enumerate(outs):
            p = p + self.alpha[i] * torch.softmax(o, dim=-1)   # eq. (3)
        return torch.log(p + 1e-9)             # fused log-probs ("logits")

    @torch.no_grad()
    def fit_alpha(self, loader, device):
        """Fit odds-ratio weights on training data (eq. 4)."""
        self.eval()
        tp = torch.ones(3, N_CLASSES, device=device)
        tn = torch.ones(3, N_CLASSES, device=device)
        fp = torch.ones(3, N_CLASSES, device=device)
        fn = torch.ones(3, N_CLASSES, device=device)
        for b in loader:
            kin, vid = b["kin"].to(device), b["vid"].to(device)
            y = b["mp"].to(device).reshape(-1)
            for i, o in enumerate(self.submodel_logits(kin, vid)):
                pred = o.argmax(-1).reshape(-1)
                for c in range(N_CLASSES):
                    is_c = y == c
                    pr_c = pred == c
                    tp[i, c] += (is_c & pr_c).sum()
                    tn[i, c] += (~is_c & ~pr_c).sum()
                    fp[i, c] += (~is_c & pr_c).sum()
                    fn[i, c] += (is_c & ~pr_c).sum()
        a = (tp * tn) / (fp * fn + 1e-5)
        self.alpha = (a / a.sum(dim=0, keepdim=True)).to(self.alpha.device)


def smooth_labels_causal(labels, w=7):
    """Causal mode filter over predicted label sequence (robustness add-on)."""
    labels = np.asarray(labels)
    out = labels.copy()
    for i in range(len(labels)):
        lo = max(0, i - w + 1)
        vals, cnt = np.unique(labels[lo:i + 1], return_counts=True)
        out[i] = vals[np.argmax(cnt)]
    return out


# ---------------------------------------------------------------------------
# daVinciNet
# ---------------------------------------------------------------------------

class _InputAttnKinEncoder(nn.Module):
    """DA-RNN style input-attention LSTM encoder (eqs. 2-3)."""

    def __init__(self, l=KIN_DIM, hidden=32):
        super().__init__()
        self.l = l
        self.hidden = hidden
        self.cell = nn.LSTMCell(l, hidden)
        self.We = nn.Linear(2 * hidden, OBS_W)
        self.Ve = nn.Linear(OBS_W, OBS_W, bias=False)
        self.ue = nn.Linear(OBS_W, 1, bias=False)

    def forward(self, x):                      # x: (B, T, l)
        B, T, l = x.shape
        h = x.new_zeros(B, self.hidden)
        s = x.new_zeros(B, self.hidden)
        series = x.transpose(1, 2)             # (B, l, T) - per-series windows
        outs = []
        for t in range(T):
            # attention over the l input series (eq. 2)
            hs = torch.cat([h, s], dim=-1)[:, None, :].expand(B, l, 2 * self.hidden)
            e = self.ue(torch.tanh(self.We(hs) + self.Ve(series))).squeeze(-1)
            a = torch.softmax(e, dim=-1)       # (B, l)
            xt = a * x[:, t]                   # eq. (3)
            h, s = self.cell(xt, (h, s))
            outs.append(h)
        return torch.stack(outs, dim=1)        # (B, T, hidden)


class _AttnDecoder(nn.Module):
    """LSTM decoder with temporal attention + target embedding (eqs. 4-6)."""

    def __init__(self, q_dim, y_dim, out_dim, hidden=96):
        super().__init__()
        self.hidden = hidden
        self.cell = nn.LSTMCell(q_dim + y_dim, hidden)
        self.Wd = nn.Linear(2 * hidden, q_dim)
        self.Vd = nn.Linear(q_dim, q_dim, bias=False)
        self.ud = nn.Linear(q_dim, 1, bias=False)
        self.emb = nn.Linear(q_dim + y_dim, y_dim)     # eq. (5)
        self.head = nn.Linear(hidden, out_dim)

    def _attend(self, d, c, Q):
        # temporal attention over Q rows (eq. 4)
        B, T, q = Q.shape
        dc = torch.cat([d, c], dim=-1)[:, None, :].expand(B, T, 2 * self.hidden)
        e = self.ud(torch.tanh(self.Wd(dc) + self.Vd(Q))).squeeze(-1)
        b = torch.softmax(e, dim=-1)
        return (b[:, :, None] * Q).sum(dim=1)          # (B, q)

    def run(self, Q, y_hist, n_pred, y_from_out):
        """Warm the decoder over the observed target history, then roll out
        n_pred autoregressive steps.

        y_hist    : (B, T_obs, y_dim) observed targets
        y_from_out: callable mapping head output -> next target input
        Returns (B, n_pred, out_dim).
        """
        B = Q.size(0)
        d = Q.new_zeros(B, self.hidden)
        c = Q.new_zeros(B, self.hidden)
        qt = self._attend(d, c, Q)
        y_prev = y_hist[:, 0]
        for t in range(1, y_hist.size(1)):
            ye = self.emb(torch.cat([qt, y_prev], dim=-1))
            d, c = self.cell(torch.cat([ye, qt], dim=-1), (d, c))
            qt = self._attend(d, c, Q)
            y_prev = y_hist[:, t]
        outs = []
        for _ in range(n_pred):
            ye = self.emb(torch.cat([qt, y_prev], dim=-1))
            d, c = self.cell(torch.cat([ye, qt], dim=-1), (d, c))
            qt = self._attend(d, c, Q)
            o = self.head(d)
            outs.append(o)
            y_prev = y_from_out(o)
        return torch.stack(outs, dim=1)


class DaVinciNet(nn.Module):
    """Joint trajectory + state prediction (daVinciNet).

    generate() matches PredictionTransformer.generate(kin, cmd, vid,
    mp_onehot, cur_state, steps) so the recovery framework works unchanged
    (cmd is unused - daVinciNet consumes kinematics, vision and the
    Fusion-KV state sequence).
    """

    def __init__(self, n_scene=32, n_kin=32, hidden=96, vid_dim=VID_DIM,
                 mask_dim=0):
        super().__init__()
        self.vid_dim = vid_dim
        self.mask_dim = mask_dim
        self.vis_proj = (VisProj(vid_dim, mask_dim, out_feat=vid_dim - mask_dim,
                                 out_mask=32) if mask_dim > 0 else None)
        scene_in = (self.vis_proj.out_dim if self.vis_proj is not None
                    else vid_dim)
        self.scene_enc = nn.LSTM(scene_in, n_scene, batch_first=True)
        self.kin_enc = _InputAttnKinEncoder(KIN_DIM, n_kin)
        q_dim = n_scene + n_kin
        self.traj_dec = _AttnDecoder(q_dim, STATE_DIM, STATE_DIM, hidden)
        self.state_dec = _AttnDecoder(q_dim, N_CLASSES, N_CLASSES, hidden)
        self.register_buffer("kin_mean", torch.zeros(KIN_DIM))
        self.register_buffer("kin_std", torch.ones(KIN_DIM))
        self.register_buffer("state_mean", torch.zeros(STATE_DIM))
        self.register_buffer("state_std", torch.ones(STATE_DIM))

    def _scale_state(self, s):
        return (s - self.state_mean) / self.state_std

    def _unscale_state(self, s):
        return s * self.state_std + self.state_mean

    def encode(self, kin, vid):
        kn = (kin - self.kin_mean) / self.kin_std
        if self.vis_proj is not None:
            vid = self.vis_proj(vid)
        hs, _ = self.scene_enc(vid)
        hk = self.kin_enc(kn)
        return torch.cat([hs, hk], dim=-1)     # Q: (B, T, q_dim)

    def forward(self, kin, vid, hist_off, hist_state_1h, steps=PRED_W):
        """hist_off: (B, T_obs, 16) SCALED pose offsets of the observed
        window relative to the current pose (last entry = 0).
        hist_state_1h: (B, T_obs, C) one-hot (estimated) state history.
        Returns (traj_off_scaled (B, steps, 16), state_logits (B, steps, C)).
        """
        Q = self.encode(kin, vid)
        traj = self.traj_dec.run(Q, hist_off, steps, lambda o: o)
        state = self.state_dec.run(
            Q, hist_state_1h, steps,
            lambda o: torch.softmax(o, dim=-1))
        return traj, state

    @torch.no_grad()
    def generate(self, kin, cmd, vid, mp_onehot, cur_state, steps=PRED_W):
        """Autoregressive generation of `steps` future raw pose states."""
        self.eval()
        hist_states = k22_to_state(kin.cpu().numpy())      # (B, T, 16)
        hist_off = torch.tensor(hist_states, dtype=torch.float32,
                                device=kin.device) - cur_state[:, None, :]
        hist_off = hist_off / self.state_std
        traj, _ = self.forward(kin, vid, hist_off, mp_onehot, steps=steps)
        return cur_state[:, None, :] + traj * self.state_std


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class DVNWindowSet(WindowSet):
    """WindowSet whose observed MP labels come from Fusion-KV estimates
    (ground-truth history is never fed at train or test time)."""

    def __init__(self, trials, keys, video, est_mp, **kw):
        super().__init__(trials, keys, video, **kw)
        self.est_mp = est_mp

    def __getitem__(self, i):
        out = super().__getitem__(i)
        k, t0 = self.samples[i]
        est = self.est_mp.get(k)
        if est is not None:
            out["mp"] = est[t0 - OBS_W + 1:t0 + 1].astype(np.int64)
        return out


@torch.no_grad()
def estimate_states(fusion, trial, video_feats, device, chunk=1024,
                    smooth=True):
    """Per-frame Fusion-KV state estimates for a whole trial."""
    fusion.eval()
    kin = torch.tensor(trial.k22(), dtype=torch.float32, device=device)
    vdim = getattr(fusion, "vid_dim", VID_DIM)
    if video_feats is not None and len(video_feats) == trial.n:
        vid = torch.tensor(np.asarray(video_feats), dtype=torch.float32,
                           device=device)
    else:
        vid = torch.zeros(trial.n, vdim, device=device)
    labs = []
    for i in range(0, trial.n, chunk):
        sl = slice(max(0, i - 64), min(trial.n, i + chunk))   # causal margin
        lg = fusion(kin[None, sl], vid[None, sl])[0]
        labs.append(lg.argmax(-1).cpu().numpy()[i - sl.start:])
    est = np.concatenate(labs)[:trial.n]
    return smooth_labels_causal(est) if smooth else est


def train_fusion_kv(trials, train_keys, video, device="cuda", epochs=8,
                    bs=48, seq_len=240, lr=1e-3, log=print,
                    vid_dim=VID_DIM, mask_dim=0):
    """Train the three Fusion-KV submodels + fit the fusion weights."""
    model = FusionKV(vid_dim=vid_dim, mask_dim=mask_dim).to(device)
    model.kin_mean, model.kin_std = _kin_stats(trials, train_keys, device)

    # sequence chunks for TCN/LSTM training
    samples = []
    for k in train_keys:
        n = trials[k].n
        for t0 in range(0, n - seq_len, seq_len // 2):
            samples.append((k, t0))

    counts = np.bincount(np.concatenate(
        [trials[k].frame_mp for k in train_keys]), minlength=N_CLASSES)
    w = counts.sum() / (counts + 1.0)
    ce = nn.CrossEntropyLoss(weight=torch.tensor(
        w / w.mean(), dtype=torch.float32, device=device))

    class SeqSet(torch.utils.data.Dataset):
        def __len__(self):
            return len(samples)

        def __getitem__(self, i):
            k, t0 = samples[i]
            tr = trials[k]
            kin = tr.k22()[t0:t0 + seq_len].astype(np.float32)
            v = video.get(k)
            vid = (v[t0:t0 + seq_len].astype(np.float32) if v is not None
                   else np.zeros((seq_len, vid_dim), np.float32))
            mp = tr.frame_mp[t0:t0 + seq_len].astype(np.int64)
            return dict(kin=kin, vid=vid, mp=mp)

    dl = torch.utils.data.DataLoader(SeqSet(), batch_size=bs, shuffle=True,
                                     drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(epochs):
        model.train()
        tot = n = acc = 0
        for b in dl:
            kin, vid = b["kin"].to(device), b["vid"].to(device)
            mp = b["mp"].to(device)
            loss = 0.0
            for o in model.submodel_logits(kin, vid):
                loss = loss + ce(o.reshape(-1, N_CLASSES), mp.reshape(-1))
                acc += (o.argmax(-1) == mp).float().sum().item() / 3.0
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * mp.numel()
            n += mp.numel()
        log(f"  fkv ep{ep + 1}/{epochs} loss {tot / n:.4f} "
            f"mean-sub acc {acc / n:.3f}")
    model.fit_alpha(dl, device)
    return model


def train_davincinet(trials, train_keys, video, est_mp, device="cuda",
                     epochs_per_stage=(3, 4, 5), bs=96, lr=1e-3, log=print,
                     vid_dim=VID_DIM, mask_dim=0):
    """End-to-end joint training with the framework's curriculum."""
    from .dataset import expertise_ranking
    model = DaVinciNet(vid_dim=vid_dim, mask_dim=mask_dim).to(device)
    model.kin_mean, model.kin_std = _kin_stats(trials, train_keys, device)
    offs = []
    for k in train_keys:
        s = k22_to_state(trials[k].k22())
        for lag in (5, 15, 30):
            offs.append(s[lag:] - s[:-lag])
    offs = np.concatenate(offs, axis=0)
    model.state_mean = torch.zeros(STATE_DIM, device=device)
    model.state_std = torch.tensor(offs.std(0) + 1e-6, dtype=torch.float32,
                                   device=device)

    groups = expertise_ranking(trials)
    nov = [k for k in train_keys if groups[trials[k].subject] == "novice"]
    inter = [k for k in train_keys if groups[trials[k].subject] == "intermediate"]
    expp = [k for k in train_keys if groups[trials[k].subject] == "expert"]
    stages = [nov, nov + inter, nov + inter + expp]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    onehot = lambda t: nn.functional.one_hot(t, N_CLASSES).float()  # noqa
    for si, (keys, eps) in enumerate(zip(stages, epochs_per_stage)):
        if not keys:
            continue
        ds = DVNWindowSet(trials, keys, video, est_mp, step=3,
                          for_prediction=True)
        dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True,
                                         drop_last=True)
        for ep in range(eps):
            model.train()
            tot = n = 0
            for b in dl:
                kin, vid = b["kin"].to(device), b["vid"].to(device)
                cur = b["cur_state"].to(device)
                fut = b["fut_state"].to(device)
                fut_mp = b["fut_mp"].to(device)
                mp1h = onehot(b["mp"].to(device))
                # scaled historic offsets relative to current pose
                kin_states = torch.tensor(
                    k22_to_state(b["kin"].numpy()), dtype=torch.float32,
                    device=device)
                hist_off = (kin_states - cur[:, None, :]) / model.state_std
                off_t = model._scale_state(fut - cur[:, None, :])
                traj, st = model(kin, vid, hist_off, mp1h)
                loss = nn.functional.mse_loss(traj, off_t) + \
                    0.5 * ce(st.reshape(-1, N_CLASSES), fut_mp.reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item() * kin.size(0)
                n += kin.size(0)
            log(f"  dvn stage{si + 1} ep{ep + 1}/{eps} ({len(keys)} trials) "
                f"loss {tot / n:.4f}")
    return model
