"""DINOv2 frame features and FastSAM segmentation-mask rasters.

Feature encoders
  * resnet18 : 512-d ImageNet ResNet-18 pool features (video_features.py)
  * dinov2   : 384-d DINOv2 ViT-S/14 CLS features (torch.hub)

Segmentation masks
  * FastSAM-s (the fast SAM variant) is used: it is fast enough to process
    every frame of both tasks.
  * Each frame's class-agnostic instance masks are rasterized to a compact
    3x64x64 uint8 tensor: [union occupancy, instance boundaries, instance
    count map]. Cached per trial under cache/masks64/.
  * For model input the raster is average-pooled to 3x16x16 and flattened
    (768 dims) and appended to the frame feature vector; a LEARNED branch
    inside each model (see davincinet.py / transformer.py mask_dim) encodes
    these dims - the cache stays model-agnostic while the representation is
    learned end-to-end.
"""
import os
import numpy as np
import cv2
import torch

from . import dataset as _ds
from .video_features import video_path

CACHE_DINO = _ds.VIDEO_FEATS_DINO_DIR
CACHE_MASK = _ds.MASKS_DIR
MASK_RASTER = 64
MASK_POOL = 16
MASK_DIM = 3 * MASK_POOL * MASK_POOL          # 768 dims appended per frame


def _resample(f, n_out):
    idx = np.linspace(0, len(f) - 1, n_out)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(f) - 1)
    w = (idx - lo).reshape(-1, *([1] * (f.ndim - 1)))
    return f[lo] * (1 - w) + f[hi] * w


@torch.no_grad()
def extract_dinov2_trial(subject, trial, n_frames_out, device="cuda",
                         batch=48):
    os.makedirs(CACHE_DINO, exist_ok=True)
    out_path = os.path.join(CACHE_DINO, f"{subject}_{trial}.npy")
    if os.path.exists(out_path):
        f = np.load(out_path)
        if len(f) == n_frames_out:
            return f
    vp = video_path(subject, trial)
    if vp is None:
        return None
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                           verbose=False).eval().to(device)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    cap = cv2.VideoCapture(vp)
    feats, buf = [], []

    def flush():
        if not buf:
            return
        x = torch.from_numpy(np.stack(buf)).permute(0, 3, 1, 2).to(device)
        feats.append(model(x).cpu().numpy())
        buf.clear()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        img = cv2.resize(frame, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        buf.append((img - mean) / std)
        if len(buf) >= batch:
            flush()
    flush()
    cap.release()
    if not feats:
        return None
    f = _resample(np.concatenate(feats, 0), n_frames_out).astype(np.float32)
    np.save(out_path, f)
    return f


def rasterize_masks(result, size=MASK_RASTER):
    """Ultralytics result -> 3xSxS uint8 raster (union, boundaries, count)."""
    out = np.zeros((3, size, size), np.uint8)
    if result.masks is None or result.masks.data is None:
        return out
    m = result.masks.data.cpu().numpy().astype(np.uint8)     # (K, h, w)
    if m.size == 0:
        return out
    union = np.zeros((size, size), np.uint8)
    count = np.zeros((size, size), np.uint16)
    edges = np.zeros((size, size), np.uint8)
    for k in range(m.shape[0]):
        mk = cv2.resize(m[k], (size, size), interpolation=cv2.INTER_NEAREST)
        union |= mk
        count += mk
        e = cv2.morphologyEx(mk, cv2.MORPH_GRADIENT,
                             np.ones((3, 3), np.uint8))
        edges |= e
    out[0] = union * 255
    out[1] = edges * 255
    out[2] = np.clip(count * 32, 0, 255).astype(np.uint8)
    return out


@torch.no_grad()
def extract_masks_trial(subject, trial, n_frames_out, device="cuda"):
    os.makedirs(CACHE_MASK, exist_ok=True)
    out_path = os.path.join(CACHE_MASK, f"{subject}_{trial}.npy")
    if os.path.exists(out_path):
        f = np.load(out_path, mmap_mode="r")
        if len(f) == n_frames_out:
            return f
    vp = video_path(subject, trial)
    if vp is None:
        return None
    from ultralytics import FastSAM
    model = FastSAM("FastSAM-s.pt")
    cap = cv2.VideoCapture(vp)
    rasters = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model(frame, device=device, verbose=False, imgsz=512,
                  conf=0.4, iou=0.9)[0]
        rasters.append(rasterize_masks(r))
    cap.release()
    if not rasters:
        return None
    f = np.stack(rasters)                                    # (n, 3, 64, 64)
    idx = np.round(np.linspace(0, len(f) - 1, n_frames_out)).astype(int)
    f = f[idx]
    np.save(out_path, f)
    return np.load(out_path, mmap_mode="r")


def load_cached_dinov2(subject, trial):
    p = os.path.join(CACHE_DINO, f"{subject}_{trial}.npy")
    return np.load(p) if os.path.exists(p) else None


def load_cached_masks(subject, trial):
    p = os.path.join(CACHE_MASK, f"{subject}_{trial}.npy")
    return np.load(p, mmap_mode="r") if os.path.exists(p) else None


def pooled_mask_features(masks64):
    """(n, 3, 64, 64) uint8 -> (n, 768) float32 pooled to 16x16, in [0,1]."""
    m = np.asarray(masks64, dtype=np.float32) / 255.0
    n, c, s, _ = m.shape
    k = s // MASK_POOL
    m = m.reshape(n, c, MASK_POOL, k, MASK_POOL, k).mean(axis=(3, 5))
    return m.reshape(n, MASK_DIM).astype(np.float32)


def build_feature_dict(trials, encoder="resnet18", use_masks=False):
    """trial-key -> (n, D[+768]) combined per-frame feature arrays."""
    from . import video_features
    out = {}
    for k, t in trials.items():
        if encoder == "dinov2":
            f = load_cached_dinov2(t.subject, t.trial)
        else:
            f = video_features.load_cached(t.subject, t.trial)
        if f is None or len(f) != t.n:
            continue
        if use_masks:
            mk = load_cached_masks(t.subject, t.trial)
            if mk is None or len(mk) != t.n:
                continue
            f = np.concatenate([f, pooled_mask_features(mk)], axis=1)
        out[k] = f.astype(np.float32)
    return out
