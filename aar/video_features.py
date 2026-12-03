"""ResNet feature extraction from Peg-Transfer videos (Sec. III-C).

Each frame is encoded with an ImageNet-pretrained ResNet-18 (512-d global
average pool). Features are resampled to the kinematics length (30 Hz) and
cached as .npy per trial.
"""
import os
import glob
import numpy as np
import cv2
import torch
import torchvision
from torchvision.models import resnet18, ResNet18_Weights

from . import dataset as _ds

CACHE = _ds.VIDEO_FEATS_DIR


def _model(device):
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity()
    return m.eval().to(device)


_TF_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_TF_STD = np.array([0.229, 0.224, 0.225], np.float32)


def video_path(subject, trial):
    """Preferred camera view for this trial, or None if no video exists."""
    # COMPASS ships most trials as .avi; a few Peg-Transfer trials only as
    # .mp4 (same resolution, 30 fps, frame count matching the kinematics)
    for view in _ds.VIEWS:
        for ext in (".avi", ".mp4"):
            p = os.path.join(_ds.DATA_ROOT, "video",
                             f"{_ds.TASK}_{subject}_{trial}_{view}{ext}")
            if os.path.exists(p):
                return p
    return None


@torch.no_grad()
def extract_trial(subject, trial, n_frames_out, device="cuda", batch=64):
    """Extract (n_frames_out, 512) features, resampled to kinematics length."""
    os.makedirs(CACHE, exist_ok=True)
    out_path = os.path.join(CACHE, f"{subject}_{trial}.npy")
    if os.path.exists(out_path):
        f = np.load(out_path)
        if len(f) == n_frames_out:
            return f
    vp = video_path(subject, trial)
    if vp is None:
        return None
    cap = cv2.VideoCapture(vp)
    model = _model(device)
    feats = []
    buf = []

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
        img = (img - _TF_MEAN) / _TF_STD
        buf.append(img)
        if len(buf) >= batch:
            flush()
    flush()
    cap.release()
    if not feats:
        return None
    f = np.concatenate(feats, axis=0)
    # linear resample to kinematics length
    idx = np.linspace(0, len(f) - 1, n_frames_out)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(f) - 1)
    w = (idx - lo)[:, None]
    f = f[lo] * (1 - w) + f[hi] * w
    np.save(out_path, f.astype(np.float32))
    return f


def load_cached(subject, trial):
    p = os.path.join(CACHE, f"{subject}_{trial}.npy")
    return np.load(p) if os.path.exists(p) else None
