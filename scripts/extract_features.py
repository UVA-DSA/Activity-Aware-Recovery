"""Extract every per-frame video feature the pipeline can consume, for the
task selected by AAR_TASK.

  resnet18 : 512-d ImageNet ResNet-18 pool features  -> cache/video_feats*
  dinov2   : 384-d DINOv2 ViT-S/14 CLS features      -> cache/video_feats_dinov2*
  masks    : FastSAM 3x64x64 instance-mask rasters   -> cache/masks64*

Each extractor is a no-op for a trial whose cache entry already matches the
kinematics length, so the script is restartable.

Usage: python scripts/extract_features.py [resnet18|dinov2|masks|all] ...
"""
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(line_buffering=True)

from aar import dataset, video_features, video_features2  # noqa

ALL = ("resnet18", "dinov2", "masks")


def main():
    which = [a for a in sys.argv[1:]] or ["all"]
    if "all" in which:
        which = list(ALL)
    pairs = dataset.list_trials()
    print(f"task {dataset.TASK}: {len(pairs)} trials, stages {which}")
    t0 = time.time()
    for stage in which:
        done = miss = 0
        for i, (s, t) in enumerate(pairs):
            tr = dataset.load_trial(s, t)
            if stage == "resnet18":
                f = video_features.extract_trial(s, t, tr.n)
            elif stage == "dinov2":
                f = video_features2.extract_dinov2_trial(s, t, tr.n)
            else:
                f = video_features2.extract_masks_trial(s, t, tr.n)
            if f is None:
                miss += 1
            else:
                done += 1
            print(f"  [{stage}] {i + 1}/{len(pairs)} {s}_{t}: "
                  f"{'NO VIDEO' if f is None else tuple(f.shape)} "
                  f"({time.time() - t0:.0f}s)")
        print(f"== {stage}: {done} extracted, {miss} without video "
              f"({time.time() - t0:.0f}s)")
    print("EXTRACTION DONE", which)


if __name__ == "__main__":
    main()
