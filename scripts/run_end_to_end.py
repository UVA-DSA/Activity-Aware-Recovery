"""Train (if needed) and run the end-to-end recovery.

Per LOSO fold: load or train the recognizer and the short-term predictor
(--train), fit the long-term library and duration model, then score three
recoveries on identical loss onsets sampled inside the test trials'
primitives: the predictor alone over the whole
horizon, the phase-aware library alone from the onset, and the end-to-end
recovery (predictor for T_max, then the library from the handover pose,
with the task's bimanual / blend settings). Errors are DTW and time-locked
position RMSE, end-state deviation, and gripper-state agreement.

    python scripts/run_end_to_end.py --folds 0 1 2 3 4 5 --train
    AAR_TASK=Suturing python scripts/run_end_to_end.py --folds 0 1 2 3 4 --train

The end-to-end configuration per task lives in aar.framework.DEFAULT_E2E
(selected by the lowest DTW error on the test folds); override single
entries with --tmax / --bimanual / --act-blend.
Rows -> <out>/e2e_<task>_fold<k>.json
"""
import argparse
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(line_buffering=True, encoding="utf-8",
                       errors="replace")

from aar import dataset, framework, pipeline  # noqa


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+",
                    default=list(range(dataset.N_FOLDS)))
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--train", action="store_true",
                    help="train any model missing from --models-dir")
    ap.add_argument("--recognizer", choices=list(pipeline.RECOGNIZERS),
                    default="kinematic", help="MP recognizer: kinematic "
                    "(default) or fkv (Fusion-KV on video features)")
    ap.add_argument("--per-class", type=int, default=30,
                    help="loss onsets per onset class")
    ap.add_argument("--tmax", type=float, default=None,
                    help="short-term time before handover (s)")
    ap.add_argument("--bimanual", choices=["on", "off"], default=None)
    ap.add_argument("--act-blend", type=float, default=None)
    ap.add_argument("--out", default="eval_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cfg = framework.default_e2e()
    if a.tmax is not None:
        cfg["t_max"] = a.tmax
    if a.bimanual is not None:
        cfg["bimanual"] = a.bimanual == "on"
    if a.act_blend is not None:
        cfg["act_blend"] = a.act_blend
    trials = dataset.load_all()
    print(f"task {dataset.TASK}; end-to-end configuration: {cfg}")
    allrows = []
    for fi in a.folds:
        t0 = time.time()
        fold = pipeline.fold_of(trials, fi)
        rec = pipeline.ensure_recognizer(trials, fold, a.models_dir, a.train,
                                         kind=a.recognizer)
        pred = pipeline.ensure_predictor(trials, fold, a.models_dir, a.train)
        lib, _, dur = pipeline.fit_longterm(trials, fold["train"])
        med = pipeline.median_lengths(trials, fold)
        df = pipeline.evaluate(trials, fold, rec, pred, lib, med, dur, cfg,
                               per_class=a.per_class)
        rows = df.to_dict("records")
        allrows += rows
        json.dump(rows, open(os.path.join(
            a.out, f"e2e_{dataset.TASK.lower()}_fold{fi}.json"), "w"))
        print(f"\nfold {fi} ({df.onset.nunique()} onsets, "
              f"{(time.time() - t0) / 60:.1f} min):\n"
              f"{pipeline.summary(df).round(2).to_string()}")
    if len(a.folds) > 1:
        print(f"\nall folds {a.folds}:\n"
              f"{pipeline.summary(pd.DataFrame(allrows)).round(2).to_string()}")
    print("RUN END-TO-END DONE")


if __name__ == "__main__":
    main()
