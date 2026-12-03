"""Run the long-term recovery.

Per LOSO fold: fit the per-class movement-primitive library (Cartesian
DMP / ProMP / CNMP / TLFSD per motion primitive) and the displacement-based
duration model on the training trials, then, for loss onsets sampled inside
the test trials' primitives, complete the current cycle from the onset with
the phase-aware rollout (remainder of the interrupted primitive from its
observed prefix, later primitives at model durations). A whole-primitive
rollout (every primitive regenerated from its start, class-median
durations) is scored on the same onsets for comparison.

    python scripts/run_longterm.py --folds 0 1 2 3 4 5
    AAR_TASK=Suturing python scripts/run_longterm.py --folds 0 1 2 3 4

Rows -> <out>/longterm_<task>_fold<k>.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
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
    ap.add_argument("--per-class", type=int, default=30,
                    help="loss onsets per onset class")
    ap.add_argument("--out", default="eval_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    trials = dataset.load_all()
    cfg = framework.default_e2e()
    print(f"task {dataset.TASK}; library: "
          f"{framework.DEFAULT_MODELS_BY_TASK.get(dataset.TASK)}")
    allrows = []
    for fi in a.folds:
        t0 = time.time()
        fold = pipeline.fold_of(trials, fi)
        lib, med, dur = pipeline.fit_longterm(trials, fold["train"])
        rng = np.random.default_rng()
        rows = []
        for o in pipeline.sample_onsets(trials, fold["test"], rng,
                                        a.per_class):
            tr, onset, end = trials[o["key"]], o["onset"], o["end"]
            base = dict(fold=fi, mp=o["mp"], trial=o["key"], onset=onset)
            # whole class shape from the onset pose
            si = next(j for j, s in enumerate(o["transfer"])
                      if s["stop"] > onset)
            hz = framework.recovery_horizon(tr, o["transfer"], si, onset)
            if hz:
                pos, ori, grip = framework.dmp_rollout_g(tr, hz, lib)
                rows.append(dict(base, method="Whole-primitive rollout",
                                 **pipeline.score(tr, onset, end, pos, ori,
                                                  grip)))
            # phase-aware remainder + duration model
            r = framework.rollout_phase_aware(tr, o["transfer"], onset, lib,
                                     cfg["mode"], cfg["duration"],
                                     dur_model=dur if cfg["dur_model"]
                                     else None)
            if r is not None:
                rows.append(dict(base, method="Phase-aware rollout",
                                 **pipeline.score(tr, onset, end, *r)))
        df = pd.DataFrame(rows)
        allrows += rows
        json.dump(rows, open(os.path.join(
            a.out, f"longterm_{dataset.TASK.lower()}_fold{fi}.json"), "w"))
        g = df.groupby("method")[["rmse_pos", "rmse_pos_tl", "end_dev_mm",
                                  "rmse_ori", "grip_acc"]].mean()
        g.columns = ["DTW (mm)", "time-locked (mm)", "end state (mm)",
                     "DTW ori (rad)", "gripper agr."]
        print(f"\nfold {fi} ({len(df) // 2} onsets, "
              f"{(time.time() - t0) / 60:.1f} min):\n{g.round(2).to_string()}")
    if len(a.folds) > 1:
        df = pd.DataFrame(allrows)
        g = df.groupby("method")[["rmse_pos", "rmse_pos_tl", "end_dev_mm"]].mean()
        g.columns = ["DTW (mm)", "time-locked (mm)", "end state (mm)"]
        print(f"\nall folds {a.folds}:\n{g.round(2).to_string()}")
    print("RUN LONG-TERM DONE")


if __name__ == "__main__":
    main()
