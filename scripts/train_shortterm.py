"""Train the short-term recovery models.

Per LOSO fold: the motion-primitive recognizer (aar.recognizer; kinematics
only, inner validation subject, early stopping on its frame accuracy) and
the short-term predictor (kinematics only; physics prior + learned residual
+ activity context), trained on an inner validation subject and
early-stopped on the validation loss-burst bank. Afterwards the recognizer's
frame accuracy on the fold's test trials is printed, and the test bursts are
scored for hold, the damped-velocity prior, and the predictor with and
without activity context.

    python scripts/train_shortterm.py --folds 0 1 2 3 4 5
    AAR_TASK=Suturing python scripts/train_shortterm.py --folds 0 1 2 3 4
    python scripts/train_shortterm.py --folds 0 --epochs 3      # quick check

Models -> <models-dir>/recognizer/rec_fold<k>.pt (+.json) and
          <models-dir>/predictor/pred_fold<k>.pt (+.json)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(line_buffering=True, encoding="utf-8",
                       errors="replace")

from aar import dataset, bursts, shortterm2, pipeline  # noqa


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+",
                    default=list(range(dataset.N_FOLDS)))
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override the recipe's epoch budget")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-recognizer", action="store_true",
                    help="skip the recognizer (predictor only)")
    ap.add_argument("--recognizer", choices=list(pipeline.RECOGNIZERS),
                    default="kinematic", help="kinematic (default, "
                    "aar.recognizer) or fkv (Fusion-KV on video features)")
    ap.add_argument("--retrain", action="store_true",
                    help="train even if model files exist")
    a = ap.parse_args()

    trials = dataset.load_all()
    cfg = {}
    if a.epochs is not None:
        cfg["epochs"] = a.epochs
    if a.seed is not None:
        cfg["seed"] = a.seed
    print(f"task {dataset.TASK}: {len(trials)} trials, folds {a.folds}, "
          f"models -> {a.models_dir}")
    print("predictor recipe:", {k: v for k, v in
                                dict(shortterm2.DEFAULT_CFG, **cfg).items()
                                if k in ("use_video", "use_ctx", "prior",
                                         "d_model", "enc_layers", "lr",
                                         "delta", "dropout", "wd", "stride",
                                         "epochs", "grip_prior", "ctx_ramp")})
    for fi in a.folds:
        t0 = time.time()
        fold = pipeline.fold_of(trials, fi)
        print(f"\n=== fold {fi}: {len(fold['train'])} train / "
              f"{len(fold['test'])} test trials")
        if a.retrain:
            for p in (pipeline.fkv_path(a.models_dir, fi),
                      pipeline.rec_path(a.models_dir, fi),
                      pipeline.pred_path(a.models_dir, fi)):
                if os.path.exists(p):
                    os.remove(p)
        if not a.no_recognizer:
            rec = pipeline.ensure_recognizer(trials, fold, a.models_dir,
                                             train=True, kind=a.recognizer)
            acc = pipeline.recognizer_accuracy(trials, fold, rec)
            print(f"  recognizer ({a.recognizer}) test frame accuracy "
                  f"{acc:.3f}")
        pred = pipeline.ensure_predictor(trials, fold, a.models_dir,
                                         train=True, cfg=cfg)
        # test-bank check of the fold (kinematics only, no recognizer)
        med = pipeline.median_lengths(trials, fold)
        P = bursts.Packed(trials, fold["test"], None, med)
        bank = bursts.burst_bank(trials, fold["test"])
        pf = shortterm2.model_predict_fn(pred, pipeline.DEVICE)
        res = {}
        for name, fn, ctx in (("hold", bursts.predict_hold, False),
                              ("damped-velocity prior",
                               bursts.make_predict_cvd(), False),
                              ("predictor", pf, False),
                              ("predictor + context", pf, True)):
            s = bursts.summarize(bursts.eval_bank(bank, P, fn, use_ctx=ctx),
                                 name)
            res[name] = s
            print("  " + bursts.fmt(s))
        json.dump(res, open(os.path.join(
            a.models_dir, "predictor", f"testbank_fold{fi}.json"), "w"), indent=1)
        print(f"fold {fi} done in {(time.time() - t0) / 60:.1f} min")
    print("TRAIN SHORT-TERM DONE")


if __name__ == "__main__":
    main()
