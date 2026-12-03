#!/usr/bin/env python
"""Run the full activity-aware recovery framework end-to-end on a recorded
teleoperation trial, with network emulation.

Trains every required model on the trial's LOSO training split (or loads
them from --models-dir), fits the long-term movement-primitive library,
emulates a lossy network channel, and replays the trial through the
dual-mode recovery controller. Reports per-segment deviation metrics and
renders an offline summary figure or a live online view.

Examples
--------
# train everything for the fold containing S01_T01, replay it at 25% loss
python run_framework.py --trial S01_T01 --train

# the Suturing task (COMPASS format), same models directory layout
AAR_TASK=Suturing python run_framework.py --trial S02_T01 --train

# load trained models, severe loss + a total communication failure at
# packet 600, live visualization
python run_framework.py --trial S02_T03 --loss-rate 0.5 --comm-loss-at 600 \
    --viz online

# re-calibrate the network model for a custom target loss rate
python run_framework.py --trial S01_T01 --loss-rate 0.35 --tune-network

Other recognizers, predictors, timers and model-selection modes are
available through --recognizer, --pipeline, --timer and --dmp-selection;
the defaults are the best-performing combination.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aar import (dataset, emulator, transformer, video_features,  # noqa
                 shortterm, framework, pipeline)
from aar.monitor import (MeanTimer, MedianTimer, MedianStdTimer,  # noqa
                         AdaptiveTimer, QuantileTimer)

TIMERS = dict(mean=MeanTimer, median=MedianTimer,
              median_std=MedianStdTimer, adaptive=AdaptiveTimer,
              quantile=QuantileTimer)


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=dataset.DATA_ROOT,
                   help="COMPASS-format Peg_Transfer directory")
    p.add_argument("--trial", default="S01_T01",
                   help="test trial key, e.g. S01_T01")
    p.add_argument("--models-dir", default="models",
                   help="model directory: recognizer/rec_fold<k>.pt + "
                        "predictor/pred_fold<k>.pt (fkv/, davincinet/ and "
                        "transformer/ hold the models of the other "
                        "--recognizer / --pipeline choices)")
    p.add_argument("--train", action="store_true",
                   help="train any model not found in --models-dir")
    p.add_argument("--pipeline",
                   choices=["default", "davincinet", "transformer"],
                   default="default",
                   help="short-term recovery models. 'default': the MP "
                        "recognizer (kinematics only) + the short-term "
                        "predictor (kinematics only, physics prior, activity "
                        "context). 'davincinet': Fusion-KV + daVinciNet on "
                        "DINOv2+mask features. 'transformer': MTRSAP-style "
                        "recognition / prediction transformers on ResNet-18 "
                        "features.")
    p.add_argument("--recognizer", choices=list(pipeline.RECOGNIZERS),
                   default="kinematic",
                   help="default pipeline only: 'kinematic' (default, "
                        "aar.recognizer) or 'fkv' (Fusion-KV on ResNet-18 + "
                        "FastSAM-mask video features)")
    # network
    p.add_argument("--loss-rate", type=float, default=0.25)
    p.add_argument("--delay", type=float, default=0.05,
                   help="mean one-way delay (s), AR(1)-correlated exponential")
    p.add_argument("--tune-network", action="store_true",
                   help="calibrate GE/Lomax parameters for --loss-rate via "
                        "differential evolution instead of using the cache")
    p.add_argument("--comm-loss-at", type=int, default=None,
                   help="packet index at which a total communication failure "
                        "begins (all later packets lost)")
    # recovery modes
    p.add_argument("--no-short-term", action="store_true")
    p.add_argument("--no-long-term", action="store_true")
    p.add_argument("--timer", choices=sorted(TIMERS), default="adaptive")
    p.add_argument("--tmax", type=float, default=None,
                   help="max time in short-term recovery before long-term "
                        "(s); default: the task's setting in "
                        "aar.framework.DEFAULT_E2E")
    p.add_argument("--dmp-selection", choices=["default", "auto"],
                   default="default",
                   help="per-MP DMP model choice: fixed defaults or "
                        "validation-based auto selection")
    # output
    p.add_argument("--viz", choices=["offline", "online", "none"],
                   default="offline")
    p.add_argument("--out", default="framework_out",
                   help="output directory for figures/metrics")
    p.add_argument("--seed", type=int, default=None,
                   help="optional seed for the network emulation "
                        "(unset: a fresh random stream every run)")
    return p.parse_args()


def _resnet_video(trials):
    video = {}
    for k, t in trials.items():
        f = video_features.load_cached(t.subject, t.trial)
        if f is not None and len(f) == t.n:
            video[k] = f
    return video


def build_transformer_stp(args, trials, fold, test_key):
    """MTRSAP-style recognition / prediction transformers (ResNet-18
    features)."""
    fi = fold["index"]
    rec_p = os.path.join(args.models_dir, "transformer", f"rec_fold{fi}.pt")
    pred_p = os.path.join(args.models_dir, "transformer",
                          f"pred_fold{fi}.pt")
    video = _resnet_video(trials)
    if os.path.exists(rec_p):
        rec = transformer.RecognitionTransformer()
        rec.load_state_dict(torch.load(rec_p, weights_only=True))
        print(f"loaded {rec_p}")
    elif args.train:
        print("training recognition model ...")
        rec = transformer.train_recognition(trials, fold["train"], video)
        os.makedirs(os.path.dirname(rec_p), exist_ok=True)
        torch.save(rec.state_dict(), rec_p)
    else:
        sys.exit("recognition model not found - pass --train")
    if os.path.exists(pred_p):
        pred = transformer.PredictionTransformer()
        pred.load_state_dict(torch.load(pred_p, weights_only=True))
        print(f"loaded {pred_p}")
    elif args.train:
        print("training prediction model ...")
        pred = transformer.train_prediction(trials, fold["train"], video)
        os.makedirs(os.path.dirname(pred_p), exist_ok=True)
        torch.save(pred.state_dict(), pred_p)
    else:
        sys.exit("prediction model not found - pass --train")
    return shortterm.ShortTermPredictor(pred, rec, video.get(test_key))


def _ensure_features(trials, keys, encoder):
    """Extract any missing per-trial features/masks (cached on disk)."""
    from aar import video_features2 as vf2
    missing = []
    for k in keys:
        t = trials[k]
        feat = (vf2.load_cached_dinov2(t.subject, t.trial)
                if encoder == "dinov2"
                else video_features.load_cached(t.subject, t.trial))
        if feat is None or vf2.load_cached_masks(t.subject, t.trial) is None:
            missing.append(k)
    if missing:
        print(f"extracting {encoder}+mask features for {len(missing)} "
              "trials (one-time, cached) ...")
        for k in missing:
            t = trials[k]
            if encoder == "dinov2":
                vf2.extract_dinov2_trial(t.subject, t.trial, t.n)
            else:
                video_features.extract_trial(t.subject, t.trial, t.n)
            vf2.extract_masks_trial(t.subject, t.trial, t.n)


def build_default_stp(args, trials, fold, test_key):
    """Default pipeline: the MP recognizer (kinematics only; or Fusion-KV
    on ResNet-18+mask features with --recognizer fkv) and the short-term
    predictor with activity context (the phase within the
    recognised MP and its recorded goal pose, the same oracle the long-term
    library uses). See aar.pipeline."""
    rec = pipeline.ensure_recognizer(trials, fold, args.models_dir,
                                     train=args.train, kind=args.recognizer)
    pred = pipeline.ensure_predictor(trials, fold, args.models_dir,
                                     train=args.train)
    vid = {}
    if pipeline.needs_video(rec):
        pipeline.ensure_features(trials, [test_key])
        vid = pipeline.video_rec(trials, [test_key])
    med = pipeline.median_lengths(trials, fold)
    return pipeline.make_stp(pred, rec, trials[test_key], vid.get(test_key),
                             med)


def build_davincinet_stp(args, trials, fold, test_key):
    """Fusion-KV recognition on ResNet-18+mask features, daVinciNet
    prediction on DINOv2+mask features."""
    from aar import davincinet, video_features2 as vf2
    fi = fold["index"]
    fkv_p = pipeline.fkv_path(args.models_dir, fi)
    dvn_p = os.path.join(args.models_dir, "davincinet", f"dvn_fold{fi}.pt")
    vdim_rec = 512 + vf2.MASK_DIM
    vdim_pred = 384 + vf2.MASK_DIM
    keys = fold["train"] + fold["test"] if args.train else fold["test"]
    _ensure_features(trials, keys, "resnet18")
    _ensure_features(trials, keys, "dinov2")
    vid_rec = vf2.build_feature_dict(
        {k: trials[k] for k in keys}, encoder="resnet18", use_masks=True)
    vid_pred = vf2.build_feature_dict(
        {k: trials[k] for k in keys}, encoder="dinov2", use_masks=True)

    if os.path.exists(fkv_p):
        fkv = davincinet.FusionKV(vid_dim=vdim_rec, mask_dim=vf2.MASK_DIM)
        fkv.load_state_dict(torch.load(fkv_p, weights_only=True))
        print(f"loaded {fkv_p}")
    elif args.train:
        print("training Fusion-KV state estimator (ResNet-18+masks) ...")
        fkv = davincinet.train_fusion_kv(trials, fold["train"], vid_rec,
                                         vid_dim=vdim_rec,
                                         mask_dim=vf2.MASK_DIM)
        os.makedirs(os.path.dirname(fkv_p), exist_ok=True)
        torch.save(fkv.state_dict(), fkv_p)
    else:
        sys.exit(f"{fkv_p} not found - pass --train")
    if os.path.exists(dvn_p):
        dvn = davincinet.DaVinciNet(vid_dim=vdim_pred, mask_dim=vf2.MASK_DIM)
        dvn.load_state_dict(torch.load(dvn_p, weights_only=True))
        print(f"loaded {dvn_p}")
    elif args.train:
        print("training daVinciNet predictor (DINOv2+masks) ...")
        est = {k: davincinet.estimate_states(fkv.cuda(), trials[k],
                                             vid_rec.get(k), "cuda")
               for k in fold["train"]}
        dvn = davincinet.train_davincinet(trials, fold["train"], vid_pred,
                                          est, vid_dim=vdim_pred,
                                          mask_dim=vf2.MASK_DIM)
        os.makedirs(os.path.dirname(dvn_p), exist_ok=True)
        torch.save(dvn.state_dict(), dvn_p)
    else:
        sys.exit(f"{dvn_p} not found - pass --train")
    return shortterm.ShortTermPredictor(dvn, fkv, vid_pred.get(test_key),
                                        video_rec=vid_rec.get(test_key))


def get_loss_model(args):
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "cache", "loss_models_final.json")
    key = str(args.loss_rate)
    if not args.tune_network and os.path.exists(cache):
        lp = json.load(open(cache))
        if key in lp:
            p = lp[key]
            return emulator.LossModel(args.loss_rate, p["p_init_gain"],
                                      p["lam_scale"])
    print(f"calibrating network model for {args.loss_rate:.0%} loss "
          "(differential evolution; a few minutes) ...")
    m = emulator.calibrate(args.loss_rate, verbose=True)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    lp = json.load(open(cache)) if os.path.exists(cache) else {}
    lp[key] = dict(p_init_gain=float(m.p_init_gain),
                   lam_scale=float(m.lam_scale), achieved=None)
    json.dump(lp, open(cache, "w"), indent=1)
    return m


def main():
    args = parse_args()
    dataset.DATA_ROOT = args.data_root
    os.makedirs(args.out, exist_ok=True)

    print("loading data ...")
    trials = dataset.load_all(args.data_root)
    if args.trial not in trials:
        sys.exit(f"unknown trial {args.trial}; available: "
                 f"{sorted(trials)[:6]} ...")
    folds = dataset.loso_folds(trials)
    fold = next((dict(f, index=i) for i, f in enumerate(folds)
                 if args.trial in f["test"]), None)
    print(f"trial {args.trial} -> LOSO fold {fold['index']} "
          f"({len(fold['train'])} train trials)")

    loss_model = get_loss_model(args)
    norm_max = dataset.command_norm_max(trials, fold["train"])
    timer = TIMERS[args.timer]()

    stp = None
    if not args.no_short_term:
        builder = {"default": build_default_stp,
                   "davincinet": build_davincinet_stp,
                   "transformer": build_transformer_stp}[args.pipeline]
        stp = builder(args, trials, fold, args.trial)
    lib = dur = None
    if not args.no_long_term:
        print("fitting long-term DMP library ...")
        lib, _ = framework.fit_dmp_library(trials, fold["train"],
                                           selection=args.dmp_selection)
        dur = framework.fit_duration_model(trials, fold["train"])
    e2e = framework.default_e2e()
    print(f"end-to-end configuration ({dataset.TASK}): {e2e}")

    tr = trials[args.trial]
    viz_cb = framework.OnlineViz(tr) if args.viz == "online" else None
    print(f"\nreplaying {args.trial}: {args.loss_rate:.0%} loss, "
          f"{args.delay * 1e3:.0f} ms delay, timer={args.timer}, "
          f"short-term={'on' if stp else 'off'}, "
          f"long-term={'on' if lib else 'off'}"
          + (f", comm-loss at packet {args.comm_loss_at}"
             if args.comm_loss_at else ""))
    out = framework.run_end_to_end(
        tr, stp, lib, timer, loss_model, norm_max,
        mean_delay=args.delay, t_max=args.tmax,
        short_term=stp is not None, long_term=lib is not None,
        comm_loss_at=args.comm_loss_at, seed=args.seed,
        viz_callback=viz_cb, dur_model=dur, e2e=e2e)

    rows = framework.summarize(tr, out)
    lt = out.get("long_term_traj")
    json.dump({"trial": args.trial,
               "loss_rate": args.loss_rate,
               "pipeline": args.pipeline,
               "end_to_end": e2e,
               "per_segment_mm": rows,
               "final_mode": out["lg"]["mode"].name,
               "long_term": ({k: lt[k] for k in ("onset", "loss_onset", "end",
                                                  "rmse_pos", "rmse_ori",
                                                  "rmse_pos_tl", "rmse_ori_tl",
                                                  "end_dev_mm")}
                             if lt else None)},
              open(os.path.join(args.out, f"{args.trial}_metrics.json"), "w"),
              indent=1, default=lambda o: o.item() if hasattr(o, "item")
              else str(o))
    if args.viz == "offline":
        path = os.path.join(args.out, f"{args.trial}_summary.png")
        framework.visualize(tr, out, path=path)
        print(f"\nsummary figure: {path}")
    elif args.viz == "online":
        input("\n[online viz] press Enter to close ...")
    print(f"metrics: {os.path.join(args.out, args.trial + '_metrics.json')}")


if __name__ == "__main__":
    main()
