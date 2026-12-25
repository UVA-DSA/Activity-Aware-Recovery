# Activity-Aware Recovery from Network Communication Loss in Teleoperated Robotic Surgery

Reference implementation of the activity-aware, dual-mode shared-control
recovery framework described in:

> S. H. R. Roodabeh and H. Alemzadeh, **"Activity-Aware Recovery from Network
> Communication Loss in Teleoperated Robotic Surgery"**, TechRxiv preprint,
> 2025. [doi:10.36227/techrxiv.176287995.54551665/v1](https://www.techrxiv.org/doi/full/10.36227/techrxiv.176287995.54551665/v1)

A safety engine on the patient side of a teleoperated surgical robot
monitors the command stream, detects packet loss and communication failures,
and recovers autonomously: short bursts of loss are covered by a
context-aware predictor of surgeon commands; prolonged communication
failures hand control to a library of movement primitives that completes
the current surgical subtask and brings the system to a safe state.

![Framework architecture](assets/fig2_architecture.png)

## How it works

1. **Network Monitor** — intercepts surgeon command packets
   (Δposition, Δorientation, Δgripper per arm), tracks inter-arrival
   statistics over an observation window.
2. **Dual-Mode Adaptive Recovery Controller** — a four-mode state machine
   (Teleoperation → Short-Term Recovery → Long-Term Recovery → E-Stop).
   Loss is detected by an adaptive switching timer whose margin shrinks with
   the magnitude of the last executed command (large motions ⇒ faster
   detection); a quantile-based timer variant is also provided.

   ![Recovery modes](assets/fig3_recovery_modes.png)

3. **Short-term recovery** — a multi-horizon transformer predicts the
   missing surgeon commands for the next 2 s from the last second of
   executed kinematics, executed commands and recognised motion-primitive
   (MP) labels. Its output is a damped-velocity physics prior plus a learned
   residual, and it is conditioned on activity context: the phase within
   the current MP and the MP's goal pose. In this implementation the
   context is an oracle input taken from the trial's MP transcript
   (ground-truth MP boundaries and the recorded pose at the end of the MP),
   the same recorded goals the long-term library uses. MP labels come from an online
   recogniser (`aar/recognizer.py`): a dilated causal TCN / GRU over
   engineered kinematic features (multi-lag differences, inter-arm
   geometry, gripper velocity), trained with an inner validation subject and
   arm-swap / time-warp augmentation, optionally fused with endoscopic video
   features, and decoded online with an HMM forward filter over the task's
   MP grammar.
4. **Long-term recovery** — the surgical task is modelled as a grammar of
   MPs; a per-MP library of movement-primitive models (Cartesian DMP,
   ProMP, CNMP, TLFSD) completes the *remainder* of the interrupted
   primitive from its observed prefix and stitches the following
   primitives to the recorded goal poses until the cycle is complete, with
   primitive durations predicted from the displacement to the goal and the
   surgeon's tempo.

   ![Peg-transfer grammar graph](assets/fig1_grammar_graph.png)

5. **Network emulation** — a four-state Gilbert–Elliott Markov chain with
   Pareto-II (Lomax) burst-loss lengths, calibrated by differential
   evolution to target loss rates, plus AR(1)-correlated exponential delays
   over an order-preserving channel.

The framework runs on two COMPASS tasks, **Peg-Transfer** (default) and
**Suturing** (`AAR_TASK=Suturing`); caches, models and results are
namespaced per task.

## Installation

```bash
git clone https://github.com/UVA-DSA/Activity-Aware-Recovery.git
cd Activity-Aware-Recovery
python -m venv .venv && .venv/Scripts/activate     # Windows (or source .venv/bin/activate)
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

**Data.** The framework is evaluated on the Peg-Transfer and Suturing tasks
of the [COMPASS dataset](https://github.com/UVA-DSA/COMPASS) (30 Hz two-arm
kinematics, MP transcripts, gesture labels and videos):

```bash
git clone --depth 1 https://github.com/UVA-DSA/COMPASS.git external/COMPASS
```

Any dataset in the same format can be used via `--data-root`.

Folds are leave-one-supertrial-out (LOSO): fold *k* tests on trial
*k* + 1 of every subject and trains on all other trials.

## Quick start — run the whole framework

`run_framework.py` trains (or loads) every model, emulates the network, and
replays a trial through the full recovery stack. Its defaults are the
best-performing combination: the kinematics-only MP recogniser (no video
features are needed at run time), the short-term predictor with activity
context, the per-class movement-primitive library with phase-aware
remainders and the duration model, the adaptive switching timer, and the
task's end-to-end settings from `aar.framework.DEFAULT_E2E` (Peg-Transfer:
2 s handover, the predictor's continued rollout drives the non-acting arm
and is blended into the acting arm; Suturing: 4 s handover).

```bash
# train all models for the LOSO fold of S01_T01, replay at 25% packet loss
python run_framework.py --trial S01_T01 --train --models-dir models

# severe loss + total communication failure at packet 900, live 3-D view
python run_framework.py --trial S01_T01 --models-dir models     --loss-rate 0.5 --comm-loss-at 900 --viz online

# the Suturing task
AAR_TASK=Suturing python run_framework.py --trial S02_T01 --train --models-dir models

# re-calibrate the network model for a custom loss rate (DE optimisation)
python run_framework.py --trial S01_T01 --models-dir models     --loss-rate 0.35 --tune-network
```

Key options: `--tmax` (short→long handover time), `--delay` (mean channel
delay), `--viz {offline,online,none}`, `--out` (metrics JSON + summary
figure), `--seed` (optional). No random seed is fixed anywhere by default,
so the emulated network, sampled loss onsets and trained models differ from
run to run. The metrics JSON reports the long-term completion's DTW and
time-locked errors and its end-state deviation.

## Scripts

Four scripts cover feature extraction, training and evaluation (add
`AAR_TASK=Suturing` for the suturing task):

```bash
# 1. short-term recovery: recogniser + predictor per LOSO fold (inner
#    validation subject; early stopping on validation frame accuracy /
#    validation burst bank); prints the recogniser's test accuracy and the
#    hold / physics-prior / predictor errors on the fold's test bursts
python scripts/train_shortterm.py --folds 0 1 2 3 4 5 --models-dir models

# 2. long-term recovery: per-class library + duration model, phase-aware
#    rollout from loss onsets sampled inside the test primitives
python scripts/run_longterm.py --folds 0 1 2 3 4 5

# 3. end-to-end: trains any missing model, then scores the predictor alone,
#    the library alone and the end-to-end recovery on identical onsets
#    (DTW, time-locked, end state, gripper agreement)
python scripts/run_end_to_end.py --folds 0 1 2 3 4 5 --models-dir models --train
```

The fourth script, `scripts/extract_features.py`, extracts per-frame video
features; the default models are kinematics-only and do not need it.

Models are stored as `<models-dir>/recognizer/rec_fold<k>.pt` and
`<models-dir>/predictor/pred_fold<k>.pt`, each with a `.json` sidecar; the
library is fitted on the fly (seconds). The network loss models used for
the loss-burst banks are calibrated on first use and cached in
`cache/loss_models_final.json`.

## Other components to explore

Every default can be swapped for another implementation that ships with the
package:

| Option | Choices |
|---|---|
| `--recognizer` | `kinematic` (default), `fkv` (Fusion-KV on ResNet-18 + FastSAM-mask video features) |
| `--pipeline` | `default`, `davincinet` (Fusion-KV + daVinciNet on DINOv2 + mask features), `transformer` (MTRSAP-style recognition / prediction transformers on ResNet-18 features) |
| `--timer` | `adaptive` (default), `quantile`, `median`, `median_std`, `mean` |
| `--dmp-selection` | `default` (per-class models in `aar.framework.DEFAULT_MODELS`), `auto` (validation-based choice among Cartesian DMP, ProMP, CNMP, TLFSD) |
| `--no-short-term`, `--no-long-term` | switch either recovery mode off |

The video-fused choices extract their features on first use (or ahead of
time with `scripts/extract_features.py resnet18 masks dinov2`). A UKF
predictor (`aar/ukf.py`) and hold / damped-velocity predictors
(`aar/bursts.py`) are available for burst-level comparisons.

## Package layout

| Module (`aar/`) | Role |
|---|---|
| `dataset.py` | COMPASS loading for both tasks, MP labels, cycles, LOSO splits, delta-command packets |
| `emulator.py` | Gilbert–Elliott + Lomax loss model, DE calibration, correlated delays |
| `monitor.py` | Network monitor + switching timers (mean/median/median+std/**adaptive**/quantile) |
| `controller.py` | dual-mode recovery controller (state machine, out-of-order handling) |
| `shortterm2.py` | **short-term predictor**: multi-horizon transformer, physics prior, activity context, training loop |
| `bursts.py` | loss-burst banks, tangent-space pose offsets, batched burst scoring, activity context |
| `shortterm.py` | runtime predictor wrapper (rolling buffers, chunked rollout, context hook, recogniser window) |
| `recognizer.py` | **MP recogniser**: engineered causal kinematic features, dilated TCN / GRU / causal Transformer backbones, early/late video fusion, validated training with augmentation, online decoders (argmax, mode, hysteresis, HMM forward filter) |
| `davincinet.py` | Fusion-KV recogniser + daVinciNet predictor |
| `transformer.py` | MTRSAP-style recognition / prediction transformers |
| `dmps.py` | movement-primitive library: Cartesian DMP, ProMP, CNMP, TLFSD |
| `dmps2.py` | **phase-aware remainders** of the interrupted primitive, duration model |
| `gripper.py` | geometry-derived open/closed criterion, binary gripper metrics |
| `framework.py` | library fitting, per-task end-to-end configuration, phase-aware rollout, recovery replay, metrics, viz |
| `pipeline.py` | the default pipeline: model files, training/loading, end-to-end rollout and evaluation |
| `ukf.py` | UKF predictor (damped constant-acceleration + quaternion filter) |
| `metrics.py`, `quat.py` | DTW / time-locked RMSE, quaternion utilities |
| `video_features.py`, `video_features2.py` | ResNet-18 / DINOv2 frame features, FastSAM mask rasters |

## Integrating the framework

```python
from aar import dataset, emulator, framework, pipeline
from aar.monitor import AdaptiveTimer

trials = dataset.load_all("path/to/Peg_Transfer")
fold = pipeline.fold_of(trials, "S01_T01")            # its LOSO fold

rec = pipeline.ensure_recognizer(trials, fold, "models", train=True)
pred = pipeline.ensure_predictor(trials, fold, "models", train=True)
lib, _, dur = pipeline.fit_longterm(trials, fold["train"])
stp = pipeline.make_stp(pred, rec, trials["S01_T01"], None,     # video features only for
                        pipeline.median_lengths(trials, fold))   # video-fused recognisers
loss = emulator.calibrate(target_rate=0.25)

log = framework.run_end_to_end(
    trials["S01_T01"], stp, lib, AdaptiveTimer(), loss,
    dataset.command_norm_max(trials, fold["train"]),
    comm_loss_at=900, dur_model=dur)          # t_max / bimanual: task defaults
framework.summarize(trials["S01_T01"], log)
framework.visualize(trials["S01_T01"], log, path="summary.png")
```

Any predictor exposing
`generate(kin, cmd, vid, mp_onehot, cur_state, steps[, ctx]) -> pose states`
and any recogniser exposing `forward(kin, vid) -> per-frame logits` drop
into `ShortTermPredictor` unchanged.

## Results

Quantitative results are reported in the paper; this repository contains
the framework code only.

## Related work and data

The movement-primitive and transformer models in `aar/` are
re-implementations that follow
[dmp_pp](https://github.com/mginesi/dmp_pp) (Cartesian DMP formulation),
[TLFSD](https://github.com/brenhertel/TLFSD) (learning from successful and
failed demonstrations) and
[MTRSAP](https://github.com/UVA-DSA/MTRSAP) (multimodal transformers for
surgical activity recognition/prediction); none of that code is included
here. The daVinciNet/Fusion-KV pipeline follows Qin et al. (IROS 2020 /
ICRA 2020). The [COMPASS dataset](https://github.com/UVA-DSA/COMPASS) is
cloned separately into `external/COMPASS` (see Installation).

## Repository information and contact

The [recovery controller](aar/controller.py) predicts missing commands during brief packet loss and completes the current subtask during longer outages. Use the [experiment runner](run_framework.py) to evaluate both modes.

[Project page](https://uva-dsa.github.io/Recovery/) · [Published paper](https://doi.org/10.1109/TMRB.2026.3763220)

For questions about the code or experiments, contact the repository maintainer.

- **Seyed Hamid Reza Roodabeh** — [ydq9ag@virginia.edu](mailto:ydq9ag@virginia.edu)

## Citation

```bibtex
@article{roodabeh2025activity,
  title   = {Activity-Aware Recovery from Network Communication Loss in
             Teleoperated Robotic Surgery},
  author  = {Roodabeh, Seyed Hamid Reza and Alemzadeh, Homa},
  journal = {TechRxiv preprint},
  year    = {2025},
  doi     = {10.36227/techrxiv.176287995.54551665/v1}
}
```

## License

The code is released under the [MIT License](LICENSE). Figures in this README
are from the paper (CC-BY 4.0).
