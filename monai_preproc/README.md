# MONAI segmentation (additive)

A MONAI-based re-implementation of the Paxos2025 **cropping/segmentation** stage.
It is **purely additive**: nothing in `cropping/`, `informative_frames/`, `data/`
or the existing `scripts/*.sh` is modified; the MONAI pipeline reads the *same*
split CSV (`cropping/split_cropping_5fold_paxos2025_from_q5v3.csv`) and keeps the
same anti-leakage val-fold protocol as `cropping/train_segmentation.py` (the
original smp `UnetPlusPlus`/EfficientNet-B4 pipeline): fold *i* trains on
`fold==i & split=="train"` and validates on `fold==i & split=="val"`.

The informative-frame **classifier** (cls stage) is part of this package too, as two
separate files (below): `crop_inf.py` crops the raw informative frames with ONE chosen
seg config's checkpoints from the first grid search (`--seg_config`, e.g.
`unet_b1_768` or any `unetpp_*` entry), and `sweep_cls.py` grid-searches the
classifier configs on those crops in its own output folder.

## How it mirrors the original UNet++ pipeline

- Model: UNet-style `FlexibleUNet` (`seg_arch="flexunet"`) or UNet++
  (`seg_arch="unetpp"` = `smp.UnetPlusPlus`), both with an ImageNet-pretrained
  EfficientNet backbone (`unetpp_b4_768` is exactly cropping/'s model @768).
  Everything in the sweep grid is pretrained — from-scratch training does not
  make sense for this task.
- Training (`train.py`): Adam(lr=1e-4), batch_size=4, epochs=40, Dice loss from
  logits with smooth=1.0 — the same form as `smp.losses.DiceLoss(BINARY_MODE,
  from_logits=True)`; optional AMP (`--amp`); seed 42; best-val-micro-IoU
  checkpoint `seg_fold_<fold>.pth` (+ `.json` config sidecar), same naming as
  `cropping/models/`.
- Transforms (`transforms.py`): the val chain is numerically identical to
  `cropping.segmentation_pipeline.get_transforms(train=False)` (parity-tested);
  the train chain mirrors `get_transforms(train=True)` (random 80–100% square
  crop, flips, affine rotate ±180°/translate ±5%/scale 0.95–1.05, blur,
  brightness/contrast, ImageNet normalize).
- Evaluation (`evaluate.py`): per-image IoU/Dice/accuracy at threshold 0.5, micro
  + macro per fold; outputs (`per_image_metrics.csv`, `summary.csv`,
  `bar_summary.csv`, `segmentation_eval.png`) match `cropping/eval/` exactly,
  plus cost columns (params/flops/latency_ms) in `summary.csv`.

On top of the original, training adds **TensorBoard logging**
(`<out_dir>/runs/fold_<i>/`; `tensorboard --logdir <out_dir>/runs`) logging
`train/loss`, `val/iou`, `best/val_iou` and the improvement figure, **early
stopping** (`patience=3` by default; disable with `PATIENCE=0 sbatch
scripts/monai_sweep.sh` or `--patience 0`), and a **2×5 visualization saved on every
new best val IoU** (`<out_dir>/vis/fold<i>_best_epoch<e>.png`: top row = original
val images, bottom row = image with everything outside the predicted mask
blacked out; also logged to TensorBoard as `val/best_masked`).

## Layout

| File | Purpose |
|---|---|
| `configs.py` | `PreprocConfig` + named grids (`DEFAULT_GRID`, `ARCH_GRID` for seg; `CLS_ARCH_GRID` for cls) for the cost/performance sweep |
| `transforms.py` | MONAI transform chains for seg (val chain parity-tested against albumentations); cls chains identical to `informative_frames/classify_frames.py` |
| `models.py` | seg: MONAI `UNet` / `FlexibleUNet` / smp `UnetPlusPlus`; cls: torchvision EfficientNet-b0..b4 with 1-logit head; checkpoint + config-sidecar I/O; `measure_cost` (params/FLOPs/latency) |
| `data.py` | seg dataset over the cropping annotation/split CSVs; cls dataset over the cropped informative frames; **missing files are skipped with a warning, never an error** |
| `crop_inf.py` | `python -m monai_preproc.crop_inf --seg_config unet_b1_768` — one-time crop step: crops the raw informative frames with the chosen seg config's checkpoints from `monai_preproc/results/monai_sweep_full5` (never retrains seg; largest-CC + ellipse-fit mask, each frame by its own val-fold model) into `monai_preproc/results/monai_sweep_cls/crops/<seg_config>/<label>/` |
| `sweep_cls.py` | `python -m monai_preproc.sweep_cls --seg_config unet_b1_768` — cls grid search on those crops, own folder `monai_preproc/results/monai_sweep_cls/` with `sweep_results.csv`, `pareto.csv`, `overview.png` (PR-AUC vs time) |
| `train.py` | `--stage seg` (default): `python -m monai_preproc.train --config NAME --fold i` — TensorBoard + early stopping + best-IoU checkpoint and 2×5 plot. `--stage cls`: classifier training (best-val-PR-AUC checkpoint `cls_fold_<i>.pth`, TensorBoard, early stopping; **no per-model plots**) |
| `evaluate.py` | `--stage seg` (default): same outputs as `cropping/eval/` + cost columns. `--stage cls`: `per_image_metrics.csv`, `summary.csv` (+ cost columns), `bar_summary.csv` (no plot) over the cls val folds |
| `sweep.py` | seg grid only: `python -m monai_preproc.sweep --out_dir monai_preproc/results/monai_sweep` — trains+evaluates every config, writes `sweep_results.csv`, `pareto.csv`, `overview.png` |
| `vis_seg.py` | `python -m monai_preproc.vis_seg --config NAME --folds 0 1` — per-fold val prediction figures (input | GT | pred | TP/FP/FN + fitted ellipses) |
| `eval_cc.py` | `python -m monai_preproc.eval_cc --sweep_csv monai_preproc/results/monai_sweep_full5/sweep_results.csv` — re-evaluates every swept config three ways: normal (thr 0.5), largest-connected-component (as during extraction, imported from `informative_frames.crop_frames`), and ellipse-fit on that CC (`cv2.fitEllipse` on its contour — fast least-squares, no Hough); writes `sweep_results_postproc.csv` (incl. `postproc_ms` timed on the real predictions) + `overview_postproc.png` (three overlaid bars per config, mean over folds) |
| `overview.py` | `python -m monai_preproc.overview --sweep_dir monai_preproc/results/monai_sweep_full5` — merges the sweep CSV with the postproc CSV (which now carries `postproc_ms` measured on the **real** predicted masks by eval_cc; synthetic estimate only as fallback) and plots perf vs **total** runtime (`overview_cc.csv` + `overview_cc.png`, Pareto front on the CC series) |
| `export_mobile.py` | `python -m monai_preproc.export_mobile --stage seg|cls --checkpoint .../seg_fold_0.pth` — traces a fold checkpoint at a fixed `[1,3,S,S]` input and saves a TorchScript-Lite `.ptl` for Android (PyTorch Mobile), plus an eager-vs-exported parity check on val frames/crops |

Shell entry points (additive): `scripts/monai_sweep.sh` (sweep),
`scripts/monai_vis_seg.sh` (val-prediction plots), `scripts/monai_eval_cc.sh`
(normal vs largest-CC/ellipse eval of a finished sweep), `scripts/monai_overview.sh`
(overview plot with postproc runtime included).

## Quick start

```bash
pip install monai tensorboard   # plus the repo's existing env job_new

# train one config, one fold (TensorBoard logs under monai_preproc/models/seg/runs/)
python -u -m monai_preproc.train --config unetpp_b4_768 --fold 0 --amp
tensorboard --logdir monai_preproc/models/seg/runs

# evaluate it (same output files as cropping/eval/)
python -u -m monai_preproc.evaluate --config unetpp_b4_768 \
  --models_dir monai_preproc/models/seg --out_dir monai_preproc/eval/unetpp_b4_768

# inspect val predictions of a swept config
sbatch scripts/monai_vis_seg.sh    # CONFIG=unet_b0_256 FOLDS="0 1" N_IMAGES=6 sbatch ...

# cost/performance sweep over the FlexibleUNet grid
sbatch scripts/monai_sweep.sh      # or: python -u -m monai_preproc.sweep --out_dir monai_preproc/results/monai_sweep
```

## Cost/performance sweep

Two named grids live in `configs.py` (`GRIDS`): `default` (`DEFAULT_GRID`, the
original mixed grid, kept for reference) and `arch` (`ARCH_GRID`, the default of
`monai_preproc.sweep` / `scripts/monai_sweep.sh`): a grid search over **UNet vs
UNet++** — `unet_*` = MONAI FlexibleUNet, `unetpp_*` = smp UnetPlusPlus — both
with ImageNet-pretrained EfficientNet-B0/B1/B2/B4 encoders at 256/384/512/768
input (16 backbone × size combos per arch, 32 configs total — image size is
pushed to 768 even for the smallest backbone since latency barely depends on it).
All entries use `pretrained=True` (matching the old pipeline's
`encoder_weights="imagenet"`); checkpoints are always *loaded* with
`pretrained=False` so no weights are downloaded at eval time. Each config is
trained on the selected folds (`FOLDS="0 1"` in the shell script for a quick
first pass, `FOLDS="0 1 2 3 4"` for the final full run; `--folds` in the CLI)
and evaluated on the corresponding val folds (never trained on), with per-frame
latency/params/FLOPs recorded. The loss is always the original plain Dice loss
(a Dice+BCE variant was tried and did not help, so it was removed).

Outputs in `--out_dir` (default `monai_preproc/results/monai_sweep`):

- `sweep_results.csv` — one row per config (`perf` = mean micro IoU over the 5
  val folds; cost = `latency_ms` per frame, `params`, `flops`)
- `pareto.csv` — Pareto-optimal configs
- `overview.png` — performance-vs-cost plot with the Pareto front highlighted
  (re-render from an existing CSV without training:
  `python -u -m monai_preproc.sweep --plot_only monai_preproc/results/monai_sweep/sweep_results.csv`)
- `models/<config>/seg/` — fold checkpoints, TensorBoard runs (`runs/`), and the
  best-IoU 2×5 plots (`vis/`)
- `eval/<config>/seg/` — per-fold eval detail (same CSV/plot format as `cropping/eval/`)

The sweep compares architectures only — the loss is fixed to the original plain
Dice (an additional BCE term was tried and did not improve val IoU, so it was
removed; no custom losses are used). In `overview.png`, UNet++ configs are orange
and UNet configs blue.

Extend or override a grid with a JSON file:
`python -m monai_preproc.sweep --grid my_grid.json`, where the file is
`{"my_config": {"seg_img_size": 384, "seg_backbone": "efficientnet-b0", ...}}`;
`train.py` / `evaluate.py` / `vis_seg.py` take the same `--preset`/`--grid` flags
to address configs by name.

<<<<<<< HEAD
## Cls stage: informative-frame classifier grid search (separate files, separate folder)

The cls stage never touches the seg sweep outputs and never (re-)trains the seg
model. It is two files:

1. **`monai_preproc/crop_inf.py`** (`scripts/monai_crop_inf.sh`) — the one-time crop
   step. Takes the **chosen seg config's checkpoints as saved by the first grid
   search** under `monai_preproc/results/monai_sweep_full5/models/<seg_config>/seg/` (`--seg_config`,
   default `unet_b1_768`; any `unetpp_*` UNet++ entry works too — the `.json` sidecars
   pick the architecture) and crops every labeled raw frame with the seg model of its
   **own val fold** (anti-leakage), mask = **largest connected component + ellipse
   fit on that CC** (`eval_cc.fit_ellipse_on_cc`), square crop into
   `monai_preproc/results/monai_sweep_cls/crops/<seg_config>/<label>/` (the crops folder is kept
   there). No training here — missing checkpoints are an error, not a retrain.
2. **`monai_preproc/sweep_cls.py`** (`scripts/monai_sweep_cls.sh`) — the cls grid
   search given the seg model name: reads the crops from
   `<out_dir>/crops/<seg_config>/` and grid-searches the cls configs
   (`CLS_ARCH_GRID`, preset `cls`: EfficientNet-b0/b1/b2/b4 at 256/384/512, all
   ImageNet-pretrained). Writes its **own** `monai_preproc/results/monai_sweep_cls/` folder with
   `sweep_results.csv` (one row per cls config: `perf` = mean PR-AUC over the val
   folds, `seg_config` column, cost = `latency_ms`/`params`/`flops`), `pareto.csv`
   and `overview.png` (PR-AUC vs latency per frame — time and performance in one CSV
   + one plot). `train_cls`: BCE, class-weighted sampler, TensorBoard, early
   stopping, best-val-PR-AUC `cls_fold_<i>.pth` + sidecar — **no per-model plots**
   for cls; `evaluate_cls`: acc/F1/precision/recall @0.5 + ROC-AUC/PR-AUC + cost
   columns, CSVs only.

```bash
sbatch scripts/monai_crop_inf.sh                                # once: crops by SEG_CONFIG=unet_b1_768
sbatch scripts/monai_sweep_cls.sh                               # cls grid, folds 0 1 (quick first pass)
FOLDS="0 1 2 3 4" sbatch scripts/monai_sweep_cls.sh              # FINAL RUN: all 5 folds
SEG_CONFIG=unetpp_b1_768 sbatch scripts/monai_crop_inf.sh       # a UNet++ seg model instead
SEG_CONFIG=unetpp_b1_768 sbatch scripts/monai_sweep_cls.sh
CLS_ONLY="cls_b4_512,cls_b1_384" EPOCHS=15 sbatch scripts/monai_sweep_cls.sh
# or directly:
python -u -m monai_preproc.crop_inf --seg_config unet_b1_768
python -u -m monai_preproc.sweep_cls --seg_config unet_b1_768 --folds 0 1
```

Extend/override the cls grid with `--cls_grid my_cls_grid.json`
(`{"my_cls": {"cls_backbone": "efficientnet-b2", ...}}`).

## On-device (Android) export

Export one swept fold checkpoint to TorchScript Lite for PyTorch Mobile on Android —
CPU-only, no GPU needed. Seg stage (`--stage seg`, default) and cls stage
(`--stage cls`) both work; the sidecar `.json` next to the checkpoint picks the
architecture and input size:

```bash
# seg: unet_b1_768 fold 0  ->  .ptl taking [1,3,768,768] (pad-to-square -> resize ->
# ImageNet normalize, exactly seg_val_transforms), returning [1,1,768,768] logits
python -u -m monai_preproc.export_mobile --stage seg \
  --checkpoint monai_preproc/results/monai_sweep_full5/models/unet_b1_768/seg/seg_fold_0.pth \
  --out       monai_preproc/results/monai_sweep_full5/models/unet_b1_768/seg/seg_fold_0.ptl \
  --fold 0 --parity 8

# cls: cls_b0_256 fold 0  ->  .ptl taking [1,3,256,256] (seg crop -> resize -> CLAHE ->
# ImageNet normalize, exactly cls_val_transforms), returning [1,1] logits (sigmoid = prob)
python -u -m monai_preproc.export_mobile --stage cls \
  --checkpoint monai_preproc/results/monai_sweep_cls/models/cls_b0_256/cls/cls_fold_0.pth \
  --out       monai_preproc/results/monai_sweep_cls/models/cls_b0_256/cls/cls_fold_0.ptl \
  --fold 0 --parity 8
```

The parity check re-runs eager vs exported on val frames (seg) or val crops (cls) and
prints max |logit diff| (must be ~0) plus mean IoU vs GT (seg) / PR-AUC (cls). Copy the
model files into the app's `assets/`.

Two backends: `--backend torchscript` (default, `.ptl` for PyTorch Mobile) and
`--backend onnx` (`.onnx` for ONNX Runtime Mobile — handy for NNAPI/GPU delegates and
quantization). If tracing the seg model segfaults on CPU (`optimize_for_inference` can
do that with MONAI FlexibleUNet on some torch builds), retry with `--no-optimize`, then
`--device cuda`, then `--backend onnx`. The `TracerWarning` from MONAI's shape check
during tracing is expected and harmless — the input size is fixed on purpose.

## Tests

```bash
python -m pytest tests/test_monai_preproc.py -q
```

Covers val-transform parity with the albumentations chain, model forward + cost,
checkpoint roundtrip, end-to-end seg train (TensorBoard events, early stopping,
best-IoU plot, TensorBoard events) + eval on synthetic frames, the UNet++ arch,
and the sweep (CSV/pareto/overview outputs, `--plot_only`).
