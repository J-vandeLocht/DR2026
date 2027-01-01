# preproc_experiments

Pre-processing experiments for the Paxos2025 pipeline, merged from the former
`monai_preproc/` and `lens_swap_train/` folders. They mirror the old defaults in
`cropping/` (seg) and `informative_frames/` (cls) -- same split CSVs, same
anti-leakage val-fold protocol (fold *i* trains on `fold==i & split=="train"`,
validates on `fold==i & split=="val"`), same albumentations transforms
(`cropping.segmentation_pipeline.get_transforms`), same smp models, Adam,
Dice/BCE losses, one run per fold with seed 42 -- so the results are directly
comparable to the old defaults.

The five-output EfficientNet ellipse/classification experiment is documented
separately in [`ellipse_cls/README.md`](ellipse_cls/README.md); it does not change
the original grids below.

**The two original grid scripts are callable** (everything else in this package
just assists them):

```bash
# 1. seg grid search: UNet++ vs UNet, each with EfficientNet B4@768 (the old
#    cropping/ default), B1@256 and B0@128 (the small Android checkpoint):
python -u -m preproc_experiments.run_seg_grid
#    -> preproc_experiments/results/seg/{results.csv, seg_tradeoff.png,
#       models/<config>/seg_fold_<fold>.pth (+runs/, vis/), eval/<config>/}

# 2. cls grid search for one seg config (EfficientNet B4@512 = the old
#    informative_frames/ default, B1@256, B0@128), on the crops made by that seg
#    config (raw mask and CC+ellipse mask):
python -u -m preproc_experiments.run_cls_grid --seg_config unetpp_b0_128
#    -> preproc_experiments/results/cls/{results.csv, cls_tradeoff.png,
#       crops/<seg_config>/..., models/<seg_config>/<cls_config>/<variant>/,
#       eval/<seg_config>/<cls_config>/<variant>/}
```

Shell wrappers for SLURM: `scripts/preproc_seg_grid.sh`, `scripts/preproc_cls_grid.sh`,
and `scripts/preproc_ellipse_real_a40.sh` (one-fold real direct-model benchmark).
Useful flags: `--folds 0 1` (quick first pass; default is all 5 folds),
`--only unetpp_b0_128,unet_b0_128`, `--mode normal` (disable the lens swap;
`special` is the default), `--epochs` (default 50 seg / 10 cls), `--patience` (default 0 = off), `--no-train`
(re-evaluate existing checkpoints), `--amp`.

## Grids

- `SEG_GRID` (configs.py): `unetpp_b4_768`, `unetpp_b1_256`, `unetpp_b0_128` and
  `unet_b4_768`, `unet_b1_256`, `unet_b0_128` -- `unetpp` = smp.UnetPlusPlus,
  `unet` = smp.Unet, all with ImageNet-pretrained EfficientNet encoders.
- `CLS_GRID`: `cls_b4_512`, `cls_b1_256`, `cls_b0_128` -- torchvision EfficientNet
  with a 1-logit head.

## Metrics and plots

- All seg metrics are computed at a **fixed 768x768**: the GT ellipse is rendered at
  the native frame size and resized to 768x768 (nearest), every predicted mask is
  resized from the model's input size to 768x768 (bilinear) before thresholding at
  0.5 -- the same GT for every config, so sizes are comparable.
- Each seg config is evaluated twice: **raw** (thresholded mask) and
  **cc_ellipse** (largest connected component + `cv2.fitEllipse` on that CC -- the
  extraction post-processing; its measured runtime is `postproc_ms`).
- All runtimes (`latency_ms`, `postproc_ms`) are measured on **CPU only**, so the
  trade-off plots fairly compare model time vs CC/ellipse time.
- `seg_tradeoff.png`: runtime per frame (ms, CPU; model latency, + postproc for
  the processed variant) vs micro IoU @768. Circle = raw, X = CC+ellipse; color =
  the config variant -- three red-ish shades for UNet++ and three blue-ish for
  UNet, darkest = B4@768, lightest = B0@128; legend only (lists all variants plus
  the marker meaning).
- `cls_tradeoff.png`: cls latency (CPU) vs PR-AUC, same scheme; circle = cls on
  raw-mask crops, X = cls on CC+ellipse crops; the three shades are the cls
  variants (B4@512 dark … B0@128 light) within the seg-arch family that
  produced the crops (red-ish = UNet++, blue-ish = UNet).

## Layout

| File | Purpose |
|---|---|
| `run_seg_grid.py` | **callable**: seg grid search -> `results/seg/` |
| `run_cls_grid.py` | **callable**: cls grid search for `--seg_config` -> `results/cls/` |
| `configs.py` | `PreprocConfig`, `SEG_GRID`, `CLS_GRID` |
| `data.py` | seg dataset (optional lens swap, missing files skipped with a warning), cls dataset over the crops |
| `transforms.py` | seg = `cropping.segmentation_pipeline.get_transforms`; cls = the `informative_frames` CLAHE chain |
| `models.py` | smp.Unet/UnetPlusPlus + EfficientNet builders, checkpoint + `.json` sidecar I/O, `measure_cost` |
| `train.py` | `train_seg` / `train_cls` (TensorBoard, early stopping, best-checkpoint + 2x5 vis for seg) |
| `evaluate.py` | seg eval @768 raw + cc_ellipse (with measured postproc time) + cost; cls eval (PR-AUC etc.) + cost |
| `crops.py` | crop the raw informative frames with a seg config, per variant (+ `_swap` sets in special mode) |
| `plot.py` | the two trade-off plots |
| `masks.py` | largest-CC + ellipse-fit mask post-processing |
| `lens_swap.py`, `lens_clusters.py` | lens-swap augmentation (special mode, the default) and the size clusters |
| `export_mobile.py` | export a checkpoint to ONNX (Android) / TorchScript-Lite + parity check |

## Lens-swap "special" mode (default)

`--mode special` (default) augments seg training by warping each frame's lens
into a same-cluster host frame (`lens_swap.swap_lens`; GT becomes the host
ellipse); for cls, training uses the additional lens-swapped crop sets
(`crops/<seg_config>/<variant>_swap/`, label stays the donor's). Val is never
swapped. `--mode normal` disables all of this.

## Android export (later)

```bash
python -u -m preproc_experiments.export_mobile --stage seg --backend onnx \
  --checkpoint preproc_experiments/results/seg/models/unetpp_b0_128/seg_fold_0.pth --fold 0 --parity 8
```

writes `seg_fold_0.onnx` next to the checkpoint (copy it into `android/app/assets/`).
`--stage cls --backend onnx` works the same on a cls checkpoint; the crops dir
for the parity check is derived from the checkpoint path (or pass `--crops_dir`).

## Tests

```bash
python -m pytest tests/test_preproc_experiments.py -q
```

CPU-only, synthetic frames: grids, model forward + checkpoint roundtrip, end-to-end
tiny seg train + 768-eval, cls train + eval on synthetic crops, the trade-off
plots, and the ONNX export roundtrip.
