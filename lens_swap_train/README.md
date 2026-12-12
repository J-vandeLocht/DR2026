# lens_swap_train

Lens-swap augmentation experiment for the fundus-cropping model: UNet-B0
(`unet_b0_256`, smp.Unet on ImageNet EfficientNet-B0) vs UNet++-B0
(`unetpp_b0_256`, smp.UnetPlusPlus on B0), both at 256x256, each trained twice:

- **normal** — exactly `cropping/train_segmentation.py`: same folds
  (`load_fold`), same `FundusDataset` loading, the same albumentations transforms
  (`cropping.segmentation_pipeline.get_transforms`), smp DiceLoss, Adam, AMP,
  micro-IoU validation, best-val-IoU checkpoint `seg_fold_<fold>.pth` +
  `seg_fold_<fold>_log.json`.
- **special** — identical, except `SwapFundusDataset` first warps each training
  frame's lens into a same-cluster frame (`monai_preproc.lens_clusters` +
  `monai_preproc.lens_swap.swap_lens`), i.e. swaps the background; the GT mask
  becomes the host frame's ellipse. Self-swap (no-op) is allowed.

The only differences from `cropping/` are the model (B0 @256 instead of
UnetPlusPlus-B4 @768) and the swap augmentation. Eval mirrors
`cropping/evaluate_segmentation.py` (per-image IoU/Dice/acc, micro + macro).

All outputs stay inside this folder under `results/`:
`results/<mode>/<config>/fold_<fold>/` (checkpoint, log, `vis/augmentation_preview.png`)
and `results/metrics_best_checkpoints.csv` with the val metrics of each run's
best checkpoint.

```bash
python -u -m lens_swap_train.train --folds 0          # all 2 archs x 2 modes, 40 epochs
python -u -m lens_swap_train.train --folds 0 1 2 3 4  # all 5 folds
python -u -m lens_swap_train.train --folds 0 --epochs 5 # smoke run

After the runs: aggregate the metrics CSV (20 rows = 4 configs x 5 folds) into a bar
chart over the folds + a mean+/-std summary:

```bash
python -u -m lens_swap_train.aggregate            # -> results/metrics_barplot_val_iou.png + metrics_summary.csv
```

Full-resolution re-evaluation (predicted masks upscaled to native 1920x1920, scored
against the full-res GT; then largest-CC + ellipse-fit post-processing and scored
again). Writes `eval_fullres.csv`, `eval_fullres_summary.csv` and one bar plot per
metric with 8 bars (4 configs x raw/cc_ellipse), mean +/- std over the folds:

```bash
python -u -m lens_swap_train.eval_fullres          # reads results/metrics_best_checkpoints.csv
```
# cluster (A40devel, 1h):
FOLD="0 1 2 3 4" EPOCHS=25 PATIENCE=0 BATCH_SIZE=32 K=10 IMG_SIZE=256 sbatch scripts/lens_swap_train.sh   # add IMG_SIZE=128 to go smaller
```
