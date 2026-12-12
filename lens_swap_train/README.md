# lens_swap_train

Lens-swap experiment for both stages of the DR pipeline, normal vs special:

- **seg** — UNet-B0 (`unet_b0_<S>`, smp.Unet on ImageNet EfficientNet-B0) vs
  UNet++-B0 (`unetpp_b0_<S>`, smp.UnetPlusPlus on B0) at S ∈ {256, 128}.
  Mirrors `cropping/train_segmentation.py` + `cropping/evaluate_segmentation.py`
  100% (folds, FundusDataset-style loading, the same albumentations transforms,
  smp DiceLoss, Adam/AMP, micro-IoU, best-val-IoU `seg_fold_<fold>.pth` + log,
  per-image IoU/Dice/acc micro+macro eval). Only the model and the swap differ.
- **cls** — EfficientNet-B0 (`cls_b0_<S>`) at S ∈ {256, 128}. Mirrors
  `informative_frames/classify_frames.py` (info split CSV, CLAHE/flip/rot90
  transforms, class-weighted sampler, BCEWithLogitsLoss, Adam + StepLR, val
  PR-AUC/ROC-AUC/acc/F1, best-PR-AUC `cls_fold_<fold>.pth` + log).

**special mode** swaps the lens into a same-cluster frame (k-means on
lens radii): for seg the GT mask becomes the host ellipse; for cls the crop is
taken around the pasted lens and the **label stays the donor lens frame's
label**, so the informative label remains true. Self-swap (no-op) is allowed.
Val is never swapped. Early stopping (patience) and TensorBoard are on top of
the cropping/classify loops.

All outputs stay inside this folder under `results/`:
`results/<stage>/<mode>/<config>/fold_<fold>/` (checkpoint, log, runs/, vis/),
`results/metrics_best_checkpoints.csv` (stage column, best-checkpoint metrics,
merged across re-runs), plus `aggregate.py` / `eval_fullres.py` /
`export_mobile.py` outputs.

```bash
# 1. lens ellipses for the raw informative frames (needed by the cls stage):
python -u -m lens_swap_train.predict_ellipses \
  --checkpoint lens_swap_train/results/seg/special/unet_b0_128/fold_0/seg_fold_0.pth \
  --img_dir data/informative_frames/frames_raw_extract     # -> results/lens_ellipses.csv

# 2. train both stages, all folds, both sizes, both modes:
FOLD="0 1 2 3 4" sbatch scripts/lens_swap_train.sh        # STAGE=both IMG_SIZES="256 128" by default
STAGE=cls FOLD=0 sbatch scripts/lens_swap_train.sh        # cls only

# 3. aggregate + full-res eval + android export:
python -u -m lens_swap_train.aggregate                    # bar plots over folds + summary CSV
python -u -m lens_swap_train.eval_fullres                 # native 1920x1920 eval + CC/ellipse bars
python -u -m lens_swap_train.export_mobile --checkpoint results/seg/special/unet_b0_128/fold_0/seg_fold_0.pth --fold 0
```
