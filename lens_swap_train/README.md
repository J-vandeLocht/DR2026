# lens_swap_train

Lens-swap augmentation experiment for the fundus-cropping model: UNet-B0
(`unet_b0_256`, FlexibleUNet on ImageNet EfficientNet-B0) vs UNet++-B0
(`unetpp_b0_256`, smp.UnetPlusPlus on B0), both at 256x256, each trained twice:

- **normal** — plain annotated frames, protocol identical to
  `monai_preproc.train.train_seg` (Adam, Dice loss from logits, early stopping,
  best-val-IoU checkpoint `seg_fold_<fold>.pth` + `.json` sidecar, TensorBoard,
  improvement plots).
- **special** — every training frame gets its lens warped into another frame of
  the same lens-size cluster (`monai_preproc.lens_clusters` + `monai_preproc.lens_swap.swap_lens`),
  i.e. the background is swapped; the GT mask becomes the host frame's ellipse.
  A frame may be swapped with itself (no-op).

All outputs stay inside this folder under `results/`:
`results/<mode>/<config>/fold_<fold>/` (checkpoint, sidecar, `runs/`, `vis/`) and
`results/metrics_best_checkpoints.csv` with the val metrics (IoU, Dice,
precision, recall, accuracy) of each run's best checkpoint.

```bash
python -u -m lens_swap_train.train --fold 0            # all 2 archs x 2 modes
python -u -m lens_swap_train.train --fold 0 --epochs 5 # smoke run
```
