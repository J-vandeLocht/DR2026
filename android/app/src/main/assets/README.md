The main screen has two model options. Only the assets for the selected option are required.

## Option 1: two-stage UNet + classifier

- `seg_fold_0.onnx` — segmentation model (UNet++ / EfficientNet-B0 @ 128×128)
- `cls_fold_0.onnx` — classification model (EfficientNet-B0 @ 128×128 + CLAHE)

Optional quantized variants are preferred when present:

- `seg_fold_0_int8.onnx`
- `cls_fold_0_int8.onnx`

See **Step 0** in [`android/README.md`](../../../README.md) for the original export procedure.

## Option 2: early ROI single model (experimental)

- `early_roi_b0_128.onnx` — one five-output EfficientNet-B0 model @ 128×128
- `early_roi_b0_128_int8.onnx` — optional quantized variant, preferred if present

Export it from the repo root in the `job_new` environment:

```bash
pip install onnx onnxruntime  # once
python -u -m preproc_experiments.ellipse_cls.export_onnx \
  --checkpoint preproc_experiments/results/ellipse_real/models/early_roi_b0_128/direct_fold_0.pt \
  --out android/app/src/main/assets/early_roi_b0_128.onnx \
  --fold 0 --parity 8
```

For the five-fold run, use this checkpoint instead:

```text
preproc_experiments/results/ellipse_real_5fold/fold_0/models/early_roi_b0_128/direct_fold_0.pt
```

The command writes the ONNX model and an `early_roi_b0_128.onnx.json` metadata/parity report. Both are gitignored. `--parity 8` checks eight real validation frames with the same padding, resize, CLAHE, and normalization used by the app. Use `--random-parity` instead when the real validation data are unavailable, or `--parity 0` to skip parity.

### Direct-model interface

- Input: `input`, float32 `[1,3,128,128]`, square-padded RGB with CLAHE and ImageNet normalization applied by the app.
- Output: `outputs`, float32 `[1,5]` = `cx, cy, rx, ry, class_logit`.
- Ellipse coordinates are normalized to the **square-padded input frame**. The app maps them back through the padding offsets and renders an axis-aligned ellipse.
- `sigmoid(class_logit)` is the informative-frame score. It is **not** a calibrated probability or a retina/objectness score.
- Classification uses the full padded frame. The crop shown in the single-frame UI is for display only.

Select **Early ROI single model (experimental)** on the app's main screen before opening Single frame or Single video. Video mode performs one direct inference per sampled frame and writes ellipse and classification records from that same result.

## Validation

At startup the app validates the selected option's assets and 128×128 input shape. The direct option additionally requires exactly five output values. Missing assets, an incompatible input shape, or an invalid output produces a clear error instead of incorrect results. ONNX Runtime Android 1.20.0 or newer is required; verify the exported `RoiAlign` operator on the target phone because desktop ONNX Runtime parity does not prove mobile operator support.
