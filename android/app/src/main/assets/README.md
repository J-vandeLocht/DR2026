# Model Assets

This directory **must** contain the following ONNX model files before the app will run:

- `seg_fold_0.onnx` — segmentation model (UNet++ / EfficientNet-B0 @ 128×128)
- `cls_fold_0.onnx` — classification model (EfficientNet-B0 @ 128×128 + CLAHE)

Optionally, quantized variants are preferred when present:

- `seg_fold_0_int8.onnx`
- `cls_fold_0_int8.onnx`

## How to obtain the models

See the **Step 0** section in [`android/README.md`](../../../README.md) for the full
export procedure. In short, from the repo root on the server:

```bash
python -u -m preproc_experiments.export_mobile --stage seg --backend onnx \
  --checkpoint preproc_experiments/results/seg/models/unetpp_b0_128/seg_fold_0.pth --fold 0 --parity 8
python -u -m preproc_experiments.export_mobile --stage cls --backend onnx \
  --checkpoint preproc_experiments/results/cls/models/unetpp_b0_128/cls_b0_128/raw/cls_fold_0.pth --fold 0 --parity 8
```

Then copy the resulting `.onnx` files into this directory.

## Why are the models not in git?

The `.onnx` files are large (~32 MB + ~16 MB) and are gitignored. They are generated
from training checkpoints that are also not in git. Each developer must export and
copy them manually.

## Validation

The app validates at startup that:
1. Both model files exist in assets
2. Both models have a 128×128 input shape (matching `MODEL_INPUT`)

If validation fails, the app shows a clear error message instead of crashing or
producing incorrect results.
