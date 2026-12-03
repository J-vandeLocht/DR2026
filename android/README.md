# Android app: on-device retina crop + informative-frame score (prototype)

Runs the two chosen fold-0 models fully on the phone (no server, no internet):

- **seg** `unet_b1_768` (FlexibleUNet / EfficientNet-B1 @ 768×768): fundus mask
  → largest connected component → ellipse fit → square retina crop
- **cls** `cls_b0_256` (EfficientNet-B0 @ 256×256 + CLAHE): informative-frame probability

The app mirrors the server pipeline exactly (`monai_preproc/crop_inf.py`,
`monai_preproc/transforms.py`, `monai_preproc/eval_cc.py`,
`informative_frames/crop_frames.py`) — same pad-to-square, resize, ImageNet
normalization, 0.5 threshold, CC + `fitEllipse`, square crop, CLAHE.

Runtime: **ONNX Runtime Android** (`com.microsoft.onnxruntime:onnxruntime-android`),
models as `.onnx` in `app/src/main/assets/`. We use ONNX rather than PyTorch Mobile
because Maven Central's `pytorch_android_lite` stops at 2.1.0 while the exported
`.ptl` comes from a newer torch — `.onnx` has no such version coupling.

## Step 0 — export the models on the server (repo root, `job_new` env)

```bash
git checkout vibe/android-export-1ebe19 && git pull
python -u -m monai_preproc.export_mobile --stage seg --backend onnx \
  --checkpoint results/monai_sweep_full5/models/unet_b1_768/seg/seg_fold_0.pth --fold 0 --parity 8
python -u -m monai_preproc.export_mobile --stage cls --backend onnx \
  --checkpoint results/monai_sweep_cls/models/cls_b0_256/cls/cls_fold_0.pth --fold 0 --parity 8
```

This writes `seg_fold_0.onnx` (~39 MB) and `cls_fold_0.onnx` (~21 MB) next to the
checkpoints. The parity lines must show `max|logit diff|` ≈ 0.

## Step 1 — create the project in Android Studio

1. Install Android Studio (https://developer.android.com/studio), open it.
2. **New Project** → template **"Empty Views Activity"** (NOT Compose) →
   Name `DrRetina`, Package name `com.example.drretina`, Minimum SDK **API 24**, language Kotlin → Finish.
3. Replace these 4 generated files with the ones from `android/` in this repo:
   - `app/build.gradle.kts` ← `android/app/build.gradle.kts`
   - `app/src/main/AndroidManifest.xml` ← `android/app/src/main/AndroidManifest.xml`
   - `app/src/main/java/com/example/drretina/MainActivity.kt` ← same path under `android/`
   - `app/src/main/res/layout/activity_main.xml` ← `android/app/src/main/res/layout/activity_main.xml`
   (keep the generated `settings.gradle.kts`, root `build.gradle.kts`, gradle wrapper, `res/values/themes.xml` etc. — they already include `mavenCentral()`)
4. Create `app/src/main/assets/` and copy the two model files into it:
   ```bash
   mkdir -p app/src/main/assets
   cp ~/job/DR2026/results/monai_sweep_full5/models/unet_b1_768/seg/seg_fold_0.onnx app/src/main/assets/
   cp ~/job/DR2026/results/monai_sweep_cls/models/cls_b0_256/cls/cls_fold_0.onnx app/src/main/assets/
   ```
5. **Sync Project with Gradle Files** (elephant icon / banner), then **Run** on your
   phone (enable Developer options → USB debugging) or an emulator.

## Step 2 — use it

Tap **"Pick fundus photo"**, choose a Paxos-style fundus frame from the gallery.
The app shows the original, the cropped retina, the on-device timings, and the
informative-frame probability from the cls model. No permissions needed (gallery pick).

## Notes / later improvements

- Both models run on CPU (XNNPACK) — expect roughly a second for seg @768 on a
  mid-range phone. Later: NNAPI delegate (`OrtSession.SessionOptions().addNnapi()`)
  or int8-quantized `.onnx` to speed this up several-fold.
- Prototype uses the fold-0 checkpoints; a release model should be retrained on all data.
- Camera capture instead of gallery pick needs CAMERA permission + a FileProvider —
  deliberately left out of this minimal version.
- The DR grading itself (DINOv3 + transformer) stays server-side; this app only does
  the pre-processing stage (crop + frame selection).
