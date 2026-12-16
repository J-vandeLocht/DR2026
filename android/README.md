# Android app: on-device retina crop + informative-frame score (prototype)

The `android/` folder **is a complete, self-contained Android Studio project** — open it
directly, no "New Project", no file copying.

It runs the two chosen fold-0 models fully on the phone (no server, no internet):

- **seg** `unet_b1_768` (FlexibleUNet / EfficientNet-B1 @ 768×768): fundus mask
  → largest connected component → ellipse fit → square retina crop
- **cls** `cls_b0_256` (EfficientNet-B0 @ 256×256 + CLAHE): informative-frame probability

The app mirrors the server pipeline exactly (`preproc_experiments/crops.py`,
`preproc_experiments/transforms.py`, `preproc_experiments/masks.py`,
`informative_frames/crop_frames.py`) — same pad-to-square, resize, ImageNet
normalization, 0.5 threshold, CC + `fitEllipse`, square crop, CLAHE.

Runtime: **ONNX Runtime Android** (`com.microsoft.onnxruntime:onnxruntime-android` in
`gradle/libs.versions.toml`), models as `.onnx` in `app/src/main/assets/`. ONNX rather
than PyTorch Mobile because Maven Central's `pytorch_android_lite` stops at 2.1.0 while
the exported `.ptl` comes from a newer torch — `.onnx` has no such version coupling.

## Step 0 — export the models on the server (repo root, `job_new` env)

```bash
git checkout vibe/android-export-1ebe19 && git pull
pip install onnx onnxruntime   # once
python -u -m preproc_experiments.export_mobile --stage seg --backend onnx \
  --checkpoint preproc_experiments/results/seg/models/unetpp_b0_128/seg_fold_0.pth --fold 0 --parity 8
python -u -m preproc_experiments.export_mobile --stage cls --backend onnx \
  --checkpoint preproc_experiments/results/cls/models/unetpp_b0_128/cls_b0_128/raw/cls_fold_0.pth --fold 0 --parity 8
```

This writes `seg_fold_0.onnx` (~32 MB) and `cls_fold_0.onnx` (~16 MB) next to the
checkpoints. Parity lines must show `max|logit diff|` ≈ 0 (seg IoU must equal the
eager value).

## Step 1 — open the project on your computer (one path, no copying)

Terminal on your PC (not the server):

```bash
git clone https://github.com/J-vandeLocht/DR2026.git   # skip if you already have a clone
cd DR2026 && git checkout vibe/android-export-1ebe19 && git pull

# fetch the two models from the server into the project's assets (gitignored):
mkdir -p android/app/src/main/assets
scp s6jovand@login-01:~/job/DR2026/preproc_experiments/results/seg/models/unetpp_b0_128/seg_fold_0.onnx android/app/src/main/assets/
scp s6jovand@login-01:~/job/DR2026/preproc_experiments/results/cls/models/unetpp_b0_128/cls_b0_128/raw/cls_fold_0.onnx android/app/src/main/assets/
```

Windows PowerShell equivalent:

```powershell
cd $HOME\DR2026; git checkout vibe/android-export-1ebe19; git pull
New-Item -ItemType Directory -Force android\app\src\main\assets
scp s6jovand@login-01:~/job/DR2026/preproc_experiments/results/seg/models/unetpp_b0_128/seg_fold_0.onnx android\app\src\main\assets\
scp s6jovand@login-01:~/job/DR2026/preproc_experiments/results/cls/models/unetpp_b0_128/cls_b0_128/raw/cls_fold_0.onnx android\app\src\main\assets\
```

Android Studio:

1. Welcome screen → **Open** (NOT "New Project") → select the **`android/` folder** inside
   your `DR2026` clone → **OK**.
2. If it mentions the Gradle wrapper: accept using Android Studio's bundled Gradle
   (the project has no wrapper jar on purpose). Wait for indexing + the first Gradle
   sync (downloads AGP 8.7.3 / Kotlin 2.0.21 / dependencies — several minutes).
3. If it asks to install **SDK platform 35** (compileSdk 35): let it download via the SDK
   Manager notification; alternatively lower `compileSdk`/`targetSdk` to 34 in
   `app/build.gradle.kts`.
4. **File → Sync Project with Gradle Files** (or the banner's Sync Now). Wait until idle.

**Sanity check before opening** — the opened folder must contain all of these (if
`settings.gradle.kts` is missing, Gradle treats the folder as a single module and fails with
`processDebugMainManifest ... src\main\AndroidManifest.xml doesn't exist` at the ROOT):
```
android/settings.gradle.kts
android/build.gradle.kts
android/gradle.properties
android/gradle/libs.versions.toml
android/app/build.gradle.kts
android/app/src/main/AndroidManifest.xml
android/app/src/main/java/com/example/drretina/MainActivity.kt
```
If any are missing, your copy is stale — wipe the folder and re-copy the whole `android/`
directory from a freshly pulled clone (see Step 1).

## Step 2 — run on your phone

1. Phone: Settings → About phone → tap **Build number** 7× → **Developer options** →
   **USB debugging ON** → connect USB → tap **OK** on the phone's RSA popup.
2. Top toolbar: device dropdown next to ▶ → pick your phone → click **▶ Run** (Shift+F10).
   First run installs the app (~50 MB, the two models) and launches it.
3. No phone? Emulator: right sidebar → **Device Manager** → **Create Device** → Pixel 7 +
   API 34 image → download → ▶.
4. The app opens on a **menu with two pages**: **Single frame** and **Single video**.
   - *Single frame*: tap **"Pick fundus photo"** → choose an image. To get a real test
     frame onto the phone: `adb push frame.png /sdcard/Pictures/` (scp one from the
     server's `cropping/frames_to_annotate_larger/` first). The page shows the original,
     the ellipse lens mask overlay, the lens crop, on-device timings, and the
     informative-frame probability.
   - *Single video*: tap **"Pick video"** → choose an mp4. The whole clip is processed in
     **two sweeps with `MediaMetadataRetriever`** (the framework decodes and color-converts
     the frames — no manual native buffer handling): phase 1 runs seg once per second,
     phase 2 processes every 2nd frame (15 fps at 30 fps native) with a forward-interpolated
     **ellipse lens crop** + cls. `METADATA_KEY_VIDEO_ROTATION` is applied via
     `Matrix.postRotate` so portrait videos (coded landscape) show upright. Three synced
     videos play in **real time at the original fps** (each processed frame is held for
     2 ticks): original + mask overlay, lens-cropped, informative-only lens crops.
     **Replay** re-plays the result. Long videos are capped at 900 processed frames.

## Troubleshooting

- `Cannot add extension with name 'kotlin'`: the plugins were declared twice / in mixed
  forms. This project is self-consistent (`alias(libs.plugins.*)` in both root and
  `app/build.gradle.kts` via `gradle/libs.versions.toml`) — make sure you opened the
  repo's `android/` folder itself and did not merge in files from a separately generated
  project. Check `app/build.gradle.kts` line 1-6: `alias(libs.plugins.android.application)`
  and `alias(libs.plugins.kotlin.android)`, each exactly once.
- Build errors: bottom **Build** tab — paste the message verbatim.
- Runtime crashes: bottom **Logcat**, filter `package:com.example.drretina` — paste it.
- `compileSdk = 35` unknown: install SDK 35 (SDK Manager) or set 34 in `app/build.gradle.kts`.
- `Unresolved reference 'OpenCVLoader'/'Utils'`: wrong OpenCV artifact. This project uses
  the official **`org.opencv:opencv:4.14.0`** AAR (classes + native libs per ABI incl. x86_64
  emulators). `org.openpnp:opencv` is a desktop jar without `org.opencv.android` classes.
- `dlopen failed: cannot locate symbol "__lttf2"` (instant crash on API 34+ emulators): the
  old `com.quickbirdstudios:opencv:4.5.3` AAR was built with an old NDK. Fixed by the
  official `org.opencv:opencv` AAR. If the manifest merger complains that the AAR needs a
  higher `minSdk`, raise `minSdk` in `app/build.gradle.kts` to the stated value.
- Instant close on launch with no visible error: the cause is in **Logcat** (View → Tool
  Windows → Logcat, filter `package:com.example.drretina`, look for `FATAL EXCEPTION` /
  `Caused by:`). Since the latest commit, `onCreate` catches startup errors and shows them
  on screen instead of crashing — so if models are missing from `app/src/main/assets/` or a
  native lib fails, the app stays open and tells you why.
- After any dependency change: **Build → Clean Project**, then Sync, then Run.

## Notes / later improvements

- Both models run on CPU (XNNPACK) — expect roughly a second for seg @768 on a mid-range
  phone. Later: NNAPI delegate (`OrtSession.SessionOptions().addNnapi()`) or an
  int8-quantized `.onnx` to speed this up several-fold.
- Prototype uses the fold-0 checkpoints; a release model should be retrained on all data.
- Camera capture instead of gallery pick needs CAMERA permission + FileProvider —
  deliberately left out of this minimal version.
- The DR grading itself (DINOv3 + transformer) stays server-side; this app only does the
  pre-processing stage (crop + frame selection).
