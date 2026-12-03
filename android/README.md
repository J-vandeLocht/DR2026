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

## Step 0b — get the files onto your computer (run in a terminal ON YOUR COMPUTER, not the server)

```bash
# 1) the app skeleton from git (skip if you already have a clone of the repo):
cd ~
git clone https://github.com/J-vandeLocht/DR2026.git
cd DR2026 && git checkout vibe/android-export-1ebe19 && git pull

# 2) the two exported models from the server:
mkdir -p ~/Downloads
scp s6jovand@login-01:~/job/DR2026/results/monai_sweep_full5/models/unet_b1_768/seg/seg_fold_0.onnx ~/Downloads/
scp s6jovand@login-01:~/job/DR2026/results/monai_sweep_cls/models/cls_b0_256/cls/cls_fold_0.onnx ~/Downloads/
ls -lh ~/Downloads/*.onnx   # expect ~31 MB and ~16 MB
```

## Step 1 — create the project in Android Studio (first-time walkthrough)

1. **Install**: download Android Studio from https://developer.android.com/studio, run the
   installer, keep all defaults ("Standard" setup). On first launch choose
   **"Do not import settings"**; it then downloads the Android SDK — wait for that to finish.
2. On the welcome screen click **"New Project"** (or File → New → New Project).
3. In the template gallery (left column) pick **"Empty Views Activity"** (NOT "Empty Compose
   Activity") → **Next**.
4. "Configure your project" dialog:
   - Name: `DrRetina`
   - Package name: `com.example.drretina`
   - Save location: e.g. `~/AndroidStudioProjects/DrRetina` (remember it)
   - Minimum SDK: open the dropdown and pick **"API 24: Android 7.0 (Nougat)"**
   - Build configuration language: **Kotlin DSL (build.gradle.kts)** [default]
   → **Finish**. First build downloads Gradle/AGP (several minutes) — watch the bottom bar.
5. **Replace the generated files** with ours. On Windows use PowerShell commands like this
   (run in Android Studio's bottom **Terminal** tab, or any PowerShell window; adjust paths):
   ```powershell
   $SRC = "$HOME\DR2026\android"
   $DST = "$HOME\AndroidStudioProjects\DrRetina"
   Copy-Item "$SRC\app\build.gradle.kts"                          "$DST\app\build.gradle.kts" -Force
   Copy-Item "$SRC\app\src\main\AndroidManifest.xml"              "$DST\app\src\main\AndroidManifest.xml" -Force
   Copy-Item "$SRC\app\src\main\res\values\themes.xml"            "$DST\app\src\main\res\values\themes.xml" -Force
   Remove-Item "$DST\app\src\main\res\values-night\themes.xml" -ErrorAction SilentlyContinue
   Copy-Item "$SRC\app\src\main\java\com\example\drretina\MainActivity.kt" "$DST\app\src\main\java\com\example\drretina\MainActivity.kt" -Force
   Copy-Item "$SRC\app\src\main\res\layout\activity_main.xml"     "$DST\app\src\main\res\layout\activity_main.xml" -Force
   ```
   (Linux/macOS: the same with `cp` as in the earlier version of this README.)

   **Important**: `app/build.gradle.kts` must use the template's own plugin style
   (`alias(libs.plugins.android.application)` / `alias(libs.plugins.kotlin.android)`) —
   our file in `android/` does. If you ever see
   `Cannot add extension with name 'kotlin'`, the plugins block was mixed/duplicated:
   open `app/build.gradle.kts`, make sure the `plugins { }` block contains each plugin
   exactly once, and keep the root `build.gradle.kts` untouched.

   **Bulletproof alternative** if replacing `build.gradle.kts` keeps failing: leave the
   generated one as-is and only edit it in the Android Studio editor — inside its
   existing `dependencies { }` block add:
   ```kotlin
   implementation("androidx.activity:activity-ktx:1.9.3")
   implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
   implementation("org.openpnp:opencv:4.9.0-0")
   ```
   and make sure `defaultConfig` has `minSdk = 24` (recent templates already do).
6. **Copy the models into the app assets**:
   ```powershell
   New-Item -ItemType Directory -Force "$DST\app\src\main\assets"
   Copy-Item "$HOME\Downloads\seg_fold_0.onnx", "$HOME\Downloads\cls_fold_0.onnx" "$DST\app\src\main\assets\" -Force
   ```
   (bash: `mkdir -p $DST/app/src/main/assets && cp ~/Downloads/*.onnx $DST/app/src/main/assets/`)
   In the Project panel (left) you should now see `app/src/main/assets/seg_fold_0.onnx` and
   `cls_fold_0.onnx`.
7. **Sync**: a banner says "Gradle files have changed since last project sync" → click
   **Sync Now** (or File → Sync Project with Gradle Files). Wait until the bottom status bar
   is idle. If it complains about `compileSdk = 35`, let it install that SDK (SDK Manager) or
   lower `compileSdk`/`targetSdk` to 34 in `app/build.gradle.kts`.
8. **Run on your phone**:
   - Phone: Settings → About phone → tap **Build number** 7× → back → **Developer options** →
     **USB debugging ON** → connect USB cable → tap **OK** on the "Allow USB debugging" popup.
   - In Android Studio's top toolbar, the device dropdown (next to the green ▶) should list your
     phone. Select it, click **▶ Run** (or Shift+F10). First run installs the app (~50 MB, the
     two models) and launches it.
   - No phone handy? Use an emulator: right sidebar → **Device Manager** → **Create Device** →
     Pixel 7, system image API 34 → download → ▶ runs on the emulator (slower).
9. **Use it**: tap **"Pick fundus photo"** → the system file picker opens → pick a fundus image.
   To get a test image onto the phone: `adb push some_frame.png /sdcard/Pictures/`
   (e.g. from `cropping/frames_to_annotate_larger/` on the server, scp'd over).
10. **If something fails**: build errors appear in the bottom **Build** tab — copy them verbatim.
    Runtime crashes appear in **Logcat** (bottom); set the filter to `package:com.example.drretina`.
    Paste either here and I'll fix it.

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
