# Android app: on-device retina crop + informative-frame score (prototype)

The `android/` folder **is a complete, self-contained Android Studio project** — open it
directly, no "New Project", no file copying.

It runs the two chosen fold-0 models fully on the phone (no server, no internet):

- **seg** `unetpp_b0_128` (UNet++ / EfficientNet-B0 @ 128×128): fundus mask
  → largest connected component → ellipse fit → square retina crop
- **cls** `cls_b0_128` (EfficientNet-B0 @ 128×128 + CLAHE): informative-frame probability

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
git checkout vibe/monai-5400d8 && git pull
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
cd DR2026 && git checkout vibe/monai-5400d8 && git pull

# fetch the two models from the server into the project's assets (gitignored):
mkdir -p android/app/src/main/assets
scp s6jovand@login-01:~/job/DR2026/preproc_experiments/results/seg/models/unetpp_b0_128/seg_fold_0.onnx android/app/src/main/assets/
scp s6jovand@login-01:~/job/DR2026/preproc_experiments/results/cls/models/unetpp_b0_128/cls_b0_128/raw/cls_fold_0.onnx android/app/src/main/assets/
```

Windows PowerShell equivalent:

```powershell
cd $HOME\DR2026; git checkout vibe/monai-5400d8; git pull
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
   - *Single video*: tap **"Pick video"** → choose an mp4. One sequential
     **`MediaExtractor` + `MediaCodec`** pass decodes the clip in presentation order. Seg
     defaults to 5 fps and crop + cls to 15 fps (both selectable). Only the union of those
     frames is color-converted; a frame needed by both stages is converted once. Cls frames
     between seg samples wait in a short queue for the next mask, preserving the previous
     5→15 fps interpolation. `METADATA_KEY_VIDEO_ROTATION` is applied via `Matrix.postRotate`
     so portrait videos (coded landscape) show upright. Three synced videos play in **real
     time at the original fps**: original + ellipse overlay, lens-cropped, and informative-only
     lens crops. **Replay** re-plays the result. The selected seg/cls fps applies to the entire
     video; there is no duration-based frame cap.

### Playback parameters and annotation reuse

Before processing, three parameters are selectable: seg fps, cls fps, and informative-frame
confidence threshold (0.05–0.95, default 0.50). A frame is informative when
`clsProbability >= threshold`.

The processing pass caches normalized ellipse parameters (center, full axis lengths, and angle),
every cls probability, and compressed original/lens frames for the current activity. Original JPEGs
are 512 px wide with native aspect ratio; lens JPEGs are 512×512 (quality 85). They are streamed to
an app-cache directory, not retained as heap byte arrays. Playback always uses these 512 px images;
this does not change the 128×128 model inputs or the source working resolution.

Native 128×128 probability masks are used for cls-mask interpolation during extraction. Only the
current and previous masks are retained, so this buffer has constant size regardless of video
duration. The interpolated map is resized to the working resolution for the existing lens/cls
ellipse and crop computations, then released before playback. The original-video overlay instead
interpolates the cached ellipse parameters and maps them into the centered square region used for
model input. Playback decodes only the current JPEG files and reuses native OpenCV mats for ellipse
rendering. The cache is deleted when a new video is processed or the activity is destroyed.

There is no long-video sample cap. Processing work, annotation-list memory, pending-frame memory,
and JPEG cache usage therefore grow with duration and the selected fps; only the probability-mask
window is constant-size. A decoding or processing error aborts the run instead of silently
producing a shortened or re-timed result.

After a result exists, seg/cls fps are locked. The threshold remains editable, including during
playback, and changing it restarts playback from the cached annotations with **no seg run, cls run,
or original-video decode**. Picking another video unlocks the processing parameters and replaces
the cache. This reuse lasts for the current activity and rebuilds the three playback views; it does
not export an MP4 or persist annotations across app restarts. The summary reports the current
threshold, informative count, and compressed JPEG storage size.

## Performance design and benchmark logs

At 30 fps with the default settings, `segStep=6` and `step=2`. The old implementation decoded
every frame twice and converted every frame to a Bitmap in both sweeps (60 conversions per
second of video). The single pass decodes 30 frames and converts only the 15 fps union, so it
halves hardware decoding and reduces YUV/Bitmap conversion by 4×. At most two cls frames wait
for the next seg mask with these settings; pending frames hold working-resolution OpenCV mats,
not full-size Bitmaps.

The native 128×128 mask window removes the former working→half-working→working resize round trip.
Lens/cls ellipse fitting still uses the working resolution to limit changes to crop geometry, but
noisy probability maps can produce small post-processing differences from logs produced by the old
half-working-resolution buffer. Compare lens crops and cls scores when benchmarking against those
older runs.

The decoder also handles the codec crop rectangle and planar/semi-planar YUV strides. NV12 versus
NV21 is detected from the U/V plane addresses, and conversion produces RGBA directly. This fixes
the previous V-before-U/NV12 and BGR/RGB mismatch, so updated predictions can differ from the old
color-distorted phone input and should be checked against the server pipeline.

For an S23 before/after comparison, use the same video, model assets, and fps settings. Do one
warm-up run, then run at least three times and keep the logs from `Download/DRRetina/`. The summary
reports total wall time and mean milliseconds per invocation for:

- `decode (MediaCodec sequential)`: codec loop only, averaged over all decoded frames;
- `YUV->RGBA + scale`: conversion only, averaged over converted frames;
- `seg @128` and `cls @128`: preprocessing + ONNX for each model invocation;
- mask interpolation, ellipse fitting, lens cropping, and original/lens JPEG caching separately.

Model loading is excluded from `processing total`. Decoder callback work is excluded from both
decoder timings, so the categories no longer double-count seg/cls. The log also records decoded
and converted frame counts, actual and metadata-estimated sample counts, fps, and frame steps.
Any decoding or processing error aborts the run and is logged with its frame index.

Within each model call, ImageNet normalization uses a 256-entry lookup per channel with identical
float32 values, the CLAHE instance is reused, mask bounds use native `boundingRect`, and temporary
OpenCV/ONNX resources are released promptly. These changes reduce allocation and native-memory
pressure without changing the model computation.

These optimizations introduce no quantization, model replacement, or input-resolution change.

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

- Video decoding uses the S23's hardware MediaCodec decoder. Both models and OpenCV processing run
  on CPU (XNNPACK/native CPU code) at 128×128; the Adreno GPU and Hexagon DSP/NPU are not used for
  model inference. NNAPI or Qualcomm QNN are possible future experiments, but need separate
  accuracy and latency comparisons on the target phone.
- Prototype uses the fold-0 checkpoints; a release model should be retrained on all data.
- Camera capture instead of gallery pick needs CAMERA permission + FileProvider —
  deliberately left out of this minimal version.
- The DR grading itself (DINOv3 + transformer) stays server-side; this app only does the
  pre-processing stage (crop + frame selection).
