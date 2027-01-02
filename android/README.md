# Android app: on-device retina crop + informative-frame score (prototype)

The `android/` folder **is a complete, self-contained Android Studio project** — open it
directly, no "New Project", no file copying.

It runs the selected fold-0 model option fully on the phone (no server, no internet):

- **Two-stage:** **seg** `unetpp_b0_128` (UNet++ / EfficientNet-B0 @ 128×128): fundus mask
  → largest connected component → ellipse fit → square retina crop, then **cls**
  `cls_b0_128` (EfficientNet-B0 @ 128×128 + CLAHE) for the informative-frame probability.
- **Early ROI (experimental):** one `early_roi_b0_128` EfficientNet-B0 @ 128×128
  producing normalized `(cx, cy, rx, ry)` and an informative-frame logit in one inference.

The app follows the server pipeline's processing stages
(`preproc_experiments/crops.py`, `preproc_experiments/transforms.py`,
`preproc_experiments/masks.py`, `informative_frames/crop_frames.py`): pad-to-square,
resize, ImageNet normalization, 0.5 mask threshold, CC + `fitEllipse`, square crop,
and CLAHE. All application-level analysis is deliberately performed at **128×128**;
only playback uses larger images. Ellipse/crop geometry and cls scores can therefore
differ from native-resolution reference post-processing.

Runtime: **ONNX Runtime Android** (`com.microsoft.onnxruntime:onnxruntime-android` in
`gradle/libs.versions.toml`), models as `.onnx` in `app/src/main/assets/`. ONNX rather
than PyTorch Mobile because Maven Central's `pytorch_android_lite` stops at 2.1.0 while
the exported `.ptl` comes from a newer torch — `.onnx` has no such version coupling.

## Step 0 — export the models on the server (repo root, `job_new` env)

```bash
git checkout vibe/android-robustness-616817 && git pull
pip install onnx onnxruntime   # once
python -u -m preproc_experiments.export_mobile --stage seg --backend onnx \
  --checkpoint preproc_experiments/results/seg/models/unetpp_b0_128/seg_fold_0.pth --fold 0 --parity 8
python -u -m preproc_experiments.export_mobile --stage cls --backend onnx \
  --checkpoint preproc_experiments/results/cls/models/unetpp_b0_128/cls_b0_128/raw/cls_fold_0.pth --fold 0 --parity 8
```

This writes `seg_fold_0.onnx` (~32 MB) and `cls_fold_0.onnx` (~16 MB) next to the
checkpoints. Parity lines must show `max|logit diff|` ≈ 0 (seg IoU must equal the
eager value).

### Optional: export the early ROI single model

Use the new branch and export the decoded five-output model directly into assets:

```bash
git checkout vibe/android-early-roi-onnx-c1c096 && git pull
python -u -m preproc_experiments.ellipse_cls.export_onnx \
  --checkpoint preproc_experiments/results/ellipse_real/models/early_roi_b0_128/direct_fold_0.pt \
  --out android/app/src/main/assets/early_roi_b0_128.onnx \
  --fold 0 --parity 8
```

For the five-fold checkpoint, replace the checkpoint path with
`preproc_experiments/results/ellipse_real_5fold/fold_0/models/early_roi_b0_128/direct_fold_0.pt`.
The export writes `early_roi_b0_128.onnx` (~16 MB) and an `.onnx.json` parity report.
If the PC has a separate clone, copy the model with:

```bash
scp s6jovand@login-01:~/job/DR2026/android/app/src/main/assets/early_roi_b0_128.onnx \
  android/app/src/main/assets/
```

The output layout is `[cx, cy, rx, ry, class_logit]`, normalized to the square-padded
input. `sigmoid(class_logit)` is an informative-frame score, **not** an ellipse
objectness score or a guaranteed calibrated probability. Classification uses the full
padded frame; the single-frame crop is for display only. Select **Early ROI single model
(experimental)** in the main-screen model dropdown. See `app/src/main/assets/README.md`
for parity options and mobile `RoiAlign` validation requirements.

## Step 1 — open the project on your computer (one path, no copying)

Terminal on your PC (not the server):

```bash
git clone https://github.com/J-vandeLocht/DR2026.git   # skip if you already have a clone
cd DR2026 && git checkout vibe/android-robustness-616817 && git pull

# fetch the two models from the server into the project's assets (gitignored):
mkdir -p android/app/src/main/assets
scp s6jovand@login-01:~/job/DR2026/preproc_experiments/results/seg/models/unetpp_b0_128/seg_fold_0.onnx android/app/src/main/assets/
scp s6jovand@login-01:~/job/DR2026/preproc_experiments/results/cls/models/unetpp_b0_128/cls_b0_128/raw/cls_fold_0.onnx android/app/src/main/assets/
```

Windows PowerShell equivalent:

```powershell
cd $HOME\DR2026; git checkout vibe/android-robustness-616817; git pull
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
4. The app opens on a **model dropdown and a menu with three pages**: **Single frame**,
   **Single video**, and **Capture video**. The dropdown chooses the two-stage pipeline
   or the experimental early ROI single model; only the selected option's assets are needed.
   - *Single frame*: tap **"Pick fundus photo"** → choose an image. To get a real test
     frame onto the phone: `adb push frame.png /sdcard/Pictures/` (scp one from the
     server's `cropping/frames_to_annotate_larger/` first). The page shows the original,
     the ellipse lens mask overlay, the lens crop, on-device timings, and the
     informative-frame probability.
   - *Single video*: tap **"Pick video"** → choose an mp4. Processing has two passes. The
     analysis pass decodes the clip once, runs seg at 5 fps and crop + cls at 15 fps by default,
     and writes `predictions.csv`. The playback pass reads that CSV and decodes the MP4 again.
     For analysis, the decoder scales the frame content into a **128×128 black-padded square**
     and the app then applies the video rotation metadata. For example, an unrotated 1920×1080
     frame has 128×72 content at offset `(0, 28)`; a 90° rotation produces 72×128 content at
     `(28, 0)`. Seg, mask interpolation, connected components, ellipse fitting, crop geometry,
     and cls cropping all use this 128×128 square. No native-resolution OpenCV analysis frame,
     probability-mask warp, or half-resolution mask buffer is created. Three synchronized views
     show the padded square original + ellipse overlay, square lens crops, and informative lens
     crops. **Replay** reads the predictions and decodes the video again. The selected seg/cls
     fps applies to the entire video; there is no duration-based frame cap.
   - *Capture video*: opens the phone's normal camera app through Android's
     `ActivityResultContracts.CaptureVideo` contract. The camera writes an MP4 into app-private
     storage through `FileProvider`; after a successful, non-empty recording, `VideoActivity`
     opens and automatically runs the same analysis as **Single video**. Cancellation, failure,
     and empty recordings delete the partial file and do not start analysis. Successful MP4s are
     retained in `Android/data/com.example.drretina/files/Movies/` (or internal `files/captures/`
     when external storage is unavailable), retrievable with `adb pull` or Device File Explorer.
     **Replay** works from the resulting CSV exactly as for a picked video. There is no live
     inference, frame queue, custom camera preview, or additional MP4 exporter, and no CAMERA
     permission is requested because recording is delegated to the external camera app.

### Predictions and playback reuse

Before processing, three parameters are selectable: seg fps, cls fps, and informative-frame
confidence threshold (0.05–0.95, default 0.50). A frame is informative when
`clsProbability >= threshold`.

The analysis pass writes `predictions.csv` in the current run's app-cache directory. Seg rows store
the frame index, presentation timestamp, and normalized ellipse center, full axis lengths, and
angle. Cls rows additionally store the normalized square-crop center and size, plus the cls
probability. Coordinates are normalized to the black-padded square, so they can be reconstructed
at any playback size. No probability-mask images or original/lens JPEGs are saved.

Only the current and previous **128×128** probability masks are retained during analysis.
Pending BGR frames, interpolated probabilities, fitted masks, crop geometry, and cls inputs all
stay at that resolution. Codec-internal YUV images can retain their coded size, but the decoder
returns an already scaled and padded 128×128 Bitmap to the analysis callback. A component too
small to fit an ellipse is treated as no lens with score 0, because playback stores ellipse
geometry rather than fallback mask images. A decoding or processing error aborts the run instead
of silently producing a shortened or re-timed result.

Playback reads the CSV and decodes the original MP4 again. The first view is a **512×512** black
padded square with the interpolated ellipse overlay. The second clips the larger source frame to
the saved ellipse and places the crop inside a **512×512** square black canvas at cls samples; the
crop itself is not stretched to fit. The third holds the latest informative crop between informative
samples. Playback uses Android Canvas for padding, ellipse drawing, clipping, cropping, and
scaling rather than allocating full-frame OpenCV matrices. The decoder thread renders into a
reusable worker bitmap. Under the playback lock, the UI thread copies it into a separate display
bitmap before updating the views, so an `ImageView` never draws a bitmap being mutated by the decoder.

After a result exists, seg/cls fps are locked. Changing the threshold reads the same CSV and starts
another source-video playback pass, with **no seg or cls rerun**. Picking another video replaces
the predictions. The cache lasts for the current activity and is deleted when a new video is
processed or the activity is destroyed; the app does not export an annotated MP4 or persist
predictions across app restarts. Captured input MP4s are retained as described above.

There is no long-video sample cap. Analysis work, pending-frame memory, CSV size, and playback work
grow with duration and the selected fps, but there is no linear JPEG-frame cache. Only the
probability-mask window is constant-size.

## Performance design and benchmark logs

At 30 fps with the default settings, `segStep=6` and `step=2`. Analysis decodes 30 frames per
second and converts only the 15 fps seg/cls union. Playback then performs a second, full-rate decode
so the padded original can be shown at 30 fps; cls crops are reconstructed only at the 15 fps cls
samples. At most two cls frames wait for the next seg mask with these settings. Pending frames hold
128×128 padded BGR mats, not native-resolution frames or JPEGs.

The analysis decoder returns square 128×128 Bitmaps directly, and seg consumes those model-size
frames without another padding copy. This removes the former native-resolution BGR/padded mats,
working→half-working→working mask resizes, and probability-to-frame affine warps from application
analysis. Only the codec's internal coded image and its temporary YUV/RGBA conversion are larger;
all saved predictions and all subsequent analysis arrays are based on 128×128. Playback alone
uses larger decode geometry for 512×512 visualization. Consequently, compare repeated Android
runs with each other: older native-analysis logs and server reference cls scores are not expected
to match pixel-for-pixel.

The decoder also handles the codec crop rectangle and planar/semi-planar YUV strides. NV12 versus
NV21 is detected from the U/V plane addresses, and conversion produces RGBA directly. This fixes
the previous V-before-U/NV12 and BGR/RGB mismatch, so updated predictions can differ from the old
color-distorted phone input and should be checked against the server pipeline.

For an S23 before/after comparison, use the same video, model assets, and fps settings. Do one
warm-up run, then run at least three times and keep the logs from
`Android/data/com.example.drretina/files/logs/` (retrieve via `adb pull` or Device File Explorer).
The summary
reports total wall time and mean milliseconds per invocation for:

- `decode (MediaCodec sequential)`: codec loop only, averaged over all decoded frames;
- `YUV->RGBA + scale`: conversion only, averaged over converted frames;
- `seg @128` and `cls @128`: preprocessing + ONNX for each model invocation;
- mask interpolation, ellipse fitting, lens cropping/cls, and predictions CSV writing separately.

Model loading and the later playback pass are excluded from `analysis total`. Decoder callback
work is excluded from both decoder timings, so the categories no longer double-count seg/cls. The log also records decoded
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
- Camera capture is delegated to the phone's normal camera app and saved through `FileProvider`;
  live inference during recording is deliberately not part of this version.
- The DR grading itself (DINOv3 + transformer) stays server-side; this app only does the
  pre-processing stage (crop + frame selection).

## Robustness & explicit fallback policy (v2)

Unrecoverable errors stop with a clear typed error instead of producing potentially incorrect
results. Safe compatibility paths — including I420 planar YUV, FPS source selection, and
metadata defaults — are explicitly logged with `[FALLBACK]` tags and may continue processing.
Fallbacks are never silent.

### YUV format support (older phones)

The decoder supports both major YUV 4:2:0 layouts found on Android devices:

| Format | Layout | Devices | Log tag |
|---|---|---|---|
| **NV12/NV21** | Semi-planar (Y + interleaved UV/VU) | Modern Qualcomm, ARM Mali, Google | `[OPTIMIZATION]` fast path |
| **I420/YV12** | Fully planar (Y + U + V separate) | Older Samsung, MediaTek, Spreadtrum, software decoders | `[FALLBACK]` compatibility path |

The I420 path copies each plane respecting `rowStride` and `pixelStride` into a packed
buffer before conversion. This is the **same correct conversion** as the original code —
it is now explicitly logged so you can see which path was taken on each device.

### Logging categories

Logs use categorized tags for easy filtering:

- `[INFO]` — general progress and state
- `[FALLBACK]` — a compatibility code path was used (e.g. I420 YUV, duration fallback, rotation default)
- `[OPTIMIZATION]` — a fast path or optimization is active (e.g. NV12 YUV, int8 models, frame filtering)
- `[ERROR]` — something went wrong

Device info (manufacturer, model, SDK, ABI, hardware) is logged at the start of each run
to help diagnose device-specific issues.

### What changed

| Area | Before | After |
|---|---|---|
| **FPS detection** | Silent 30fps fallback if metadata unavailable | Metadata → track → 30fps cascade; every fallback is logged |
| **FPS cross-check** | None | Advisory metadata/track comparison; mismatches are logged and metadata remains preferred |
| **FPS constraint** | None | seg FPS <= cls FPS enforced by slider coupling + validation |
| **YUV conversion** | NV12/NV21 + I420 (silent) | NV12/NV21 (logged as OPTIMIZATION) + I420 (logged as FALLBACK) |
| **Model input size** | `forceInputSize(128)` silently overrode model | Validates model input matches 128×128; fails on mismatch |
| **Model variant** | int8 preferred silently | int8 vs fp32 choice logged as OPTIMIZATION/INFO |
| **Video length** | Unlimited | Soft warning at 2min/3600 frames with resource estimates; no hard block. Pending queue guard (64 frames) prevents OOM |
| **VFR videos** | Not detected | Sustained VFR fails; isolated encoder jitter is tolerated and logged |
| **Error handling** | `require()` / `IllegalStateException` crashes | Typed `VideoError` sealed class with user-friendly messages |
| **CSV parsing** | Basic `split(',')` with `require()` | Strict validation with line-number error reports |
| **Log storage** | Public `Download/DRRetina/` (world-readable) | App-private `Android/data/.../files/logs/` |
| **Log categories** | Plain text | Categorized: INFO / FALLBACK / OPTIMIZATION / ERROR |
| **Orientation** | Activity destroyed on rotation, state lost | Locked to portrait via `screenOrientation="portrait"` — rotation not needed for this app |
| **Playback timing** | `Thread.sleep()` only | Sleep + busy-wait last ~1ms for tighter pacing |
| **Release build** | `isMinifyEnabled = false` | ProGuard/R8 enabled with keep rules for ONNX/OpenCV |
| **Dimensions** | Validated during decode | Validated upfront in `probe()` — fails earlier |

### Error types

All failures are reported as `VideoError` subtypes with user-facing messages:

- `ModelMissing` / `ModelInputMismatch` — model files absent or wrong input size
- `OpenCVInitFailed` — native libraries won't load on this device
- `NoVideoTrack` / `UnsupportedMimeType` — not a valid/supported video
- `UnsupportedYuvFormat` / `UnsupportedYuvLayout` — decoder output format not supported
- `InvalidFrameDimensions` / `InvalidCropRect` — malformed video geometry
- `VariableFrameRate` — sustained VFR detected after three timestamp outliers; re-encode to CFR
- `UnsupportedRotation` — rotation not a multiple of 90°
- `SegFpsExceedsClsFps` — seg FPS > cls FPS (breaks mask interpolation);
  sliders enforce seg FPS <= cls FPS automatically
- `PendingQueueOverflow` — too many cls frames waiting for seg masks (seg FPS << cls FPS);
  suggests lowering cls FPS, raising seg FPS, or trimming the video
- `OutOfMemoryDuringAnalysis` — OOM during processing; suggests lower fps, trimming,
  lower resolution, or closing other apps
- `NoPredictionsProduced` — no seg/cls results (empty/corrupted video)
- `SegMaskSequenceBroken` — frames dropped or out of order

### Result compatibility

For videos that processed successfully with the previous version, the analysis results
(predictions.csv values) are **identical**. The computation path — frame sampling, model
inference, post-processing, normalization — is unchanged. Differences only appear when the
old code would have silently produced wrong results (e.g., wrong FPS fallback, I420 color
corruption); those cases now use an explicit logged fallback or fail with a typed error,
depending on whether processing can continue safely.
