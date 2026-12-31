# Android Pipeline Simulation

Offline simulation harness that mirrors the exact Kotlin logic from the Android
source files. Used to stress-test edge cases without needing an Android device.

## Running

```bash
python3 test_harness.py   # 118 unit tests covering all critical logic
python3 device_lab.py     # 15 device/video scenario simulations with log output
```

## What's tested

### test_harness.py — 118 unit tests

| Area | Tests | Coverage |
|---|---|---|
| **VideoGeometry** | 14 | Resolutions (2x2 to 4K), rotations (0/90/180/270/negative/360), invalid dims, odd rotations |
| **PlaybackPolicy** | 15 | Frame stepping (1-60fps), sample counts, progress calculation, edge cases |
| **Soft warning + pending queue** | 16 | No hard limit; 2min warning threshold; pending queue calculation; 64-frame safety limit |
| **FPS constraint** | 15 | seg FPS <= cls FPS validation; slider coupling logic; exhaustive invariant check |
| **VFR detection** | 11 | CFR passthrough, startup jitter, isolated/sustained spikes, drift tolerance, empty/single frame |
| **YUV fallback** | 9 | NV12, NV21, I420, non-adjacent planes, mixed strides, device-specific profiles |
| **SegMaskWindow** | 8 | Sequential puts, ring buffer eviction, out-of-order detection, clear |
| **EllipseParams** | 5 | Normalization round-trip, canonicalization, offset handling |
| **FPS cross-check** | 9 | Match, tolerance boundary (0.5), advisory mismatch, metadata/track/30fps fallback chain |
| **Frame sampling** | 4 | Full pipeline dry-run at 24/30/60fps, memory estimation |
| **CSV round-trip** | 7 | Write/parse, null fields, scientific notation, error detection |
| **Extreme aspect ratios** | 4 | 21:9 ultrawide, 20:9 portrait, 7:1 extreme, square |

### device_lab.py — 15 scenario simulations

Simulates concrete device + video combinations with colored log output showing
exactly what the app would log:

| Scenario | Device | Video | Expected outcome |
|---|---|---|---|
| 1 | Pixel 8 (Qualcomm NV12) | 1080p 30s | SUCCESS — fast path |
| 2 | Samsung S21 (Exynos I420) | 1080p 30s | SUCCESS — I420 fallback logged |
| 3 | Samsung A52 (no FPS meta) | 1080p 30s | SUCCESS — track FPS fallback logged |
| 4 | Redmi Note 10 (MediaTek NV21) | 720p 2min | SUCCESS — NV21 fast path |
| 5 | Old Samsung J5 (29.97 vs 30) | 1080p 30s | SUCCESS — within 0.5 tolerance |
| 6 | Pixel 8 | 4K 1min | SUCCESS — geometry scales correctly |
| 7 | Pixel 8 | Rotated 90° | SUCCESS — content 72x128 at (28,0) |
| 8 | Pixel 8 | 5min | SUCCESS — soft warning shown, processes |
| 9 | Pixel 8 | 10min | SUCCESS — soft warning shown, processes (no hard limit!) |
| 10 | Pixel 8 | 60fps 4min | SUCCESS — soft warning shown, processes |
| 11 | Pixel 8 | Sustained VFR video | FAILED — VariableFrameRate |
| 12 | Emulator (software I420) | 1080p 30s | SUCCESS — I420 fallback logged |
| 13 | Pixel 8 | Max valid fps ratio (seg=1, cls=30) | SUCCESS — 29 pending frames (~1.4 MiB) |
| 14 | Pixel 8 | Invalid fps (seg=30, cls=5) | FAILED — SegFpsExceedsClsFps |
| 15 | Pixel 8 | Camera startup jitter | SUCCESS — isolated jitter tolerated and logged |

## Design philosophy verified

- **No silent fallbacks**: FPS selection cascades from metadata to track to 30fps,
  with every fallback logged; sustained VFR and invalid seg/cls FPS combinations fail
  clearly, while isolated encoder timestamp jitter is tolerated and logged
- **No hard duration limit**: long videos get a soft warning with resource
  estimates, but processing continues. Memory stays bounded by design
  (pending queue depends on fps ratio, not video length)
- **Pending queue guard**: if seg FPS is extremely low relative to cls FPS,
  a 64-frame pending limit prevents OOM with actionable remediation hints
- **Fallbacks are logged**: I420 planar YUV is used on older devices but always
  tagged `[FALLBACK]` in logs
- **Optimizations are logged**: NV12/NV21 fast path, int8 models, frame
  filtering, mask window — all tagged `[OPTIMIZATION]`
- **Results unchanged**: the computation path (frame sampling, geometry,
  normalization) is identical to the original code
