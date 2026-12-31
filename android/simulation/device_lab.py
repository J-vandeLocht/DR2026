#!/usr/bin/env python3
"""
Device Lab — Simulates how the app behaves on different phones and videos.
Shows concrete log output for each scenario.

Run: python3 device_lab.py
"""

import math

# ─── Colored output ───
class C:
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BLUE = "\033[94m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"

def header(text):
    print(f"\n{C.BOLD}{C.BLUE}{'─' * 72}{C.RESET}")
    print(f"{C.BOLD}{C.BLUE}{text}{C.RESET}")
    print(f"{C.BOLD}{C.BLUE}{'─' * 72}{C.RESET}")

def log(category, msg):
    colors = {"INFO": C.DIM, "FALLBACK": C.YELLOW, "OPTIMIZATION": C.GREEN, "ERROR": C.RED}
    color = colors.get(category, C.RESET)
    print(f"  {color}[{category:12s}]{C.RESET} {msg}")

def result(ok, msg):
    icon = f"{C.GREEN}✓{C.RESET}" if ok else f"{C.RED}✗{C.RESET}"
    print(f"  {icon} {C.BOLD}{msg}{C.RESET}")

# ─── Simulated device profiles ───
DEVICES = {
    "Pixel 8 (modern Qualcomm)": {
        "yuv": "NV12", "decoder": "c2.android.avc.decoder",
        "fps_meta": 30.0, "fps_track": 30.0,
    },
    "Samsung S21 (Exynos 2100)": {
        "yuv": "I420", "decoder": "OMX.Exynos.avc.decoder",
        "fps_meta": 30.0, "fps_track": 30.0,
    },
    "Samsung A52 (older Exynos)": {
        "yuv": "I420", "decoder": "OMX.Exynos.AVC.Decoder",
        "fps_meta": None, "fps_track": 30.0,  # metadata FPS unavailable!
    },
    "Xiaomi Redmi Note 10 (MediaTek)": {
        "yuv": "NV21", "decoder": "OMX.MTK.VIDEO.DECODER.AVC",
        "fps_meta": 30.0, "fps_track": 30.0,
    },
    "Old Samsung J5 (2017, Exynos 7870)": {
        "yuv": "I420", "decoder": "OMX.Exynos.AVC.Decoder",
        "fps_meta": 29.97, "fps_track": 30.0,  # slight mismatch but within tolerance
    },
    "Emulator (software decoder)": {
        "yuv": "I420", "decoder": "c2.android.avc.decoder",
        "fps_meta": 30.0, "fps_track": 30.0,
    },
}

# ─── Simulated video profiles ───
VIDEOS = {
    "Fundus video 1080p 30s": {"w": 1920, "h": 1080, "fps": 30.0, "dur_s": 30, "rotation": 0},
    "Fundus video 720p 2min": {"w": 1280, "h": 720, "fps": 30.0, "dur_s": 120, "rotation": 0},
    "Fundus video 4K 1min": {"w": 3840, "h": 2160, "fps": 30.0, "dur_s": 60, "rotation": 0},
    "Portrait video 5min": {"w": 1080, "h": 1920, "fps": 30.0, "dur_s": 300, "rotation": 0},
    "Rotated video 90°": {"w": 1920, "h": 1080, "fps": 30.0, "dur_s": 60, "rotation": 90},
    "Long video (10min)": {"w": 1920, "h": 1080, "fps": 30.0, "dur_s": 600, "rotation": 0},
    "High fps 60fps 4min": {"w": 1920, "h": 1080, "fps": 60.0, "dur_s": 240, "rotation": 0},
    "VFR iPhone video": {"w": 1920, "h": 1080, "fps": 30.0, "dur_s": 30, "rotation": 0, "vfr": True},
    "Camera startup jitter": {"w": 1920, "h": 1080, "fps": 30.0, "dur_s": 6, "rotation": 90, "vfr": "startup"},
    "Max fps ratio (seg=1, cls=30)": {"w": 1920, "h": 1080, "fps": 30.0, "dur_s": 60, "rotation": 0, "seg_fps": 1, "cls_fps": 30},
    "Invalid fps (seg=30, cls=5)": {"w": 1920, "h": 1080, "fps": 30.0, "dur_s": 60, "rotation": 0, "seg_fps": 30, "cls_fps": 5},
}

def simulate(device_name, video_name):
    dev = DEVICES[device_name]
    vid = VIDEOS[video_name]

    header(f"{device_name}  +  {video_name}")
    print(f"  {C.DIM}Device: {dev['decoder']}, YUV={dev['yuv']}{C.RESET}")
    print(f"  {C.DIM}Video: {vid['w']}x{vid['h']} @ {vid['fps']}fps, {vid['dur_s']}s, rot={vid['rotation']}°{C.RESET}")
    print()

    # ─── Startup ───
    log("INFO", f"device: {device_name}")
    log("OPTIMIZATION", "OpenCV native libraries loaded successfully")
    log("OPTIMIZATION" if "int8" in dev.get("model", "int8") else "INFO",
        f"seg model: using {'int8 quantized' if 'int8' in dev.get('model', 'int8') else 'fp32'} variant")

    # ─── FPS source cascade ───
    metadata_fps = dev["fps_meta"]
    track_fps = dev["fps_track"]
    if metadata_fps is not None and track_fps:
        fps_diff = abs(metadata_fps - track_fps)
        if fps_diff > 0.5:
            log("FALLBACK", f"fps mismatch: metadata={metadata_fps}, track={track_fps}; using metadata")
        else:
            log("OPTIMIZATION", f"fps cross-check passed: metadata={metadata_fps} track={track_fps}")
        fps = metadata_fps
        log("INFO", f"fps source: MediaMetadataRetriever={fps}")
    elif metadata_fps is not None:
        fps = metadata_fps
        log("INFO", f"fps source: MediaMetadataRetriever={fps} (track FPS unavailable)")
    elif track_fps:
        fps = track_fps
        log("FALLBACK", f"fps metadata unavailable, using track FPS={fps}")
    else:
        fps = 30.0
        log("FALLBACK", "fps unavailable from metadata and track, falling back to 30.0")

    # ─── FPS constraint: seg FPS <= cls FPS ───
    segFpsSel = vid.get("seg_fps", 5.0)
    clsFpsSel = vid.get("cls_fps", 15.0)

    if segFpsSel > clsFpsSel:
        log("ERROR", f"SegFpsExceedsClsFps: seg={segFpsSel} > cls={clsFpsSel}")
        result(False, "FAILED — seg FPS cannot exceed cls FPS")
        return

    # ─── Duration/length check — soft warning, not a hard block ───
    dur_us = vid["dur_s"] * 1_000_000
    nTotal = round(vid["dur_s"] * vid["fps"])

    segStep = max(1, round(vid["fps"] / segFpsSel))
    clsStep = max(1, round(vid["fps"] / clsFpsSel))

    # Calculate max pending frames
    maxPending = 0
    if segStep > clsStep:
        current = 0
        for i in range(1, segStep):
            if i % clsStep == 0:
                current += 1
                maxPending = max(maxPending, current)

    # Check pending queue limit (the real safety guard)
    if maxPending > 64:
        log("ERROR", f"PendingQueueOverflow: {maxPending} > 64 (segStep={segStep}, clsStep={clsStep})")
        log("ERROR", "  Try: lower cls FPS, raise seg FPS, or trim the video")
        result(False, "FAILED — pending queue would exceed safe limit")
        return

    # Soft warning for long videos (doesn't block)
    if vid["dur_s"] > 120 or nTotal > 3600:
        log("FALLBACK", f"large video: {vid['dur_s']}s/{nTotal} frames exceeds soft warning (120s/3600)")
        log("INFO", f"  Estimated: {nTotal // segStep} seg + {nTotal // clsStep} cls inferences")
        log("INFO", f"  Memory: ~{maxPending * 48}KiB pending (constant regardless of length)")
        log("INFO", "  Processing will continue — if it fails, try lower fps or trim")
    else:
        log("INFO", f"duration: {vid['dur_s']}s, ~{nTotal} frames")

    # ─── VFR check ───
    if vid.get("vfr") is True:
        log("ERROR", "VariableFrameRate: sustained PTS deltas vary beyond tolerance")
        result(False, "FAILED — VFR detected, re-encode to CFR")
        return
    if vid.get("vfr") == "startup":
        log("FALLBACK", "VFR check: isolated startup timestamp jitter tolerated")

    # ─── YUV path ───
    yuv = dev["yuv"]
    if yuv in ("NV12", "NV21"):
        log("OPTIMIZATION", f"YUV conversion: {yuv} (semi-planar, fast path)")
    else:
        log("FALLBACK", f"YUV conversion: I420 (planar, compatibility path)")
        log("FALLBACK", f"  yStride={vid['w']} uStride={vid['w']//2} vStride={vid['w']//2}")

    # ─── Decoder ───
    log("INFO", f"decoder: name={dev['decoder']} mime=video/avc {vid['w']}x{vid['h']}")

    # ─── Geometry ───
    model_size = 128
    scale = min(model_size / vid["w"], model_size / vid["h"])
    fw = max(1, round(vid["w"] * scale))
    fh = max(1, round(vid["h"] * scale))
    if vid["rotation"] % 180 != 0:
        fw, fh = fh, fw
    xoff = (model_size - fw) // 2
    yoff = (model_size - fh) // 2
    log("INFO", f"geometry: content={fw}x{fh} at ({xoff},{yoff}) in {model_size}x{model_size} padded square")

    # ─── Frame sampling ───
    nSeg = (nTotal + segStep - 1) // segStep
    nCls = (nTotal + clsStep - 1) // clsStep
    log("OPTIMIZATION", f"analysis decode: {model_size}x{model_size} square-padded, frame filter segStep={segStep} step={clsStep}")
    log("INFO", f"expected: seg={nSeg} samples, cls={nCls} samples")

    # ─── Memory ───
    log("OPTIMIZATION", f"seg mask window: retaining only 2 most recent 128x128 masks (~128 KiB)")
    pending = len([i for i in range(1, segStep) if i % clsStep == 0])
    mem_kib = pending * 128 * 128 * 3 / 1024
    log("INFO", f"max pending cls frames: {pending} (~{mem_kib:.0f} KiB BGR mats)")

    # ─── Playback ───
    log("OPTIMIZATION", f"playback pacing: sleep + busy-wait last 1ms (period={int(1000/vid['fps'])}ms @ {vid['fps']}fps)")

    result(True, "SUCCESS — analysis + playback completed")

# ─── Run scenarios ───
print(f"\n{C.BOLD}{'=' * 72}{C.RESET}")
print(f"{C.BOLD}  DR2026 Android — Device Lab Simulation{C.RESET}")
print(f"{C.BOLD}{'=' * 72}{C.RESET}")

# Scenario 1: Modern phone, standard video
simulate("Pixel 8 (modern Qualcomm)", "Fundus video 1080p 30s")

# Scenario 2: Samsung with I420 fallback
simulate("Samsung S21 (Exynos 2100)", "Fundus video 1080p 30s")

# Scenario 3: Older Samsung — FPS metadata missing → should FAIL
simulate("Samsung A52 (older Exynos)", "Fundus video 1080p 30s")

# Scenario 4: MediaTek with NV21
simulate("Xiaomi Redmi Note 10 (MediaTek)", "Fundus video 720p 2min")

# Scenario 5: Old phone with slight FPS mismatch (within tolerance)
simulate("Old Samsung J5 (2017, Exynos 7870)", "Fundus video 1080p 30s")

# Scenario 6: 4K video
simulate("Pixel 8 (modern Qualcomm)", "Fundus video 4K 1min")

# Scenario 7: Rotated video
simulate("Pixel 8 (modern Qualcomm)", "Rotated video 90°")

# Scenario 8: 5min video → warning shown but processes
simulate("Pixel 8 (modern Qualcomm)", "Portrait video 5min")

# Scenario 9: 10min video → warning shown but processes (no hard limit!)
simulate("Pixel 8 (modern Qualcomm)", "Long video (10min)")

# Scenario 10: 60fps 4min → warning shown but processes
simulate("Pixel 8 (modern Qualcomm)", "High fps 60fps 4min")

# Scenario 11: VFR video → should FAIL
simulate("Pixel 8 (modern Qualcomm)", "VFR iPhone video")

# Scenario 12: Emulator with software decoder (I420)
simulate("Emulator (software decoder)", "Fundus video 1080p 30s")

# Scenario 13: Max valid fps ratio (seg=1, cls=30 on 30fps) → 29 pending, OK
simulate("Pixel 8 (modern Qualcomm)", "Max fps ratio (seg=1, cls=30)")

# Scenario 14: Invalid fps (seg=30 > cls=5) → should FAIL with SegFpsExceedsClsFps
simulate("Pixel 8 (modern Qualcomm)", "Invalid fps (seg=30, cls=5)")

# Scenario 15: Camera startup jitter → tolerated and logged, processing continues
simulate("Pixel 8 (modern Qualcomm)", "Camera startup jitter")

print(f"\n{C.BOLD}{'=' * 72}{C.RESET}")
print(f"{C.BOLD}  Summary{C.RESET}")
print(f"{C.BOLD}{'=' * 72}{C.RESET}")
print(f""
      f"  {C.GREEN}✓{C.RESET} Modern phones (NV12/NV21): fast path, full speed\n"
      f"  {C.YELLOW}⚠{C.RESET}  Older phones (I420): fallback path, slightly slower but correct\n"
      f"  {C.YELLOW}⚠{C.RESET}  Long videos (>2min): soft warning shown, processing continues\n"
      f"  {C.YELLOW}⚠{C.RESET}  Missing FPS metadata: track/30fps fallback is logged\n"
      f"  {C.RED}✗{C.RESET} Sustained VFR: detected and rejected\n"
      f"  {C.YELLOW}⚠{C.RESET}  Isolated camera timestamp jitter: tolerated and logged\n"
      f"  {C.YELLOW}⚠{C.RESET}  FPS mismatch > 0.5: warning logged; metadata preferred\n"
      f"  {C.RED}✗{C.RESET} seg FPS > cls FPS: rejected (breaks mask interpolation)\n"
      f"  {C.DIM}  Slider coupling: seg and cls FPS spinners keep each other in check\n"
      f"  {C.DIM}  No hard duration limit — memory stays bounded by design.{C.RESET}\n")
