"""Cross-fitted multi-fold real benchmark with incremental fold summaries."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from preproc_experiments.crops import crop_informative_frames
from preproc_experiments.models import find_fold_checkpoint
from preproc_experiments.train import train_seg

from .real_plot import plot_real_tradeoff
from .run_real import (DIRECT_SPECS, _write_json, build_baseline_config,
                       run_real_benchmark)

CROP_COMPLETE_FILENAME = "cross_fit_complete.json"
SUMMARY_METRICS = (
    "seg_macro_iou", "seg_micro_iou", "seg_raw_macro_iou", "seg_raw_micro_iou",
    "pr_auc", "roc_auc", "f1", "acc", "precision", "recall",
    "center_mae", "radius_mae", "params", "cpu_latency_ms",
)


def _model_names(cfg):
    if isinstance(cfg.models, str):
        return tuple(name.strip() for name in cfg.models.split(",") if name.strip())
    return tuple(cfg.models)


def _info_home_folds(split_csv):
    frame = pd.read_csv(split_csv)
    val = frame[frame["split"] == "val"]
    folds = tuple(sorted(int(fold) for fold in val["fold"].unique()))
    if not folds:
        raise ValueError(f"No validation/home folds found in {split_csv}")
    return folds


def _crop_marker_covers(marker, folds):
    if not marker.exists():
        return False
    completion = json.loads(marker.read_text())
    return (completion.get("complete") is True
            and completion.get("allow_fallback") is False
            and set(folds).issubset(set(completion.get("folds", []))))


def _prepare_baseline_assets(cfg, folds, device, log):
    assets_dir = Path(cfg.out_dir) / "baseline_assets"
    model_cfg = build_baseline_config(cfg)
    seg_dir = assets_dir / "models" / "baseline" / "seg"
    for fold in folds:
        checkpoint = seg_dir / f"seg_fold_{fold}.pth"
        if cfg.reuse_existing and checkpoint.exists():
            log(f"Reusing shared baseline segmentation checkpoint {checkpoint}")
            continue
        log(f"=== shared baseline segmentation fold {fold} ===")
        train_seg(
            model_cfg, fold, cfg.ann_csv, cfg.seg_splits_csv, cfg.seg_img_dir,
            seg_dir, mode="normal", epochs=cfg.seg_epochs, patience=cfg.patience,
            amp=cfg.amp, num_workers=cfg.num_workers, device=device,
            seed=cfg.seed, log=log)
    for fold in folds:
        find_fold_checkpoint(seg_dir, "seg_", fold)

    crops_dir = assets_dir / "crops" / "baseline"
    marker = crops_dir / CROP_COMPLETE_FILENAME
    marker_covers = _crop_marker_covers(marker, folds)
    if cfg.reuse_existing and marker_covers:
        log(f"Reusing complete shared cross-fitted crops in {crops_dir}")
    else:
        if marker.exists() and any(crops_dir.rglob("*.png")):
            raise RuntimeError(
                f"Existing crops in {crops_dir} do not cover folds {folds} without fallback; "
                "use a new output directory")
        log(f"Generating shared crops with home-fold models for folds {folds}; no fallback")
        written, skipped = crop_informative_frames(
            model_cfg, seg_dir, cfg.info_split_csv, cfg.info_img_dir, crops_dir,
            swap=False, folds=tuple(folds), batch_size=cfg.batch_size,
            device=device, seed=cfg.seed, log=log, allow_fallback=False)
        _write_json(marker, {"complete": True, "folds": list(folds), "cross_fitted": True,
                             "allow_fallback": False, "written": written, "skipped": skipped})
    _write_json(assets_dir / "preparation.json", {
        "folds": list(folds), "seg_dir": str(seg_dir), "crops_dir": str(crops_dir),
        "cross_fitted": True,
    })
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return assets_dir


def summarize_real_folds(out_dir, rows, folds, models, log=print):
    """Write combined rows and per-model fold mean/std summaries incrementally."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = tuple(int(fold) for fold in folds)
    models = tuple(models)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        if "fold" not in frame:
            raise ValueError("Multi-fold rows require a fold column")
        frame["fold"] = frame["fold"].astype(int)
        duplicates = frame.duplicated(subset=("fold", "name"), keep=False)
        if duplicates.any():
            raise ValueError("Duplicate model results within a fold")
    frame.to_csv(out_dir / "results.csv", index=False)
    _write_json(out_dir / "results.json", frame.to_dict("records"))

    summary_rows = []
    for name in models:
        group = frame[frame["name"] == name] if not frame.empty else frame
        present_folds = set(group["fold"]) if not group.empty else set()
        complete = present_folds == set(folds) and len(group) == len(folds)
        first = group.iloc[0] if not group.empty else {}
        row = {
            "family": first.get("family", ""), "name": name,
            "backbone": first.get("backbone", ""), "img_size": first.get("img_size", ""),
            "head": first.get("head", ""), "strategy": first.get("strategy", ""),
            "folds_completed": len(present_folds), "folds_expected": len(folds),
            "complete": complete,
        }
        for metric in SUMMARY_METRICS:
            if group.empty or metric not in group:
                continue
            values = pd.to_numeric(group[metric], errors="coerce").to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_n"] = int(len(values))
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    complete = bool(summary_rows) and all(row["complete"] for row in summary_rows)
    completed_folds = sorted(set(frame["fold"]).intersection(folds)) if not frame.empty else []
    payload = {
        "requested_folds": list(folds), "completed_folds": completed_folds,
        "complete": complete, "models": summary_rows,
        "aggregation": "unweighted fold mean and sample standard deviation (ddof=1)",
    }
    _write_json(out_dir / "summary.json", payload)

    plot_rows = []
    for row in summary_rows:
        values = [row.get(f"{metric}_mean", np.nan)
                  for metric in ("cpu_latency_ms", "pr_auc", "roc_auc")]
        if np.isfinite(values).all():
            plot_rows.append({
                "family": row["family"], "name": row["name"],
                "cpu_latency_ms": values[0], "pr_auc": values[1], "roc_auc": values[2],
            })
    if plot_rows:
        state = "complete" if complete else "partial"
        plot_real_tradeoff(
            pd.DataFrame(plot_rows), out_dir / "runtime_tradeoff.png",
            title=(f"{len(folds)}-fold mean real-data tradeoff ({state}); "
                   "fold std in summary.csv"))
    log(f"Wrote {out_dir / 'summary.csv'} ({'complete' if complete else 'partial'})")
    return summary, payload


def run_real_folds_benchmark(cfg, log=print):
    """Run selected models over folds with shared cross-fitted baseline assets."""
    if isinstance(cfg.folds, str):
        folds = tuple(int(value.strip()) for value in cfg.folds.split(",") if value.strip())
    else:
        folds = tuple(int(fold) for fold in cfg.folds)
    models = _model_names(cfg)
    if not folds or len(set(folds)) != len(folds) or any(fold < 0 for fold in folds):
        raise ValueError("Multi-fold comparison requires unique, non-negative folds")
    if len(set(models)) != len(models):
        raise ValueError("Multi-fold comparison requires unique model names")
    unknown = set(models) - ({"baseline"} | set(DIRECT_SPECS))
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    if not models:
        raise ValueError("At least one model must be selected")

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "config.json", asdict(cfg))
    requested = torch.device(cfg.train_device)
    if requested.type == "cuda" and not torch.cuda.is_available():
        log("CUDA was requested but is unavailable; using CPU for training as a fallback")
        device = torch.device("cpu")
    else:
        device = requested

    assets_dir = None
    if "baseline" in models:
        asset_folds = _info_home_folds(cfg.info_split_csv)
        log(f"Outer comparison folds {folds}; shared baseline home folds {asset_folds}")
        assets_dir = _prepare_baseline_assets(cfg, asset_folds, device, log)

    rows = []
    statuses = []
    payload = {"complete": False}
    for fold in folds:
        fold_dir = out_dir / f"fold_{fold}"
        fold_cfg = replace(
            cfg, fold=fold, folds=(), models=models, out_dir=str(fold_dir),
            baseline_assets_dir=str(assets_dir) if assets_dir is not None else "")
        log(f"=== comparison fold {fold} ===")
        fold_frame = run_real_benchmark(fold_cfg, log=log)
        fold_rows = fold_frame.to_dict("records")
        for row in fold_rows:
            row["fold"] = fold
        rows.extend(fold_rows)
        present = set(fold_frame["name"])
        statuses.append({
            "fold": fold, "completed_models": [name for name in models if name in present],
            "missing_models": [name for name in models if name not in present],
        })
        _write_json(out_dir / "status.json", {"folds": statuses})
        _, payload = summarize_real_folds(out_dir, rows, folds, models, log=log)

    if not payload["complete"]:
        raise RuntimeError(
            f"Multi-fold comparison is incomplete; inspect {out_dir / 'status.json'} "
            "and resume with --reuse-existing")
    return pd.DataFrame(rows)
