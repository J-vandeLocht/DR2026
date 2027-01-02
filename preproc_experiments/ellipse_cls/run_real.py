r"""Real-data benchmark with GPU training and CPU-only evaluation/timing.

Default full run on an A40:
    python -u -m preproc_experiments.ellipse_cls.run_real \
      --out-dir preproc_experiments/results/ellipse_real --fold 0 \
      --train-device cuda --amp --cpu-threads 16 --num-workers 8

Cross-fitted multi-fold comparison with per-fold results and mean/std summaries:
    python -u -m preproc_experiments.ellipse_cls.run_real \
      --out-dir preproc_experiments/results/ellipse_real_5fold \
      --folds 0,1,2,3,4 --models baseline,moments_b0_128,early_roi_b0_128 \
      --train-device cuda --amp --reuse-existing

Quick path check (metrics are not comparable when --max-* limits are used):
    python -u -m preproc_experiments.ellipse_cls.run_real \
      --models baseline,early_roi_b0_128 --geometry-epochs 1 \
      --classifier-epochs 1 --seg-epochs 1 --baseline-cls-epochs 1 \
      --max-train-ellipse 32 --max-train-cls 128 \
      --max-val-ellipse 16 --max-val-cls 128 --timing-iters 2 --no-amp

The baseline is exactly UNet-B0@128 + CC/ellipse crop + EfficientNet-B0@128.
Direct models train on the separate real ellipse and classification fold datasets;
no pseudo-groundtruth is generated. Final metrics and all runtime measurements use
CPU models. Timing includes preprocessing and post-processing but excludes disk I/O.
"""

import argparse
import json
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision

from preproc_experiments.configs import PreprocConfig
from preproc_experiments.crops import crop_informative_frames
from preproc_experiments.data import load_info_fold, load_seg_fold
from preproc_experiments.evaluate import evaluate_cls, evaluate_seg
from preproc_experiments.models import (find_fold_checkpoint, load_cls_model,
                                        load_seg_model)
from preproc_experiments.train import train_cls, train_seg

from .configs import DirectConfig
from .metrics import classification_metrics
from .models import load_direct_checkpoint
from .real_data import (ClassificationFrameDataset, EllipseFrameDataset,
                        evaluate_real_direct, load_timing_frames,
                        measure_baseline_cpu, measure_direct_cpu)
from .real_plot import plot_real_tradeoff
from .real_train import save_direct_real_checkpoint, train_direct_real

DIRECT_SPECS = {
    "moments_b0_128": ("efficientnet-b0", 128, "moments"),
    "moments_b0_256": ("efficientnet-b0", 256, "moments"),
    "moments_roi_b0_128": ("efficientnet-b0", 128, "moments_roi"),
    "moments_roi_b0_256": ("efficientnet-b0", 256, "moments_roi"),
    "early_roi_b0_128": ("efficientnet-b0", 128, "moments_roi_early"),
    "early_roi_b0_256": ("efficientnet-b0", 256, "moments_roi_early"),
    "early_roi_b1_256": ("efficientnet-b1", 256, "moments_roi_early"),
    "early_roi_b2_256": ("efficientnet-b2", 256, "moments_roi_early"),
    "early_roi_b1_384": ("efficientnet-b1", 384, "moments_roi_early"),
    "early_roi_b2_384": ("efficientnet-b2", 384, "moments_roi_early"),
}
DEFAULT_MODELS = (
    "baseline", "moments_b0_128", "moments_b0_256", "moments_roi_b0_256",
    "early_roi_b0_128", "early_roi_b0_256", "early_roi_b1_256",
    "early_roi_b2_256", "early_roi_b2_384",
)


@dataclass
class RealBenchmarkConfig:
    out_dir: str = "preproc_experiments/results/ellipse_real"
    fold: int = 0
    folds: tuple = field(default_factory=tuple)
    baseline_assets_dir: str = ""
    models: tuple = field(default_factory=lambda: DEFAULT_MODELS)
    ann_csv: str = "cropping/annotations_cropping_2025.csv"
    seg_splits_csv: str = "cropping/split_cropping_5fold_paxos2025_from_q5v3.csv"
    seg_img_dir: str = "cropping/frames_to_annotate_larger"
    info_split_csv: str = "informative_frames/split_info_5fold_paxos2025_from_q5v3.csv"
    info_img_dir: str = "data/informative_frames/frames_raw_extract"
    seed: int = 42
    train_device: str = "cuda"
    cpu_threads: int = 16
    cv2_threads: int = 1
    num_workers: int = 8
    eval_workers: int = 8
    batch_size: int = 32
    eval_batch_size: int = 64
    geometry_epochs: int = 40
    classifier_epochs: int = 30
    seg_epochs: int = 50
    baseline_cls_epochs: int = 10
    patience: int = 8
    lr: float = 5e-4
    classifier_backbone_lr: float = 1e-4
    baseline_lr: float = 1e-4
    amp: bool = True
    pretrained: bool = True
    clahe: bool = True
    eval_size: int = 768
    timing_frames: int = 16
    timing_warmup: int = 3
    timing_iters: int = 20
    max_train_ellipse: int = 0
    max_train_cls: int = 0
    max_val_ellipse: int = 0
    max_val_cls: int = 0
    reuse_existing: bool = False


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=_json_default) + "\n")


def build_direct_config(name, cfg):
    if name not in DIRECT_SPECS:
        raise ValueError(f"Unknown direct model {name!r}; choose from {sorted(DIRECT_SPECS)}")
    backbone, img_size, head = DIRECT_SPECS[name]
    batch_size = cfg.batch_size if img_size <= 256 else max(1, cfg.batch_size // 2)
    return DirectConfig(
        name=name, backbone=backbone, img_size=img_size, eval_size=cfg.eval_size,
        head=head, spatial_level=3, pretrained=cfg.pretrained,
        epochs=cfg.classifier_epochs, staged_epochs=cfg.geometry_epochs,
        staged_order="ellipse_first", batch_size=batch_size, lr=cfg.lr,
        backbone_lr=0.0, classifier_backbone_lr=cfg.classifier_backbone_lr,
        classifier_geometric_augmentation=False, weight_decay=1e-4,
        iou_temperature=0.02, iou_size=64, patience=cfg.patience,
        detach_ellipse=True,
    )


def build_baseline_config(cfg):
    return PreprocConfig(
        name="baseline_unet_b0_128_plus_cls_b0_128",
        seg_arch="unet", seg_backbone="efficientnet-b0", seg_img_size=128,
        cls_arch="efficientnet", cls_backbone="efficientnet-b0", cls_img_size=128,
        pretrained=cfg.pretrained, epochs=cfg.seg_epochs,
        cls_epochs=cfg.baseline_cls_epochs, batch_size=cfg.batch_size,
        cls_batch_size=cfg.batch_size, lr=cfg.baseline_lr,
        patience=cfg.patience, mode="normal",
    )


def _limited(df, limit, seed):
    if limit <= 0 or len(df) <= limit:
        return df.reset_index(drop=True)
    return df.sample(n=limit, random_state=seed).sort_index().reset_index(drop=True)


def load_real_tasks(cfg, log=print):
    ellipse_train_df, ellipse_val_df = load_seg_fold(
        cfg.ann_csv, cfg.seg_splits_csv, cfg.fold)
    cls_train_df = load_info_fold(cfg.info_split_csv, cfg.fold, "train")
    cls_val_df = load_info_fold(cfg.info_split_csv, cfg.fold, "val")
    ellipse_train_df = _limited(ellipse_train_df, cfg.max_train_ellipse, cfg.seed)
    ellipse_val_df = _limited(ellipse_val_df, cfg.max_val_ellipse, cfg.seed + 1)
    cls_train_df = _limited(cls_train_df, cfg.max_train_cls, cfg.seed + 2)
    cls_val_df = _limited(cls_val_df, cfg.max_val_cls, cfg.seed + 3)
    tasks = {
        "ellipse_train": EllipseFrameDataset(
            ellipse_train_df, cfg.seg_img_dir, seed=cfg.seed, geometric=True),
        "ellipse_val": EllipseFrameDataset(
            ellipse_val_df, cfg.seg_img_dir, seed=cfg.seed + 1, geometric=False),
        "cls_train": ClassificationFrameDataset(
            cls_train_df, cfg.info_img_dir, seed=cfg.seed + 2, clahe=cfg.clahe),
        "cls_val": ClassificationFrameDataset(
            cls_val_df, cfg.info_img_dir, seed=cfg.seed + 3, clahe=cfg.clahe),
    }
    for name, dataset in tasks.items():
        if not len(dataset):
            raise RuntimeError(f"Real fold dataset {name} is empty; check paths, fold, and limits")
    for name in ("cls_train", "cls_val"):
        if len(np.unique(tasks[name].labels)) < 2:
            raise RuntimeError(f"Real fold dataset {name} must contain both classes")
    log(f"fold {cfg.fold}: ellipse train/val={len(tasks['ellipse_train'])}/{len(tasks['ellipse_val'])}; "
        f"cls train/val={len(tasks['cls_train'])}/{len(tasks['cls_val'])}")
    return tasks


def _cost_fields(cost):
    return {
        "params": int(cost["params"]),
        "cpu_latency_ms": float(cost["latency_ms"]),
        "timing_frames": int(cost["timing_frames"]),
        "timing_iterations": int(cost["timing_iterations"]),
        "timing_warmup": int(cost["timing_warmup"]),
        "timing_device": "cpu", "timing_clahe": cost.get("clahe"),
    }


def _train_baseline(cfg, device, log):
    out_dir = Path(cfg.out_dir)
    assets_dir = Path(cfg.baseline_assets_dir) if cfg.baseline_assets_dir else None
    asset_root = assets_dir if assets_dir is not None else out_dir
    model_cfg = build_baseline_config(cfg)
    seg_dir = asset_root / "models" / "baseline" / "seg"
    cls_dir = out_dir / "models" / "baseline" / "cls"
    crops_dir = asset_root / "crops" / "baseline"
    seg_checkpoint = seg_dir / f"seg_fold_{cfg.fold}.pth"
    cls_checkpoint = cls_dir / f"cls_fold_{cfg.fold}.pth"
    seg_info = None
    cls_info = None
    if assets_dir is not None:
        if not seg_checkpoint.exists():
            raise RuntimeError(f"Shared baseline assets are missing {seg_checkpoint}")
        log(f"Reusing shared baseline segmentation checkpoint {seg_checkpoint}")
    elif cfg.reuse_existing and seg_checkpoint.exists():
        log(f"Reusing baseline segmentation checkpoint {seg_checkpoint}")
    else:
        seg_info = train_seg(
            model_cfg, cfg.fold, cfg.ann_csv, cfg.seg_splits_csv, cfg.seg_img_dir,
            seg_dir, mode="normal", epochs=cfg.seg_epochs, patience=cfg.patience,
            amp=cfg.amp, num_workers=cfg.num_workers, device=device,
            seed=cfg.seed, log=log)
    cc_dir = crops_dir / "cc_ellipse"
    crops_exist = cc_dir.exists() and any(cc_dir.rglob("*.png"))
    if assets_dir is not None:
        marker = crops_dir / "cross_fit_complete.json"
        if not marker.exists():
            raise RuntimeError(f"Shared baseline crops are incomplete; missing {marker}")
        completion = json.loads(marker.read_text())
        if (not completion.get("complete") or completion.get("allow_fallback") is not False
                or cfg.fold not in completion.get("folds", [])):
            raise RuntimeError(f"Shared baseline crops do not cover fold {cfg.fold} without fallback: {marker}")
        log(f"Reusing shared cross-fitted baseline crops in {cc_dir}")
    elif not (cfg.reuse_existing and crops_exist):
        crop_informative_frames(
            model_cfg, seg_dir, cfg.info_split_csv, cfg.info_img_dir, crops_dir,
            swap=False, folds=(cfg.fold,), batch_size=cfg.batch_size,
            device=device, seed=cfg.seed, log=log)
    else:
        log(f"Reusing baseline crops in {cc_dir}")
    if cfg.reuse_existing and cls_checkpoint.exists():
        log(f"Reusing baseline classifier checkpoint {cls_checkpoint}")
    else:
        cls_info = train_cls(
            model_cfg, cfg.fold, cfg.info_split_csv, str(cc_dir), str(cc_dir), cls_dir,
            epochs=cfg.baseline_cls_epochs, patience=cfg.patience, amp=cfg.amp,
            num_workers=cfg.num_workers, device=device, seed=cfg.seed, log=log)
    metadata = {"seg": seg_info, "cls": cls_info, "config": model_cfg.to_dict()}
    _write_json(out_dir / "models" / "baseline" / "training.json", metadata)
    return {"config": model_cfg, "seg_dir": seg_dir, "cls_dir": cls_dir,
            "crops_dir": crops_dir, "seg_info": seg_info, "cls_info": cls_info}


def _evaluate_baseline(cfg, trained, tasks, log):
    cpu = torch.device("cpu")
    model_cfg = trained["config"]
    out_dir = Path(cfg.out_dir)
    seg_summary = evaluate_seg(
        model_cfg, trained["seg_dir"], cfg.ann_csv, cfg.seg_splits_csv, cfg.seg_img_dir,
        out_dir / "eval" / "baseline" / "seg", folds=(cfg.fold,),
        batch_size=cfg.eval_batch_size, num_workers=cfg.eval_workers, device=cpu, log=log)
    eval_split = pd.read_csv(cfg.info_split_csv)
    eval_split = eval_split[(eval_split["fold"] == cfg.fold) &
                            (eval_split["split"] == "val")].reset_index(drop=True)
    eval_split_csv = out_dir / "eval" / "baseline" / "val_info_split.csv"
    eval_split_csv.parent.mkdir(parents=True, exist_ok=True)
    eval_split.to_csv(eval_split_csv, index=False)
    eval_crops_dir = out_dir / "crops" / "baseline_cpu_eval"
    eval_cc_dir = eval_crops_dir / "cc_ellipse"
    if not (cfg.reuse_existing and eval_cc_dir.exists() and any(eval_cc_dir.rglob("*.png"))):
        crop_informative_frames(
            model_cfg, trained["seg_dir"], str(eval_split_csv), cfg.info_img_dir,
            eval_crops_dir, swap=False, folds=(cfg.fold,),
            batch_size=cfg.eval_batch_size, device=cpu, seed=cfg.seed, log=log)
    else:
        log(f"Reusing CPU evaluation crops in {eval_cc_dir}")
    cls_summary = evaluate_cls(
        model_cfg, trained["cls_dir"], cfg.info_split_csv,
        str(eval_cc_dir), out_dir / "eval" / "baseline" / "cls",
        folds=(cfg.fold,), batch_size=cfg.eval_batch_size,
        num_workers=cfg.eval_workers, device=cpu, log=log)
    seg_per_image = pd.read_csv(out_dir / "eval" / "baseline" / "seg" / "per_image_metrics.csv")
    cls_per_image = pd.read_csv(out_dir / "eval" / "baseline" / "cls" / "per_image_metrics.csv")
    seg_row = seg_summary.iloc[0]
    cls_row = cls_summary.iloc[0]
    cls_metrics = classification_metrics(
        cls_per_image["label"].to_numpy(), cls_per_image["prob"].to_numpy())
    seg_checkpoint = find_fold_checkpoint(trained["seg_dir"], "seg_", cfg.fold)
    cls_checkpoint = find_fold_checkpoint(trained["cls_dir"], "cls_", cfg.fold)
    seg_model = load_seg_model(seg_checkpoint, cpu, cfg=model_cfg)
    cls_model = load_cls_model(cls_checkpoint, cpu, cfg=model_cfg)
    frames = load_timing_frames(tasks["cls_val"], cfg.timing_frames)
    cost = measure_baseline_cpu(
        seg_model, cls_model, model_cfg, frames,
        warmup=cfg.timing_warmup, iters=cfg.timing_iters)
    row = {
        "family": "two_stage", "name": "baseline",
        "backbone": "efficientnet-b0", "img_size": 128,
        "head": "unet_plus_cls", "strategy": "two_stage",
        "seg_macro_iou": float(seg_per_image["iou_cc_ellipse"].mean()),
        "seg_micro_iou": float(seg_row["micro_iou_cc_ellipse"]),
        "seg_raw_macro_iou": float(seg_per_image["iou_raw"].mean()),
        "seg_raw_micro_iou": float(seg_row["micro_iou_raw"]),
        "pr_auc": cls_metrics["pr_auc"], "roc_auc": cls_metrics["roc_auc"],
        "f1": cls_metrics["f1"], "acc": cls_metrics["acc"],
        "precision": cls_metrics["precision"], "recall": cls_metrics["recall"],
        "ellipse_n_images": int(seg_row["n_images"]),
        "cls_n_images": int(cls_row["n_images"]),
        "seg_best_epoch": trained["seg_info"]["best_epoch"] if trained["seg_info"] else None,
        "best_epoch": trained["cls_info"]["best_epoch"] if trained["cls_info"] else None,
        "checkpoint": str(cls_checkpoint),
        "config_json": json.dumps(model_cfg.to_dict(), sort_keys=True),
    }
    row.update(_cost_fields(cost))
    return row


def _run_baseline(cfg, tasks, device, log):
    trained = _train_baseline(cfg, device, log)
    row = _evaluate_baseline(cfg, trained, tasks, log)
    del trained
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def _evaluate_direct(cfg, checkpoint, tasks, log):
    cpu = torch.device("cpu")
    model, saved = load_direct_checkpoint(checkpoint, cpu)
    model_cfg = model.config
    metrics, details = evaluate_real_direct(
        model, tasks["ellipse_val"], tasks["cls_val"], model_cfg, cpu,
        batch_size=cfg.eval_batch_size, num_workers=cfg.eval_workers, details=True)
    eval_dir = Path(cfg.out_dir) / "eval" / model_cfg.name
    eval_dir.mkdir(parents=True, exist_ok=True)
    ellipse_rows = []
    targets = tasks["ellipse_val"].ellipses
    for index, filename in enumerate(details["ellipse"]["filenames"]):
        row = {"filename": filename, "iou": details["ellipse"]["ious"][index]}
        for column, value in zip(("cx", "cy", "rx", "ry"), details["ellipse"]["ellipses"][index]):
            row[f"pred_{column}"] = float(value)
        for column, value in zip(("cx", "cy", "rx", "ry"), targets[index]):
            row[f"target_{column}"] = float(value)
        ellipse_rows.append(row)
    pd.DataFrame(ellipse_rows).to_csv(eval_dir / "ellipse_per_image.csv", index=False)
    cls_rows = []
    for filename, label, probability in zip(
            details["cls"]["filenames"], details["cls"]["labels"],
            details["cls"]["probabilities"]):
        cls_rows.append({"filename": filename, "label": int(label),
                         "probability": float(probability), "pred": int(probability > 0.5)})
    pd.DataFrame(cls_rows).to_csv(eval_dir / "classification_per_image.csv", index=False)
    frames = load_timing_frames(tasks["cls_val"], cfg.timing_frames)
    cost = measure_direct_cpu(
        model, model_cfg, frames, warmup=cfg.timing_warmup, iters=cfg.timing_iters,
        clahe=cfg.clahe)
    row = {
        "family": "direct", "name": model_cfg.name,
        "backbone": model_cfg.backbone, "img_size": model_cfg.img_size,
        "head": model_cfg.head, "strategy": saved.get("strategy", "staged"),
        "seg_macro_iou": metrics["macro_iou"], "seg_micro_iou": metrics["micro_iou"],
        "center_mae": metrics["center_mae"], "radius_mae": metrics["radius_mae"],
        "pr_auc": metrics["pr_auc"], "roc_auc": metrics["roc_auc"],
        "f1": metrics["f1"], "acc": metrics["acc"],
        "precision": metrics["precision"], "recall": metrics["recall"],
        "ellipse_n_images": metrics["ellipse_n_images"],
        "cls_n_images": metrics["cls_n_images"],
        "best_epoch": saved.get("best_epoch"),
        "pretrain_best_epoch": saved.get("pretrain_best_epoch"),
        "checkpoint": str(checkpoint),
        "config_json": json.dumps(model_cfg.to_dict(), sort_keys=True),
    }
    row.update(_cost_fields(cost))
    log(f"{model_cfg.name} CPU eval: IoU {metrics['macro_iou']:.4f} | "
        f"PR-AUC {metrics['pr_auc']:.4f} | ROC-AUC {metrics['roc_auc']:.4f} | "
        f"{cost['latency_ms']:.2f} ms/frame")
    return row


def _run_direct(cfg, name, tasks, device, log):
    model_cfg = build_direct_config(name, cfg)
    model_dir = Path(cfg.out_dir) / "models" / name
    checkpoint = model_dir / f"direct_fold_{cfg.fold}.pt"
    if cfg.reuse_existing and checkpoint.exists():
        log(f"Reusing direct checkpoint {checkpoint}")
    else:
        _write_json(model_dir / "resolved_config.json", model_cfg.to_dict())
        result = train_direct_real(
            model_cfg, tasks, device, seed=cfg.seed, num_workers=cfg.num_workers,
            eval_batch_size=cfg.eval_batch_size, eval_workers=cfg.eval_workers,
            amp=cfg.amp, log=log)
        save_direct_real_checkpoint(result, checkpoint, cfg.fold)
        _write_json(model_dir / "history.json", result["history"])
        del result
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return _evaluate_direct(cfg, checkpoint, tasks, log)


def run_real_benchmark(cfg, log=print):
    """Run the selected one-fold models and write incremental metrics and plots."""
    if isinstance(cfg.models, str):
        cfg.models = tuple(name.strip() for name in cfg.models.split(",") if name.strip())
    unknown = set(cfg.models) - ({"baseline"} | set(DIRECT_SPECS))
    if unknown:
        raise ValueError(f"Unknown models {sorted(unknown)}; available: {['baseline'] + sorted(DIRECT_SPECS)}")
    if not cfg.models:
        raise ValueError("At least one model must be selected")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    requested = torch.device(cfg.train_device)
    if requested.type == "cuda" and not torch.cuda.is_available():
        log("CUDA was requested but is unavailable; using CPU for training as a fallback")
        device = torch.device("cpu")
    else:
        device = requested
    torch.set_num_threads(cfg.cpu_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    cv2.setNumThreads(cfg.cv2_threads)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    _write_json(out_dir / "config.json", asdict(cfg))
    environment = {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "numpy": np.__version__, "opencv": cv2.__version__,
        "pandas": pd.__version__, "train_device": str(device),
        "eval_device": "cpu", "cpu_threads": cfg.cpu_threads,
        "cv2_threads": cfg.cv2_threads,
    }
    if device.type == "cuda":
        environment["gpu"] = torch.cuda.get_device_name(device)
    _write_json(out_dir / "environment.json", environment)
    tasks = load_real_tasks(cfg, log=log)
    rows = []
    errors = []

    def record(row):
        rows.append(row)
        frame = pd.DataFrame(rows)
        frame.to_csv(out_dir / "results.csv", index=False)
        _write_json(out_dir / "results.json", rows)
        plot_real_tradeoff(frame, out_dir / "runtime_tradeoff.png")
        log(f"Wrote {out_dir / 'results.csv'} and runtime_tradeoff.png ({len(rows)} models)")

    for name in cfg.models:
        log(f"=== {name} ===")
        try:
            if name == "baseline":
                row = _run_baseline(cfg, tasks, device, log)
            else:
                row = _run_direct(cfg, name, tasks, device, log)
        except RuntimeError as error:
            message = f"{name}: {error}"
            errors.append(message)
            _write_json(out_dir / "errors.json", errors)
            log(f"WARNING: {message}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        record(row)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if not rows:
        raise RuntimeError(f"No models completed successfully: {errors}")
    return pd.DataFrame(rows)


def parse_args(argv=None):
    defaults = RealBenchmarkConfig()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=defaults.out_dir)
    parser.add_argument("--fold", type=int, default=defaults.fold)
    parser.add_argument("--folds", default="",
                        help="Comma-separated folds for a cross-fitted multi-fold comparison")
    parser.add_argument("--baseline-assets-dir", default=defaults.baseline_assets_dir,
                        help=argparse.SUPPRESS)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS),
                        help=f"Comma-separated subset of baseline,{','.join(DIRECT_SPECS)}")
    parser.add_argument("--ann-csv", default=defaults.ann_csv)
    parser.add_argument("--seg-splits-csv", default=defaults.seg_splits_csv)
    parser.add_argument("--seg-img-dir", default=defaults.seg_img_dir)
    parser.add_argument("--info-split-csv", default=defaults.info_split_csv)
    parser.add_argument("--info-img-dir", default=defaults.info_img_dir)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--train-device", default=defaults.train_device)
    parser.add_argument("--cpu-threads", type=int, default=defaults.cpu_threads)
    parser.add_argument("--cv2-threads", type=int, default=defaults.cv2_threads)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--eval-workers", type=int, default=defaults.eval_workers)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--eval-batch-size", type=int, default=defaults.eval_batch_size)
    parser.add_argument("--geometry-epochs", type=int, default=defaults.geometry_epochs)
    parser.add_argument("--classifier-epochs", type=int, default=defaults.classifier_epochs)
    parser.add_argument("--seg-epochs", type=int, default=defaults.seg_epochs)
    parser.add_argument("--baseline-cls-epochs", type=int, default=defaults.baseline_cls_epochs)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--classifier-backbone-lr", type=float,
                        default=defaults.classifier_backbone_lr)
    parser.add_argument("--baseline-lr", type=float, default=defaults.baseline_lr)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=defaults.amp)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction,
                        default=defaults.pretrained)
    parser.add_argument("--clahe", action=argparse.BooleanOptionalAction, default=defaults.clahe,
                        help="CLAHE for direct models; the existing baseline always retains its CLAHE transform")
    parser.add_argument("--eval-size", type=int, default=defaults.eval_size)
    parser.add_argument("--timing-frames", type=int, default=defaults.timing_frames)
    parser.add_argument("--timing-warmup", type=int, default=defaults.timing_warmup)
    parser.add_argument("--timing-iters", type=int, default=defaults.timing_iters)
    parser.add_argument("--max-train-ellipse", type=int, default=defaults.max_train_ellipse)
    parser.add_argument("--max-train-cls", type=int, default=defaults.max_train_cls)
    parser.add_argument("--max-val-ellipse", type=int, default=defaults.max_val_ellipse)
    parser.add_argument("--max-val-cls", type=int, default=defaults.max_val_cls)
    parser.add_argument("--reuse-existing", action=argparse.BooleanOptionalAction,
                        default=defaults.reuse_existing)
    return parser.parse_args(argv)


def config_from_args(argv=None):
    cfg = RealBenchmarkConfig(**vars(parse_args(argv)))
    if isinstance(cfg.folds, str):
        cfg.folds = tuple(int(value.strip()) for value in cfg.folds.split(",") if value.strip())
    if len(set(cfg.folds)) != len(cfg.folds) or any(fold < 0 for fold in cfg.folds):
        raise ValueError("--folds must contain unique, non-negative fold indices")
    return cfg


def main(argv=None):
    cfg = config_from_args(argv)
    if cfg.folds:
        from .real_5fold import run_real_folds_benchmark
        return run_real_folds_benchmark(cfg)
    return run_real_benchmark(cfg)


if __name__ == "__main__":
    main()
