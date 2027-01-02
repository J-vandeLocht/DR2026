"""Reproducible CPU benchmark entry point.

Run from the repository root:
    python -m preproc_experiments.ellipse_cls.run --preset smoke --output-dir tmp/ellipse_smoke

A JSON config can replace the preset with ``data``, ``baseline``, ``direct``,
``seed``, and ``evaluate_test`` keys. ``direct`` is a list of DirectConfig objects.
"""

import argparse
import json
import os
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision

from .configs import BaselineConfig, DataConfig, DirectConfig
from .engine import (evaluate_baseline, evaluate_direct, measure_baseline_cost,
                     measure_direct_cost, train_baseline, train_direct)
from .geometry import render_ellipse
from .synthetic import generate_splits


def smoke_config():
    data = DataConfig(train_samples=128, val_samples=64, test_samples=64, seed=42)
    baseline = BaselineConfig(seg_epochs=2, cls_epochs=2, batch_size=16, patience=0)
    direct = [DirectConfig(name="smoke_direct", epochs=2, batch_size=16, patience=0)]
    return {"data": data, "baseline": baseline, "direct": direct,
            "seed": 42, "evaluate_test": True}


def _dataclass(instance, values):
    if values is None:
        return instance
    known = {field for field in instance.__dataclass_fields__}
    for key, value in values.items():
        if key in known:
            setattr(instance, key, value)
    return instance


def load_config(path=None, preset="smoke"):
    if path is None:
        if preset != "smoke":
            raise ValueError(f"Unknown preset {preset!r}")
        return smoke_config()
    raw = json.loads(Path(path).read_text())
    data = _dataclass(DataConfig(), raw.get("data"))
    baseline = None if "baseline" in raw and raw["baseline"] is None else _dataclass(
        BaselineConfig(), raw.get("baseline"))
    direct = [_dataclass(DirectConfig(), values) for values in raw.get("direct", [])]
    return {"data": data, "baseline": baseline, "direct": direct,
            "seed": int(raw.get("seed", data.seed)),
            "evaluate_test": bool(raw.get("evaluate_test", False))}


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=_json_default) + "\n")


def _common_metrics(family, metrics):
    if family == "direct":
        ellipse_macro = metrics["macro_iou"]
        ellipse_micro = metrics["micro_iou"]
    else:
        ellipse_macro = metrics["seg_macro_iou"]
        ellipse_micro = metrics["seg_micro_iou"]
    return {
        "ellipse_macro_iou": ellipse_macro,
        "ellipse_micro_iou": ellipse_micro,
        "pr_auc": metrics["pr_auc"],
        "roc_auc": metrics["roc_auc"],
        "f1": metrics["f1"],
        "acc": metrics["acc"],
    }


def save_synthetic_panel(dataset, path):
    indices = np.linspace(0, len(dataset) - 1, 4, dtype=int)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for column, index in enumerate(indices):
        image = dataset.images[index].copy()
        ellipse = dataset.ellipses[index]
        size = image.shape[0]
        target = render_ellipse(ellipse, size)
        axes[0, column].imshow(image)
        axes[0, column].set_title(f"label={dataset.labels[index]}")
        axes[1, column].imshow(image)
        axes[1, column].contour(target, levels=[0.5], colors=["lime"], linewidths=1)
        axes[1, column].set_title("ellipse target")
        for row in range(2):
            axes[row, column].axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _save_direct_checkpoint(result, path):
    torch.save({
        "model_state": result["model"].state_dict(),
        "criterion_state": result["criterion"].state_dict(),
        "config": result["config"].to_dict(),
        "history": result["history"],
        "best_epoch": result["best_epoch"],
        "pretrain_best_epoch": result.get("pretrain_best_epoch"),
        "strategy": result.get("strategy", "joint"),
        "frozen_iou": result.get("frozen_iou"),
        "frozen_pr_auc": result.get("frozen_pr_auc"),
        "ellipse_train_samples": result.get("ellipse_train_samples", 0),
        "val_metrics": result["val_metrics"],
    }, path)


def _save_baseline_checkpoint(result, path):
    torch.save({
        "seg_state": result["seg_model"].state_dict(),
        "cls_state": result["cls_model"].state_dict(),
        "config": result["config"].to_dict(),
        "seg_history": result["seg_history"],
        "cls_history": result["cls_history"],
        "cross_fit_history": result["cross_fit_history"],
        "seg_best_epoch": result["seg_best_epoch"],
        "cls_best_epoch": result["cls_best_epoch"],
        "val_metrics": result["val_metrics"],
    }, path)


def run_benchmark(config, output_dir, device=torch.device("cpu"), log=print):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_config = config["data"]
    seed = config["seed"]
    evaluate_test = config["evaluate_test"]
    _write_json(output_dir / "config.json", {
        "data": data_config.__dict__,
        "baseline": config["baseline"].to_dict() if config["baseline"] is not None else None,
        "direct": [item.to_dict() for item in config["direct"]],
        "seed": seed, "evaluate_test": evaluate_test,
    })
    _write_json(output_dir / "environment.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "numpy": np.__version__, "opencv": cv2.__version__,
        "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "threads": torch.get_num_threads(), "device": str(device),
    })
    splits = generate_splits(data_config)
    save_synthetic_panel(splits["train"], output_dir / "synthetic_examples.png")
    log(f"Generated {len(splits['train'])} train / {len(splits['val'])} val / "
        f"{len(splits['test'])} test synthetic frames")
    if data_config.ellipse_train_samples:
        log(f"Disjoint supervision: {data_config.ellipse_train_samples} ellipse-only / "
            f"{len(splits['train']) - data_config.ellipse_train_samples} classification-only training frames")
    rows = []

    def record(row):
        rows.append(row)
        pd.DataFrame(rows).to_csv(output_dir / "results.csv", index=False)
        _write_json(output_dir / "results.json", rows)

    baseline = config["baseline"]
    if baseline is not None:
        result = train_baseline(baseline, splits, device, seed=seed, log=log,
                                ellipse_train_samples=data_config.ellipse_train_samples)
        val_metrics = result["val_metrics"]
        row = {"family": "two_stage", "name": baseline.name,
               "best_epoch": result["cls_best_epoch"], "config": baseline.to_dict(),
               "ellipse_train_samples": data_config.ellipse_train_samples}
        row.update({f"val_{key}": value for key, value in _common_metrics("two_stage", val_metrics).items()})
        row.update({f"val_{key}": value for key, value in val_metrics.items()
                    if key.startswith("seg_raw")})
        if evaluate_test:
            test_metrics, details = evaluate_baseline(result, splits["test"], device, details=True)
            row.update({f"test_{key}": value for key, value in _common_metrics("two_stage", test_metrics).items()})
            np.savez(output_dir / "baseline_test_predictions.npz",
                     probabilities=details["probabilities"], labels=details["labels"])
        cost = measure_baseline_cost(result, splits["val"], torch.device("cpu"))
        row.update(cost)
        _save_baseline_checkpoint(result, output_dir / "two_stage.pt")
        record(row)
        log(f"Two-stage baseline: val IoU {row['val_ellipse_macro_iou']:.4f}, "
            f"val PR-AUC {row['val_pr_auc']:.4f}, CPU {cost['latency_ms']:.2f} ms/frame")
        del result

    for direct_config in config["direct"]:
        result = train_direct(direct_config, splits, device, seed=seed, log=log,
                              ellipse_train_samples=data_config.ellipse_train_samples)
        val_metrics = result["val_metrics"]
        row = {"family": "direct", "name": direct_config.name,
               "best_epoch": result["best_epoch"],
               "strategy": result.get("strategy", "joint"),
               "config": direct_config.to_dict(),
               "ellipse_train_samples": data_config.ellipse_train_samples}
        row.update({f"val_{key}": value for key, value in _common_metrics("direct", val_metrics).items()})
        if evaluate_test:
            test_metrics, details = evaluate_direct(result["model"], splits["test"], direct_config,
                                                    device, details=True)
            row.update({f"test_{key}": value for key, value in _common_metrics("direct", test_metrics).items()})
            np.savez(output_dir / f"{direct_config.name}_test_predictions.npz",
                     probabilities=details["probabilities"], labels=details["labels"],
                     ellipses=details["ellipses"])
        cost = measure_direct_cost(result["model"], direct_config, torch.device("cpu"))
        row.update(cost)
        _save_direct_checkpoint(result, output_dir / f"{direct_config.name}.pt")
        _write_json(output_dir / f"{direct_config.name}_history.json", result["history"])
        record(row)
        log(f"{direct_config.name}: val IoU {row['val_ellipse_macro_iou']:.4f}, "
            f"val PR-AUC {row['val_pr_auc']:.4f}, CPU {cost['latency_ms']:.2f} ms/frame")
        del result
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", help="JSON benchmark configuration")
    parser.add_argument("--preset", default="smoke", choices=["smoke"])
    parser.add_argument("--threads", type=int, default=min(5, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, help="Override the data and training seed")
    parser.add_argument("--evaluate-test", action="store_true", help="Also evaluate the held-out test split")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    config = load_config(args.config, args.preset)
    if args.seed is not None:
        config["seed"] = args.seed
        config["data"].seed = args.seed
    if args.evaluate_test:
        config["evaluate_test"] = True
    run_benchmark(config, args.output_dir, device=torch.device("cpu"))


if __name__ == "__main__":
    main()
