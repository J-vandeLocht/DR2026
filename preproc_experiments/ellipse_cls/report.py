"""Evaluate saved checkpoints and render held-out ellipse predictions.

Example:
    python -m preproc_experiments.ellipse_cls.report \
      --config tmp/run/config.json --direct-checkpoint tmp/run/direct.pt \
      --baseline-checkpoint tmp/run/two_stage.pt --output-dir tmp/report
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import cv2
import numpy as np
import pandas as pd
import torch

from .engine import (evaluate_baseline, evaluate_direct, measure_baseline_cost,
                     measure_direct_cost)
from .geometry import iou_counts, render_ellipse
from .models import load_baseline_checkpoint, load_direct_checkpoint
from .run import load_config
from .synthetic import generate_splits


def _write_json(path, value):
    def default(item):
        if isinstance(item, (np.integer,)):
            return int(item)
        if isinstance(item, (np.floating,)):
            return float(item)
        if isinstance(item, np.ndarray):
            return item.tolist()
        raise TypeError(type(item).__name__)
    path.write_text(json.dumps(value, indent=2, default=default) + "\n")


def _summary(direct_metrics, baseline_metrics):
    summary = {"direct": direct_metrics}
    if baseline_metrics is not None:
        summary["two_stage"] = baseline_metrics
        summary["direct_minus_two_stage"] = {
            "ellipse_macro_iou": direct_metrics["macro_iou"] - baseline_metrics["seg_macro_iou"],
            "ellipse_micro_iou": direct_metrics["micro_iou"] - baseline_metrics["seg_micro_iou"],
            "pr_auc": direct_metrics["pr_auc"] - baseline_metrics["pr_auc"],
            "roc_auc": direct_metrics["roc_auc"] - baseline_metrics["roc_auc"],
            "f1": direct_metrics["f1"] - baseline_metrics["f1"],
            "acc": direct_metrics["acc"] - baseline_metrics["acc"],
        }
        summary["parity_within_0_01"] = bool(
            abs(summary["direct_minus_two_stage"]["ellipse_macro_iou"]) <= 0.01 and
            abs(summary["direct_minus_two_stage"]["pr_auc"]) <= 0.01)
    return summary


def _prediction_rows(dataset, eval_size, direct_details, baseline_details):
    rows = []
    direct_ious = []
    baseline_ious = []
    for index, target_ellipse in enumerate(dataset.ellipses):
        target = render_ellipse(target_ellipse, eval_size)
        direct_mask = render_ellipse(direct_details["ellipses"][index], eval_size)
        direct_intersection, direct_union = iou_counts(direct_mask, target)
        direct_iou = direct_intersection / max(1, direct_union)
        direct_ious.append(direct_iou)
        row = {"index": index, "label": int(dataset.labels[index]),
               "direct_probability": direct_details["probabilities"][index],
               "direct_iou": direct_iou}
        for name, value in zip(("cx", "cy", "rx", "ry"), direct_details["ellipses"][index]):
            row[f"direct_{name}"] = value
        if baseline_details is not None:
            baseline_mask = baseline_details["predictions"]["fitted_masks"][index]
            baseline_intersection, baseline_union = iou_counts(baseline_mask, target)
            baseline_iou = baseline_intersection / max(1, baseline_union)
            baseline_ious.append(baseline_iou)
            row["two_stage_probability"] = baseline_details["probabilities"][index]
            row["two_stage_iou"] = baseline_iou
        rows.append(row)
    return rows, np.asarray(direct_ious), np.asarray(baseline_ious)


def save_prediction_panel(dataset, eval_size, direct_details, baseline_details,
                          direct_ious, path):
    indices = np.argsort(direct_ious)[:4]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for column, index in enumerate(indices):
        image = dataset.images[index]
        if image.shape[:2] != (eval_size, eval_size):
            image = cv2.resize(image, (eval_size, eval_size), interpolation=cv2.INTER_AREA)
        target = render_ellipse(dataset.ellipses[index], eval_size)
        direct = render_ellipse(direct_details["ellipses"][index], eval_size)
        axes[0, column].imshow(image)
        axes[0, column].contour(target, levels=[0.5], colors=["lime"], linewidths=1.2)
        axes[0, column].contour(direct, levels=[0.5], colors=["red"], linewidths=1.2)
        axes[0, column].set_title(f"direct #{index} | y={dataset.labels[index]} | "
                                  f"p={direct_details['probabilities'][index]:.3f} | "
                                  f"IoU={direct_ious[index]:.3f}")
        axes[1, column].imshow(image)
        axes[1, column].contour(target, levels=[0.5], colors=["lime"], linewidths=1.2)
        if baseline_details is not None:
            baseline = baseline_details["predictions"]["fitted_masks"][index]
            axes[1, column].contour(baseline, levels=[0.5], colors=["cyan"], linewidths=1.2)
            title = f"two-stage | p={baseline_details['probabilities'][index]:.3f}"
        else:
            title = "ground truth"
        axes[1, column].set_title(title)
        for row in range(2):
            axes[row, column].axis("off")
    handles = [Line2D([0], [0], color="lime", label="ground truth"),
               Line2D([0], [0], color="red", label="direct"),
               Line2D([0], [0], color="cyan", label="two-stage")]
    fig.legend(handles=handles, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--direct-checkpoint", required=True)
    parser.add_argument("--baseline-checkpoint")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--threads", type=int, default=min(5, os.cpu_count() or 1))
    return parser.parse_args()


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    splits = generate_splits(config["data"])
    dataset = splits[args.split]
    device = torch.device("cpu")
    direct_model, direct_checkpoint = load_direct_checkpoint(args.direct_checkpoint, device)
    direct_config = direct_model.config
    eval_size = direct_config.eval_size or direct_config.img_size
    direct_metrics, direct_details = evaluate_direct(
        direct_model, dataset, direct_config, device, details=True)
    baseline_metrics = None
    baseline_details = None
    baseline_result = None
    if args.baseline_checkpoint:
        baseline_result = load_baseline_checkpoint(args.baseline_checkpoint, device)
        baseline_config = baseline_result["config"]
        baseline_eval_size = baseline_config.eval_size or baseline_config.img_size
        if baseline_eval_size != eval_size:
            raise ValueError(f"Direct eval_size {eval_size} != baseline eval_size {baseline_eval_size}")
        baseline_metrics, baseline_details = evaluate_baseline(
            baseline_result, dataset, device, details=True)
    rows, direct_ious, _ = _prediction_rows(
        dataset, eval_size, direct_details, baseline_details)
    pd.DataFrame(rows).to_csv(output_dir / "per_image_metrics.csv", index=False)
    summary = _summary(direct_metrics, baseline_metrics)
    summary["direct_strategy"] = direct_checkpoint.get("strategy", "joint")
    summary["direct_best_epoch"] = direct_checkpoint.get("best_epoch")
    summary["direct_pretrain_best_epoch"] = direct_checkpoint.get("pretrain_best_epoch")
    summary["direct_cost"] = measure_direct_cost(direct_model, direct_config, device)
    if baseline_result is not None:
        summary["two_stage_cost"] = measure_baseline_cost(baseline_result, dataset, device)
    _write_json(output_dir / "metrics.json", summary)
    save_prediction_panel(dataset, eval_size, direct_details, baseline_details,
                          direct_ious, output_dir / "predictions.png")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
