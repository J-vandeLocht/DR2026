"""Runtime-versus-classification plots for the real one-fold benchmark."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _pareto(frame, metric):
    ordered = frame.sort_values("cpu_latency_ms")
    points = []
    best = -np.inf
    for _, row in ordered.iterrows():
        value = row[metric]
        if np.isfinite(value) and (not points or value > best):
            points.append((row["cpu_latency_ms"], value))
            best = value
    return points


def plot_real_tradeoff(frame, out_path, title=None):
    """Plot CPU runtime against PR-AUC and ROC-AUC with labels and Pareto frontiers."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plottable = frame[np.isfinite(frame["cpu_latency_ms"])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    for axis, metric, title in zip(axes, ("pr_auc", "roc_auc"), ("PR-AUC", "ROC-AUC")):
        metric_frame = plottable[np.isfinite(plottable[metric])]
        for _, row in metric_frame.iterrows():
            baseline = row["family"] == "two_stage"
            axis.scatter(
                row["cpu_latency_ms"], row[metric],
                marker="*" if baseline else "o", s=180 if baseline else 85,
                color="#d62728" if baseline else "#1f77b4",
                edgecolor="black", linewidth=0.7, zorder=3,
            )
            axis.annotate(row["name"], (row["cpu_latency_ms"], row[metric]),
                          xytext=(5, 5), textcoords="offset points", fontsize=8)
        points = _pareto(metric_frame, metric)
        if len(points) > 1:
            axis.plot([point[0] for point in points], [point[1] for point in points],
                      linestyle="--", color="#666666", alpha=0.8, label="Pareto frontier")
        axis.set_xlabel("End-to-end runtime per raw frame (ms, CPU)")
        axis.set_ylabel(title)
        axis.set_title(f"{title} versus CPU runtime")
        axis.grid(alpha=0.25)
        if len(points) > 1:
            axis.legend(frameon=False, loc="lower right")
    fig.suptitle(title or "One-fold real-data model tradeoff (higher metric and lower runtime are better)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return out_path
