
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

import preproc_experiments.ellipse_cls.real_data as real_data
from preproc_experiments.ellipse_cls.configs import BaselineConfig, DirectConfig
from preproc_experiments.ellipse_cls.geometry import decode_ellipse, iou_counts, render_ellipse
from preproc_experiments.ellipse_cls.models import (build_direct_model, build_image_classifier,
                                                    build_seg_model, load_direct_checkpoint)
from preproc_experiments.ellipse_cls.real_data import (ClassificationFrameDataset,
                                                       EllipseFrameDataset,
                                                       evaluate_real_direct,
                                                       load_timing_frames,
                                                       measure_baseline_cpu,
                                                       measure_direct_cpu)
from preproc_experiments.ellipse_cls.real_plot import _pareto, plot_real_tradeoff
from preproc_experiments.ellipse_cls.real_train import (save_direct_real_checkpoint,
                                                        train_direct_real)
from preproc_experiments.ellipse_cls.run_real import (DEFAULT_MODELS, RealBenchmarkConfig,
                                                      build_baseline_config,
                                                      build_direct_config, load_real_tasks)


def make_real_fixture(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    seg_dir = root / "seg_images"
    cls_dir = root / "cls_images"
    seg_dir.mkdir()
    cls_dir.mkdir()
    seg_rows = []
    split_rows = []
    cls_rows = []
    for index in range(8):
        filename = f"frame_{index}.png"
        image = np.full((96, 96, 3), 30 + index * 5, dtype=np.uint8)
        cv2.ellipse(image, (48, 48), (25, 20), 0, 0, 360, (180, 120, 70), -1)
        cv2.imwrite(str(seg_dir / filename), image)
        split = "train" if index < 6 else "val"
        seg_rows.append({"filename": filename, "center_x": 48, "center_y": 48,
                         "radius_x": 25, "radius_y": 20})
        split_rows.append({"filename": filename, "video_id": f"seg_{index}",
                           "fold": 0, "split": split})
        raw = np.full((80, 120, 3), 40 + index * 3, dtype=np.uint8)
        cv2.ellipse(raw, (60, 40), (30, 20), 0, 0, 360, (190, 130, 80), -1)
        cv2.imwrite(str(cls_dir / filename), raw)
        cls_rows.append({"filename": filename, "video_id": f"cls_{index}",
                         "label": index % 2, "fold": 0, "split": split})
    ann_csv = root / "annotations.csv"
    seg_splits_csv = root / "seg_splits.csv"
    info_split_csv = root / "info_splits.csv"
    info_rows = []
    for row in cls_rows:
        info_rows.append(row)
        other_fold = dict(row)
        other_fold["fold"] = 1
        other_fold["split"] = "val" if row["split"] == "train" else "train"
        info_rows.append(other_fold)
    pd.DataFrame(seg_rows).to_csv(ann_csv, index=False)
    pd.DataFrame(split_rows).to_csv(seg_splits_csv, index=False)
    pd.DataFrame(info_rows).to_csv(info_split_csv, index=False)
    return {"root": root, "seg_dir": seg_dir, "cls_dir": cls_dir,
            "ann_csv": ann_csv, "seg_splits_csv": seg_splits_csv,
            "info_split_csv": info_split_csv,
            "seg_df": pd.DataFrame(seg_rows), "cls_df": pd.DataFrame(cls_rows)}


def make_tasks(fixture):
    seg_df = fixture["seg_df"]
    cls_df = fixture["cls_df"]
    return {
        "ellipse_train": EllipseFrameDataset(seg_df.iloc[:6], fixture["seg_dir"], seed=1),
        "ellipse_val": EllipseFrameDataset(seg_df.iloc[6:], fixture["seg_dir"], seed=2),
        "cls_train": ClassificationFrameDataset(
            cls_df.iloc[:6], fixture["cls_dir"], seed=3, clahe=False),
        "cls_val": ClassificationFrameDataset(
            cls_df.iloc[6:], fixture["cls_dir"], seed=4, clahe=False),
    }


def tiny_direct_config():
    return DirectConfig(name="tiny_real", backbone="efficientnet-b0", img_size=64,
                        eval_size=64, head="moments_roi_early", spatial_level=3,
                        pretrained=False, epochs=1, staged_epochs=1, batch_size=2,
                        lr=1e-4, classifier_backbone_lr=1e-4, iou_size=64,
                        iou_temperature=0.02, patience=0)


def test_real_ellipse_dataset_normalizes_and_preserves_targets(tmp_path):
    fixture = make_real_fixture(tmp_path)
    dataset = EllipseFrameDataset(fixture["seg_df"].iloc[6:], fixture["seg_dir"],
                                  input_size=64, training=False, geometric=False)
    image, target, _, mask = dataset[0]
    ellipse = decode_ellipse(target.unsqueeze(0))[0].numpy()
    assert image.shape == (3, 64, 64)
    assert mask.shape == (64, 64)
    assert np.allclose(ellipse, [0.5, 0.5, 25 / 96, 20 / 96], atol=1e-6)
    rendered = render_ellipse(ellipse, 64)
    intersection, union = iou_counts(rendered, mask.numpy())
    assert intersection / union > 0.95


def test_real_classification_dataset_handles_rectangular_frames(tmp_path):
    fixture = make_real_fixture(tmp_path)
    dataset = ClassificationFrameDataset(fixture["cls_df"].iloc[6:], fixture["cls_dir"],
                                         input_size=64, clahe=False)
    image, _, label, _ = dataset[0]
    assert image.shape == (3, 64, 64)
    assert label == int(fixture["cls_df"].iloc[6]["label"])
    assert dataset.paths[0].name == "frame_6.png"


def test_load_real_tasks_uses_project_fold_csvs(tmp_path):
    fixture = make_real_fixture(tmp_path)
    cfg = RealBenchmarkConfig(
        ann_csv=str(fixture["ann_csv"]), seg_splits_csv=str(fixture["seg_splits_csv"]),
        seg_img_dir=str(fixture["seg_dir"]), info_split_csv=str(fixture["info_split_csv"]),
        info_img_dir=str(fixture["cls_dir"]), train_device="cpu", num_workers=0,
        eval_workers=0, pretrained=False, clahe=False)
    tasks = load_real_tasks(cfg, log=lambda *args: None)
    assert len(tasks["ellipse_train"]) == 6
    assert len(tasks["ellipse_val"]) == 2
    assert len(tasks["cls_train"]) == 6
    assert len(tasks["cls_val"]) == 2


def test_real_direct_evaluation_details_and_cpu_timing(tmp_path):
    fixture = make_real_fixture(tmp_path)
    tasks = make_tasks(fixture)
    config = tiny_direct_config()
    model = build_direct_model(config).eval()
    metrics, details = evaluate_real_direct(
        model, tasks["ellipse_val"], tasks["cls_val"], config, torch.device("cpu"),
        batch_size=2, num_workers=0, details=True)
    assert 0 <= metrics["macro_iou"] <= 1
    assert 0 <= metrics["pr_auc"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1
    assert details["ellipse"]["filenames"] == ["frame_6.png", "frame_7.png"]
    assert details["cls"]["probabilities"].shape == (2,)
    frames = load_timing_frames(tasks["cls_val"], 2)
    cost = measure_direct_cpu(model, config, frames, warmup=0, iters=1, clahe=False)
    assert cost["device"] == "cpu"
    assert cost["clahe"] is False
    assert cost["latency_ms"] > 0
    assert cost["params"] > 0


def test_real_evaluation_rejects_nonfinite_outputs(tmp_path):
    fixture = make_real_fixture(tmp_path)
    tasks = make_tasks(fixture)
    config = tiny_direct_config()
    model = build_direct_model(config).eval()
    with torch.no_grad():
        model.roi_classifier.bias.fill_(float("nan"))

    with pytest.raises(RuntimeError, match="Non-finite direct-model outputs"):
        evaluate_real_direct(
            model, tasks["ellipse_val"], tasks["cls_val"], config, torch.device("cpu"),
            batch_size=2, num_workers=0, tasks=("cls",))


def test_repeated_validation_uses_nonpersistent_workers(tmp_path, monkeypatch):
    fixture = make_real_fixture(tmp_path)
    tasks = make_tasks(fixture)
    config = tiny_direct_config()
    model = build_direct_model(config).eval()
    captured = []
    actual_loader = real_data.DataLoader

    def recording_loader(*args, **kwargs):
        captured.append(kwargs["persistent_workers"])
        return actual_loader(*args, **kwargs)

    monkeypatch.setattr(real_data, "DataLoader", recording_loader)
    for _ in range(3):
        evaluate_real_direct(
            model, tasks["ellipse_val"], tasks["cls_val"], config, torch.device("cpu"),
            batch_size=2, num_workers=2, tasks=("ellipse", "cls"))
    assert len(captured) == 6
    assert captured == [False] * 6


def test_real_staged_training_checkpoint_and_frozen_geometry(tmp_path):
    fixture = make_real_fixture(tmp_path)
    tasks = make_tasks(fixture)
    config = tiny_direct_config()
    result = train_direct_real(config, tasks, torch.device("cpu"), seed=3,
                               num_workers=0, eval_batch_size=2, eval_workers=0,
                               amp=False, log=lambda *args: None)
    assert [row["stage"] for row in result["history"]] == ["ellipse", "classifier"]
    classifier_row = result["history"][-1]
    assert classifier_row["val_macro_iou"] == pytest.approx(result["frozen_iou"], abs=1e-7)
    assert torch.count_nonzero(result["model"].roi_adapter[-1].weight) > 0
    checkpoint = tmp_path / "direct.pt"
    save_direct_real_checkpoint(result, checkpoint, fold=0)
    loaded, saved = load_direct_checkpoint(checkpoint, torch.device("cpu"))
    assert saved["real_data"] is True
    images = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(loaded(images), result["model"].eval()(images), atol=1e-6)


def test_full_baseline_cpu_timing(tmp_path):
    fixture = make_real_fixture(tmp_path)
    tasks = make_tasks(fixture)
    config = BaselineConfig(img_size=64, pretrained=False)
    seg_model = build_seg_model(config).eval()
    cls_model = build_image_classifier(config).eval()
    frames = load_timing_frames(tasks["cls_val"], 2)
    cost = measure_baseline_cpu(seg_model, cls_model, config, frames, warmup=0, iters=1)
    assert cost["device"] == "cpu"
    assert cost["img_size"] == 64
    assert cost["cls_img_size"] == 64
    assert cost["clahe"] is True
    assert cost["latency_ms"] > 0
    assert cost["params"] > 0


def test_real_tradeoff_plot_and_pareto(tmp_path):
    frame = pd.DataFrame([
        {"family": "two_stage", "name": "baseline", "cpu_latency_ms": 3.0,
         "pr_auc": 0.8, "roc_auc": 0.85},
        {"family": "direct", "name": "small", "cpu_latency_ms": 1.0,
         "pr_auc": 0.75, "roc_auc": 0.8},
        {"family": "direct", "name": "large", "cpu_latency_ms": 2.0,
         "pr_auc": 0.9, "roc_auc": 0.95},
        {"family": "direct", "name": "dominated", "cpu_latency_ms": 4.0,
         "pr_auc": 0.85, "roc_auc": 0.9},
    ])
    assert _pareto(frame, "pr_auc") == [(1.0, 0.75), (2.0, 0.9)]
    path = plot_real_tradeoff(frame, tmp_path / "tradeoff.png")
    assert path.exists() and path.stat().st_size > 1000


def test_default_grid_uses_requested_baseline_and_staged_variants():
    cfg = RealBenchmarkConfig(pretrained=False)
    baseline = build_baseline_config(cfg)
    assert baseline.seg_arch == "unet"
    assert baseline.seg_backbone == "efficientnet-b0"
    assert baseline.cls_backbone == "efficientnet-b0"
    assert baseline.seg_img_size == 128
    assert baseline.cls_img_size == 128
    assert DEFAULT_MODELS[0] == "baseline"
    assert "early_roi_b2_384" in DEFAULT_MODELS
    for name in DEFAULT_MODELS[1:]:
        direct = build_direct_config(name, cfg)
        assert direct.staged_epochs > 0
        assert direct.staged_order == "ellipse_first"
        assert direct.eval_size == cfg.eval_size


def slurm_script():
    return Path(__file__).resolve().parents[1] / "scripts" / "preproc_ellipse_real_a40.sh"


def test_slurm_script_header_and_syntax():
    script = slurm_script()
    assert script.read_text().splitlines()[:7] == [
        "#!/bin/bash",
        "#SBATCH --nodes=1",
        "#SBATCH --partition=A40devel",
        "#SBATCH --time=01:00:00",
        "#SBATCH --gpus=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=8",
    ]
    subprocess.run(["bash", "-n", str(script)], check=True)


def test_slurm_script_dry_run_smoke_and_custom_commands():
    script = slurm_script()
    env = os.environ.copy()
    for key in ("OUT_DIR", "MODELS", "REUSE_EXISTING", "EXTRA"):
        env.pop(key, None)
    env.update({"DRY_RUN": "1", "SMOKE": "1"})
    smoke = subprocess.run(["bash", str(script)], env=env, check=True,
                           capture_output=True, text=True).stdout
    assert "--out-dir tmp/ellipse_real_smoke" in smoke
    assert "--geometry-epochs 1" in smoke
    assert "--max-train-ellipse 32" in smoke
    assert "--models baseline,early_roi_b0_128" in smoke
    assert "--no-amp" in smoke and "--no-pretrained" in smoke
    env.pop("SMOKE")
    env.update({"MODELS": "baseline,early_roi_b2_256", "REUSE_EXISTING": "1"})
    custom = subprocess.run(["bash", str(script)], env=env, check=True,
                            capture_output=True, text=True).stdout
    assert "--models baseline,early_roi_b2_256" in custom
    assert "--reuse-existing" in custom
    assert "--cpu-threads 8" in custom


def test_slurm_script_uses_submit_dir_for_spooled_copy(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    spooled = tmp_path / "slurm_script"
    spooled.write_text(slurm_script().read_text())
    for submit_dir in (repo, repo / "scripts"):
        env = os.environ.copy()
        env.pop("REPO_ROOT", None)
        env.update({"DRY_RUN": "1", "SLURM_SUBMIT_DIR": str(submit_dir)})
        result = subprocess.run(["bash", str(spooled)], cwd=tmp_path, env=env,
                                check=True, capture_output=True, text=True).stdout
        assert f"Repository: {repo}" in result
        assert "preproc_experiments.ellipse_cls.run_real" in result
