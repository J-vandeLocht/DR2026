import json
import os
from pathlib import Path
import subprocess

import pandas as pd
import pytest
import torch

import preproc_experiments.ellipse_cls.real_5fold as real_5fold
from preproc_experiments.crops import crop_informative_frames
from preproc_experiments.ellipse_cls.engine import seed_everything
from preproc_experiments.ellipse_cls.models import build_direct_model
from preproc_experiments.ellipse_cls.real_5fold import (CROP_COMPLETE_FILENAME,
                                                        _prepare_baseline_assets,
                                                        run_real_folds_benchmark,
                                                        summarize_real_folds)
from preproc_experiments.ellipse_cls.run_real import (RealBenchmarkConfig,
                                                      _train_baseline,
                                                      build_baseline_config,
                                                      build_direct_config,
                                                      config_from_args)


def result_row(fold, name, pr_auc, iou, latency):
    return {
        "fold": fold, "family": "two_stage" if name == "baseline" else "direct",
        "name": name, "backbone": "efficientnet-b0", "img_size": 128,
        "head": "test", "strategy": "staged", "pr_auc": pr_auc,
        "roc_auc": pr_auc + 0.02, "seg_macro_iou": iou,
        "cpu_latency_ms": latency, "params": 100,
    }


def test_seed_everything_disables_deterministic_algorithms():
    torch.use_deterministic_algorithms(True, warn_only=True)
    seed_everything(7)
    assert not torch.are_deterministic_algorithms_enabled()


def test_moments_roi_128_is_available_and_finite():
    cfg = config_from_args([
        "--folds", "0,1,2,3,4", "--models", "baseline,moments_roi_b0_128",
        "--no-pretrained",
    ])
    assert cfg.folds == (0, 1, 2, 3, 4)
    direct = build_direct_config("moments_roi_b0_128", cfg)
    assert direct.img_size == 128
    assert direct.head == "moments_roi"
    model = build_direct_model(direct).eval()
    with torch.no_grad():
        outputs = model(torch.randn(1, 3, 128, 128))
    assert outputs.shape == (1, 5)
    assert torch.isfinite(outputs).all()


def test_fold_summary_computes_mean_sample_std_and_completion(tmp_path):
    rows = [
        result_row(0, "baseline", 0.80, 0.90, 10.0),
        result_row(1, "baseline", 0.90, 0.80, 14.0),
        result_row(0, "direct", 0.75, 0.85, 4.0),
        result_row(1, "direct", 0.85, 0.95, 6.0),
    ]
    summary, payload = summarize_real_folds(
        tmp_path, rows, (0, 1), ("baseline", "direct"), log=lambda *args: None)
    assert payload["complete"] is True
    baseline = summary[summary["name"] == "baseline"].iloc[0]
    assert baseline["pr_auc_mean"] == pytest.approx(0.85)
    assert baseline["pr_auc_std"] == pytest.approx(0.070710678, abs=1e-8)
    assert baseline["cpu_latency_ms_mean"] == pytest.approx(12.0)
    assert baseline["cpu_latency_ms_std"] == pytest.approx(2.828427125, abs=1e-8)
    assert baseline["folds_completed"] == 2
    assert (tmp_path / "results.csv").exists()
    assert (tmp_path / "runtime_tradeoff.png").exists()
    assert json.loads((tmp_path / "summary.json").read_text())["complete"] is True


def test_fold_summary_marks_missing_fold_partial(tmp_path):
    rows = [result_row(0, "baseline", 0.80, 0.90, 10.0)]
    summary, payload = summarize_real_folds(
        tmp_path, rows, (0, 1), ("baseline",), log=lambda *args: None)
    assert payload["complete"] is False
    assert summary.iloc[0]["complete"] == False
    assert summary.iloc[0]["folds_expected"] == 2


def test_shared_assets_require_all_folds_and_complete_crops(tmp_path, monkeypatch):
    cfg = RealBenchmarkConfig(
        out_dir=str(tmp_path), folds=(0, 1, 2), models=("baseline",),
        train_device="cpu", pretrained=False, reuse_existing=True)
    trained = []
    crop_folds = []

    def fake_train_seg(model_cfg, fold, ann_csv, splits_csv, img_dir, out_dir, **kwargs):
        trained.append(fold)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"seg_fold_{fold}.pth").write_bytes(b"checkpoint")

    def fake_crop(model_cfg, seg_dir, split_csv, input_dir, out_dir, **kwargs):
        folds = tuple(kwargs["folds"])
        crop_folds.append(folds)
        assert kwargs["allow_fallback"] is False
        for fold in folds:
            assert (Path(seg_dir) / f"seg_fold_{fold}.pth").exists()
        crop_dir = Path(out_dir) / "cc_ellipse" / "0"
        crop_dir.mkdir(parents=True, exist_ok=True)
        (crop_dir / "frame.png").write_bytes(b"png")
        return 1, 0

    monkeypatch.setattr(real_5fold, "train_seg", fake_train_seg)
    monkeypatch.setattr(real_5fold, "crop_informative_frames", fake_crop)
    assets = _prepare_baseline_assets(cfg, cfg.folds, torch.device("cpu"), lambda *args: None)
    assert trained == [0, 1, 2]
    assert crop_folds == [(0, 1, 2)]
    marker = assets / "crops" / "baseline" / CROP_COMPLETE_FILENAME
    completion = json.loads(marker.read_text())
    assert completion["folds"] == [0, 1, 2]
    assert completion["allow_fallback"] is False

    _prepare_baseline_assets(cfg, cfg.folds, torch.device("cpu"), lambda *args: None)
    assert trained == [0, 1, 2]
    assert crop_folds == [(0, 1, 2)]


def test_external_baseline_assets_reject_missing_or_incomplete_inputs(tmp_path):
    assets = tmp_path / "assets"
    cfg = RealBenchmarkConfig(
        out_dir=str(tmp_path / "run"), baseline_assets_dir=str(assets),
        fold=0, models=("baseline",), train_device="cpu", pretrained=False)
    with pytest.raises(RuntimeError, match="missing"):
        _train_baseline(cfg, torch.device("cpu"), lambda *args: None)

    seg_dir = assets / "models" / "baseline" / "seg"
    seg_dir.mkdir(parents=True)
    (seg_dir / "seg_fold_0.pth").write_bytes(b"checkpoint")
    with pytest.raises(RuntimeError, match="incomplete"):
        _train_baseline(cfg, torch.device("cpu"), lambda *args: None)


def test_crop_can_forbid_missing_home_fold_fallback(tmp_path):
    split_csv = tmp_path / "info.csv"
    pd.DataFrame([{"filename": "frame.png", "label": 0, "fold": 0, "split": "val"}]).to_csv(
        split_csv, index=False)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "frame.png").write_bytes(b"")
    cfg = RealBenchmarkConfig(pretrained=False)
    with pytest.raises(FileNotFoundError):
        crop_informative_frames(
            build_baseline_config(cfg), tmp_path / "models", str(split_csv), str(raw_dir),
            tmp_path / "crops", folds=(0,), allow_fallback=False)


def test_multi_fold_driver_reuses_shared_assets_and_aggregates(tmp_path, monkeypatch):
    cfg = RealBenchmarkConfig(
        out_dir=str(tmp_path), folds=(0, 1),
        models=("baseline", "moments_roi_b0_128"), train_device="cpu",
        pretrained=False, reuse_existing=True)
    assets = tmp_path / "shared"
    seen = []

    monkeypatch.setattr(real_5fold, "_info_home_folds", lambda split_csv: (0, 1))
    monkeypatch.setattr(real_5fold, "_prepare_baseline_assets",
                        lambda cfg, folds, device, log: assets)

    def fake_run(fold_cfg, log=print):
        seen.append((fold_cfg.fold, fold_cfg.baseline_assets_dir, fold_cfg.folds))
        return pd.DataFrame([
            result_row(fold_cfg.fold, name, 0.8 + 0.01 * fold_cfg.fold,
                       0.9, 10.0 if name == "baseline" else 4.0)
            for name in fold_cfg.models
        ])

    monkeypatch.setattr(real_5fold, "run_real_benchmark", fake_run)
    frame = run_real_folds_benchmark(cfg, log=lambda *args: None)
    assert len(frame) == 4
    assert seen == [(0, str(assets), ()), (1, str(assets), ())]
    assert json.loads((tmp_path / "summary.json").read_text())["complete"] is True


def a40medium_script():
    return Path(__file__).resolve().parents[1] / "scripts" / "preproc_ellipse_real_a40medium_5fold.sh"


def test_a40medium_header_and_selected_model_dry_run():
    script = a40medium_script()
    assert script.read_text().splitlines()[:7] == [
        "#!/bin/bash",
        "#SBATCH --nodes=1",
        "#SBATCH --partition=A40medium",
        "#SBATCH --time=24:00:00",
        "#SBATCH --gpus=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=8",
    ]
    subprocess.run(["bash", "-n", str(script)], check=True)
    repo = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    for key in ("OUT_DIR", "FOLDS", "MODELS", "REUSE_EXISTING", "SMOKE", "EXTRA", "REPO_ROOT",
                "BATCH_SIZE", "PATIENCE"):
        env.pop(key, None)
    env.update({"DRY_RUN": "1", "SLURM_SUBMIT_DIR": str(repo)})
    output = subprocess.run(["bash", str(script)], env=env, check=True,
                            capture_output=True, text=True).stdout
    assert "--folds 0,1,2,3,4" in output
    assert ("--models baseline,moments_b0_128,early_roi_b0_128,early_roi_b0_256,"
            "moments_roi_b0_256,moments_roi_b0_128") in output
    assert "--out-dir preproc_experiments/results/ellipse_real_5fold" in output
    assert "--batch-size 256" in output
    assert "--patience 5" in output
    assert "--reuse-existing" in output

    env.update({"BATCH_SIZE": "128", "PATIENCE": "5"})
    fallback = subprocess.run(["bash", str(script)], env=env, check=True,
                              capture_output=True, text=True).stdout
    assert "--batch-size 128" in fallback
    assert "--patience 5" in fallback

    env.update({"BATCH_SIZE": "32", "PATIENCE": "8"})
    custom = subprocess.run(["bash", str(script)], env=env, check=True,
                            capture_output=True, text=True).stdout
    assert "--batch-size 32" in custom
    assert "--patience 8" in custom


def test_a40medium_smoke_and_spooled_submission(tmp_path):
    script = a40medium_script()
    repo = Path(__file__).resolve().parents[1]
    spooled = tmp_path / "slurm_script"
    spooled.write_text(script.read_text())
    env = os.environ.copy()
    for key in ("OUT_DIR", "FOLDS", "MODELS", "REUSE_EXISTING", "EXTRA", "REPO_ROOT",
                "BATCH_SIZE", "PATIENCE"):
        env.pop(key, None)
    env.update({"DRY_RUN": "1", "SMOKE": "1", "SLURM_SUBMIT_DIR": str(repo / "scripts")})
    output = subprocess.run(["bash", str(spooled)], cwd=tmp_path, env=env, check=True,
                            capture_output=True, text=True).stdout
    assert f"Repository: {repo}" in output
    assert "--out-dir tmp/ellipse_real_5fold_smoke" in output
    assert "--folds 0,1" in output
    assert "--models baseline,moments_roi_b0_128,early_roi_b0_128" in output
    assert "--patience 0" in output
    assert "--no-amp" in output and "--no-pretrained" in output
