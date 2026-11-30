"""
Run from the repo root:  python -m pytest tests/test_informative_frames.py -q
All tests are CPU-only and use synthetic data (random frames), so they run
without the cluster, GPU or the real Paxos data.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from informative_frames.configs import ARCH_GRID, GRIDS, SelectorConfig, is_seg_arch, load_grid
from informative_frames.models import (build_selector, dense_target, find_fold_checkpoint,
                                        frame_scores, load_selector, save_checkpoint,
                                        scores_from_output, selector_config_for)
from informative_frames.classify_frames import train_fold
from informative_frames.evaluate_classification import evaluate_fold
from informative_frames.sweep import run_sweep, main as sweep_main
from cropping.models import (build_seg_model, load_config_for, load_seg_model,
                              save_checkpoint as save_seg_checkpoint)


def tiny_cfg(name="tiny_unet", arch="unet"):
    return SelectorConfig(name=name, arch=arch, encoder_name="resnet18",
                          img_size=64, batch_size=2, lr=1e-4, epochs=1)


def random_frame(h=96, w=96, seed=0):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 255, size=(h, w, 3), dtype=np.uint8)


def test_grid_covers_unet_unetpp_and_baseline():
    grid = load_grid(None, preset="arch")
    assert set(grid) == set(ARCH_GRID) == set(GRIDS["arch"])
    archs = {c.arch for c in grid.values()}
    assert {"unet", "unetpp", "efficientnet"} <= archs  # both unet and unet++ allowed
    override = {"my_unet_config": {"arch": "unet", "encoder_name": "efficientnet-b0", "img_size": 384}}
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(override, f)
        path = f.name
    grid2 = load_grid(path, preset="arch")
    assert grid2["my_unet_config"].arch == "unet" and grid2["my_unet_config"].img_size == 384
    assert set(grid2) >= set(ARCH_GRID)


def test_build_selector_all_archs_forward_and_scores():
    x = torch.randn(2, 3, 64, 64)
    for cfg in (tiny_cfg("t_unet", "unet"), tiny_cfg("t_unetpp", "unetpp"),
                SelectorConfig(name="t_eff", arch="efficientnet", img_size=64, batch_size=2)):
        model = build_selector(cfg, pretrained=False).eval()
        with torch.no_grad():
            out = model(x)
            probs = frame_scores(model, cfg.arch, x)
        assert probs.shape == (2,)
        assert torch.all((probs >= 0) & (probs <= 1))
        if is_seg_arch(cfg.arch):
            assert out.shape == (2, 1, 64, 64)
            assert torch.allclose(probs, scores_from_output(out, cfg.arch))
    tgt = dense_target(torch.tensor([1.0, 0.0]), 64, 64)
    assert tgt.shape == (2, 1, 64, 64) and tgt[0].sum() == 64 * 64 and tgt[1].sum() == 0
    with torch.no_grad():  # efficientnet arch rejects other encoders
        try:
            build_selector(SelectorConfig(name="bad", arch="efficientnet", encoder_name="resnet18"),
                           pretrained=False)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_selector_checkpoint_sidecar_roundtrip_and_legacy_fallback(tmp_path):
    cfg = tiny_cfg()
    model = build_selector(cfg, pretrained=False)
    ckpt = tmp_path / "cls_fold_0.pth"
    save_checkpoint(model, cfg, ckpt)
    assert ckpt.with_suffix(".json").exists()
    # sidecar wins over flags
    assert selector_config_for(ckpt, arch="unetpp").arch == "unet"
    loaded = load_selector(ckpt, torch.device("cpu"))
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(loaded(x), model.eval()(x))
    # legacy checkpoint without sidecar -> efficientnet-b4 default, or the arch flags
    legacy = tmp_path / "cls_fold_1.pth"
    torch.save(build_selector(SelectorConfig(name="l", arch="efficientnet"), pretrained=False).state_dict(),
               legacy)
    assert selector_config_for(legacy).arch == "efficientnet"
    assert selector_config_for(legacy, arch="unetpp", encoder_name="efficientnet-b0").arch == "unetpp"
    legacy_unet = tmp_path / "cls_fold_2.pth"
    torch.save(build_selector(tiny_cfg(), pretrained=False).state_dict(), legacy_unet)
    m = load_selector(legacy_unet, torch.device("cpu"), arch="unet", encoder_name="resnet18")
    with torch.no_grad():
        assert m(torch.randn(1, 3, 64, 64)).shape == (1, 1, 64, 64)
    assert find_fold_checkpoint(tmp_path, 0).name == "cls_fold_0.pth"


def test_cropping_seg_models_unet_and_unetpp_roundtrip(tmp_path):
    for arch in ("unetpp", "unet"):
        model = build_seg_model(arch=arch, encoder_name="resnet18", pretrained=False)
        ckpt = tmp_path / f"seg_fold_0_{arch}.pth"
        save_seg_checkpoint(model, ckpt, arch=arch, encoder_name="resnet18")
        assert load_config_for(ckpt) == (arch, "resnet18")
        loaded = load_seg_model(ckpt, torch.device("cpu"))
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            assert torch.allclose(loaded(x), model.eval()(x))
    legacy = tmp_path / "seg_fold_1.pth"
    torch.save(build_seg_model(arch="unetpp", encoder_name="efficientnet-b4").state_dict(), legacy)
    assert load_config_for(legacy) == ("unetpp", "efficientnet-b4")  # legacy default
    assert load_config_for(legacy, arch="unet") == ("unet", "efficientnet-b4")  # flag fallback


def make_cls_fixture(tmp_path, n_train=4, n_val=2):
    img_base = tmp_path / "img_base"
    split_dir = tmp_path / "splits"
    split_dir.mkdir(parents=True)
    rows = []
    for i in range(n_train + n_val):
        label = i % 2
        name = f"f{i:03d}.png"
        folder = img_base / "frames_cropped" / str(label)
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / name), random_frame(seed=10 + i))
        rows.append({"filename": name, "video_id": f"vid{i}", "label": label, "fold": 0,
                     "split": "train" if i < n_train else "val"})
    pd.DataFrame(rows).to_csv(split_dir / "split_info_5fold_paxos2025_from_q5v3.csv", index=False)
    return img_base, split_dir


def test_train_and_evaluate_fold_end_to_end(tmp_path):
    img_base, split_dir = make_cls_fixture(tmp_path)
    for arch in ("unet", "efficientnet"):
        cfg = tiny_cfg(f"t_{arch}", arch) if arch == "unet" else \
            SelectorConfig(name="t_eff", arch="efficientnet", img_size=64, batch_size=2, epochs=1)
        models_dir = tmp_path / "models" / arch
        res = train_fold(cfg, 0, str(img_base), str(split_dir), str(models_dir),
                         num_workers=0, device=torch.device("cpu"), tb_dir=tmp_path / "runs",
                         pretrained=False, log=lambda *a: None)
        assert Path(res["model"]).exists()
        assert (models_dir / "cls_fold_0.json").exists()
        assert (models_dir / "cls_fold_0_log.json").exists()
        assert list((tmp_path / "runs").rglob("events.*")), "tensorboard events missing"
        row, per_image = evaluate_fold(cfg, 0, models_dir, str(img_base), str(split_dir),
                                       batch_size=2, num_workers=0, device=torch.device("cpu"),
                                       log=lambda *a: None)
        assert {"pr_auc", "roc_auc", "f1", "acc", "fold", "arch"} <= set(row)
        assert len(per_image) == 2


def test_run_sweep_writes_results_and_overview(tmp_path):
    img_base, split_dir = make_cls_fixture(tmp_path)
    grid = {"tiny_unet": tiny_cfg("tiny_unet", "unet"), "tiny_unetpp": tiny_cfg("tiny_unetpp", "unetpp")}
    out_dir = tmp_path / "sweep"
    df = run_sweep(grid, out_dir, folds=[0], epochs=1, train=True, img_base=str(img_base),
                   split_dir=str(split_dir), num_workers=0, device=torch.device("cpu"),
                   pretrained=False, log=lambda *a: None)
    assert len(df) == 2
    assert {"config", "arch", "pr_auc_mean", "params", "latency_ms"} <= set(df.columns)
    for f in ["sweep_results.csv", "fold_metrics.csv", "overview.png"]:
        assert (out_dir / f).exists(), f
    # plot_only re-renders from the CSV
    df2 = sweep_main(["--plot_only", str(out_dir / "sweep_results.csv"), "--out_dir", str(tmp_path / "replot")])
    assert len(df2) == 2 and (tmp_path / "replot" / "overview.png").exists()
