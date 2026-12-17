"""
Run from the repo root:  python -m pytest tests/test_preproc_experiments.py -q
All tests are CPU-only and use synthetic data (random frames), so they run
without the cluster, GPU or the real Paxos data.
"""

from pathlib import Path

import pytest
import cv2
import numpy as np
import pandas as pd
import torch

from preproc_experiments.configs import PreprocConfig, SEG_GRID, CLS_GRID
from preproc_experiments.masks import fit_ellipse_on_cc, largest_cc_mask
from preproc_experiments.models import (build_cls_model, build_seg_model, load_cls_model,
                                        load_seg_model, measure_cost, save_checkpoint)
from preproc_experiments.train import train_cls, train_seg
from preproc_experiments.evaluate import EVAL_SIZE, evaluate_cls, evaluate_seg
from preproc_experiments.export_mobile import export_onnx, export_torchscript, parity_check


def tiny_cfg(name="tiny"):
    return PreprocConfig(name=name, seg_arch="unetpp", seg_backbone="efficientnet-b0",
                         seg_img_size=64, batch_size=2, epochs=1, patience=3,
                         pretrained=False, mode="normal")


def tiny_cls_cfg(name="tiny_cls"):
    return PreprocConfig(name=name, cls_arch="efficientnet", cls_backbone="efficientnet-b0",
                         cls_img_size=64, cls_batch_size=2, epochs=1, patience=0,
                         pretrained=False, mode="normal")


def random_frame(h=96, w=96, seed=0):
    rng = np.random.RandomState(seed)
    img = rng.randint(0, 255, size=(h, w, 3), dtype=np.uint8)
    cv2.ellipse(img, (w // 2, h // 2), (w // 4, h // 4), 0, 0, 360, (255, 255, 255), -1)
    return img


def make_seg_fixture(tmp_path, n_train=4, n_val=2, n_folds=2):
    """Cropping annotations + split CSV with the real per-fold structure: every frame
    has a home fold (i % n_folds) where it is "val" and is "train" in all other folds."""
    img_dir = tmp_path / "frames"
    img_dir.mkdir()
    rows, split_rows = [], []
    for i in range(n_train + n_val):
        name = f"f{i:03d}.png"
        cv2.imwrite(str(img_dir / name), random_frame(seed=10 + i))
        rows.append({"filename": name, "center_x": 48, "center_y": 48,
                     "radius_x": 24, "radius_y": 24})
        home = i % n_folds
        for fold in range(n_folds):
            split_rows.append({"filename": name, "video_id": f"vid{i}", "fold": fold,
                               "split": "val" if fold == home else "train"})
    ann_csv = tmp_path / "ann.csv"
    splits_csv = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(ann_csv, index=False)
    pd.DataFrame(split_rows).to_csv(splits_csv, index=False)
    return ann_csv, splits_csv, img_dir


def make_cls_fixture(tmp_path, n_frames=6, n_folds=2):
    """Raw informative frames + an informative-frame split CSV (filename, video_id,
    label, fold, split): every frame is "val" in exactly its home fold."""
    raw_dir = tmp_path / "frames_raw"
    raw_dir.mkdir()
    rows = []
    for i in range(n_frames):
        name = f"f{i:03d}.png"
        cv2.imwrite(str(raw_dir / name), random_frame(seed=20 + i))
        home = i % n_folds
        for fold in range(n_folds):
            rows.append({"filename": name, "video_id": f"vid{i}", "label": (i // 2) % 2,
                         "fold": fold, "split": "val" if fold == home else "train"})
    split_csv = tmp_path / "split_info.csv"
    pd.DataFrame(rows).to_csv(split_csv, index=False)
    return split_csv, raw_dir


def _train_tiny_seg(tmp_path, folds=(0, 1)):
    cfg = tiny_cfg()
    ann_csv, splits_csv, img_dir = make_seg_fixture(tmp_path)
    seg_models_dir = tmp_path / "models" / "tiny"
    for fold in folds:
        train_seg(cfg, fold, str(ann_csv), str(splits_csv), str(img_dir), str(seg_models_dir),
                  mode="normal", epochs=1, batch_size=2, num_workers=0,
                  device=torch.device("cpu"), log=lambda *a: None)
    return cfg, seg_models_dir


def test_grids():
    assert set(SEG_GRID) == {"unetpp_b4_768", "unetpp_b1_256", "unetpp_b0_128",
                            "unet_b4_768", "unet_b1_256", "unet_b0_128"}
    assert {c.seg_arch for c in SEG_GRID.values()} == {"unet", "unetpp"}
    assert {(c.seg_backbone, c.seg_img_size) for c in SEG_GRID.values()} == {
        ("efficientnet-b4", 768), ("efficientnet-b1", 256), ("efficientnet-b0", 128)}
    assert all(c.pretrained for c in SEG_GRID.values())
    assert set(CLS_GRID) == {"cls_b4_512", "cls_b1_256", "cls_b0_128"}
    assert {c.cls_backbone for c in CLS_GRID.values()} == {
        "efficientnet-b4", "efficientnet-b1", "efficientnet-b0"}
    assert {c.cls_img_size for c in CLS_GRID.values()} == {512, 256, 128}
    assert all(c.cls_arch == "efficientnet" and c.pretrained for c in CLS_GRID.values())


def test_mask_postproc():
    mask = np.zeros((64, 64), dtype=np.uint8)
    cv2.ellipse(mask, (32, 32), (20, 20), 0, 0, 360, 1, -1)
    cv2.circle(mask, (5, 5), 3, 1, -1)  # satellite blob: CC must drop it
    cc = largest_cc_mask(mask)
    assert cc.sum() < mask.sum() and cc[5, 5] == 0
    ell = fit_ellipse_on_cc(mask)
    assert ell.shape == mask.shape and ell.sum() > 0
    assert largest_cc_mask(np.zeros((8, 8), dtype=np.uint8)).sum() == 0
    assert fit_ellipse_on_cc(np.zeros((8, 8), dtype=np.uint8)).sum() == 0


def test_seg_models_forward_and_cost():
    x = torch.randn(2, 3, 64, 64)
    for arch in ("unet", "unetpp"):
        cfg = PreprocConfig(name=f"tiny_{arch}", seg_arch=arch, seg_backbone="efficientnet-b0",
                           seg_img_size=64, batch_size=2, epochs=1, pretrained=False)
        model = build_seg_model(cfg, pretrained=False)
        with torch.no_grad():
            assert model(x).shape == (2, 1, 64, 64)
        cost = measure_cost(model, 64, torch.device("cpu"))
        assert cost["params"] > 0 and cost["latency_ms"] > 0 and cost["img_size"] == 64


def test_checkpoint_roundtrip_with_sidecar(tmp_path):
    cfg = tiny_cfg()
    model = build_seg_model(cfg, pretrained=False)
    ckpt = tmp_path / "seg_fold_0.pth"
    save_checkpoint(model, cfg, ckpt)
    assert ckpt.with_suffix(".json").exists()
    loaded = load_seg_model(ckpt, torch.device("cpu"))
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(loaded(x), model.eval()(x))


def test_cls_model_forward_and_sidecar_roundtrip(tmp_path):
    cfg = tiny_cls_cfg()
    model = build_cls_model(cfg, pretrained=False)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert model(x).shape == (2, 1)
    ckpt = tmp_path / "cls_fold_0.pth"
    save_checkpoint(model, cfg, ckpt)
    loaded = load_cls_model(ckpt, torch.device("cpu"))
    with torch.no_grad():
        assert torch.allclose(loaded(x), model.eval()(x))
    try:
        build_cls_model(PreprocConfig(name="bad", cls_backbone="resnet18"), pretrained=False)
        raise AssertionError("expected ValueError for unknown cls_backbone")
    except ValueError:
        pass


def test_train_seg_and_evaluate_seg_end_to_end(tmp_path):
    cfg = tiny_cfg()
    ann_csv, splits_csv, img_dir = make_seg_fixture(tmp_path)
    models_dir = tmp_path / "models"
    res = train_seg(cfg, 0, str(ann_csv), str(splits_csv), str(img_dir), str(models_dir),
                    mode="normal", epochs=1, batch_size=2, num_workers=0,
                    device=torch.device("cpu"), log=lambda *a: None)
    assert Path(res["model"]).exists()
    assert (models_dir / "seg_fold_0.json").exists()
    assert list((models_dir / "runs" / "fold_0").glob("events.*")), "tensorboard events missing"
    assert list((models_dir / "vis").glob("fold0_best_epoch*.png")), "best-IoU 2x5 plot missing"
    out_dir = tmp_path / "eval"
    summary = evaluate_seg(cfg, str(models_dir), str(ann_csv), str(splits_csv), str(img_dir),
                             str(out_dir), folds=[0], batch_size=2, num_workers=0,
                             device=torch.device("cpu"), log=lambda *a: None)
    for f in ["per_image_metrics.csv", "summary.csv"]:
        assert (out_dir / f).exists(), f
    assert {"micro_iou_raw", "micro_iou_cc_ellipse", "postproc_ms", "params", "flops",
            "latency_ms", "seg_img_size", "seg_arch"} <= set(summary.columns)
    assert len(summary) == 1
    assert 0 <= summary["micro_iou_raw"].iloc[0] <= 1
    assert 0 <= summary["micro_iou_cc_ellipse"].iloc[0] <= 1
    assert summary["postproc_ms"].iloc[0] > 0  # measured on the real predicted masks
    assert EVAL_SIZE == 768


def test_train_seg_special_mode_swap_smoke(tmp_path):
    from preproc_experiments.data import SegDataset
    from cropping.segmentation_pipeline import get_transforms
    ann_csv, splits_csv, img_dir = make_seg_fixture(tmp_path, n_train=2, n_val=2, n_folds=2)
    from preproc_experiments.data import load_seg_fold
    train_df, _ = load_seg_fold(str(ann_csv), str(splits_csv), 0)
    ds = SegDataset(train_df, str(img_dir), get_transforms(True, 64), swap=True, k=2, seed=0)
    img, mask = ds[0]
    assert img.shape == (3, 64, 64) and mask.shape == (1, 64, 64)


def test_run_seg_grid_end_to_end(tmp_path):
    from preproc_experiments.run_seg_grid import run_seg_grid
    ann_csv, splits_csv, img_dir = make_seg_fixture(tmp_path)
    out_dir = tmp_path / "seg"
    # patch the grid to a single tiny config for the test
    import preproc_experiments.run_seg_grid as mod
    tiny = tiny_cfg()
    orig = dict(mod.SEG_GRID)
    mod.SEG_GRID.clear()
    mod.SEG_GRID["tiny"] = tiny
    try:
        df = run_seg_grid(str(out_dir), folds=[0], mode="normal", epochs=1, train=True,
                          ann_csv=str(ann_csv), splits_csv=str(splits_csv), img_dir=str(img_dir),
                          num_workers=0, device=torch.device("cpu"), log=lambda *a: None)
    finally:
        mod.SEG_GRID.clear()
        mod.SEG_GRID.update(orig)
    assert len(df) == 1 and df.iloc[0]["config"] == "tiny"
    for f in ["results.csv", "seg_tradeoff.png"]:
        assert (out_dir / f).exists(), f
    assert (out_dir / "models" / "tiny" / "seg_fold_0.pth").exists()
    assert (out_dir / "eval" / "tiny" / "summary.csv").exists()
    assert {"arch", "latency_ms", "postproc_ms", "iou_raw", "iou_cc_ellipse"} <= set(df.columns)


def test_crops_use_both_mask_variants(tmp_path):
    from preproc_experiments.crops import crop_informative_frames
    cfg, seg_models_dir = _train_tiny_seg(tmp_path)
    info_csv, raw_dir = make_cls_fixture(tmp_path)
    crops_dir = tmp_path / "crops" / "tiny"
    n_written, n_skipped = crop_informative_frames(
        cfg, seg_models_dir, str(info_csv), str(raw_dir), str(crops_dir),
        swap=False, folds=[0, 1], batch_size=2, device=torch.device("cpu"), log=lambda *a: None)
    assert n_written + n_skipped == 12  # all 6 frames x 2 variants (val row of their home fold)
    assert n_written == 12
    for variant in ("raw", "cc_ellipse"):
        files = list((crops_dir / variant).rglob("*.png"))
        assert len(files) == 6 and {p.parent.name for p in files} == {"0", "1"}
        for p in files:
            img = cv2.imread(str(p))
            assert img is not None and img.shape[0] == img.shape[1]  # square crop


def test_crops_single_fold_fallback_crops_all_frames(tmp_path):
    """With only a fold-0 seg checkpoint, the crop step must still crop EVERY
    labeled frame with the fold-0 model (fold-0 cls train rows live in other
    home folds), not just the fold-0 val frames."""
    from preproc_experiments.crops import crop_informative_frames
    cfg = tiny_cfg()
    ann_csv, splits_csv, img_dir = make_seg_fixture(tmp_path)
    seg_models_dir = tmp_path / "models" / "tiny"
    train_seg(cfg, 0, str(ann_csv), str(splits_csv), str(img_dir), str(seg_models_dir),
              mode="normal", epochs=1, batch_size=2, num_workers=0,
              device=torch.device("cpu"), log=lambda *a: None)  # fold 0 only
    info_csv, raw_dir = make_cls_fixture(tmp_path, n_frames=6, n_folds=2)
    crops_dir = tmp_path / "crops" / "tiny"
    n_written, _ = crop_informative_frames(
        cfg, seg_models_dir, str(info_csv), str(raw_dir), str(crops_dir),
        swap=False, folds=[0], batch_size=2, device=torch.device("cpu"), log=lambda *a: None)
    assert n_written == 12  # all 6 frames x 2 variants, cropped with the fold-0 model


def test_run_cls_grid_end_to_end(tmp_path):
    from preproc_experiments.crops import crop_informative_frames
    from preproc_experiments.run_cls_grid import run_cls_grid
    cfg_seg, seg_models_dir = _train_tiny_seg(tmp_path)
    info_csv, raw_dir = make_cls_fixture(tmp_path)
    out_dir = tmp_path / "cls_out"
    import preproc_experiments.run_cls_grid as mod
    orig = dict(mod.CLS_GRID)
    mod.CLS_GRID.clear()
    mod.CLS_GRID["tiny_cls"] = tiny_cls_cfg()
    try:
        df = run_cls_grid("tiny", str(out_dir), seg_models_root=str(tmp_path / "models"),
                          folds=[0, 1], mode="normal", epochs=1, patience=0, train=True,
                          info_split_csv=str(info_csv), info_img_dir=str(raw_dir),
                          num_workers=0, device=torch.device("cpu"),
                          log=lambda *a: None, seg_cfg=cfg_seg)
    finally:
        mod.CLS_GRID.clear()
        mod.CLS_GRID.update(orig)
    assert len(df) == 2  # two variants (raw, cc_ellipse) x one cls config
    assert set(df["variant"]) == {"raw", "cc_ellipse"}
    assert set(df["seg_config"]) == {"tiny"} and set(df["seg_arch"]) == {"unetpp"}
    for f in ["results.csv", "cls_tradeoff.png"]:
        assert (out_dir / f).exists(), f
    for variant in ("raw", "cc_ellipse"):
        assert (out_dir / "crops" / "tiny" / variant).exists()
        assert (out_dir / "models" / "tiny" / "tiny_cls" / variant / "cls_fold_0.pth").exists()
        assert (out_dir / "eval" / "tiny" / "tiny_cls" / variant / "summary.csv").exists()
    assert not (out_dir / "models" / "tiny" / "seg").exists()  # cls grid never retrains seg


def test_run_cls_grid_unknown_seg_config(tmp_path):
    from preproc_experiments.run_cls_grid import run_cls_grid
    with pytest.raises(SystemExit):
        run_cls_grid("nope", str(tmp_path / "out"), log=lambda *a: None)


def test_train_cls_and_evaluate_cls_end_to_end(tmp_path):
    from preproc_experiments.crops import crop_informative_frames
    cfg_seg, seg_models_dir = _train_tiny_seg(tmp_path)
    info_csv, raw_dir = make_cls_fixture(tmp_path)
    crops_dir = tmp_path / "crops" / "tiny" / "raw"
    crop_informative_frames(cfg_seg, seg_models_dir, str(info_csv), str(raw_dir),
                            tmp_path / "crops" / "tiny", swap=False, folds=[0, 1], batch_size=2,
                            device=torch.device("cpu"), log=lambda *a: None)
    cls_cfg = tiny_cls_cfg()
    cls_models_dir = tmp_path / "models" / "tiny_cls" / "raw"
    res = train_cls(cls_cfg, 0, str(info_csv), str(crops_dir), str(crops_dir), str(cls_models_dir),
                    epochs=1, batch_size=2, num_workers=0, device=torch.device("cpu"),
                    log=lambda *a: None)
    assert Path(res["model"]).exists()
    assert (cls_models_dir / "cls_fold_0.json").exists()
    assert list((cls_models_dir / "runs" / "fold_0").glob("events.*")), "tensorboard events missing"
    assert not (cls_models_dir / "vis").exists()  # no per-model visualization plots for cls
    out_dir = tmp_path / "eval" / "tiny_cls" / "raw"
    summary = evaluate_cls(cls_cfg, str(cls_models_dir), str(info_csv), str(crops_dir), str(out_dir),
                           folds=[0], batch_size=2, num_workers=0, device=torch.device("cpu"),
                           log=lambda *a: None)
    assert {"pr_auc", "roc_auc", "f1", "acc", "params", "flops", "latency_ms",
            "cls_img_size", "cls_backbone"} <= set(summary.columns)
    assert len(summary) == 1
    for f in ["per_image_metrics.csv", "summary.csv"]:
        assert (out_dir / f).exists(), f


def test_seg_cost_measured_on_cpu_only(tmp_path, monkeypatch):
    """latency_ms must be measured on CPU (like the CC/ellipse postproc), even when
    evaluation itself runs on another device -- fair model-time vs postproc-time."""
    import preproc_experiments.evaluate as ev
    cfg = tiny_cfg()
    ann_csv, splits_csv, img_dir = make_seg_fixture(tmp_path)
    models_dir = tmp_path / "models"
    train_seg(cfg, 0, str(ann_csv), str(splits_csv), str(img_dir), str(models_dir),
              mode="normal", epochs=1, batch_size=2, num_workers=0,
              device=torch.device("cpu"), log=lambda *a: None)
    seen = {}
    orig = ev.measure_cost

    def spy(model, img_size, device, **kw):
        seen["device"] = device
        return orig(model, img_size, device, **kw)

    monkeypatch.setattr(ev, "measure_cost", spy)
    ev.evaluate_seg(cfg, str(models_dir), str(ann_csv), str(splits_csv), str(img_dir),
                    str(tmp_path / "eval"), folds=[0], num_workers=0,
                    device=torch.device("cpu"), log=lambda *a: None)
    assert seen["device"].type == "cpu"


def test_tradeoff_plots_from_synthetic_frames(tmp_path):
    from preproc_experiments.plot import plot_cls_tradeoff, plot_seg_tradeoff
    seg_df = pd.DataFrame([
        {"config": "unetpp_b0_128", "arch": "unetpp", "backbone": "efficientnet-b0",
         "img_size": 128, "latency_ms": 2.0, "postproc_ms": 0.5,
         "iou_raw": 0.80, "iou_cc_ellipse": 0.83},
        {"config": "unet_b0_128", "arch": "unet", "backbone": "efficientnet-b0",
         "img_size": 128, "latency_ms": 1.5, "postproc_ms": 0.5,
         "iou_raw": 0.78, "iou_cc_ellipse": 0.81},
        {"config": "unetpp_b4_768", "arch": "unetpp", "backbone": "efficientnet-b4",
         "img_size": 768, "latency_ms": 20.0, "postproc_ms": 3.0,
         "iou_raw": 0.90, "iou_cc_ellipse": 0.92},
    ])
    png = plot_seg_tradeoff(seg_df, tmp_path / "seg_tradeoff.png")
    assert Path(png).exists()
    cls_df = pd.DataFrame([
        {"seg_arch": "unetpp", "backbone": "efficientnet-b4", "img_size": 512,
         "variant": "raw", "latency_ms": 2.0, "pr_auc": 0.70},
        {"seg_arch": "unetpp", "backbone": "efficientnet-b4", "img_size": 512,
         "variant": "cc_ellipse", "latency_ms": 2.0, "pr_auc": 0.75},
        {"seg_arch": "unet", "backbone": "efficientnet-b0", "img_size": 128,
         "variant": "raw", "latency_ms": 1.5, "pr_auc": 0.68},
        {"seg_arch": "unet", "backbone": "efficientnet-b0", "img_size": 128,
         "variant": "cc_ellipse", "latency_ms": 1.5, "pr_auc": 0.73},
    ])
    png = plot_cls_tradeoff(cls_df, tmp_path / "cls_tradeoff.png")
    assert Path(png).exists()


def test_export_torchscript_lite_roundtrip(tmp_path):
    cfg = tiny_cfg()
    model = build_seg_model(cfg, pretrained=False)
    ckpt = tmp_path / "seg_fold_0.pth"
    save_checkpoint(model, cfg, ckpt)
    out = tmp_path / "seg_fold_0.ptl"
    info = export_torchscript(ckpt, out, optimize=False, log=lambda *a: None)  # optimize_for_inference segfaults on some CPU torch builds
    assert out.exists() and info["img_size"] == 64 and info["params"] > 0
    loaded = torch.jit.load(str(out))
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(loaded(x), model.eval()(x), atol=1e-4)


def test_export_parity_check_on_synthetic_val(tmp_path):
    cfg = tiny_cfg()
    ann_csv, splits_csv, img_dir = make_seg_fixture(tmp_path)
    model = build_seg_model(cfg, pretrained=False)
    ckpt = tmp_path / "seg_fold_0.pth"
    save_checkpoint(model, cfg, ckpt)
    out = tmp_path / "seg_fold_0.ptl"
    export_torchscript(ckpt, out, optimize=False, log=lambda *a: None)
    res = parity_check(ckpt, out, 0, str(ann_csv), str(splits_csv), str(img_dir), n=2,
                       log=lambda *a: None)
    assert res["n"] == 2 and res["max_logit_diff"] < 1e-4


def test_export_onnx_roundtrip(tmp_path):
    pytest.importorskip("onnxruntime")
    import onnxruntime  # noqa: F401
    cfg = tiny_cfg()
    model = build_seg_model(cfg, pretrained=False)
    ckpt = tmp_path / "seg_fold_0.pth"
    save_checkpoint(model, cfg, ckpt)
    out = tmp_path / "seg_fold_0.onnx"
    info = export_onnx(ckpt, out, log=lambda *a: None)
    assert out.exists() and info["backend"] == "onnx" and info["img_size"] == 64
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        ref = model.eval()(x)
    sess = onnxruntime.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = torch.from_numpy(sess.run(None, {"input": x.numpy()})[0])
    assert torch.allclose(got, ref, atol=1e-4)
