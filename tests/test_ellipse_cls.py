"""CPU-only tests for the direct ellipse/classification benchmark."""

import numpy as np
import pytest
import torch

from preproc_experiments.ellipse_cls.configs import BaselineConfig, DataConfig, DirectConfig
from preproc_experiments.ellipse_cls.engine import (evaluate_baseline, evaluate_direct,
                                                    measure_baseline_cost, train_baseline,
                                                    train_direct)
from preproc_experiments.ellipse_cls.geometry import (crop_from_mask, decode_ellipse,
                                                      ellipse_moments, encode_ellipse,
                                                      encode_ellipse_np, fit_ellipse_on_cc,
                                                      render_ellipse, soft_ellipse_mask)
from preproc_experiments.ellipse_cls.losses import EllipseClassificationLoss
from preproc_experiments.ellipse_cls.models import build_direct_model, load_direct_checkpoint
from preproc_experiments.ellipse_cls.synthetic import generate_split, generate_splits


def tiny_splits():
    return generate_splits(DataConfig(train_samples=16, val_samples=8, test_samples=8,
                                      img_size=64, positive_rate=0.5, seed=7))


def test_synthetic_data_is_reproducible_and_geometry_roundtrips():
    first = generate_split(8, 11, img_size=64, positive_rate=0.5)
    second = generate_split(8, 11, img_size=64, positive_rate=0.5)
    assert np.array_equal(first.images, second.images)
    assert np.array_equal(first.ellipses, second.ellipses)
    assert set(first.labels) == {0, 1}
    encoded = torch.from_numpy(np.stack([encode_ellipse_np(value) for value in first.ellipses]))
    decoded = decode_ellipse(encoded).numpy()
    assert np.allclose(decoded, first.ellipses, atol=1e-6)
    mask = render_ellipse(first.ellipses[0], 64)
    fitted = fit_ellipse_on_cc(mask)
    intersection = np.logical_and(fitted, mask).sum()
    union = np.logical_or(fitted, mask).sum()
    assert intersection / union > 0.95
    crop = crop_from_mask(first.images[0], fitted, out_size=32)
    assert crop.shape == (32, 32, 3)


def test_mask_moments_recover_ellipse_parameters():
    dataset = generate_split(8, 17, img_size=64, positive_rate=0.5)
    raw = torch.from_numpy(np.stack([encode_ellipse_np(value) for value in dataset.ellipses]))
    probability = soft_ellipse_mask(decode_ellipse(raw), (64, 64), 0.01)
    recovered = ellipse_moments(probability)
    assert torch.allclose(decode_ellipse(encode_ellipse(recovered)), recovered, atol=1e-5)
    for ellipse, target in zip(recovered.detach().numpy(), dataset.ellipses):
        predicted = render_ellipse(ellipse, 64) > 0.5
        expected = render_ellipse(target, 64) > 0.5
        intersection = np.logical_and(predicted, expected).sum()
        union = np.logical_or(predicted, expected).sum()
        assert intersection / max(1, union) > 0.95


def test_geometric_augmentation_preserves_ellipse_targets():
    dataset = generate_split(8, 23, img_size=64, positive_rate=0.5,
                             geometric_augmentation=True).view(training=True, seed=5, input_size=64)
    for index in range(len(dataset)):
        _, target, _, mask = dataset[index]
        ellipse = decode_ellipse(target.unsqueeze(0))[0].numpy()
        rendered = render_ellipse(ellipse, 64)
        augmented = mask.numpy() > 0.5
        intersection = np.logical_and(rendered, augmented).sum()
        union = np.logical_or(rendered, augmented).sum()
        assert intersection / max(1, union) > 0.85


def test_all_direct_heads_forward_and_backward():
    dataset = generate_split(4, 3, img_size=64, positive_rate=0.5)
    images, targets, labels, masks = dataset.view(training=False, input_size=64)[0]
    images = images.unsqueeze(0).repeat(2, 1, 1, 1)
    targets = targets.unsqueeze(0).repeat(2, 1)
    masks = masks.unsqueeze(0).repeat(2, 1, 1)
    labels = torch.tensor([labels, labels])
    heads = ("single", "global", "attention", "roi", "spatial", "spatial_attention",
             "spatial_roi", "moments", "moments_attention", "moments_roi", "moments_roi_early")
    for head in heads:
        uses_spatial = head.startswith("spatial") or head.startswith("moments")
        config = DirectConfig(head=head, spatial_level=3 if uses_spatial else -1,
                              img_size=64, epochs=1, iou_size=64 if head.startswith("moments") else 32)
        model = build_direct_model(config)
        outputs, predicted_mask = model.forward_with_mask(images)
        assert outputs.shape == (2, 5)
        assert model(images).shape == (2, 5)
        if head.startswith("moments"):
            assert predicted_mask.shape == (2, 1, 64, 64)
        else:
            assert predicted_mask is None
        loss, components = EllipseClassificationLoss(config)(
            outputs, targets, labels, masks, predicted_mask=predicted_mask)
        loss.backward()
        assert torch.isfinite(loss)
        assert float(components["soft_iou"]) >= 0


def test_geometry_only_forward_matches_full_and_skips_later_blocks():
    config = DirectConfig(head="moments_roi", spatial_level=3, img_size=64, iou_size=64)
    model = build_direct_model(config)
    images = torch.randn(2, 3, 64, 64)
    model.eval()
    with torch.no_grad():
        full, full_mask = model.forward_with_mask(images)
        geometry, geometry_mask = model.forward_geometry(images)
    assert torch.allclose(geometry[:, :4], full[:, :4], atol=1e-6)
    assert torch.allclose(geometry_mask, full_mask, atol=1e-6)
    model.train()
    later_state = {name: value.clone() for name, value in model.state_dict().items()
                   if name.startswith("backbone.features.4.") and
                   (name.endswith("running_mean") or name.endswith("running_var") or
                    name.endswith("num_batches_tracked"))}
    assert later_state
    model.forward_geometry(images)
    for name, value in model.state_dict().items():
        if name in later_state:
            assert torch.equal(value, later_state[name])


def test_direct_checkpoint_roundtrip(tmp_path):
    config = DirectConfig(head="moments_attention", spatial_level=3, img_size=64,
                          iou_size=64, pretrained=False)
    model = build_direct_model(config).eval()
    path = tmp_path / "direct.pt"
    torch.save({"model_state": model.state_dict(), "config": config.to_dict()}, path)
    loaded, _ = load_direct_checkpoint(path, torch.device("cpu"))
    images = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(loaded(images), model(images), atol=1e-6)


def test_uncertainty_loss_updates_log_variances():
    config = DirectConfig(balancing="uncertainty")
    criterion = EllipseClassificationLoss(config)
    outputs = torch.randn(3, 5, requires_grad=True)
    targets = torch.randn(3, 4)
    labels = torch.tensor([0, 1, 0])
    masks = torch.ones(3, 32, 32)
    loss, _ = criterion(outputs, targets, labels, masks)
    loss.backward()
    assert criterion.log_ellipse_variance.grad is not None
    assert criterion.log_cls_variance.grad is not None


def test_missing_task_loss_masks_gradients():
    criterion = EllipseClassificationLoss(DirectConfig())
    targets = torch.randn(3, 4)
    labels = torch.tensor([0, 1, 0])
    masks = torch.ones(3, 32, 32)
    outputs = torch.randn(3, 5, requires_grad=True)
    loss, _ = criterion(outputs, targets, labels, masks, ellipse_enabled=False, cls_enabled=True)
    loss.backward()
    assert torch.count_nonzero(outputs.grad[:, :4]) == 0
    assert torch.count_nonzero(outputs.grad[:, 4]) > 0
    outputs = torch.randn(3, 5, requires_grad=True)
    loss, _ = criterion(outputs, targets, labels, masks, ellipse_enabled=True, cls_enabled=False)
    loss.backward()
    assert torch.count_nonzero(outputs.grad[:, :4]) > 0
    assert torch.count_nonzero(outputs.grad[:, 4]) == 0


def test_identical_ellipse_parameters_have_unit_soft_iou():
    dataset = generate_split(4, 19, img_size=64, positive_rate=0.5)
    targets = torch.from_numpy(np.stack([encode_ellipse_np(value) for value in dataset.ellipses]))
    outputs = torch.cat([targets, torch.zeros(4, 1)], dim=1)
    config = DirectConfig(iou_size=64, iou_temperature=0.02)
    _, components = EllipseClassificationLoss(config)(
        outputs, targets, torch.from_numpy(dataset.labels), torch.from_numpy(dataset.masks).float())
    assert float(components["soft_iou"]) == pytest.approx(1.0)
    assert float(components["ellipse"]) == pytest.approx(0.0, abs=1e-6)


def test_tiny_direct_training_and_evaluation():
    splits = tiny_splits()
    config = DirectConfig(name="tiny", img_size=64, epochs=1, batch_size=4, patience=0)
    result = train_direct(config, splits, torch.device("cpu"), seed=7, log=lambda *args: None)
    metrics, details = evaluate_direct(result["model"], splits["test"], config,
                                       torch.device("cpu"), details=True)
    assert len(result["history"]) == 1
    assert 0 <= metrics["macro_iou"] <= 1
    assert 0 <= metrics["pr_auc"] <= 1
    assert details["ellipses"].shape == (8, 4)
    assert details["probabilities"].shape == (8,)


def test_tiny_two_stage_training_evaluation_and_cost():
    splits = tiny_splits()
    config = BaselineConfig(img_size=64, seg_epochs=1, cls_epochs=1,
                            batch_size=4, cross_fit=True, patience=0)
    result = train_baseline(config, splits, torch.device("cpu"), seed=7, log=lambda *args: None)
    metrics = evaluate_baseline(result, splits["test"], torch.device("cpu"))
    cost = measure_baseline_cost(result, splits["test"], torch.device("cpu"), warmup=0, iters=1)
    assert len(result["seg_history"]) == 1
    assert len(result["cls_history"]) == 1
    assert len(result["cross_fit_history"]) == 2
    assert 0 <= metrics["seg_macro_iou"] <= 1
    assert 0 <= metrics["pr_auc"] <= 1
    assert cost["params"] > 0 and cost["latency_ms"] > 0


def test_tiny_disjoint_task_training():
    splits = tiny_splits()
    direct_config = DirectConfig(name="tiny_disjoint", img_size=64, epochs=1,
                                 batch_size=4, patience=0)
    direct = train_direct(direct_config, splits, torch.device("cpu"), seed=7,
                          log=lambda *args: None, ellipse_train_samples=4)
    assert direct["ellipse_train_samples"] == 4
    assert len(direct["history"]) == 1
    baseline_config = BaselineConfig(img_size=64, seg_epochs=1, cls_epochs=1,
                                     batch_size=4, patience=0)
    baseline = train_baseline(baseline_config, splits, torch.device("cpu"), seed=7,
                              log=lambda *args: None, ellipse_train_samples=4)
    assert baseline["ellipse_train_samples"] == 4
    metrics = evaluate_baseline(baseline, splits["test"], torch.device("cpu"))
    assert 0 <= metrics["pr_auc"] <= 1


def test_staged_training_keeps_frozen_geometry_constant():
    splits = tiny_splits()
    config = DirectConfig(name="tiny_staged", head="moments", spatial_level=3,
                          img_size=64, iou_size=64, staged_epochs=1, epochs=2,
                          batch_size=4, patience=0)
    result = train_direct(config, splits, torch.device("cpu"), seed=7,
                          log=lambda *args: None, ellipse_train_samples=4)
    rows = [row for row in result["history"] if row["stage"] == "classifier"]
    assert result["strategy"] == "staged"
    assert len(rows) == 2
    assert rows[0]["val_macro_iou"] == pytest.approx(rows[1]["val_macro_iou"], abs=1e-7)


def test_early_roi_staging_trains_adapter_without_changing_geometry():
    splits = tiny_splits()
    config = DirectConfig(name="tiny_early_roi", head="moments_roi_early", spatial_level=3,
                          img_size=64, iou_size=64, staged_epochs=1, epochs=2,
                          batch_size=4, patience=0)
    result = train_direct(config, splits, torch.device("cpu"), seed=7,
                          log=lambda *args: None, ellipse_train_samples=4)
    rows = [row for row in result["history"] if row["stage"] == "classifier"]
    assert len(rows) == 2
    assert rows[0]["val_macro_iou"] == pytest.approx(rows[1]["val_macro_iou"], abs=1e-7)
    assert torch.count_nonzero(result["model"].roi_adapter[-1].weight) > 0


def test_early_roi_classifier_is_finite_under_float16_autocast():
    torch.manual_seed(7)
    config = DirectConfig(name="tiny_early_roi_amp", head="moments_roi_early",
                          spatial_level=3, img_size=64, iou_size=64, pretrained=False)
    model = build_direct_model(config).eval()
    features = (torch.randn(2, 40, 8, 8) * 1e6).requires_grad_()
    ellipse = torch.tensor([[0.5, 0.5, 0.01, 0.01],
                            [0.0, 0.0, 0.006, 1.0]])

    with torch.autocast("cpu", dtype=torch.float16):
        logit = model._classify_roi_early(features, ellipse)

    assert torch.isfinite(logit).all()
    logit.sum().backward()
    assert torch.isfinite(features.grad).all()


def test_classifier_first_staging_keeps_frozen_classification_constant():
    splits = tiny_splits()
    config = DirectConfig(name="tiny_classifier_first", head="moments", spatial_level=3,
                          img_size=64, iou_size=64, staged_epochs=2, epochs=1,
                          staged_order="classifier_first", batch_size=4, patience=0)
    result = train_direct(config, splits, torch.device("cpu"), seed=7,
                          log=lambda *args: None, ellipse_train_samples=4)
    rows = [row for row in result["history"] if row["stage"] == "ellipse"]
    assert result["strategy"] == "staged_classifier_first"
    assert len(rows) == 2
    assert rows[0]["val_pr_auc"] == pytest.approx(rows[1]["val_pr_auc"], abs=1e-7)
    assert result["val_metrics"]["pr_auc"] == pytest.approx(result["frozen_pr_auc"], abs=1e-7)
