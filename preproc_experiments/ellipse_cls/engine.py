"""CPU training, evaluation, and latency measurement for both pipeline families."""

import copy
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader, WeightedRandomSampler

from .configs import BaselineConfig, DirectConfig
from .geometry import (crop_from_mask, decode_ellipse, fit_ellipse_on_cc,
                       largest_cc_mask, render_ellipse)
from .losses import EllipseClassificationLoss
from .metrics import classification_metrics, ellipse_metrics, mask_iou_metrics
from .models import build_direct_model, build_image_classifier, build_seg_model
from .synthetic import CropDataset, SyntheticDataset, _image_tensor


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def dataset_prior(dataset):
    values = np.concatenate([
        dataset.ellipses.mean(axis=0),
        [dataset.labels.mean()],
    ])
    return values.astype(np.float32)


def subset_dataset(dataset, indices):
    indices = np.asarray(indices, dtype=np.int64)
    return SyntheticDataset(dataset.images[indices], dataset.ellipses[indices],
                            dataset.labels[indices], dataset.masks[indices],
                            geometric=dataset.geometric)


def split_task_datasets(dataset, ellipse_train_samples, seed):
    if not 0 < ellipse_train_samples < len(dataset):
        raise ValueError("ellipse_train_samples must be between zero and the training-set size")
    indices = np.random.RandomState(seed + 999).permutation(len(dataset))
    ellipse_indices = indices[:ellipse_train_samples]
    cls_indices = indices[ellipse_train_samples:]
    return subset_dataset(dataset, ellipse_indices), subset_dataset(dataset, cls_indices)


def task_prior(ellipse_dataset, cls_dataset):
    return np.concatenate([ellipse_dataset.ellipses.mean(axis=0),
                           [cls_dataset.labels.mean()]]).astype(np.float32)


def make_loader(dataset, batch_size, training=False, seed=42, weighted=True):
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    shuffle = False
    if training and weighted:
        counts = np.bincount(dataset.labels, minlength=2).astype(np.float64)
        counts[counts == 0] = 1
        weights = 1.0 / counts[dataset.labels]
        sampler = WeightedRandomSampler(torch.from_numpy(weights).double(),
                                        num_samples=len(dataset), generator=generator)
    elif training:
        shuffle = True
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                      num_workers=0, generator=generator)


def _resize_mask(mask, size):
    if mask.shape[:2] == (size, size):
        return mask
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


def _resize_image(image, size):
    if image.shape[:2] == (size, size):
        return image
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


@torch.no_grad()
def evaluate_direct(model, dataset, config: DirectConfig, device, batch_size=64, details=False):
    model.eval()
    eval_dataset = dataset.view(training=False, input_size=config.img_size)
    loader = make_loader(eval_dataset, batch_size, training=False)
    raw_outputs, labels = [], []
    for images, _, batch_labels, _ in loader:
        outputs = model(images.to(device))
        raw_outputs.append(outputs.float().cpu())
        labels.extend(batch_labels.numpy().tolist())
    raw_outputs = torch.cat(raw_outputs)
    ellipses = decode_ellipse(raw_outputs[:, :4]).numpy()
    probabilities = torch.sigmoid(raw_outputs[:, 4]).numpy()
    result = classification_metrics(labels, probabilities)
    result.update(ellipse_metrics(ellipses, dataset, config.eval_size or config.img_size))
    if details:
        return result, {"ellipses": ellipses, "probabilities": probabilities,
                        "labels": np.asarray(labels)}
    return result


def _infinite_batches(loader):
    while True:
        for batch in loader:
            yield batch


def _disjoint_batches(ellipse_loader, cls_loader, ellipse_probability):
    if not 0 < ellipse_probability < 1:
        raise ValueError("ellipse_task_probability must be between zero and one")
    ellipse_iterator = _infinite_batches(ellipse_loader)
    cls_iterator = _infinite_batches(cls_loader)
    steps = max(2, len(ellipse_loader), len(cls_loader))
    credit = 0.0
    for _ in range(steps):
        credit += ellipse_probability
        if credit >= 1.0 - 1e-9:
            credit -= 1.0
            yield (*next(ellipse_iterator), True, False)
        else:
            yield (*next(cls_iterator), False, True)


def _direct_optimizer(model, criterion, config):
    parameters = list(model.parameters()) + list(criterion.parameters())
    if config.backbone_lr > 0:
        head_parameters = [parameter for name, parameter in model.named_parameters()
                           if not name.startswith("backbone.")]
        groups = [{"params": model.backbone.parameters(), "lr": config.backbone_lr},
                  {"params": head_parameters, "lr": config.lr}]
        criterion_parameters = list(criterion.parameters())
        if criterion_parameters:
            groups.append({"params": criterion_parameters, "lr": config.lr})
        optimizer = torch.optim.AdamW(groups, lr=config.lr, weight_decay=config.weight_decay)
    else:
        optimizer = torch.optim.AdamW(parameters, lr=config.lr, weight_decay=config.weight_decay)
    return optimizer, parameters


def _geometry_modules(model):
    modules = [model.backbone]
    if model.is_moments:
        modules.append(model.mask_head)
    elif model.is_spatial:
        modules.extend([model.spatial_conv, model.spatial_head])
    else:
        modules.append(model.ellipse_head)
    return modules


def _classifier_modules(model):
    if model.is_roi:
        modules = [model.roi_head, model.roi_classifier]
        if model.config.head == "moments_roi_early":
            modules.insert(0, model.roi_adapter)
        return modules
    if model.config.head == "single":
        raise ValueError("Staged training requires separate ellipse and classification heads")
    return [model.cls_head]


def _frozen_geometry_modules(model):
    head_modules = [module for module in _geometry_modules(model)
                    if module is not model.backbone]
    if model.uses_spatial_features and model.config.spatial_level >= 0:
        level = model.config.spatial_level
        return list(model.backbone.features[:level + 1]) + head_modules
    return [model.backbone] + head_modules


def _reset_classifier(model, prior):
    for module in _classifier_modules(model):
        for submodule in module.modules():
            if hasattr(submodule, "reset_parameters"):
                submodule.reset_parameters()
    label = float(np.clip(prior[4], 1e-4, 1 - 1e-4))
    bias = float(np.log(label / (1 - label)))
    with torch.no_grad():
        if model.config.head == "moments_roi_early":
            model.roi_adapter[-1].weight.zero_()
            model.roi_adapter[-1].bias.zero_()
        if model.is_roi:
            model.roi_classifier.bias.fill_(bias)
        else:
            model.cls_head.bias.fill_(bias)


def train_direct_staged_classifier_first(config: DirectConfig, splits, device, seed=42,
                                         log=print, ellipse_train_samples=0):
    if ellipse_train_samples <= 0:
        raise ValueError("Staged training requires disjoint ellipse and classification subsets")
    if config.balancing != "fixed":
        raise ValueError("Staged training currently supports fixed loss weights only")
    if config.head not in {"global", "spatial", "moments"}:
        raise ValueError("Classifier-first staging requires global, spatial, or moments head")
    seed_everything(seed)
    ellipse_data, cls_data = split_task_datasets(splits["train"], ellipse_train_samples, seed)
    ellipse_dataset = ellipse_data.view(training=True, seed=seed, input_size=config.img_size)
    cls_dataset = cls_data.view(training=True, seed=seed + 1, input_size=config.img_size,
                                geometric=config.classifier_geometric_augmentation)
    prior = task_prior(ellipse_data, cls_data)
    model = build_direct_model(config, prior=prior).to(device)
    criterion = EllipseClassificationLoss(config).to(device)
    classifier_modules = [model.backbone] + _classifier_modules(model)
    classifier_parameters = [parameter for module in classifier_modules
                             for parameter in module.parameters()]
    if config.backbone_lr > 0:
        head_parameters = [parameter for module in _classifier_modules(model)
                           for parameter in module.parameters()]
        groups = [{"params": model.backbone.parameters(), "lr": config.backbone_lr},
                  {"params": head_parameters, "lr": config.lr}]
        optimizer = torch.optim.AdamW(groups, lr=config.lr, weight_decay=config.weight_decay)
    else:
        optimizer = torch.optim.AdamW(classifier_parameters, lr=config.lr,
                                      weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    cls_loader = make_loader(cls_dataset, config.batch_size, training=True, seed=seed + 1)
    history = []
    best_pr_auc = -1.0
    best_epoch = 0
    best_state = None
    since_best = 0
    for epoch in range(config.epochs):
        model.train()
        loss_sum = 0.0
        n_samples = 0
        for images, ellipse_targets, labels, masks in cls_loader:
            images = images.to(device)
            ellipse_targets = ellipse_targets.to(device)
            labels = labels.to(device)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs, predicted_mask = model.forward_with_mask(images)
            loss, _ = criterion(outputs, ellipse_targets, labels, masks,
                                ellipse_enabled=False, cls_enabled=True,
                                predicted_mask=predicted_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(classifier_parameters, max_norm=5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * images.shape[0]
            n_samples += images.shape[0]
        scheduler.step()
        val_metrics = evaluate_direct(model, splits["val"], config, device)
        row = {"stage": "classifier_pretrain", "epoch": epoch + 1,
               "train_loss": loss_sum / max(1, n_samples)}
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(row)
        log(f"{config.name} classifier pretrain {epoch + 1}/{config.epochs} | "
            f"loss {row['train_loss']:.4f} | val PR-AUC {val_metrics['pr_auc']:.4f}")
        if val_metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = val_metrics["pr_auc"]
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            since_best = 0
        else:
            since_best += 1
            if config.patience > 0 and since_best >= config.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    pretrain_best_epoch = best_epoch
    frozen_pr_auc = best_pr_auc
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    geometry_modules = [module for module in _geometry_modules(model)
                        if module is not model.backbone]
    geometry_parameters = [parameter for module in geometry_modules
                           for parameter in module.parameters()]
    for parameter in geometry_parameters:
        parameter.requires_grad_(True)
    ellipse_loader = make_loader(ellipse_dataset, config.batch_size, training=True,
                                 seed=seed, weighted=False)
    optimizer = torch.optim.AdamW(geometry_parameters, lr=config.lr,
                                  weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.staged_epochs)
    best_iou = -1.0
    best_epoch = 0
    best_state = None
    since_best = 0
    for epoch in range(config.staged_epochs):
        model.train()
        for module in [model.backbone] + _classifier_modules(model):
            module.eval()
        loss_sum = 0.0
        n_samples = 0
        for images, ellipse_targets, labels, masks in ellipse_loader:
            images = images.to(device)
            ellipse_targets = ellipse_targets.to(device)
            labels = labels.to(device)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs, predicted_mask = model.forward_geometry(images)
            loss, _ = criterion(outputs, ellipse_targets, labels, masks,
                                ellipse_enabled=True, cls_enabled=False,
                                predicted_mask=predicted_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(geometry_parameters, max_norm=5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * images.shape[0]
            n_samples += images.shape[0]
        scheduler.step()
        val_metrics = evaluate_direct(model, splits["val"], config, device)
        row = {"stage": "ellipse", "epoch": epoch + 1,
               "train_loss": loss_sum / max(1, n_samples)}
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(row)
        log(f"{config.name} frozen ellipse {epoch + 1}/{config.staged_epochs} | "
            f"loss {row['train_loss']:.4f} | val IoU {val_metrics['macro_iou']:.4f} | "
            f"val PR-AUC {val_metrics['pr_auc']:.4f}")
        if val_metrics["macro_iou"] > best_iou:
            best_iou = val_metrics["macro_iou"]
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            since_best = 0
        else:
            since_best += 1
            if config.patience > 0 and since_best >= config.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    val_metrics = evaluate_direct(model, splits["val"], config, device)
    return {"model": model, "criterion": criterion, "history": history,
            "best_epoch": best_epoch, "pretrain_best_epoch": pretrain_best_epoch,
            "val_metrics": val_metrics, "config": config,
            "ellipse_train_samples": ellipse_train_samples,
            "strategy": "staged_classifier_first", "frozen_pr_auc": frozen_pr_auc}


def train_direct_staged(config: DirectConfig, splits, device, seed=42, log=print,
                        ellipse_train_samples=0):
    if ellipse_train_samples <= 0:
        raise ValueError("Staged training requires disjoint ellipse and classification subsets")
    if config.balancing != "fixed":
        raise ValueError("Staged training currently supports fixed loss weights only")
    seed_everything(seed)
    ellipse_data, cls_data = split_task_datasets(splits["train"], ellipse_train_samples, seed)
    ellipse_dataset = ellipse_data.view(training=True, seed=seed, input_size=config.img_size)
    cls_dataset = cls_data.view(training=True, seed=seed + 1, input_size=config.img_size,
                                geometric=config.classifier_geometric_augmentation)
    prior = task_prior(ellipse_data, cls_data)
    model = build_direct_model(config, prior=prior).to(device)
    criterion = EllipseClassificationLoss(config).to(device)
    ellipse_loader = make_loader(ellipse_dataset, config.batch_size, training=True,
                                 seed=seed, weighted=False)
    optimizer, parameters = _direct_optimizer(model, criterion, config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.staged_epochs)
    history = []
    best_iou = -1.0
    best_epoch = 0
    best_state = None
    since_best = 0
    for epoch in range(config.staged_epochs):
        model.train()
        loss_sum = 0.0
        n_samples = 0
        for images, ellipse_targets, labels, masks in ellipse_loader:
            images = images.to(device)
            ellipse_targets = ellipse_targets.to(device)
            labels = labels.to(device)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs, predicted_mask = model.forward_geometry(images)
            loss, _ = criterion(outputs, ellipse_targets, labels, masks,
                                ellipse_enabled=True, cls_enabled=False,
                                predicted_mask=predicted_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * images.shape[0]
            n_samples += images.shape[0]
        scheduler.step()
        val_metrics = evaluate_direct(model, splits["val"], config, device)
        row = {"stage": "ellipse", "epoch": epoch + 1,
               "train_loss": loss_sum / max(1, n_samples)}
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(row)
        log(f"{config.name} ellipse pretrain {epoch + 1}/{config.staged_epochs} | "
            f"loss {row['train_loss']:.4f} | val IoU {val_metrics['macro_iou']:.4f}")
        if val_metrics["macro_iou"] > best_iou:
            best_iou = val_metrics["macro_iou"]
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            since_best = 0
        else:
            since_best += 1
            if config.patience > 0 and since_best >= config.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    pretrain_best_epoch = best_epoch
    geometry_modules = _frozen_geometry_modules(model)
    for module in geometry_modules:
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    _reset_classifier(model, prior)
    classifier_modules = _classifier_modules(model)
    classifier_parameters = [parameter for module in classifier_modules
                             for parameter in module.parameters()]
    for parameter in classifier_parameters:
        parameter.requires_grad_(True)
    backbone_parameters = [parameter for parameter in model.backbone.parameters()
                           if parameter.requires_grad]
    classifier_parameters.extend(backbone_parameters)
    cls_loader = make_loader(cls_dataset, config.batch_size, training=True, seed=seed + 1)
    classifier_backbone_lr = config.classifier_backbone_lr or config.backbone_lr
    if classifier_backbone_lr > 0 and backbone_parameters:
        head_parameters = [parameter for module in classifier_modules
                           for parameter in module.parameters()]
        optimizer = torch.optim.AdamW([
            {"params": backbone_parameters, "lr": classifier_backbone_lr},
            {"params": head_parameters, "lr": config.lr},
        ], lr=config.lr, weight_decay=config.weight_decay)
    else:
        optimizer = torch.optim.AdamW(classifier_parameters, lr=config.lr,
                                      weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    best_pr_auc = -1.0
    best_epoch = 0
    best_state = None
    since_best = 0
    frozen_iou = None
    for epoch in range(config.epochs):
        model.train()
        for module in geometry_modules:
            module.eval()
        loss_sum = 0.0
        n_samples = 0
        for images, ellipse_targets, labels, masks in cls_loader:
            images = images.to(device)
            ellipse_targets = ellipse_targets.to(device)
            labels = labels.to(device)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs, predicted_mask = model.forward_with_mask(images)
            loss, _ = criterion(outputs, ellipse_targets, labels, masks,
                                ellipse_enabled=False, cls_enabled=True,
                                predicted_mask=predicted_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(classifier_parameters, max_norm=5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * images.shape[0]
            n_samples += images.shape[0]
        scheduler.step()
        val_metrics = evaluate_direct(model, splits["val"], config, device)
        if frozen_iou is None:
            frozen_iou = val_metrics["macro_iou"]
        row = {"stage": "classifier", "epoch": epoch + 1,
               "train_loss": loss_sum / max(1, n_samples)}
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(row)
        log(f"{config.name} classifier {epoch + 1}/{config.epochs} | "
            f"loss {row['train_loss']:.4f} | val IoU {val_metrics['macro_iou']:.4f} | "
            f"val PR-AUC {val_metrics['pr_auc']:.4f}")
        if val_metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = val_metrics["pr_auc"]
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            since_best = 0
        else:
            since_best += 1
            if config.patience > 0 and since_best >= config.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    val_metrics = evaluate_direct(model, splits["val"], config, device)
    return {"model": model, "criterion": criterion, "history": history,
            "best_epoch": best_epoch, "pretrain_best_epoch": pretrain_best_epoch,
            "val_metrics": val_metrics, "config": config,
            "ellipse_train_samples": ellipse_train_samples, "strategy": "staged",
            "frozen_iou": frozen_iou}


def train_direct(config: DirectConfig, splits, device, seed=42, log=print, ellipse_train_samples=0):
    if config.selection not in {"sum", "min"}:
        raise ValueError("selection must be 'sum' or 'min'")
    if config.staged_epochs > 0:
        if config.staged_order == "ellipse_first":
            return train_direct_staged(config, splits, device, seed, log, ellipse_train_samples)
        if config.staged_order == "classifier_first":
            return train_direct_staged_classifier_first(
                config, splits, device, seed, log, ellipse_train_samples)
        raise ValueError("staged_order must be 'ellipse_first' or 'classifier_first'")
    seed_everything(seed)
    disjoint = ellipse_train_samples > 0
    if disjoint:
        ellipse_data, cls_data = split_task_datasets(splits["train"], ellipse_train_samples, seed)
        ellipse_dataset = ellipse_data.view(training=True, seed=seed, input_size=config.img_size)
        cls_dataset = cls_data.view(training=True, seed=seed + 1, input_size=config.img_size,
                                geometric=config.classifier_geometric_augmentation)
        ellipse_loader = make_loader(ellipse_dataset, config.batch_size, training=True,
                                     seed=seed, weighted=False)
        cls_loader = make_loader(cls_dataset, config.batch_size, training=True, seed=seed + 1)
        prior = task_prior(ellipse_data, cls_data)
    else:
        train_dataset = splits["train"].view(training=True, seed=seed, input_size=config.img_size)
        loader = make_loader(train_dataset, config.batch_size, training=True, seed=seed)
        prior = dataset_prior(splits["train"])
    model = build_direct_model(config, prior=prior).to(device)
    criterion = EllipseClassificationLoss(config).to(device)
    optimizer, parameters = _direct_optimizer(model, criterion, config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    best_score = -float("inf")
    best_epoch = 0
    best_model = None
    best_criterion = None
    since_best = 0
    history = []
    for epoch in range(config.epochs):
        model.train()
        criterion.train()
        totals = {}
        counts = {}
        if disjoint:
            batches = _disjoint_batches(ellipse_loader, cls_loader,
                                        config.ellipse_task_probability)
        else:
            batches = ((*batch, True, True) for batch in loader)
        for images, ellipse_targets, labels, masks, ellipse_enabled, cls_enabled in batches:
            images = images.to(device)
            ellipse_targets = ellipse_targets.to(device)
            labels = labels.to(device)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            if ellipse_enabled and not cls_enabled:
                outputs, predicted_mask = model.forward_geometry(images)
            else:
                outputs, predicted_mask = model.forward_with_mask(images)
            loss, components = criterion(outputs, ellipse_targets, labels, masks,
                                         ellipse_enabled=ellipse_enabled, cls_enabled=cls_enabled,
                                         predicted_mask=predicted_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=5.0)
            optimizer.step()
            batch_size = images.shape[0]
            for name, value in components.items():
                if not ellipse_enabled and name in {"ellipse", "parameter", "soft_iou", "ellipse_task_weight"}:
                    continue
                if not cls_enabled and name in {"classification", "cls_task_weight"}:
                    continue
                totals[name] = totals.get(name, 0.0) + float(value) * batch_size
                counts[name] = counts.get(name, 0) + batch_size
        scheduler.step()
        train_values = {name: totals[name] / max(1, counts[name]) for name in totals}
        val_metrics = evaluate_direct(model, splits["val"], config, device)
        if config.selection == "min":
            val_score = min(val_metrics["macro_iou"], val_metrics["pr_auc"])
        else:
            val_score = val_metrics["macro_iou"] + val_metrics["pr_auc"]
        row = {"epoch": epoch + 1, "val_score": val_score}
        row.update({f"train_{key}": value for key, value in train_values.items()})
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(row)
        log(f"{config.name} epoch {epoch + 1}/{config.epochs} | "
            f"loss {train_values['total']:.4f} | ellipse {train_values['ellipse']:.4f} | "
            f"cls {train_values['classification']:.4f} | val IoU {val_metrics['macro_iou']:.4f} | "
            f"val PR-AUC {val_metrics['pr_auc']:.4f}")
        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch + 1
            best_model = copy.deepcopy(model.state_dict())
            best_criterion = copy.deepcopy(criterion.state_dict())
            since_best = 0
        else:
            since_best += 1
            if config.patience > 0 and since_best >= config.patience:
                break
    if best_model is not None:
        model.load_state_dict(best_model)
        criterion.load_state_dict(best_criterion)
    val_metrics = evaluate_direct(model, splits["val"], config, device)
    return {"model": model, "criterion": criterion, "history": history,
            "best_epoch": best_epoch, "val_metrics": val_metrics, "config": config,
            "ellipse_train_samples": ellipse_train_samples}


@torch.no_grad()
def predict_seg_masks(model, dataset, config: BaselineConfig, device, batch_size=64):
    model.eval()
    eval_dataset = dataset.view(training=False, input_size=config.img_size)
    loader = make_loader(eval_dataset, batch_size, training=False)
    probabilities = []
    for images, _, _, _ in loader:
        logits = model(images.to(device))
        probabilities.append(torch.sigmoid(logits)[:, 0].float().cpu().numpy())
    return np.concatenate(probabilities)


def _seg_epoch_metrics(model, dataset, config, device):
    probabilities = predict_seg_masks(model, dataset, config, device)
    predicted = [(probability > 0.5).astype(np.uint8) for probability in probabilities]
    target = [_resize_mask(mask, config.img_size) for mask in dataset.masks]
    return mask_iou_metrics(predicted, target)


def train_seg(config: BaselineConfig, splits, device, seed=42, log=print):
    seed_everything(seed)
    train_dataset = splits["train"].view(training=True, seed=seed, input_size=config.img_size)
    model = build_seg_model(config).to(device)
    loader = make_loader(train_dataset, config.batch_size, training=True, seed=seed, weighted=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.seg_lr,
                                  weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.seg_epochs)
    dice = smp.losses.DiceLoss(smp.losses.BINARY_MODE, from_logits=True)
    best_iou = -1.0
    best_epoch = 0
    best_model = None
    since_best = 0
    history = []
    for epoch in range(config.seg_epochs):
        model.train()
        loss_sum = 0.0
        n_samples = 0
        for images, _, _, masks in loader:
            images = images.to(device)
            masks = masks.to(device).unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = dice(logits, masks)
            if config.seg_bce_weight:
                loss = loss + config.seg_bce_weight * F.binary_cross_entropy_with_logits(logits, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * images.shape[0]
            n_samples += images.shape[0]
        scheduler.step()
        val_metrics = _seg_epoch_metrics(model, splits["val"], config, device)
        row = {"epoch": epoch + 1, "train_loss": loss_sum / max(1, n_samples),
               "val_macro_iou": val_metrics["macro_iou"],
               "val_micro_iou": val_metrics["micro_iou"]}
        history.append(row)
        log(f"{config.name} seg epoch {epoch + 1}/{config.seg_epochs} | "
            f"loss {row['train_loss']:.4f} | val raw IoU {val_metrics['macro_iou']:.4f}")
        if val_metrics["macro_iou"] > best_iou:
            best_iou = val_metrics["macro_iou"]
            best_epoch = epoch + 1
            best_model = copy.deepcopy(model.state_dict())
            since_best = 0
        else:
            since_best += 1
            if config.patience > 0 and since_best >= config.patience:
                break
    if best_model is not None:
        model.load_state_dict(best_model)
    return {"model": model, "history": history, "best_epoch": best_epoch}


@torch.no_grad()
def evaluate_image_classifier(model, images, labels, config: BaselineConfig, device,
                              batch_size=64, details=False):
    model.eval()
    dataset = CropDataset(images, labels, training=False, input_size=config.img_size)
    loader = make_loader(dataset, batch_size, training=False, weighted=False)
    probabilities = []
    for batch_images, _ in loader:
        logits = model(batch_images.to(device))
        probabilities.extend(torch.sigmoid(logits)[:, 0].float().cpu().numpy().tolist())
    result = classification_metrics(labels, probabilities)
    if details:
        return result, np.asarray(probabilities)
    return result


def train_classifier(config: BaselineConfig, train_images, train_labels, val_images, val_labels,
                     prior, device, seed=42, log=print):
    seed_everything(seed + 100)
    train_dataset = CropDataset(train_images, train_labels, training=True, seed=seed,
                                input_size=config.img_size)
    model = build_image_classifier(config, prior=prior).to(device)
    loader = make_loader(train_dataset, config.batch_size, training=True, seed=seed)
    if config.cls_backbone_lr > 0:
        optimizer = torch.optim.AdamW([
            {"params": model.features.parameters(), "lr": config.cls_backbone_lr},
            {"params": model.classifier.parameters(), "lr": config.cls_lr},
        ], lr=config.cls_lr, weight_decay=config.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.cls_lr,
                                      weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.cls_epochs)
    best_score = -float("inf")
    best_epoch = 0
    best_model = None
    since_best = 0
    history = []
    for epoch in range(config.cls_epochs):
        model.train()
        loss_sum = 0.0
        n_samples = 0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device).float()
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)[:, 0]
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * images.shape[0]
            n_samples += images.shape[0]
        scheduler.step()
        val_metrics = evaluate_image_classifier(model, val_images, val_labels, config, device)
        row = {"epoch": epoch + 1, "train_loss": loss_sum / max(1, n_samples)}
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(row)
        log(f"{config.name} cls epoch {epoch + 1}/{config.cls_epochs} | "
            f"loss {row['train_loss']:.4f} | val PR-AUC {val_metrics['pr_auc']:.4f}")
        if val_metrics["pr_auc"] > best_score:
            best_score = val_metrics["pr_auc"]
            best_epoch = epoch + 1
            best_model = copy.deepcopy(model.state_dict())
            since_best = 0
        else:
            since_best += 1
            if config.patience > 0 and since_best >= config.patience:
                break
    if best_model is not None:
        model.load_state_dict(best_model)
    return {"model": model, "history": history, "best_epoch": best_epoch}


def predict_pipeline(seg_model, dataset, config: BaselineConfig, device):
    probabilities = predict_seg_masks(seg_model, dataset, config, device)
    eval_size = config.eval_size or config.img_size
    raw_masks, fitted_masks, crops, targets = [], [], [], []
    for image, probability, ellipse in zip(dataset.images, probabilities, dataset.ellipses):
        model_image = _resize_image(image, config.img_size)
        model_raw = (probability > 0.5).astype(np.uint8)
        model_fitted = fit_ellipse_on_cc(largest_cc_mask(model_raw))
        crops.append(crop_from_mask(model_image, model_fitted, out_size=config.img_size))
        metric_probability = cv2.resize(probability, (eval_size, eval_size),
                                        interpolation=cv2.INTER_LINEAR)
        raw = (metric_probability > 0.5).astype(np.uint8)
        fitted = fit_ellipse_on_cc(largest_cc_mask(raw))
        raw_masks.append(raw)
        fitted_masks.append(fitted)
        targets.append(render_ellipse(ellipse, eval_size))
    result = {
        "raw_masks": raw_masks,
        "fitted_masks": fitted_masks,
        "crops": np.stack(crops),
        "target_masks": targets,
    }
    raw_metrics = mask_iou_metrics(raw_masks, targets)
    fitted_metrics = mask_iou_metrics(fitted_masks, targets)
    result["metrics"] = {
        "seg_raw_macro_iou": raw_metrics["macro_iou"],
        "seg_raw_micro_iou": raw_metrics["micro_iou"],
        "seg_macro_iou": fitted_metrics["macro_iou"],
        "seg_micro_iou": fitted_metrics["micro_iou"],
    }
    return result


def cross_fit_crops(config: BaselineConfig, dataset, device, seed=42, log=print):
    crops = np.empty((len(dataset), config.img_size, config.img_size, 3), dtype=np.uint8)
    histories = []
    indices = np.arange(len(dataset))
    for fold in range(2):
        crop_indices = indices[indices % 2 == fold]
        fit_indices = indices[indices % 2 != fold]
        fold_config = copy.deepcopy(config)
        fold_config.name = f"{config.name}_cross_{fold}"
        fold_config.cross_fit = False
        fold_splits = {"train": subset_dataset(dataset, fit_indices),
                       "val": subset_dataset(dataset, crop_indices)}
        fold_result = train_seg(fold_config, fold_splits, device, seed=seed + 101 + fold, log=log)
        fold_dataset = subset_dataset(dataset, crop_indices)
        predictions = predict_pipeline(fold_result["model"], fold_dataset, fold_config, device)
        crops[crop_indices] = predictions["crops"]
        histories.append(fold_result["history"])
        log(f"{config.name}: cross-fit fold {fold} cropped {len(crop_indices)} frames "
            f"with a model trained on the other {len(fit_indices)}")
    return crops, histories


def train_baseline(config: BaselineConfig, splits, device, seed=42, log=print,
                   ellipse_train_samples=0):
    disjoint = ellipse_train_samples > 0
    if disjoint and config.cross_fit:
        raise ValueError("Disjoint task subsets are already leakage-free; disable cross_fit")
    if disjoint:
        ellipse_data, cls_data = split_task_datasets(splits["train"], ellipse_train_samples, seed)
        seg_result = train_seg(config, {"train": ellipse_data, "val": splits["val"]},
                               device, seed=seed, log=log)
        seg_model = seg_result["model"]
        train_crops = predict_pipeline(seg_model, cls_data, config, device)["crops"]
        train_labels = cls_data.labels
        prior = task_prior(ellipse_data, cls_data)
    else:
        seg_result = train_seg(config, splits, device, seed=seed, log=log)
        seg_model = seg_result["model"]
        train_labels = splits["train"].labels
        prior = dataset_prior(splits["train"])
    cross_fit_history = None
    if not disjoint and config.cross_fit:
        train_crops, cross_fit_history = cross_fit_crops(config, splits["train"], device,
                                                         seed=seed, log=log)
    elif not disjoint:
        train_crops = predict_pipeline(seg_model, splits["train"], config, device)["crops"]
    val_predictions = predict_pipeline(seg_model, splits["val"], config, device)
    cls_result = train_classifier(
        config, train_crops, train_labels,
        val_predictions["crops"], splits["val"].labels, prior, device,
        seed=seed, log=log,
    )
    val_metrics = dict(val_predictions["metrics"])
    val_metrics.update(evaluate_image_classifier(
        cls_result["model"], val_predictions["crops"], splits["val"].labels, config, device))
    return {"seg_model": seg_model, "cls_model": cls_result["model"],
            "seg_history": seg_result["history"], "cls_history": cls_result["history"],
            "cross_fit_history": cross_fit_history,
            "seg_best_epoch": seg_result["best_epoch"], "cls_best_epoch": cls_result["best_epoch"],
            "val_metrics": val_metrics, "config": config,
            "ellipse_train_samples": ellipse_train_samples}


def evaluate_baseline(result, dataset, device, details=False):
    config = result["config"]
    predictions = predict_pipeline(result["seg_model"], dataset, config, device)
    metrics = dict(predictions["metrics"])
    cls_metrics, probabilities = evaluate_image_classifier(
        result["cls_model"], predictions["crops"], dataset.labels, config, device, details=True)
    metrics.update(cls_metrics)
    if details:
        return metrics, {"probabilities": probabilities, "labels": dataset.labels,
                         "predictions": predictions}
    return metrics


@torch.no_grad()
def measure_direct_cost(model, config: DirectConfig, device, warmup=2, iters=10):
    model.eval()
    images = torch.randn(1, 3, config.img_size, config.img_size, device=device)
    for _ in range(warmup):
        model(images)
    start = time.perf_counter()
    for _ in range(iters):
        model(images)
    latency = (time.perf_counter() - start) / iters * 1000
    return {"params": sum(parameter.numel() for parameter in model.parameters()),
            "latency_ms": latency, "img_size": config.img_size}


@torch.no_grad()
def measure_baseline_cost(result, dataset, device, warmup=2, iters=10):
    config = result["config"]
    seg_model = result["seg_model"].eval()
    cls_model = result["cls_model"].eval()
    image = _resize_image(dataset.images[0], config.img_size)
    images = _image_tensor(image, config.img_size).unsqueeze(0).to(device)

    def infer():
        probability = torch.sigmoid(seg_model(images))[0, 0].float().cpu().numpy()
        fitted = fit_ellipse_on_cc(probability > 0.5)
        crop = crop_from_mask(image, fitted, out_size=config.img_size)
        crop_tensor = _image_tensor(crop, config.img_size).unsqueeze(0).to(device)
        cls_model(crop_tensor)

    for _ in range(warmup):
        infer()
    start = time.perf_counter()
    for _ in range(iters):
        infer()
    latency = (time.perf_counter() - start) / iters * 1000
    params = sum(parameter.numel() for parameter in seg_model.parameters())
    params += sum(parameter.numel() for parameter in cls_model.parameters())
    return {"params": params, "latency_ms": latency, "img_size": config.img_size}
