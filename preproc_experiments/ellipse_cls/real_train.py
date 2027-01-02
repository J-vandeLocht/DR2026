"""Staged direct-model training on separate real ellipse and classification folds."""

import copy
import gc

import numpy as np
import torch

from .configs import DirectConfig
from .engine import (_classifier_modules, _direct_optimizer, _frozen_geometry_modules,
                     _reset_classifier, seed_everything)
from .losses import EllipseClassificationLoss
from .models import build_direct_model
from .real_data import evaluate_real_direct, make_real_loader, real_task_prior


def _step(optimizer, parameters, loss, scaler):
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(parameters, max_norm=5.0)
    scaler.step(optimizer)
    scaler.update()


def save_direct_real_checkpoint(result, path, fold):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": result["model"].state_dict(),
        "criterion_state": result["criterion"].state_dict(),
        "config": result["config"].to_dict(),
        "history": result["history"],
        "best_epoch": result["best_epoch"],
        "pretrain_best_epoch": result.get("pretrain_best_epoch"),
        "strategy": result.get("strategy", "staged"),
        "frozen_iou": result.get("frozen_iou"),
        "val_metrics": result["val_metrics"],
        "fold": fold,
        "real_data": True,
    }, path)


def train_direct_real(config: DirectConfig, tasks, device, seed=42, num_workers=4,
                      eval_batch_size=64, eval_workers=None, amp=False, log=print):
    """Train geometry and classification separately on unpaired real annotations."""
    if config.staged_epochs <= 0 or config.epochs <= 0:
        raise ValueError("Real disjoint training requires positive staged_epochs and epochs")
    if config.staged_order != "ellipse_first":
        raise ValueError("Real disjoint training currently supports ellipse_first only")
    if config.balancing != "fixed":
        raise ValueError("Real staged training supports fixed loss weights only")
    required = {"ellipse_train", "cls_train", "ellipse_val", "cls_val"}
    if set(tasks) != required:
        raise ValueError(f"tasks must contain exactly {sorted(required)}")
    if not all(len(tasks[name]) for name in required):
        raise ValueError("Real train/validation task datasets must all be non-empty")
    if len(np.unique(tasks["cls_train"].labels)) < 2 or len(np.unique(tasks["cls_val"].labels)) < 2:
        raise ValueError("Real classification train and validation folds must both contain both classes")
    eval_workers = num_workers if eval_workers is None else eval_workers
    use_amp = amp and device.type == "cuda"
    seed_everything(seed)
    prior = real_task_prior(tasks["ellipse_train"], tasks["cls_train"])
    model = build_direct_model(config, prior=prior).to(device)
    criterion = EllipseClassificationLoss(config).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pin_memory = device.type == "cuda"

    def validate(tasks_to_evaluate):
        return evaluate_real_direct(
            model, tasks["ellipse_val"], tasks["cls_val"], config, device,
            batch_size=eval_batch_size, num_workers=eval_workers,
            amp=use_amp, tasks=tasks_to_evaluate)

    ellipse_dataset = tasks["ellipse_train"].view(
        training=True, seed=seed, input_size=config.img_size, geometric=True)
    ellipse_loader = make_real_loader(
        ellipse_dataset, config.batch_size, training=True, seed=seed,
        weighted=False, num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=True)
    optimizer, parameters = _direct_optimizer(model, criterion, config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.staged_epochs)
    history = []
    best_iou = -float("inf")
    best_epoch = 0
    best_state = None
    since_best = 0
    for epoch in range(config.staged_epochs):
        model.train()
        criterion.train()
        loss_sum = 0.0
        n_samples = 0
        for images, ellipse_targets, labels, masks in ellipse_loader:
            images = images.to(device, non_blocking=True)
            ellipse_targets = ellipse_targets.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs, predicted_mask = model.forward_geometry(images)
                loss, _ = criterion(
                    outputs, ellipse_targets, labels, masks,
                    ellipse_enabled=True, cls_enabled=False, predicted_mask=predicted_mask)
            _step(optimizer, parameters, loss, scaler)
            loss_sum += float(loss.detach()) * images.shape[0]
            n_samples += images.shape[0]
        scheduler.step()
        val_metrics = validate(("ellipse",))
        row = {"stage": "ellipse", "epoch": epoch + 1,
               "train_loss": loss_sum / max(1, n_samples)}
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(row)
        log(f"{config.name} geometry {epoch + 1}/{config.staged_epochs} | "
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
    if best_state is None:
        raise RuntimeError(f"No finite geometry checkpoint was produced for {config.name}")
    model.load_state_dict(best_state)
    pretrain_best_epoch = best_epoch
    del ellipse_loader
    gc.collect()

    geometry_modules = _frozen_geometry_modules(model)
    for module in geometry_modules:
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    _reset_classifier(model, prior)
    classifier_modules = _classifier_modules(model)
    head_parameters = [parameter for module in classifier_modules
                       for parameter in module.parameters()]
    for parameter in head_parameters:
        parameter.requires_grad_(True)
    backbone_parameters = [parameter for parameter in model.backbone.parameters()
                           if parameter.requires_grad]
    classifier_parameters = head_parameters + backbone_parameters
    classifier_backbone_lr = config.classifier_backbone_lr or config.backbone_lr
    if classifier_backbone_lr > 0 and backbone_parameters:
        optimizer = torch.optim.AdamW([
            {"params": backbone_parameters, "lr": classifier_backbone_lr},
            {"params": head_parameters, "lr": config.lr},
        ], lr=config.lr, weight_decay=config.weight_decay)
    else:
        optimizer = torch.optim.AdamW(classifier_parameters, lr=config.lr,
                                      weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    cls_dataset = tasks["cls_train"].view(
        training=True, seed=seed + 1, input_size=config.img_size,
        geometric=config.classifier_geometric_augmentation)
    cls_loader = make_real_loader(
        cls_dataset, config.batch_size, training=True, seed=seed + 1,
        weighted=True, num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=True)
    best_pr_auc = -float("inf")
    best_epoch = 0
    best_state = None
    since_best = 0
    frozen_iou = None
    for epoch in range(config.epochs):
        model.train()
        criterion.train()
        for module in geometry_modules:
            module.eval()
        loss_sum = 0.0
        n_samples = 0
        for images, ellipse_targets, labels, masks in cls_loader:
            images = images.to(device, non_blocking=True)
            ellipse_targets = ellipse_targets.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs, predicted_mask = model.forward_with_mask(images)
                loss, _ = criterion(
                    outputs, ellipse_targets, labels, masks,
                    ellipse_enabled=False, cls_enabled=True, predicted_mask=predicted_mask)
            _step(optimizer, classifier_parameters, loss, scaler)
            loss_sum += float(loss.detach()) * images.shape[0]
            n_samples += images.shape[0]
        scheduler.step()
        val_metrics = validate(("ellipse", "cls"))
        if frozen_iou is None:
            frozen_iou = val_metrics["macro_iou"]
        if abs(val_metrics["macro_iou"] - frozen_iou) > 1e-5:
            raise RuntimeError(f"Frozen geometry changed for {config.name}: "
                               f"{frozen_iou} -> {val_metrics['macro_iou']}")
        row = {"stage": "classifier", "epoch": epoch + 1,
               "train_loss": loss_sum / max(1, n_samples)}
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(row)
        log(f"{config.name} classifier {epoch + 1}/{config.epochs} | "
            f"loss {row['train_loss']:.4f} | val IoU {val_metrics['macro_iou']:.4f} | "
            f"val PR-AUC {val_metrics['pr_auc']:.4f} | val ROC-AUC {val_metrics['roc_auc']:.4f}")
        if val_metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = val_metrics["pr_auc"]
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            since_best = 0
        else:
            since_best += 1
            if config.patience > 0 and since_best >= config.patience:
                break
    if best_state is None:
        raise RuntimeError(f"No finite classification checkpoint was produced for {config.name}")
    model.load_state_dict(best_state)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    del cls_loader
    gc.collect()
    val_metrics = validate(("ellipse", "cls"))
    return {
        "model": model, "criterion": criterion, "history": history,
        "best_epoch": best_epoch, "pretrain_best_epoch": pretrain_best_epoch,
        "val_metrics": val_metrics, "config": config, "strategy": "staged",
        "frozen_iou": frozen_iou,
    }
