"""Frame-selection model builder and checkpoint I/O.

arch "efficientnet": torchvision EfficientNet-B4 with a 1-logit classifier head (the
original informative_frames/classify_frames.py model; frame score = sigmoid logit).
arch "unet" / "unetpp": smp.Unet / smp.UnetPlusPlus with a configurable smp encoder and
a 1-channel output map; frame score = mean sigmoid over the map (scores_from_output).

Checkpoints are saved as cls_fold_<i>.pth with a <name>.json config sidecar, so any
loader can rebuild the exact architecture; legacy checkpoints without a sidecar fall
back to arch "efficientnet" + encoder "efficientnet-b4" (or the --arch/--encoder_name
flags), matching the previously hardcoded model.
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from torchvision import models

from .configs import SelectorConfig, is_seg_arch

LEGACY_CONFIG = SelectorConfig(name="legacy_effnet_b4", arch="efficientnet",
                               encoder_name="efficientnet-b4", img_size=512)


def build_selector(cfg: SelectorConfig, pretrained=True) -> nn.Module:
    if cfg.arch == "efficientnet":
        if cfg.encoder_name != "efficientnet-b4":
            raise ValueError(f"arch 'efficientnet' only supports encoder_name='efficientnet-b4', "
                             f"got {cfg.encoder_name!r}")
        weights = models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b4(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        return model
    if is_seg_arch(cfg.arch):
        kwargs = dict(encoder_name=cfg.encoder_name,
                      encoder_weights="imagenet" if pretrained else None,
                      in_channels=3, classes=1)
        if cfg.arch == "unet":
            return smp.Unet(**kwargs)
        return smp.UnetPlusPlus(**kwargs)
    raise ValueError(f"unknown arch {cfg.arch!r} (choose 'efficientnet', 'unet' or 'unetpp')")


def scores_from_output(out, arch):
    """Per-frame informativeness probability from a model output batch (B, ...)."""
    if is_seg_arch(arch):
        return torch.sigmoid(out).mean(dim=(1, 2, 3))
    return torch.sigmoid(out).view(-1)


def frame_scores(model, arch, x):
    """Per-frame informativeness probability for an input batch x (B, 3, H, W)."""
    return scores_from_output(model(x), arch)


def dense_target(labels, h, w):
    """Broadcast a frame label (B,) to a full dense target map (B, 1, H, W):
    all-ones for informative frames, all-zeros for non-informative ones."""
    return labels.view(-1, 1, 1, 1).expand(-1, 1, h, w)


def save_checkpoint(model: nn.Module, cfg: SelectorConfig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    path.with_suffix(".json").write_text(json.dumps(cfg.to_dict(), indent=2))


def selector_config_for(path, cfg=None, arch=None, encoder_name=None):
    """Config for a checkpoint: sidecar <name>.json when present, else cfg, else the
    arch/encoder_name flags, else the legacy EfficientNet-B4 default (checkpoints saved
    before sidecars existed)."""
    path = Path(path)
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        return SelectorConfig.from_dict(json.loads(sidecar.read_text()))
    if cfg is not None:
        return cfg
    return SelectorConfig(name=path.stem, arch=arch or LEGACY_CONFIG.arch,
                          encoder_name=encoder_name or LEGACY_CONFIG.encoder_name,
                          img_size=LEGACY_CONFIG.img_size)


def load_selector(path, device, cfg=None, arch=None, encoder_name=None) -> nn.Module:
    cfg = selector_config_for(path, cfg=cfg, arch=arch, encoder_name=encoder_name)
    model = build_selector(cfg, pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


def find_fold_checkpoint(models_dir, fold, prefix="cls_"):
    """<prefix>fold_<fold>*.pth (preferred) or *fold_<fold>*.pth (plus the legacy
    *Fold<fold>*.pth spelling for cls_ checkpoints)."""
    models_dir = Path(models_dir)
    paths = sorted(models_dir.glob(f"{prefix}fold_{fold}*.pth"))
    if not paths:
        paths = sorted(models_dir.glob(f"*fold_{fold}*.pth"))
    if not paths and prefix == "cls_":
        paths = sorted(models_dir.glob(f"*Fold{fold}*.pth"))
    if not paths:
        raise FileNotFoundError(f"no checkpoint for fold {fold} in {models_dir} (prefix {prefix!r})")
    return paths[0]


def measure_cost(model: nn.Module, img_size: int, device, batch_size: int = 1, warmup: int = 2,
                 iters: int = 5):
    """Cost of one forward pass: parameter count, FLOPs (if torch flop counter is
    available) and wall-clock latency per batch on the given device."""
    import time

    model.eval()
    params = sum(p.numel() for p in model.parameters())
    x = torch.randn(batch_size, 3, img_size, img_size, device=device)
    flops = None
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(model, inputs=(x,)) as fcm:
            model(x)
        flops = int(fcm.get_total_flops())
    except Exception:
        flops = None
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) / iters * 1000.0
    return {"params": params, "flops": flops, "latency_ms": latency_ms,
            "img_size": img_size, "batch_size": batch_size}
