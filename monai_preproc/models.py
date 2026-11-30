"""Model builders and checkpoint I/O for the MONAI pre-processing pipeline.

Seg stage (cropping), all grid entries with ImageNet-pretrained encoders:
  "flexunet": MONAI FlexibleUNet -- UNet-style decoder on a pretrained
              EfficientNet encoder (timm-style backbone name).
  "unetpp":   smp.UnetPlusPlus with the same pretrained EfficientNet encoder
              (exactly cropping/'s model family).
  "unet":     plain MONAI UNet, from scratch (kept for reference configs only).
Cls stage (informative-frame classifier):
  "efficientnet": torchvision EfficientNet-b0..b4 with a 1-logit classifier head
              (the informative_frames/classify_frames.py model family).

Checkpoints are saved as seg_fold_<i>.pth / cls_fold_<i>.pth with a <name>.json
config sidecar, so any loader can rebuild the exact architecture (same naming as
cropping/models and informative_frames/models).
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from monai.networks.nets import UNet, FlexibleUNet
from torchvision import models as tv_models

from .configs import PreprocConfig

_EFFNET_CTORS = {
    0: (tv_models.efficientnet_b0, tv_models.EfficientNet_B0_Weights),
    1: (tv_models.efficientnet_b1, tv_models.EfficientNet_B1_Weights),
    2: (tv_models.efficientnet_b2, tv_models.EfficientNet_B2_Weights),
    3: (tv_models.efficientnet_b3, tv_models.EfficientNet_B3_Weights),
    4: (tv_models.efficientnet_b4, tv_models.EfficientNet_B4_Weights),
}


def build_seg_model(cfg: PreprocConfig, pretrained=None) -> nn.Module:
    pre = cfg.pretrained if pretrained is None else pretrained
    if cfg.seg_arch == "unet":
        # MONAI expects len(strides) == len(channels) - 1 and ignores extra strides
        # (with a UserWarning); truncate so legacy config sidecars stay quiet too.
        strides = list(cfg.seg_strides)[: len(cfg.seg_channels) - 1]
        return UNet(spatial_dims=2, in_channels=3, out_channels=1,
                    channels=list(cfg.seg_channels), strides=strides,
                    num_res_units=2)
    if cfg.seg_arch == "flexunet":
        return FlexibleUNet(in_channels=3, out_channels=1, backbone=cfg.seg_backbone,
                            pretrained=pre, spatial_dims=2)
    if cfg.seg_arch == "unetpp":
        return smp.UnetPlusPlus(encoder_name=cfg.seg_backbone,
                                encoder_weights="imagenet" if pre else None,
                                in_channels=3, classes=1)
    raise ValueError(f"unknown seg_arch '{cfg.seg_arch}' (choose 'unet', 'flexunet' or 'unetpp')")


def save_checkpoint(model: nn.Module, cfg: PreprocConfig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    path.with_suffix(".json").write_text(json.dumps(cfg.to_dict(), indent=2))


def load_config_for(path, cfg=None):
    path = Path(path)
    if cfg is not None:
        return cfg
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        return PreprocConfig.from_dict(json.loads(sidecar.read_text()))
    raise FileNotFoundError(f"no config given and no sidecar {sidecar} next to {path}")


def load_seg_model(path, device, cfg=None) -> nn.Module:
    cfg = load_config_for(path, cfg)
    model = build_seg_model(cfg, pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


def build_cls_model(cfg: PreprocConfig, pretrained=None) -> nn.Module:
    """Informative-frame classifier: torchvision EfficientNet (cls_backbone) with a
    1-logit head, exactly the informative_frames/classify_frames.py model."""
    pre = cfg.pretrained if pretrained is None else pretrained
    if cfg.cls_arch != "efficientnet":
        raise ValueError(f"unknown cls_arch {cfg.cls_arch!r} (only 'efficientnet')")
    bb = cfg.cls_backbone
    if not bb.startswith("efficientnet-b") or int(bb.rsplit("-b", 1)[1]) not in _EFFNET_CTORS:
        raise ValueError(f"unknown cls_backbone {bb!r} (choose 'efficientnet-b0'..'efficientnet-b4')")
    ctor, weights_cls = _EFFNET_CTORS[int(bb.rsplit("-b", 1)[1])]
    model = ctor(weights=weights_cls.DEFAULT if pre else None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    return model


def load_cls_model(path, device, cfg=None) -> nn.Module:
    cfg = load_config_for(path, cfg)
    model = build_cls_model(cfg, pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


def find_fold_checkpoint(models_dir, prefix, fold):
    """seg_fold_<fold>*.pth (preferred) or *fold_<fold>* -- same glob logic as the
    existing loaders in informative_frames/crop_frames.py."""
    models_dir = Path(models_dir)
    paths = sorted(models_dir.glob(f"{prefix}fold_{fold}*.pth"))
    if not paths:
        paths = sorted(models_dir.glob(f"*{prefix[:-1] if prefix.endswith('_') else prefix}fold_{fold}*.pth"))
    if not paths and prefix == "seg_":
        paths = sorted(models_dir.glob(f"*fold_{fold}*.pth"))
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
