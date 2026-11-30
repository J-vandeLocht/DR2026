"""smp segmentation model builder and checkpoint I/O for the cropping stage.

arch "unetpp": smp.UnetPlusPlus (the original cropping model, cropping/train_segmentation.py)
arch "unet":   smp.Unet -- both with a configurable smp encoder, so cropping checkpoints
of either architecture load interchangeably.

Checkpoints are saved as seg_fold_<i>.pth with a <name>.json sidecar ({"arch": ...,
"encoder_name": ...}) so any loader can rebuild the exact architecture. Legacy
checkpoints without a sidecar fall back to the --arch/--encoder_name flags
(default "unetpp" + "efficientnet-b4", matching the previously hardcoded model).
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

SEG_ARCHS = ("unetpp", "unet")
DEFAULT_ARCH = "unetpp"
DEFAULT_ENCODER = "efficientnet-b4"


def build_seg_model(arch=DEFAULT_ARCH, encoder_name=DEFAULT_ENCODER, pretrained=False) -> nn.Module:
    kwargs = dict(encoder_name=encoder_name,
                  encoder_weights="imagenet" if pretrained else None,
                  in_channels=3, classes=1)
    if arch == "unetpp":
        return smp.UnetPlusPlus(**kwargs)
    if arch == "unet":
        return smp.Unet(**kwargs)
    raise ValueError(f"unknown arch {arch!r} (choose 'unetpp' or 'unet')")


def save_checkpoint(model: nn.Module, path, arch=DEFAULT_ARCH, encoder_name=DEFAULT_ENCODER):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    path.with_suffix(".json").write_text(json.dumps({"arch": arch, "encoder_name": encoder_name},
                                                    indent=2))


def load_config_for(path, arch=None, encoder_name=None):
    """Sidecar <name>.json if present, else the arch/encoder_name flags, else the
    legacy default (unetpp + efficientnet-b4)."""
    path = Path(path)
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        d = json.loads(sidecar.read_text())
        return d.get("arch", DEFAULT_ARCH), d.get("encoder_name", DEFAULT_ENCODER)
    return arch or DEFAULT_ARCH, encoder_name or DEFAULT_ENCODER


def load_seg_model(path, device, arch=None, encoder_name=None) -> nn.Module:
    arch, encoder_name = load_config_for(path, arch=arch, encoder_name=encoder_name)
    model = build_seg_model(arch=arch, encoder_name=encoder_name, pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


def find_fold_checkpoint(models_dir, fold, prefix="seg_"):
    """<prefix>fold_<fold>*.pth (preferred) or *fold_<fold>*.pth -- same glob logic as
    the loaders in informative_frames/crop_frames.py."""
    models_dir = Path(models_dir)
    paths = sorted(models_dir.glob(f"{prefix}fold_{fold}*.pth"))
    if not paths:
        paths = sorted(models_dir.glob(f"*fold_{fold}*.pth"))
    if not paths:
        raise FileNotFoundError(f"no checkpoint for fold {fold} in {models_dir} (prefix {prefix!r})")
    return paths[0]
