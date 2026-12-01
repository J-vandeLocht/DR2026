"""Named configurations for the MONAI pre-processing pipeline and the cost/performance sweep.

A PreprocConfig fully determines BOTH stages of the pipeline:
  seg stage (fundus cropping): seg_arch "unet" (MONAI UNet, from scratch,
        configurable channels/strides), "flexunet" (MONAI FlexibleUNet: UNet-style
        decoder on an ImageNet-pretrained EfficientNet encoder) or "unetpp"
        (smp.UnetPlusPlus with an ImageNet-pretrained EfficientNet encoder, like
        cropping/); the cls stage crops the raw informative frames with whichever
        seg config is selected (--seg_config, e.g. "unet_b1_768" or any "unetpp_*"
        entry of ARCH_GRID) via the per-fold checkpoints' .json sidecars.
  cls stage (informative-frame classifier): cls_arch "efficientnet" (torchvision
        EfficientNet classifier with a 1-logit head -- the
        informative_frames/classify_frames.py model family) with cls_backbone
        ("efficientnet-b0".."-b4") and cls_img_size.

Training hyperparameters mirror cropping/train_segmentation.py and
informative_frames/classify_frames.py: Adam(lr), epochs, patience (early
stopping, 0 disables) and TensorBoard logging in train.py; seg uses Dice loss
from logits + best-val-micro-IoU checkpoint seg_fold_<fold>.pth, cls uses BCE
loss + best-val-PR-AUC checkpoint cls_fold_<fold>.pth; both with a .json config
sidecar.

DEFAULT_GRID is the original mixed grid (UNet vs FlexibleUNet comparison).
ARCH_GRID is the seg sweep's default preset ("arch"): a grid search over UNet
("flexunet") vs UNet++ ("unetpp"), both with ImageNet-pretrained EfficientNet
encoders, across backbone x input-size combinations. All entries use
pretrained=True -- training from scratch does not make sense for this task.
CLS_ARCH_GRID is the cls sweep's default preset ("cls"): a grid search over the
informative-frame classifier backbones x input sizes. load_grid / load_cls_grid
select a named grid (GRIDS/CLS_GRIDS[preset]) and optionally extend/override it
from a JSON file ({name: {field: value, ...}}).
"""

import json
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class PreprocConfig:
    name: str = "default"
    seg_arch: str = "unet"
    seg_backbone: str = "efficientnet-b0"
    pretrained: bool = False
    seg_channels: tuple = (32, 64, 128, 256, 512)
    seg_strides: tuple = (2, 2, 2, 2)
    seg_img_size: int = 768
    batch_size: int = 4
    lr: float = 1e-4
    epochs: int = 40
    patience: int = 3
    cls_arch: str = "efficientnet"
    cls_backbone: str = "efficientnet-b4"
    cls_img_size: int = 512
    cls_batch_size: int = 16

    def to_dict(self):
        d = asdict(self)
        d["seg_channels"] = list(self.seg_channels)
        d["seg_strides"] = list(self.seg_strides)
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d)
        if "seg_channels" in d:
            d["seg_channels"] = tuple(d["seg_channels"])
        if "seg_strides" in d:
            d["seg_strides"] = tuple(d["seg_strides"])
        known = {f for f in PreprocConfig.__dataclass_fields__}
        return PreprocConfig(**{k: v for k, v in d.items() if k in known})


DEFAULT_GRID = {
    "baseline_flexunet_b4_768": PreprocConfig(
        name="baseline_flexunet_b4_768",
        seg_arch="flexunet", seg_backbone="efficientnet-b4", seg_img_size=768,
        pretrained=True,
    ),
    "flexunet_b1_512": PreprocConfig(
        name="flexunet_b1_512",
        seg_arch="flexunet", seg_backbone="efficientnet-b1", seg_img_size=512,
        pretrained=True,
    ),
    "unet_medium_512": PreprocConfig(
        name="unet_medium_512",
        seg_arch="unet", seg_channels=(32, 64, 128, 256, 512), seg_strides=(2, 2, 2, 2),
        seg_img_size=512, pretrained=True,
    ),
    "unet_small_384": PreprocConfig(
        name="unet_small_384",
        seg_arch="unet", seg_channels=(16, 32, 64, 128), seg_strides=(2, 2, 2),
        seg_img_size=384, batch_size=8, pretrained=True,
    ),
    "unet_tiny_256": PreprocConfig(
        name="unet_tiny_256",
        seg_arch="unet", seg_channels=(8, 16, 32, 64), seg_strides=(2, 2, 2),
        seg_img_size=256, batch_size=16, pretrained=True,
    ),
}

ARCH_GRID = {}
for _arch, _tag in (("flexunet", "unet"), ("unetpp", "unetpp")):
    for _bb in ("efficientnet-b0", "efficientnet-b1", "efficientnet-b2", "efficientnet-b4"):
        for _s in (256, 384, 512, 768):
            _name = f"{_tag}_{_bb.replace('efficientnet-', '')}_{_s}"
            _bs = 16 if _s == 256 else (8 if _s <= 512 else 4)
            ARCH_GRID[_name] = PreprocConfig(name=_name, seg_arch=_arch, seg_backbone=_bb,
                                             seg_img_size=_s, batch_size=_bs, pretrained=True)

GRIDS = {"default": DEFAULT_GRID, "arch": ARCH_GRID}

CLS_ARCH_GRID = {}
for _bb in ("efficientnet-b0", "efficientnet-b1", "efficientnet-b2", "efficientnet-b4"):
    for _s in (256, 384, 512):
        _name = f"cls_{_bb.replace('efficientnet-', '')}_{_s}"
        _bs = 32 if _s == 256 else (16 if _s == 384 else 8)
        CLS_ARCH_GRID[_name] = PreprocConfig(name=_name, cls_arch="efficientnet", cls_backbone=_bb,
                                             cls_img_size=_s, cls_batch_size=_bs, pretrained=True)

CLS_GRIDS = {"cls": CLS_ARCH_GRID}


def _load_grid_from(grids, path, preset):
    grid = {k: PreprocConfig(**v.to_dict()) for k, v in grids[preset].items()}
    if path:
        extra = json.loads(Path(path).read_text())
        for name, fields in extra.items():
            base = grid[name].to_dict() if name in grid else PreprocConfig(name=name).to_dict()
            base.update(fields)
            base["name"] = name
            grid[name] = PreprocConfig.from_dict(base)
    return grid


def load_grid(path=None, preset="default"):
    """GRIDS[preset] (default: DEFAULT_GRID), optionally overridden/extended
    by a JSON file of {name: {...}}."""
    return _load_grid_from(GRIDS, path, preset)


def load_cls_grid(path=None, preset="cls"):
    """CLS_GRIDS[preset] (default: CLS_ARCH_GRID), optionally overridden/extended
    by a JSON file of {name: {...}}."""
    return _load_grid_from(CLS_GRIDS, path, preset)
