"""Named configurations for the preproc experiments (seg + cls grid searches).

A PreprocConfig fully determines one run of one stage:
  seg stage (fundus cropping): seg_arch "unet" (smp.Unet) or "unetpp"
        (smp.UnetPlusPlus, the cropping/ default architecture), both with an
        ImageNet-pretrained EfficientNet encoder (seg_backbone) at seg_img_size.
  cls stage (informative-frame classifier): cls_arch "efficientnet"
        (torchvision EfficientNet, the informative_frames/classify_frames.py model
        family) with cls_backbone and cls_img_size. The cls stage always trains
        on the crops made by the chosen seg config (see run_cls_grid.py).

SEG_GRID is the seg grid search: UNet++ vs UNet, each with EfficientNet
B4 @ 768 (the old cropping/ default), B1 @ 256 and B0 @ 128 (the small
checkpoints used on Android). CLS_GRID is the cls grid search: EfficientNet
B4 @ 512 (the old informative_frames/ default), B1 @ 256 and B0 @ 128.

Training hyperparameters mirror cropping/train_segmentation.py and
informative_frames/classify_frames.py; mode is "special" (lens-swap augmentation,
the default) or "normal". One run per fold per config, seed fixed to 42.
"""

from dataclasses import dataclass, asdict


@dataclass
class PreprocConfig:
    name: str = "default"
    seg_arch: str = "unetpp"            # "unet" (smp.Unet) or "unetpp" (smp.UnetPlusPlus)
    seg_backbone: str = "efficientnet-b0"
    pretrained: bool = True             # ImageNet encoder weights
    seg_img_size: int = 128
    batch_size: int = 16
    lr: float = 1e-4
    epochs: int = 50                    # seg stage epochs (default 50)
    cls_epochs: int = 10                # cls stage epochs (default 10)
    patience: int = 0                   # early stopping; 0 = disabled (default: no patience)
    mode: str = "special"                # "special" = lens-swap augmentation, "normal" = plain
    k: int = 10                         # lens-size clusters for the swap groups
    cls_arch: str = "efficientnet"
    cls_backbone: str = "efficientnet-b0"
    cls_img_size: int = 128
    cls_batch_size: int = 32

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        known = {f for f in PreprocConfig.__dataclass_fields__}
        return PreprocConfig(**{k: v for k, v in dict(d).items() if k in known})


def _seg_cfg(name, arch, backbone, size):
    # batch sizes sized for an A40 (48 GB VRAM, with AMP)
    bs = 64 if size <= 128 else (32 if size <= 256 else 8)
    return PreprocConfig(name=name, seg_arch=arch, seg_backbone=backbone,
                         seg_img_size=size, batch_size=bs, pretrained=True)


_SEG_COMBOS = (("efficientnet-b4", "b4", 768), ("efficientnet-b1", "b1", 256),
               ("efficientnet-b0", "b0", 128))

SEG_GRID = {}
for _arch in ("unetpp", "unet"):
    for _bb, _btag, _s in _SEG_COMBOS:
        _name = f"{_arch}_{_btag}_{_s}"
        SEG_GRID[_name] = _seg_cfg(_name, _arch, _bb, _s)


def _cls_cfg(name, backbone, size):
    bs = 128 if size <= 128 else (64 if size <= 256 else 16)
    return PreprocConfig(name=name, cls_arch="efficientnet", cls_backbone=backbone,
                         cls_img_size=size, cls_batch_size=bs, pretrained=True)


CLS_GRID = {
    "cls_b4_512": _cls_cfg("cls_b4_512", "efficientnet-b4", 512),
    "cls_b1_256": _cls_cfg("cls_b1_256", "efficientnet-b1", 256),
    "cls_b0_128": _cls_cfg("cls_b0_128", "efficientnet-b0", 128),
}
