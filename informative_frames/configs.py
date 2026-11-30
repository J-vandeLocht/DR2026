"""Named configurations for the informative-frame selection architecture search.

A SelectorConfig fully determines the frame-selection model:
  arch: "efficientnet" (torchvision EfficientNet-B4 with a 1-logit head -- the original
        informative_frames/classify_frames.py model), or "unet" / "unetpp"
        (smp.Unet / smp.UnetPlusPlus with a 1-channel output map; the frame score is the
        mean sigmoid of the map, trained with per-pixel BCE against the frame label
        broadcast over the whole map -- a fully convolutional formulation of the same
        binary task, so unet and unet++ can be compared directly).
  encoder_name: smp encoder for "unet"/"unetpp" (e.g. "efficientnet-b0".."-b4");
        must be "efficientnet-b4" for arch "efficientnet".

ARCH_GRID is the default search grid (--preset arch): a few configurations that cover
most of the landscape -- the current EfficientNet-B4 baseline plus unet AND unet++
at a small (b0 @ 384) and a large (b4 @ 512) capacity point. load_grid selects a
named grid (GRIDS[preset]) and optionally extends/overrides it from a JSON file
({name: {field: value, ...}}), so the final UNet config can be passed later without
touching the code.
"""

import json
from dataclasses import dataclass, asdict
from pathlib import Path

SEG_ARCHS = ("unet", "unetpp")
ARCHS = ("efficientnet",) + SEG_ARCHS


def is_seg_arch(arch):
    return arch in SEG_ARCHS


@dataclass
class SelectorConfig:
    name: str = "default"
    arch: str = "efficientnet"
    encoder_name: str = "efficientnet-b4"
    img_size: int = 512
    batch_size: int = 16
    lr: float = 1e-4
    epochs: int = 10

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        d = dict(d)
        known = {f for f in SelectorConfig.__dataclass_fields__}
        return SelectorConfig(**{k: v for k, v in d.items() if k in known})


ARCH_GRID = {
    "baseline_effnet_b4_512": SelectorConfig(
        name="baseline_effnet_b4_512", arch="efficientnet", encoder_name="efficientnet-b4",
        img_size=512, batch_size=16,
    ),
    "unet_b0_384": SelectorConfig(
        name="unet_b0_384", arch="unet", encoder_name="efficientnet-b0",
        img_size=384, batch_size=16,
    ),
    "unetpp_b0_384": SelectorConfig(
        name="unetpp_b0_384", arch="unetpp", encoder_name="efficientnet-b0",
        img_size=384, batch_size=16,
    ),
    "unet_b4_512": SelectorConfig(
        name="unet_b4_512", arch="unet", encoder_name="efficientnet-b4",
        img_size=512, batch_size=8,
    ),
    "unetpp_b4_512": SelectorConfig(
        name="unetpp_b4_512", arch="unetpp", encoder_name="efficientnet-b4",
        img_size=512, batch_size=8,
    ),
}

GRIDS = {"arch": ARCH_GRID}


def load_grid(path=None, preset="arch"):
    """GRIDS[preset] (default: ARCH_GRID), optionally overridden/extended
    by a JSON file of {name: {...}}."""
    grid = {k: SelectorConfig(**v.to_dict()) for k, v in GRIDS[preset].items()}
    if path:
        extra = json.loads(Path(path).read_text())
        for name, fields in extra.items():
            base = grid[name].to_dict() if name in grid else SelectorConfig(name=name).to_dict()
            base.update(fields)
            base["name"] = name
            grid[name] = SelectorConfig.from_dict(base)
    return grid
