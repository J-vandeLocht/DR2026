"""Configuration objects for the synthetic two-stage and direct-model benchmarks."""

from dataclasses import asdict, dataclass


@dataclass
class DataConfig:
    train_samples: int = 2048
    val_samples: int = 512
    test_samples: int = 512
    img_size: int = 128
    positive_rate: float = 0.23
    difficulty: str = "easy"
    geometric_augmentation: bool = False
    ellipse_train_samples: int = 0
    seed: int = 42


@dataclass
class DirectConfig:
    name: str = "direct_global_b0_128"
    backbone: str = "efficientnet-b0"
    img_size: int = 128
    eval_size: int = 0
    head: str = "global"
    spatial_level: int = -1
    pretrained: bool = False
    epochs: int = 40
    staged_epochs: int = 0
    staged_order: str = "ellipse_first"
    selection: str = "sum"
    batch_size: int = 32
    lr: float = 5e-4
    backbone_lr: float = 0.0
    classifier_backbone_lr: float = 0.0
    classifier_geometric_augmentation: bool = False
    weight_decay: float = 1e-4
    ellipse_weight: float = 1.0
    cls_weight: float = 1.0
    iou_weight: float = 1.0
    iou_temperature: float = 0.15
    iou_size: int = 32
    balancing: str = "fixed"
    ellipse_task_probability: float = 0.5
    detach_ellipse: bool = True
    temperature: float = 0.15
    patience: int = 10

    def to_dict(self):
        return asdict(self)


@dataclass
class BaselineConfig:
    name: str = "unet_b0_128_plus_cls_b0_128"
    seg_backbone: str = "efficientnet-b0"
    cls_backbone: str = "efficientnet-b0"
    img_size: int = 128
    eval_size: int = 0
    pretrained: bool = False
    seg_epochs: int = 40
    cls_epochs: int = 30
    batch_size: int = 32
    seg_lr: float = 5e-4
    cls_lr: float = 5e-4
    cls_backbone_lr: float = 0.0
    weight_decay: float = 1e-4
    seg_bce_weight: float = 0.0
    cross_fit: bool = False
    patience: int = 10

    def to_dict(self):
        return asdict(self)
