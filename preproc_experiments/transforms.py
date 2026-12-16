"""Transform chains for the preproc experiments.

Seg stage: exactly cropping/segmentation_pipeline.get_transforms (albumentations)
for both train and val -- identical to the old cropping defaults the experiments
are compared against (train: random 80-100% square crop, flips, affine, blur,
brightness/contrast, ImageNet normalize; val: Resize + ImageNet normalize).

Cls stage: identical to informative_frames/classify_frames.py (PIL-based:
Resize, CLAHE, flips / rot90 for train, ToTensor, ImageNet normalize).
"""

from torchvision import transforms as tv_transforms

from cropping.segmentation_pipeline import get_transforms as _cropping_get_transforms
from misc.utils import apply_clahe_cv2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seg_train_transforms(img_size):
    return _cropping_get_transforms(train=True, img_size=img_size)


def seg_val_transforms(img_size):
    return _cropping_get_transforms(train=False, img_size=img_size)


def cls_train_transforms(img_size):
    s = int(img_size)
    return tv_transforms.Compose([
        tv_transforms.Resize((s, s)),
        tv_transforms.Lambda(apply_clahe_cv2),
        tv_transforms.RandomHorizontalFlip(),
        tv_transforms.RandomVerticalFlip(),
        tv_transforms.RandomRotation(90),
        tv_transforms.ToTensor(),
        tv_transforms.Normalize(list(IMAGENET_MEAN), list(IMAGENET_STD)),
    ])


def cls_val_transforms(img_size):
    s = int(img_size)
    return tv_transforms.Compose([
        tv_transforms.Resize((s, s)),
        tv_transforms.Lambda(apply_clahe_cv2),
        tv_transforms.ToTensor(),
        tv_transforms.Normalize(list(IMAGENET_MEAN), list(IMAGENET_STD)),
    ])
