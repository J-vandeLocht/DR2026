"""Export a lens_swap_train seg checkpoint to ONNX for the Android app.

The Android app (android/) loads `seg_fold_<fold>.onnx` from assets via ONNX
Runtime and reads the input size from the model shape; input pipeline is
pad-to-square -> resize -> ImageNet normalize (same as training val transforms),
output [1,1,S,S] logits; threshold/CC/ellipse/crop post-processing stays in
OpenCV on the device (Pipeline.kt).

Unlike monai_preproc.export_mobile this needs NO config sidecar: the
architecture and input size come from --arch/--img_size (default: parsed from
the run dir name, e.g. results/special/unet_b0_128/fold_0/seg_fold_0.pth).

    python -u -m lens_swap_train.export_mobile \
        --checkpoint lens_swap_train/results/special/unet_b0_128/fold_0/seg_fold_0.pth \
        --fold 0 --parity 8
    # writes seg_fold_0.onnx next to the checkpoint; then copy it into
    # android/app/src/main/assets/ (see android/README.md)
"""

import argparse
import re
from pathlib import Path

import numpy as np
import torch
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader

from cropping.segmentation_pipeline import get_transforms
from cropping.train_segmentation import load_fold

from .data import SwapFundusDataset
from .train import build_model


def parse_run(checkpoint):
    """results/<mode>/<tag>_b0_<size>/fold_<f>/seg_fold_<f>.pth -> (tag, size, fold)."""
    p = Path(checkpoint)
    m = re.match(r"(unet|unetpp)_b0_(\d+)$", p.parent.parent.name)
    fold = int(re.search(r"fold_(\d+)", p.name).group(1))
    if not m:
        raise ValueError(f"cannot parse arch/img_size from {p} -- pass --arch/--img_size")
    return m.group(1), int(m.group(2)), fold


def export_onnx(checkpoint, out_path, arch, img_size, device="cpu"):
    model = build_model(arch).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    dummy = torch.zeros(1, 3, img_size, img_size, device=device)
    torch.onnx.export(model, dummy, str(out_path), input_names=["image"],
                      output_names=["logits"], opset_version=17,
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    return out_path


def parity_onnx(checkpoint, onnx_path, arch, img_size, fold, ann_csv, splits_csv,
                img_dir, n=8, device="cpu"):
    """Eager vs ONNX Runtime on val fold: max |logit diff| and mean IoU of both."""
    import onnxruntime as ort
    val_df = load_fold(ann_csv, splits_csv, fold)[1]
    ds = SwapFundusDataset(val_df, img_dir, get_transforms(False, img_size), swap=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    model = build_model(arch).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_diff, ious = 0.0, {"eager": [], "onnx": []}
    with torch.no_grad():
        for i, (img, mask) in enumerate(loader):
            if i >= n:
                break
            logits_e = model(img.to(device))
            logits_o = torch.from_numpy(sess.run(None, {"image": img.numpy()})[0])
            max_diff = max(max_diff, (logits_e - logits_o).abs().max().item())
            m = mask.numpy()[:, 0] > 0.5
            for key, lg in (("eager", logits_e), ("onnx", logits_o)):
                p = (torch.sigmoid(lg) > 0.5).numpy()[:, 0]
                ious[key].append((p & m).sum() / (p | m).sum())
    return {"max_logit_diff": max_diff,
            "mean_iou_eager": float(np.mean(ious["eager"])),
            "mean_iou_onnx": float(np.mean(ious["onnx"]))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="seg_fold_<f>.pth from a lens_swap_train run")
    ap.add_argument("--arch", choices=["unet", "unetpp"], default=None)
    ap.add_argument("--img_size", type=int, default=None)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--out", default=None, help="default: <checkpoint stem>.onnx next to it")
    ap.add_argument("--parity", type=int, default=8, help="val samples for the parity check (0 disables)")
    ap.add_argument("--ann_csv", default="cropping/annotations_cropping_2025.csv")
    ap.add_argument("--splits_csv", default="cropping/split_cropping_5fold_paxos2025_from_q5v3.csv")
    ap.add_argument("--img_dir", default="cropping/frames_to_annotate_larger")
    args = ap.parse_args(argv)

    arch, img_size, fold = parse_run(args.checkpoint)
    arch = args.arch or arch
    img_size = args.img_size or img_size
    fold = args.fold if args.fold is not None else fold
    out = Path(args.out) if args.out else Path(args.checkpoint).with_suffix(".onnx")
    export_onnx(args.checkpoint, out, arch, img_size)
    print(f"wrote {out} (arch={arch}, input [1,3,{img_size},{img_size}])")
    if args.parity:
        res = parity_onnx(args.checkpoint, out, arch, img_size, fold, args.ann_csv,
                          args.splits_csv, args.img_dir, n=args.parity)
        print(f"parity (fold {fold}, {args.parity} val samples): {res}")
        assert res["max_logit_diff"] < 1e-3 and abs(res["mean_iou_eager"] - res["mean_iou_onnx"]) < 1e-3, \
            "parity check failed"
        print("parity OK")


if __name__ == "__main__":
    main()
