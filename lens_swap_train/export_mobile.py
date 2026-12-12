"""Export a lens_swap_train checkpoint (seg OR cls) to ONNX for the Android app.

The Android app (android/) loads `seg_fold_<fold>.onnx` / `cls_fold_<fold>.onnx`
from assets via ONNX Runtime and reads the input size from the model shape;
input pipeline is pad-to-square -> resize -> ImageNet normalize (same as the
training val transforms), output [1,1,S,S] logits; threshold/CC/ellipse/crop
post-processing stays in OpenCV on the device (Pipeline.kt).

No config sidecar needed: arch and input size are parsed from the run dir name
(e.g. results/seg/special/unet_b0_128/fold_0/seg_fold_0.pth) or --arch/--img_size.

    python -u -m lens_swap_train.export_mobile --stage seg \
        --checkpoint lens_swap_train/results/seg/special/unet_b0_128/fold_0/seg_fold_0.pth \
        --fold 0 --parity 8
    python -u -m lens_swap_train.export_mobile --stage cls \
        --checkpoint lens_swap_train/results/cls/special/cls_b0_128/fold_0/cls_fold_0.pth \
        --fold 0 --parity 8
    # writes <checkpoint stem>.onnx next to the checkpoint; copy it into
    # android/app/src/main/assets/ (see android/README.md)
"""

import argparse
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from cropping.segmentation_pipeline import get_transforms
from cropping.train_segmentation import load_fold
from monai_preproc.transforms import cls_val_transforms

from .data import SwapClsDataset, SwapFundusDataset
from .train import build_cls_model, build_model, load_info_fold


def parse_run(checkpoint):
    """results/<stage>/<mode>/<tag>_b0_<size>/fold_<f>/<stage>_fold_<f>.pth -> (tag, size, fold)."""
    p = Path(checkpoint)
    m = re.match(r"(unet|unetpp|cls)_b0_(\d+)$", p.parent.parent.name)
    fold = int(re.search(r"fold_(\d+)", p.name).group(1))
    if not m:
        raise ValueError(f"cannot parse arch/img_size from {p} -- pass --arch/--img_size")
    return m.group(1), int(m.group(2)), fold


def _build(stage, arch):
    return build_model(arch, encoder_weights=None) if stage == "seg" else build_cls_model(pretrained=False)


def export_onnx(checkpoint, out_path, stage, arch, img_size, device="cpu"):
    model = _build(stage, arch).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    dummy = torch.zeros(1, 3, img_size, img_size, device=device)
    torch.onnx.export(model, dummy, str(out_path), input_names=["input"],
                      output_names=["logits"], opset_version=17,
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    return out_path


def parity_onnx(checkpoint, onnx_path, stage, arch, img_size, fold, ann_csv, splits_csv,
                img_dir, n=8, device="cpu", info_split_csv=None, cls_img_dir=None,
                ellipses_csv=None):
    """Eager vs ONNX Runtime on the val fold: max |logit diff| plus mean IoU (seg)
    or ROC-AUC (cls) of both."""
    import onnxruntime as ort
    if stage == "seg":
        val_df = load_fold(ann_csv, splits_csv, fold)[1]
        ds = SwapFundusDataset(val_df, img_dir, get_transforms(False, img_size), swap=False)
    else:
        val_df = load_info_fold(info_split_csv, fold, "val")
        ds = SwapClsDataset(val_df, cls_img_dir, ellipses_csv,
                            cls_val_transforms(img_size), swap=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    model = _build(stage, arch).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    max_diff, score = 0.0, {"eager": [], "onnx": []}
    y_true = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= n:
                break
            if stage == "seg":
                img, mask = batch
                m = mask.numpy()[:, 0] > 0.5
            else:
                img, lbl = batch
                y_true.append(float(lbl))
            logits_e = model(img.to(device))
            logits_o = torch.from_numpy(sess.run(None, {in_name: img.numpy()})[0])
            max_diff = max(max_diff, (logits_e - logits_o).abs().max().item())
            for key, lg in (("eager", logits_e), ("onnx", logits_o)):
                if stage == "seg":
                    p = (torch.sigmoid(lg) > 0.5).numpy()[:, 0]
                    score[key].append(float((p & m).sum() / (p | m).sum()))
                else:
                    score[key].append(float(torch.sigmoid(lg).item()))
    if stage == "seg":
        return {"max_logit_diff": max_diff,
                "mean_iou_eager": float(np.mean(score["eager"])),
                "mean_iou_onnx": float(np.mean(score["onnx"]))}
    y = np.array(y_true)
    roc = float(roc_auc_score(y, score["eager"])) if len(np.unique(y)) > 1 else 0.5
    roc_o = float(roc_auc_score(y, score["onnx"])) if len(np.unique(y)) > 1 else 0.5
    return {"max_logit_diff": max_diff, "roc_auc_eager": roc, "roc_auc_onnx": roc_o}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["seg", "cls"], default="seg")
    ap.add_argument("--checkpoint", required=True,
                    help="seg_fold_<f>.pth / cls_fold_<f>.pth from a lens_swap_train run")
    ap.add_argument("--arch", default=None, help="unet|unetpp (seg); cls needs none")
    ap.add_argument("--img_size", type=int, default=None)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--out", default=None, help="default: <checkpoint stem>.onnx next to it")
    ap.add_argument("--parity", type=int, default=8, help="val samples for the parity check (0 disables)")
    ap.add_argument("--ann_csv", default="cropping/annotations_cropping_2025.csv")
    ap.add_argument("--splits_csv", default="cropping/split_cropping_5fold_paxos2025_from_q5v3.csv")
    ap.add_argument("--img_dir", default="cropping/frames_to_annotate_larger")
    ap.add_argument("--info_split_csv",
                    default="informative_frames/split_info_5fold_paxos2025_from_q5v3.csv")
    ap.add_argument("--cls_img_dir", default="data/informative_frames/frames_raw_extract")
    from .train import RESULTS_DIR
    ap.add_argument("--ellipses_csv", default=str(RESULTS_DIR / "lens_ellipses.csv"))
    args = ap.parse_args(argv)

    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found: {ckpt}\nexpected layout: "
                         f"lens_swap_train/results/<stage>/<mode>/<config>/fold_<f>/"
                         f"<stage>_fold_<f>.pth  (stage = seg|cls)")
    tag, img_size, fold = parse_run(ckpt)
    arch = args.arch or tag
    img_size = args.img_size or img_size
    fold = args.fold if args.fold is not None else fold
    out = Path(args.out) if args.out else Path(args.checkpoint).with_suffix(".onnx")
    export_onnx(ckpt, out, args.stage, arch, img_size)
    print(f"wrote {out} (stage={args.stage}, arch={arch}, input [1,3,{img_size},{img_size}])")
    if args.parity:
        res = parity_onnx(ckpt, out, args.stage, arch, img_size, fold,
                          args.ann_csv, args.splits_csv, args.img_dir, n=args.parity,
                          info_split_csv=args.info_split_csv, cls_img_dir=args.cls_img_dir,
                          ellipses_csv=args.ellipses_csv)
        print(f"parity (fold {fold}, {args.parity} val samples): {res}")
        assert res["max_logit_diff"] < 1e-3, "parity check failed"
        print("parity OK")


if __name__ == "__main__":
    main()
