"""Export a grid-search checkpoint (seg OR cls stage) to a mobile model file for
on-device inference (Android), with an eager-vs-exported parity check. Helper
for the Android work -- not one of the two grid-search entry points.

Two backends:
  onnx:        torch.onnx.export at a fixed [1, 3, S, S] input -> .onnx for ONNX
               Runtime Mobile (what the Android app loads from assets/).
  torchscript: trace at the same fixed input -> lite-interpreter .ptl for PyTorch
               Mobile.

The config sidecar (.json) next to the checkpoint fully defines the architecture
and the input size for both stages: seg checkpoints are smp.Unet ("unet") or
smp.UnetPlusPlus ("unetpp") @ seg_img_size, cls checkpoints are torchvision
EfficientNet @ cls_img_size; both take [1, 3, S, S] normalized input and return
logits ([1, 1, S, S] for seg, [1, 1] for cls). Sigmoid/thresholding and the
largest-CC + ellipse/square-crop post-processing stay in OpenCV on the device.
CPU-only by default: no GPU needed for the export.

    python -u -m preproc_experiments.export_mobile --stage seg --backend onnx \
        --checkpoint preproc_experiments/results/seg/models/unetpp_b0_128/seg_fold_0.pth \
        --fold 0 --parity 8
    python -u -m preproc_experiments.export_mobile --stage cls --backend onnx \
        --checkpoint preproc_experiments/results/cls/models/unetpp_b0_128/cls_b0_128/raw/cls_fold_0.pth \
        --crops_dir preproc_experiments/results/cls/crops/unetpp_b0_128/raw \
        --fold 0 --parity 8

Copy the resulting model file into the Android app's assets/ folder.
"""

import argparse
import inspect
from pathlib import Path

import numpy as np
import torch

from .data import ClsDataset, SegDataset, build_cls_samples, load_seg_fold
from .models import load_cls_model, load_config_for, load_seg_model
from .transforms import cls_val_transforms, seg_val_transforms


def _load_model(checkpoint, stage, device):
    if stage == "seg":
        return load_seg_model(checkpoint, device)
    if stage == "cls":
        return load_cls_model(checkpoint, device)
    raise ValueError(f"unknown stage {stage!r} (choose 'seg' or 'cls')")


def _stage_img_size(cfg, stage, img_size=None):
    if img_size is not None:
        return int(img_size)
    return int(cfg.seg_img_size if stage == "seg" else cfg.cls_img_size)


def _stage_arch(cfg, stage):
    if stage == "seg":
        return f"{cfg.seg_arch}/{cfg.seg_backbone}"
    return f"{cfg.cls_arch}/{cfg.cls_backbone}"


def _load_exported(path, backend, device):
    """Callable x -> logits for a saved model file (.ptl or .onnx)."""
    if backend == "torchscript":
        m = torch.jit.load(str(path), map_location=device)
        m.eval()

        def run(x):
            with torch.no_grad():
                return m(x)
        return run
    if backend == "onnx":
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("backend=onnx needs onnxruntime: pip install onnxruntime")
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name

        def run(x):
            return torch.from_numpy(sess.run(None, {in_name: x.cpu().numpy()})[0]).to(device)
        return run
    raise ValueError(f"unknown backend {backend!r} (choose 'torchscript' or 'onnx')")


def export_torchscript(checkpoint, out_path, stage="seg", img_size=None, optimize=True,
                       device="cpu", log=print):
    """Trace <checkpoint> (stage seg|cls) at a fixed [1, 3, S, S] input and save it
    as a lite-interpreter .ptl. optimize=False skips optimize_for_inference."""
    device = torch.device(device)
    cfg = load_config_for(Path(checkpoint))
    s = _stage_img_size(cfg, stage, img_size)
    model = _load_model(checkpoint, stage, device)
    model.eval()
    example = torch.zeros(1, 3, s, s, device=device)
    trace_fn = getattr(torch.jit, "trace", None)  # removed in torch>=2.16 -> internal fallback
    if trace_fn is None:
        trace_fn = torch.jit._trace.trace
    with torch.no_grad():
        traced = trace_fn(model, example, check_trace=False)
        if optimize:
            traced = torch.jit.optimize_for_inference(traced)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    traced._save_for_lite_interpreter(str(out_path))
    params = sum(p.numel() for p in model.parameters())
    log(f"exported [{stage}] {checkpoint} -> {out_path} "
        f"({_stage_arch(cfg, stage)} @ {s}px, {params / 1e6:.2f}M params, "
        f"{out_path.stat().st_size / 1e6:.1f} MB fp32)")
    return {"params": params, "img_size": s, "stage": stage, "backend": "torchscript",
            "arch": _stage_arch(cfg, stage), "bytes": out_path.stat().st_size}


def export_onnx(checkpoint, out_path, stage="seg", img_size=None, opset=17,
                device="cpu", log=print):
    """Export <checkpoint> at a fixed [1, 3, S, S] input to ONNX (static shape)."""
    device = torch.device(device)
    cfg = load_config_for(Path(checkpoint))
    s = _stage_img_size(cfg, stage, img_size)
    model = _load_model(checkpoint, stage, device)
    model.eval()
    example = torch.zeros(1, 3, s, s, device=device)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(input_names=["input"], output_names=["logits"],
                         opset_version=opset, dynamic_axes=None)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False  # legacy exporter: needs only the `onnx` package
    with torch.no_grad():
        torch.onnx.export(model, example, str(out_path), **export_kwargs)
    params = sum(p.numel() for p in model.parameters())
    log(f"exported [{stage}] {checkpoint} -> {out_path} "
        f"({_stage_arch(cfg, stage)} @ {s}px, {params / 1e6:.2f}M params, "
        f"{out_path.stat().st_size / 1e6:.1f} MB fp32)")
    return {"params": params, "img_size": s, "stage": stage, "backend": "onnx",
            "arch": _stage_arch(cfg, stage), "bytes": out_path.stat().st_size}


def parity_check(checkpoint, model_path, fold, ann_csv, splits_csv, img_dir, n=8,
                 stage="seg", backend="torchscript", crops_dir=None, info_split_csv=None,
                 device="cpu", img_size=None, log=print):
    """Eager vs exported model on the first n val samples of <fold>.

    seg: val frames of the cropping split CSV -> max |logit diff| (must be ~0) and
         mean IoU of the 0.5-thresholded masks vs the ellipse GT.
    cls: val crops of the informative-frame split CSV -> max |logit diff| and
         PR-AUC of the sigmoid probs vs the frame labels.
    """
    device = torch.device(device)
    cfg = load_config_for(Path(checkpoint))
    model = _load_model(checkpoint, stage, device)
    run_exported = _load_exported(model_path, backend, device)
    diffs = []
    with torch.no_grad():
        if stage == "seg":
            _, val_df = load_seg_fold(ann_csv, splits_csv, fold)
            ds = SegDataset(val_df, img_dir, seg_val_transforms(img_size or cfg.seg_img_size))
            ious = []
            for i in range(min(n, len(ds))):
                x, mask = ds[i]
                x = x.unsqueeze(0).to(device)
                gt = mask[0] > 0.5
                a, b = model(x), run_exported(x)
                diffs.append(float((a - b).abs().max()))
                pred = torch.sigmoid(b) > 0.5
                inter = int((pred & gt).sum())
                union = int((pred | gt).sum())
                ious.append(inter / (union + 1e-7))
            res = {"max_logit_diff": max(diffs), "mean_iou": float(np.mean(ious)), "n": len(diffs)}
            log(f"parity [seg/{backend}] on {res['n']} val frames of fold {fold}: "
                f"max|logit diff|={res['max_logit_diff']:.3e}, mean IoU vs GT={res['mean_iou']:.4f}")
        else:
            samples = build_cls_samples(fold, "val", crops_dir, info_split_csv)
            ds = ClsDataset(samples[:n], cls_val_transforms(img_size or cfg.cls_img_size))
            probs, labels = [], []
            for i in range(len(ds)):
                x, y = ds[i]
                x = x.unsqueeze(0).to(device)
                a, b = model(x), run_exported(x)
                diffs.append(float((a - b).abs().max()))
                probs.append(float(torch.sigmoid(b).view(-1)[0]))
                labels.append(int(y))
            from sklearn.metrics import average_precision_score
            pr_auc = float(average_precision_score(labels, probs)) if len(set(labels)) > 1 else float("nan")
            res = {"max_logit_diff": max(diffs), "pr_auc": pr_auc, "n": len(diffs)}
            log(f"parity [cls/{backend}] on {res['n']} val crops of fold {fold}: "
                f"max|logit diff|={res['max_logit_diff']:.3e}, PR-AUC={res['pr_auc']:.4f}")
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["seg", "cls"], default="seg",
                   help="which stage's checkpoint to export (default: seg)")
    p.add_argument("--backend", choices=["torchscript", "onnx"], default="onnx",
                   help="onnx (default) -> .onnx for ONNX Runtime Mobile; torchscript -> .ptl")
    p.add_argument("--checkpoint", required=True,
                   help="seg_fold_<i>.pth / cls_fold_<i>.pth; the .json sidecar must sit next to it")
    p.add_argument("--out", default=None,
                   help="output model file (default: same name as the checkpoint, .onnx/.ptl suffix)")
    p.add_argument("--img_size", type=int, default=None,
                   help="override the exported input size (default: sidecar seg/cls_img_size)")
    p.add_argument("--no-optimize", action="store_true",
                   help="[torchscript] skip optimize_for_inference")
    p.add_argument("--device", default="cpu", help="device to trace/export on (default: cpu)")
    p.add_argument("--fold", type=int, default=0, help="val fold used by the parity check")
    p.add_argument("--parity", type=int, default=8,
                   help="number of val samples for the parity check (0 disables it)")
    p.add_argument("--ann_csv", default="cropping/annotations_cropping_2025.csv")
    p.add_argument("--splits_csv", default="cropping/split_cropping_5fold_paxos2025_from_q5v3.csv")
    p.add_argument("--img_dir", default="cropping/frames_to_annotate_larger")
    p.add_argument("--crops_dir", default=None,
                   help="[stage cls] crops folder written by run_cls_grid (default: "
                        "preproc_experiments/results/cls/crops/<seg>/raw)")
    p.add_argument("--info_split_csv",
                   default="informative_frames/split_info_5fold_paxos2025_from_q5v3.csv")
    args = p.parse_args(argv)

    ckpt = Path(args.checkpoint)
    suffix = ".ptl" if args.backend == "torchscript" else ".onnx"
    out = Path(args.out) if args.out else ckpt.with_suffix(suffix)
    if args.backend == "torchscript":
        export_torchscript(ckpt, out, stage=args.stage, img_size=args.img_size,
                           optimize=not args.no_optimize, device=args.device)
    else:
        export_onnx(ckpt, out, stage=args.stage, img_size=args.img_size, device=args.device)
    if args.parity:
        crops_dir = args.crops_dir
        if args.stage == "cls" and crops_dir is None:
            # checkpoint layout: <cls out>/models/<seg_config>/<cls_config>/<variant>/cls_fold_<i>.pth
            seg_config = ckpt.parent.parent.parent.name
            variant = ckpt.parent.name
            crops_dir = str(ckpt.parents[3].parent / "crops" / seg_config / variant)
        parity_check(ckpt, out, args.fold, args.ann_csv, args.splits_csv, args.img_dir,
                     n=args.parity, stage=args.stage, backend=args.backend,
                     crops_dir=crops_dir, info_split_csv=args.info_split_csv,
                     device="cpu", img_size=args.img_size)


if __name__ == "__main__":
    main()
