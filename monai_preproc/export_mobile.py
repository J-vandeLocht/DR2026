"""Export a swept checkpoint (seg OR cls stage) to a mobile model file for
on-device inference (Android), with an eager-vs-exported parity check.

Two backends:
  torchscript (default): trace at a fixed [1, 3, S, S] input and save a
      lite-interpreter .ptl for PyTorch Mobile. NOTE: tracing MONAI FlexibleUNet
      on CPU can segfault inside optimize_for_inference on some torch builds --
      then retry with --no-optimize, --device cuda, or --backend onnx.
  onnx: torch.onnx.export at the same fixed input -> .onnx for ONNX Runtime
      Mobile (NNAPI/GPU delegates, easy quantization on Android).

The config sidecar next to the checkpoint fully defines the architecture and the
input size, for both stages:
  seg: unet_b1_768 = FlexibleUNet + ImageNet-pretrained efficientnet-b1 @ 768x768,
       input [1,3,768,768] (pad-to-square, resize, ImageNet normalize -- exactly
       transforms.seg_val_transforms), output [1,1,768,768] logits.
  cls: cls_b0_256 = torchvision EfficientNet-B0 with a 1-logit head @ 256x256,
       input [1,3,256,256] (seg crop -> resize -> CLAHE -> ImageNet normalize --
       exactly transforms.cls_val_transforms), output [1,1] logits (sigmoid = prob).

Sigmoid/thresholding and the largest-CC + ellipse/square-crop post-processing stay
in OpenCV on the device. CPU-only by default: no GPU needed for the export.

    # seg fold-0 checkpoint of the full 5-fold sweep:
    python -u -m monai_preproc.export_mobile --stage seg \
        --checkpoint monai_preproc/results/monai_sweep_full5/models/unet_b1_768/seg/seg_fold_0.pth \
        --fold 0 --parity 8
    # if that segfaults during tracing: --no-optimize, or --device cuda, or --backend onnx

    # cls fold-0 checkpoint of the cls sweep:
    python -u -m monai_preproc.export_mobile --stage cls \
        --checkpoint monai_preproc/results/monai_sweep_cls/models/cls_b0_256/cls/cls_fold_0.pth \
        --fold 0 --parity 8

Run from the repo root in the job_new env. Copy the resulting model file into the
Android app's assets/ folder.
"""

import argparse
import inspect
import shutil
from pathlib import Path

import numpy as np
import torch

from .data import MonaiFundusDataset, ClsDataset, build_cls_samples, load_seg_fold
from .models import load_config_for, load_seg_model, load_cls_model
from .transforms import seg_val_transforms, cls_val_transforms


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
    as a lite-interpreter .ptl. optimize=False skips optimize_for_inference (which
    can segfault on MONAI FlexibleUNet on some CPU torch builds)."""
    device = torch.device(device)
    cfg = load_config_for(Path(checkpoint))
    s = _stage_img_size(cfg, stage, img_size)
    model = _load_model(checkpoint, stage, device)
    model.eval()
    example = torch.zeros(1, 3, s, s, device=device)
    with torch.no_grad():
        # check_trace=False: input shape is fixed on purpose; the TracerWarning from
        # MONAI's shape check is expected and harmless (baked in as a constant)
        traced = torch.jit.trace(model, example, check_trace=False)
        if optimize:
            traced = torch.jit.optimize_for_inference(traced)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    traced._save_for_lite_interpreter(str(out_path))
    params = sum(p.numel() for p in model.parameters())
    info = {"params": params, "img_size": s, "stage": stage, "backend": "torchscript",
            "arch": _stage_arch(cfg, stage), "bytes": out_path.stat().st_size}
    log(f"exported [{stage}] {checkpoint} -> {out_path} "
        f"({info['arch']} @ {s}px, {params / 1e6:.2f}M params, "
        f"{info['bytes'] / 1e6:.1f} MB fp32; int8/fp16 quantization can shrink this later)")
    return info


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
        # force the legacy exporter on torch>=2.5 (needs only the `onnx` package;
        # the dynamo exporter would need `onnxscript` and a newer opset pipeline)
        export_kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(model, example, str(out_path), **export_kwargs)
    params = sum(p.numel() for p in model.parameters())
    info = {"params": params, "img_size": s, "stage": stage, "backend": "onnx",
            "arch": _stage_arch(cfg, stage), "bytes": out_path.stat().st_size}
    log(f"exported [{stage}] {checkpoint} -> {out_path} "
        f"({info['arch']} @ {s}px, {params / 1e6:.2f}M params, "
        f"{info['bytes'] / 1e6:.1f} MB fp32)")
    return info


def _calibration_tensors(checkpoint, stage, fold, n, ann_csv, splits_csv, img_dir,
                         crops_dir, info_split_csv, img_size=None):
    """First n val inputs (numpy [1,3,S,S]) through the stage's exact val transform chain --
    used to calibrate static quantization."""
    cfg = load_config_for(Path(checkpoint))
    if stage == "seg":
        _, val_df = load_seg_fold(ann_csv, splits_csv, fold)
        ds = MonaiFundusDataset(val_df, img_dir, seg_val_transforms(img_size or cfg.seg_img_size))
        return [ds[i]["image"].unsqueeze(0).numpy() for i in range(min(n, len(ds)))]
    samples = build_cls_samples(fold, "val", crops_dir, info_split_csv)
    ds = ClsDataset(samples[:n], cls_val_transforms(img_size or cfg.cls_img_size))
    return [ds[i][0].unsqueeze(0).numpy() for i in range(len(ds))]


def _cal_reader(input_name, tensors):
    from onnxruntime.quantization import CalibrationDataReader

    class _R(CalibrationDataReader):
        def __init__(self):
            self.i = 0

        def get_next(self):
            if self.i >= len(tensors):
                return None
            t = tensors[self.i]
            self.i += 1
            return {input_name: t}

        def rewind(self):
            self.i = 0

    return _R()


def quantize_onnx_dynamic(onnx_path, out_path, log=print):
    """Dynamic QDQ int8 (Quantize/DequantizeLinear nodes, no calibration data needed)."""
    from onnxruntime.quantization import quantize_dynamic, QuantType, QuantFormat
    quantize_dynamic(str(onnx_path), str(out_path), weight_type=QuantType.QInt8,
                     quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv", "MatMul"])
    log(f"dynamic QDQ int8 -> {out_path} ({Path(out_path).stat().st_size / 1e6:.1f} MB, "
        f"fp32 was {Path(onnx_path).stat().st_size / 1e6:.1f} MB)")


def quantize_onnx_static(onnx_path, out_path, cal_tensors, log=print):
    """Static QDQ int8 with MinMax calibration on real val inputs -- the robust option for
    FlexibleUNet-style dynamic-padding graphs (plain dynamic quantization collapsed
    IoU 0.94 -> 0.39 on this model)."""
    from onnxruntime.quantization import (quantize_static, QuantType, QuantFormat,
                                          CalibrationMethod)
    quantize_static(str(onnx_path), str(out_path), _cal_reader("input", cal_tensors),
                    quant_format=QuantFormat.QDQ, calibrate_method=CalibrationMethod.MinMax,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    per_channel=True, reduce_range=False,
                    op_types_to_quantize=["Conv", "MatMul"])
    log(f"static QDQ int8 -> {out_path} ({Path(out_path).stat().st_size / 1e6:.1f} MB, "
        f"calibrated on {len(cal_tensors)} val samples)")


def parity_check(checkpoint, model_path, fold, ann_csv, splits_csv, img_dir, n=8,
                 stage="seg", backend="torchscript", crops_dir=None, info_split_csv=None,
                 device="cpu", img_size=None, log=print):
    """Eager vs exported model on the first n val samples of <fold>.

    seg: val frames of the cropping split CSV -> max |logit diff| (must be ~0) and
         mean IoU of the 0.5-thresholded masks vs the ellipse GT (like evaluate.py).
    cls: val crops of the informative-frame split CSV -> max |logit diff| and PR-AUC
         of the sigmoid probs vs the frame labels (like evaluate_cls).
    """
    device = torch.device(device)
    cfg = load_config_for(Path(checkpoint))
    model = _load_model(checkpoint, stage, device)
    run_exported = _load_exported(model_path, backend, device)
    diffs = []
    with torch.no_grad():
        if stage == "seg":
            _, val_df = load_seg_fold(ann_csv, splits_csv, fold)
            ds = MonaiFundusDataset(val_df, img_dir, seg_val_transforms(img_size or cfg.seg_img_size))
            ious = []
            for i in range(min(n, len(ds))):
                item = ds[i]
                x = item["image"].unsqueeze(0).to(device)
                gt = item["mask"][0] > 0.5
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
    p.add_argument("--backend", choices=["torchscript", "onnx"], default="torchscript",
                   help="torchscript -> .ptl for PyTorch Mobile; onnx -> .onnx for ONNX Runtime")
    p.add_argument("--checkpoint", required=True,
                   help="seg_fold_<i>.pth / cls_fold_<i>.pth; the config sidecar .json must sit next to it")
    p.add_argument("--out", default=None,
                   help="output model file (default: same name as the checkpoint, .ptl/.onnx suffix)")
    p.add_argument("--img_size", type=int, default=None,
                   help="override the traced input size (default: sidecar seg_img_size / cls_img_size)")
    p.add_argument("--no-optimize", action="store_true",
                   help="[torchscript] skip optimize_for_inference (segfaults on some CPU builds)")
    p.add_argument("--device", default="cpu",
                   help="device to trace on, e.g. cuda (default: cpu; the exported file is portable)")
    p.add_argument("--fold", type=int, default=0, help="val fold used by the parity check")
    p.add_argument("--parity", type=int, default=8,
                   help="number of val samples for the parity check (0 disables it)")
    p.add_argument("--quantize", choices=["int8"], default=None,
                   help="also write <stem>_int8.onnx next to --out. Tries dynamic QDQ first and "
                        "parity-checks it; if the metric drops >0.02 vs fp32, falls back to "
                        "static QDQ calibrated on real val samples. Keeps the better one.")
    # seg parity data:
    p.add_argument("--ann_csv", default="cropping/annotations_cropping_2025.csv")
    p.add_argument("--splits_csv", default="cropping/split_cropping_5fold_paxos2025_from_q5v3.csv")
    p.add_argument("--img_dir", default="cropping/frames_to_annotate_larger")
    # cls parity data:
    p.add_argument("--crops_dir", default="monai_preproc/results/monai_sweep_cls/crops/unet_b1_768",
                   help="[stage cls] crops folder made by monai_preproc.crop_inf")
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

    def _parity(model_path):
        if not args.parity:
            return None
        return parity_check(ckpt, model_path, args.fold, args.ann_csv, args.splits_csv,
                            args.img_dir, n=args.parity, stage=args.stage, backend=args.backend,
                            crops_dir=args.crops_dir, info_split_csv=args.info_split_csv,
                            device="cpu", img_size=args.img_size)

    base = _parity(out)
    if args.quantize:
        if args.backend != "onnx":
            raise SystemExit("--quantize only supports --backend onnx")
        qout = out.with_name(out.stem + "_int8.onnx")
        metric_key = "mean_iou" if args.stage == "seg" else "pr_auc"
        base_metric = base[metric_key] if base else None
        # 1) dynamic QDQ; 2) if the metric degrades by more than 0.02 vs fp32, static QDQ
        #    calibrated on real val samples (robust for FlexibleUNet); keep the passing one
        dyn = out.with_name(out.stem + "_int8_dyn.onnx")
        m_dyn = None
        try:
            quantize_onnx_dynamic(out, dyn)
            m_dyn = _parity(dyn)
        except Exception as e:
            print(f"dynamic QDQ failed ({type(e).__name__}: {e}) -> static QDQ with calibration")
        dyn_metric = m_dyn[metric_key] if m_dyn else None
        if m_dyn is not None and (base_metric is None or dyn_metric >= base_metric - 0.02):
            shutil.move(str(dyn), str(qout))
            print(f"int8 (dynamic QDQ) -> {qout.name}: {metric_key}={dyn_metric} "
                  f"(fp32 {base_metric})")
        else:
            if m_dyn is not None:
                print(f"dynamic QDQ degraded {metric_key}={dyn_metric} vs fp32 {base_metric} -> "
                      f"static QDQ with calibration on val fold {args.fold}")
            cal = _calibration_tensors(ckpt, args.stage, args.fold, 64, args.ann_csv,
                                       args.splits_csv, args.img_dir, args.crops_dir,
                                       args.info_split_csv, img_size=args.img_size)
            quantize_onnx_static(out, qout, cal)
            m_st = _parity(qout)
            print(f"int8 (static QDQ) -> {qout.name}: "
                  f"{metric_key}={m_st[metric_key] if m_st else None} (fp32 {base_metric})")


if __name__ == "__main__":
    main()
