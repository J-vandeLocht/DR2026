"""Export a direct ellipse/classification checkpoint as decoded five-output ONNX.

The output layout is `[cx, cy, rx, ry, class_logit]`, with normalized ellipse
coordinates in the square-padded input frame. The class logit is not an ellipse
objectness score. Example:

    python -u -m preproc_experiments.ellipse_cls.export_onnx \
      --checkpoint preproc_experiments/results/ellipse_real/models/early_roi_b0_128/direct_fold_0.pt \
      --out android/app/src/main/assets/early_roi_b0_128.onnx --parity 8
"""

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .geometry import decode_ellipse
from .models import load_direct_checkpoint
from .real_data import ClassificationFrameDataset


class DecodedDirectModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        raw = self.model(images)
        return torch.cat((decode_ellipse(raw[:, :4]), raw[:, 4:]), dim=1)


def export_direct_onnx(checkpoint, out_path, opset=17, device="cpu", log=print):
    device = torch.device(device)
    model, saved = load_direct_checkpoint(Path(checkpoint), device)
    config = model.config
    wrapper = DecodedDirectModel(model).eval()
    example = torch.zeros(1, 3, config.img_size, config.img_size, device=device)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        input_names=["input"], output_names=["outputs"],
        opset_version=opset, dynamic_axes=None,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(wrapper, example, str(out_path), **export_kwargs)

    import onnx
    onnx.checker.check_model(onnx.load(str(out_path)))
    metadata = {
        "model": config.name,
        "head": config.head,
        "img_size": config.img_size,
        "params": sum(parameter.numel() for parameter in model.parameters()),
        "bytes": out_path.stat().st_size,
        "opset": opset,
        "input": "input: float32[1,3,S,S], ImageNet-normalized RGB",
        "output": "outputs: float32[1,5] = cx,cy,rx,ry,class_logit",
        "ellipse_coordinate_system": "normalized square-padded input frame",
        "checkpoint": str(checkpoint),
        "fold": saved.get("fold"),
    }
    log(f"Exported {config.name} to {out_path} ({metadata['bytes'] / 1e6:.1f} MB, opset {opset})")
    return metadata


def direct_onnx_parity(checkpoint, model_path, n=8, fold=0, info_split_csv=None,
                       info_img_dir=None, random_inputs=False, seed=42,
                       device="cpu", log=print):
    device = torch.device(device)
    model, _ = load_direct_checkpoint(Path(checkpoint), device)
    wrapper = DecodedDirectModel(model).eval()
    import onnxruntime as ort
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    samples = []
    labels = []
    if not random_inputs and info_split_csv is not None and info_img_dir is not None:
        frame = pd.read_csv(info_split_csv)
        val = frame[(frame["fold"] == fold) & (frame["split"] == "val")].reset_index(drop=True)
        dataset = ClassificationFrameDataset(val, info_img_dir, clahe=True)
        view = dataset.view(training=False, input_size=model.config.img_size, geometric=False)
        for index in range(min(n, len(view))):
            tensor, _, label, _ = view[index]
            samples.append(tensor.unsqueeze(0))
            labels.append(int(label))
    else:
        generator = torch.Generator().manual_seed(seed)
        samples = [torch.randn(1, 3, model.config.img_size, model.config.img_size,
                               generator=generator) for _ in range(n)]
    if not samples:
        raise ValueError("No parity samples available")

    max_diff = 0.0
    eager_probabilities = []
    exported_probabilities = []
    with torch.no_grad():
        for sample in samples:
            sample = sample.to(device)
            expected = wrapper(sample)
            actual_np = session.run(None, {input_name: sample.cpu().numpy()})[0]
            actual = torch.from_numpy(actual_np).to(device)
            max_diff = max(max_diff, float((expected - actual).abs().max()))
            eager_probabilities.append(float(torch.sigmoid(expected[0, 4])))
            exported_probabilities.append(float(torch.sigmoid(actual[0, 4])))

    result = {"n": len(samples), "max_abs_diff": max_diff}
    if labels and len(set(labels)) > 1:
        from sklearn.metrics import average_precision_score
        result["eager_pr_auc"] = float(average_precision_score(labels, eager_probabilities))
        result["exported_pr_auc"] = float(average_precision_score(labels, exported_probabilities))
    log(f"Direct ONNX parity on {len(samples)} samples: max |diff|={max_diff:.3e}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--parity", type=int, default=8)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--info-split-csv",
                        default="informative_frames/split_info_5fold_paxos2025_from_q5v3.csv")
    parser.add_argument("--info-img-dir", default="data/informative_frames/frames_raw_extract")
    parser.add_argument("--random-parity", action="store_true")
    args = parser.parse_args(argv)

    checkpoint = Path(args.checkpoint)
    out_path = Path(args.out) if args.out else checkpoint.with_suffix(".onnx")
    metadata = export_direct_onnx(
        checkpoint, out_path, opset=args.opset, device=args.device)
    if args.parity:
        metadata["parity"] = direct_onnx_parity(
            checkpoint, out_path, n=args.parity, fold=args.fold,
            info_split_csv=args.info_split_csv, info_img_dir=args.info_img_dir,
            random_inputs=args.random_parity, device=args.device)
    metadata_path = out_path.with_suffix(".onnx.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {out_path} and {metadata_path}")


if __name__ == "__main__":
    main()
