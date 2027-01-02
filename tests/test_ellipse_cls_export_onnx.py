import json

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from preproc_experiments.ellipse_cls.configs import DirectConfig
from preproc_experiments.ellipse_cls.export_onnx import direct_onnx_parity, main
from preproc_experiments.ellipse_cls.models import build_direct_model


def test_early_roi_onnx_export_and_real_image_parity(tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    config = DirectConfig(
        name="tiny_early_roi_onnx", head="moments_roi_early", spatial_level=3,
        img_size=64, iou_size=64, pretrained=False,
    )
    model = build_direct_model(config).eval()
    checkpoint = tmp_path / "direct.pt"
    torch.save({
        "model_state": model.state_dict(),
        "config": config.to_dict(),
        "fold": 0,
    }, checkpoint)

    image_dir = tmp_path / "images"
    image_dir.mkdir()
    rows = []
    for index, label in enumerate((0, 1)):
        filename = f"frame_{index}.png"
        image = np.full((80, 96, 3), 40 + 20 * index, dtype=np.uint8)
        cv2.ellipse(image, (48, 40), (25, 20), 0, 0, 360, (180, 120, 70), -1)
        cv2.imwrite(str(image_dir / filename), image)
        rows.append({"filename": filename, "label": label, "fold": 0, "split": "val"})
    split_csv = tmp_path / "info.csv"
    pd.DataFrame(rows).to_csv(split_csv, index=False)

    out_path = tmp_path / "early_roi.onnx"
    main([
        "--checkpoint", str(checkpoint), "--out", str(out_path),
        "--info-split-csv", str(split_csv), "--info-img-dir", str(image_dir),
        "--fold", "0", "--parity", "2",
    ])
    metadata = json.loads(out_path.with_suffix(".onnx.json").read_text())
    assert metadata["img_size"] == 64
    assert metadata["output"].endswith("cx,cy,rx,ry,class_logit")
    assert metadata["parity"]["n"] == 2
    assert metadata["parity"]["max_abs_diff"] < 1e-4
    assert "eager_pr_auc" in metadata["parity"]

    graph = onnx.load(str(out_path))
    onnx.checker.check_model(graph)
    assert "RoiAlign" in {node.op_type for node in graph.graph.node}
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    assert session.get_outputs()[0].shape == [1, 5]
    random_parity = direct_onnx_parity(
        checkpoint, out_path, n=2, random_inputs=True, device="cpu",
        log=lambda *args: None,
    )
    assert random_parity["max_abs_diff"] < 1e-4
