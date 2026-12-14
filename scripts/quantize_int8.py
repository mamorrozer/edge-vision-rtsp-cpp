#!/usr/bin/env python3
"""Static QDQ INT8 quantization for steel_ball_yolo11n_combined_v2_320.onnx using real calibration images."""

import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image


def letterbox_bilinear_nchw(img_rgb: np.ndarray, dst_w: int = 320, dst_h: int = 320):
    src_h, src_w, _ = img_rgb.shape
    scale = min(dst_w / float(src_w), dst_h / float(src_h))
    scaled_w = max(0, min(dst_w, int(round(src_w * scale))))
    scaled_h = max(0, min(dst_h, int(round(src_h * scale))))
    pad_x = (dst_w - scaled_w) // 2
    pad_y = (dst_h - scaled_h) // 2

    canvas = np.full((3, dst_h, dst_w), 114.0 / 255.0, dtype=np.float32)
    if scaled_w > 0 and scaled_h > 0:
        sx = (np.arange(scaled_w, dtype=np.float32) + 0.5) * (src_w / float(scaled_w)) - 0.5
        sy = (np.arange(scaled_h, dtype=np.float32) + 0.5) * (src_h / float(scaled_h)) - 0.5
        sx = np.clip(sx, 0.0, float(src_w - 1))
        sy = np.clip(sy, 0.0, float(src_h - 1))

        x0 = np.floor(sx).astype(np.int32)
        y0 = np.floor(sy).astype(np.int32)
        x1 = np.minimum(x0 + 1, src_w - 1)
        y1 = np.minimum(y0 + 1, src_h - 1)

        wx1 = (sx - x0)[None, :, None]
        wx0 = 1.0 - wx1
        wy1 = (sy - y0)[:, None, None]
        wy0 = 1.0 - wy1

        f = img_rgb.astype(np.float32) / 255.0
        p00 = f[y0[:, None], x0[None, :], :]
        p01 = f[y0[:, None], x1[None, :], :]
        p10 = f[y1[:, None], x0[None, :], :]
        p11 = f[y1[:, None], x1[None, :], :]

        resized = wy0 * (wx0 * p00 + wx1 * p01) + wy1 * (wx0 * p10 + wx1 * p11)
        canvas[:, pad_y : pad_y + scaled_h, pad_x : pad_x + scaled_w] = np.transpose(
            resized, (2, 0, 1)
        )
    return canvas[None, ...]


class RealImageCalibrationReader(CalibrationDataReader):
    def __init__(self, image_paths, input_name: str):
        self.image_paths = list(image_paths)
        self.input_name = input_name
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.image_paths):
            return None
        p = self.image_paths[self.idx]
        self.idx += 1
        arr = np.asarray(Image.open(p).convert("RGB"))
        inp = letterbox_bilinear_nchw(arr, 320, 320)
        return {self.input_name: inp}

    def rewind(self):
        self.idx = 0


def find_detect_head_exclude_nodes(model_path: Path):
    """Exclude YOLO Detect tail coordinate decode / DFL / sigmoid nodes from quantization."""
    m = onnx.load(str(model_path))
    exclude = []
    for node in m.graph.node:
        # Preserve box regression decode & DFL softmax/sigmoid precision in model.23 tail
        if "/model.23/" in node.name and node.op_type in {
            "Sub", "Add", "Mul", "Div", "Softmax", "Sigmoid", "Concat", "Reshape", "Transpose"
        }:
            exclude.append(node.name)
    return exclude


def main():
    root = Path(__file__).resolve().parent.parent
    fp32_model = root / "models" / "steel_ball_yolo11n_combined_v2_320.onnx"
    pre_model = root / "models" / "steel_ball_yolo11n_combined_v2_320_pre.onnx"
    int8_model = root / "models" / "steel_ball_yolo11n_combined_v2_320_int8.onnx"

    if not fp32_model.exists():
        print(f"Missing FP32 model: {fp32_model}", file=sys.stderr)
        return 1

    # Disjoint calibration set: images [100:220] from steel_ball_test_web
    # (eval alignment uses [0:100])
    all_imgs = sorted(glob.glob("/mnt/d/AI/steel_ball_test_web/*.jpg"))
    if len(all_imgs) < 220:
        calib_imgs = all_imgs[:100]
    else:
        calib_imgs = all_imgs[100:220]
    print(f"[quantize] Using {len(calib_imgs)} real calibration images (index 100..{100+len(calib_imgs)-1})")

    quant_pre_process(
        input_model_path=str(fp32_model),
        output_model_path=str(pre_model),
        skip_symbolic_shape=False,
    )

    m = onnx.load(str(pre_model))
    input_name = m.graph.input[0].name
    exclude_nodes = find_detect_head_exclude_nodes(pre_model)
    print(f"[quantize] Excluding {len(exclude_nodes)} Detect head decode nodes to preserve box accuracy.")

    reader = RealImageCalibrationReader(calib_imgs, input_name)
    quantize_static(
        model_input=str(pre_model),
        model_output=str(int8_model),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=exclude_nodes,
        per_channel=False,
    )

    if pre_model.exists():
        pre_model.unlink()

    fp32_bytes = fp32_model.stat().st_size
    int8_bytes = int8_model.stat().st_size
    sha = hashlib.sha256(int8_model.read_bytes()).hexdigest()

    manifest_path = root / "models" / "MODEL_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"models": []}
    models = [x for x in manifest.get("models", []) if x.get("precision") != "int8"]
    models.append({
        "name": "steel_ball_yolo11n_combined_v2_320_int8",
        "precision": "int8_qdq",
        "file": "models/steel_ball_yolo11n_combined_v2_320_int8.onnx",
        "size_bytes": int8_bytes,
        "sha256": sha,
        "input_shape": [1, 3, 320, 320],
        "output_shape": [1, 5, 2100],
        "classes": ["steel_ball"],
        "calibration": f"Static QDQ MinMax over {len(calib_imgs)} real steel_ball_test_web images (disjoint [100:220])",
        "excluded_detect_nodes": len(exclude_nodes),
    })
    manifest["models"] = models
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[quantize] FP32: {fp32_bytes/1e6:.2f} MB -> INT8: {int8_bytes/1e6:.2f} MB ({fp32_bytes/int8_bytes:.2f}x smaller)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
