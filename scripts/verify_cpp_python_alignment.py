#!/usr/bin/env python3
"""Verify C++ OnnxRuntimeYoloDetector vs Python ONNX Runtime reference alignment."""

import glob
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image


def compute_letterbox(src_w: int, src_h: int, dst_w: int = 320, dst_h: int = 320):
    scale = min(dst_w / float(src_w), dst_h / float(src_h))
    scaled_w = max(0, min(dst_w, int(round(src_w * scale))))
    scaled_h = max(0, min(dst_h, int(round(src_h * scale))))
    pad_x = (dst_w - scaled_w) // 2
    pad_y = (dst_h - scaled_h) // 2
    return scale, scaled_w, scaled_h, pad_x, pad_y


def letterbox_bilinear_nchw(img_rgb: np.ndarray, dst_w: int = 320, dst_h: int = 320):
    src_h, src_w, _ = img_rgb.shape
    scale, scaled_w, scaled_h, pad_x, pad_y = compute_letterbox(src_w, src_h, dst_w, dst_h)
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
    return canvas[None, ...], (src_w, src_h, dst_w, dst_h, scale, pad_x, pad_y)


def box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax1 + aw, bx1 + bw)
    iy2 = min(ay1 + ah, by1 + bh)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return max(0.0, min(1.0, inter / union)) if union > 0.0 else 0.0


def decode_and_nms(out: np.ndarray, lb, conf_th: float = 0.25, iou_th: float = 0.45):
    src_w, src_h, dst_w, dst_h, scale, pad_x, pad_y = lb
    pred = out[0]  # (5, 2100)
    cx = pred[0, :]
    cy = pred[1, :]
    w = pred[2, :]
    h = pred[3, :]
    scores = pred[4, :]
    mask = scores >= conf_th
    indices = np.where(mask)[0]
    cands = []
    for idx in indices:
        mx1 = (float(cx[idx]) - 0.5 * float(w[idx]))
        my1 = (float(cy[idx]) - 0.5 * float(h[idx]))
        mx2 = (float(cx[idx]) + 0.5 * float(w[idx]))
        my2 = (float(cy[idx]) + 0.5 * float(h[idx]))
        nx1 = max(0.0, min(1.0, ((mx1 - pad_x) / scale) / src_w))
        ny1 = max(0.0, min(1.0, ((my1 - pad_y) / scale) / src_h))
        nx2 = max(0.0, min(1.0, ((mx2 - pad_x) / scale) / src_w))
        ny2 = max(0.0, min(1.0, ((my2 - pad_y) / scale) / src_h))
        nw = max(0.0, nx2 - nx1)
        nh = max(0.0, ny2 - ny1)
        if nw * nh > 0.0:
            cands.append({
                "class_id": 0,
                "confidence": float(scores[idx]),
                "x": nx1, "y": ny1, "width": nw, "height": nh,
            })
    cands.sort(key=lambda d: d["confidence"], reverse=True)
    kept = []
    for c in cands:
        cbox = (c["x"], c["y"], c["width"], c["height"])
        if any(box_iou(cbox, (k["x"], k["y"], k["width"], k["height"])) > iou_th for k in kept):
            continue
        kept.append(c)
        if len(kept) >= 100:
            break
    return kept


def run_cpp_eval(cli_bin: Path, model_path: Path, image_paths: List[str], conf: float, iou: float):
    with tempfile.TemporaryDirectory() as td:
        list_file = Path(td) / "images.txt"
        out_json = Path(td) / "cpp_eval.json"
        list_file.write_text("\n".join(image_paths) + "\n", encoding="utf-8")
        cmd = [
            str(cli_bin),
            "--mode", "eval",
            "--model", str(model_path),
            "--image-list", str(list_file),
            "--out-json", str(out_json),
            "--conf", str(conf),
            "--iou", str(iou),
            "--threads", "2",
        ]
        subprocess.run(cmd, check=True)
        return json.loads(out_json.read_text(encoding="utf-8"))


def load_yolo_gt(label_path: Path):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            cls_id = int(float(parts[0]))
            cx, cy, w, h = map(float, parts[1:5])
            boxes.append((cls_id, cx - w / 2.0, cy - h / 2.0, w, h))
    return boxes


def eval_labeled_metrics(preds_by_file: Dict[str, List[dict]], labels_dir: Path, iou_thresh: float = 0.5):
    tp_total = 0
    fp_total = 0
    fn_total = 0
    all_scores_tp = []
    total_gt = 0

    for fname, dets in preds_by_file.items():
        stem = Path(fname).stem
        gt_boxes = load_yolo_gt(labels_dir / f"{stem}.txt")
        total_gt += len(gt_boxes)
        matched_gt = set()
        dets_sorted = sorted(dets, key=lambda d: d["confidence"], reverse=True)
        for d in dets_sorted:
            dbox = (d["x"], d["y"], d["width"], d["height"])
            best_iou = 0.0
            best_g = -1
            for gi, (_, gx, gy, gw, gh) in enumerate(gt_boxes):
                if gi in matched_gt:
                    continue
                iou = box_iou(dbox, (gx, gy, gw, gh))
                if iou > best_iou:
                    best_iou = iou
                    best_g = gi
            if best_iou >= iou_thresh and best_g >= 0:
                matched_gt.add(best_g)
                tp_total += 1
                all_scores_tp.append((d["confidence"], 1))
            else:
                fp_total += 1
                all_scores_tp.append((d["confidence"], 0))
        fn_total += len(gt_boxes) - len(matched_gt)

    precision = tp_total / max(1, tp_total + fp_total)
    recall = tp_total / max(1, total_gt)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Compute AP@0.5
    all_scores_tp.sort(key=lambda x: x[0], reverse=True)
    tp_cum = 0
    fp_cum = 0
    precisions = []
    recalls = []
    for _, is_tp in all_scores_tp:
        if is_tp:
            tp_cum += 1
        else:
            fp_cum += 1
        precisions.append(tp_cum / (tp_cum + fp_cum))
        recalls.append(tp_cum / max(1, total_gt))
    ap50 = 0.0
    if recalls:
        mrec = [0.0] + recalls + [1.0]
        mpre = [0.0] + precisions + [0.0]
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        for i in range(1, len(mrec)):
            if mrec[i] != mrec[i - 1]:
                ap50 += (mrec[i] - mrec[i - 1]) * mpre[i]

    return {
        "gt_count": total_gt,
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "ap50": round(ap50, 6),
    }


def main():
    root = Path(__file__).resolve().parent.parent
    cli_bin = root / "build" / "edge_vision_cli"
    model_path = root / "models" / "steel_ball_yolo11n_combined_v2_320.onnx"
    if not cli_bin.exists() or not model_path.exists():
        print("Missing build/edge_vision_cli or model", file=sys.stderr)
        return 1

    conf, iou = 0.25, 0.45
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    # 1. Alignment on 100 real images from steel_ball_test_web
    web_imgs = sorted(glob.glob("/mnt/d/AI/steel_ball_test_web/*.jpg"))[:100]
    cpp_web = run_cpp_eval(cli_bin, model_path, web_imgs, conf, iou)

    count_matches = 0
    matched_ious = []
    conf_diffs = []
    for p, cpp_entry in zip(web_imgs, cpp_web["images"]):
        arr = np.asarray(Image.open(p).convert("RGB"))
        inp, lb = letterbox_bilinear_nchw(arr, 320, 320)
        py_out = sess.run(None, {in_name: inp})[0]
        py_dets = decode_and_nms(py_out, lb, conf, iou)
        cpp_dets = cpp_entry["detections"]
        if len(py_dets) == len(cpp_dets):
            count_matches += 1
        used = set()
        for cd in cpp_dets:
            cbox = (cd["x"], cd["y"], cd["width"], cd["height"])
            best_i = -1
            best_iou = 0.0
            for j, pd in enumerate(py_dets):
                if j in used:
                    continue
                val = box_iou(cbox, (pd["x"], pd["y"], pd["width"], pd["height"]))
                if val > best_iou:
                    best_iou = val
                    best_i = j
            if best_i >= 0 and best_iou > 0.5:
                used.add(best_i)
                matched_ious.append(best_iou)
                conf_diffs.append(abs(cd["confidence"] - py_dets[best_i]["confidence"]))

    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    max_conf_diff = float(np.max(conf_diffs)) if conf_diffs else 0.0
    count_match_rate = count_matches / max(1, len(web_imgs))

    # 2. Labeled 99-image test split accuracy
    labeled_img_dir = Path("/mnt/d/AI/steel_ball_yolo/datasets/steel_ball_all_sources_v1_20260727/images/test")
    labeled_lbl_dir = Path("/mnt/d/AI/steel_ball_yolo/datasets/steel_ball_all_sources_v1_20260727/labels/test")
    labeled_imgs = sorted(
        [str(p) for p in labeled_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    cpp_lbl = run_cpp_eval(cli_bin, model_path, labeled_imgs, conf, iou)
    cpp_preds = {e["file"]: e["detections"] for e in cpp_lbl["images"]}
    py_preds = {}
    for p in labeled_imgs:
        arr = np.asarray(Image.open(p).convert("RGB"))
        inp, lb = letterbox_bilinear_nchw(arr, 320, 320)
        py_out = sess.run(None, {in_name: inp})[0]
        py_preds[Path(p).name] = decode_and_nms(py_out, lb, conf, iou)

    cpp_acc = eval_labeled_metrics(cpp_preds, labeled_lbl_dir)
    py_acc = eval_labeled_metrics(py_preds, labeled_lbl_dir)

    report = {
        "model": str(model_path.name),
        "conf_threshold": conf,
        "nms_iou_threshold": iou,
        "unlabeled_eval_images": len(web_imgs),
        "count_match_rate": round(count_match_rate, 6),
        "matched_pairs": len(matched_ious),
        "matched_mean_iou": round(mean_iou, 6),
        "max_confidence_diff": round(max_conf_diff, 6),
        "labeled_test_images": len(labeled_imgs),
        "cpp_labeled_metrics": cpp_acc,
        "python_labeled_metrics": py_acc,
        "f1_diff": round(abs(cpp_acc["f1"] - py_acc["f1"]), 6),
    }

    out_path = root / "evidence" / "latest" / "cpp_python_alignment.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    if mean_iou < 0.98 or max_conf_diff > 0.02 or report["f1_diff"] > 0.01:
        print("Alignment threshold check FAILED!", file=sys.stderr)
        return 2
    print("Alignment threshold check PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
