#!/usr/bin/env python3
"""Benchmark FP32 vs INT8 models via C++ edge_vision_cli on real images."""

import glob
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from verify_cpp_python_alignment import box_iou, eval_labeled_metrics, run_cpp_eval


def run_cpp_bench(cli_bin: Path, model_path: Path, image_paths, threads: int, iters: int = 200):
    with tempfile.TemporaryDirectory() as td:
        list_file = Path(td) / "bench_imgs.txt"
        out_json = Path(td) / "bench.json"
        list_file.write_text("\n".join(image_paths) + "\n", encoding="utf-8")
        cmd = [
            str(cli_bin),
            "--mode", "bench",
            "--model", str(model_path),
            "--image-list", str(list_file),
            "--out-json", str(out_json),
            "--threads", str(threads),
            "--iters", str(iters),
            "--warmup", "20",
        ]
        subprocess.run(cmd, check=True)
        return json.loads(out_json.read_text(encoding="utf-8"))


def main():
    root = Path(__file__).resolve().parent.parent
    cli_bin = root / "build" / "edge_vision_cli"
    fp32_model = root / "models" / "steel_ball_yolo11n_combined_v2_320.onnx"
    int8_model = root / "models" / "steel_ball_yolo11n_combined_v2_320_int8.onnx"

    if not cli_bin.exists() or not fp32_model.exists() or not int8_model.exists():
        print("Missing cli or FP32/INT8 models", file=sys.stderr)
        return 1

    conf, iou = 0.25, 0.45
    web_imgs = sorted(glob.glob("/mnt/d/AI/steel_ball_test_web/*.jpg"))[:100]

    fp32_web = run_cpp_eval(cli_bin, fp32_model, web_imgs, conf, iou)
    int8_web = run_cpp_eval(cli_bin, int8_model, web_imgs, conf, iou)

    count_match = 0
    matched_ious = []
    conf_diffs = []
    fp32_total_dets = 0
    int8_total_dets = 0
    for f_ent, i_ent in zip(fp32_web["images"], int8_web["images"]):
        fdets = f_ent["detections"]
        idets = i_ent["detections"]
        fp32_total_dets += len(fdets)
        int8_total_dets += len(idets)
        if len(fdets) == len(idets):
            count_match += 1
        used = set()
        for fd in fdets:
            fbox = (fd["x"], fd["y"], fd["width"], fd["height"])
            best_j = -1
            best_iou = 0.0
            for j, idet in enumerate(idets):
                if j in used:
                    continue
                val = box_iou(fbox, (idet["x"], idet["y"], idet["width"], idet["height"]))
                if val > best_iou:
                    best_iou = val
                    best_j = j
            if best_j >= 0 and best_iou >= 0.5:
                used.add(best_j)
                matched_ious.append(best_iou)
                conf_diffs.append(abs(fd["confidence"] - idets[best_j]["confidence"]))

    labeled_img_dir = Path("/mnt/d/AI/steel_ball_yolo/datasets/steel_ball_all_sources_v1_20260727/images/test")
    labeled_lbl_dir = Path("/mnt/d/AI/steel_ball_yolo/datasets/steel_ball_all_sources_v1_20260727/labels/test")
    labeled_imgs = sorted(
        [str(p) for p in labeled_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )

    fp32_lbl = run_cpp_eval(cli_bin, fp32_model, labeled_imgs, conf, iou)
    int8_lbl = run_cpp_eval(cli_bin, int8_model, labeled_imgs, conf, iou)
    fp32_acc = eval_labeled_metrics({e["file"]: e["detections"] for e in fp32_lbl["images"]}, labeled_lbl_dir)
    int8_acc = eval_labeled_metrics({e["file"]: e["detections"] for e in int8_lbl["images"]}, labeled_lbl_dir)

    bench_results = {}
    for threads in (1, 4):
        bench_results[f"fp32_t{threads}"] = run_cpp_bench(cli_bin, fp32_model, web_imgs[:20], threads=threads, iters=200)
        bench_results[f"int8_t{threads}"] = run_cpp_bench(cli_bin, int8_model, web_imgs[:20], threads=threads, iters=200)

    fp32_size = fp32_model.stat().st_size
    int8_size = int8_model.stat().st_size

    report = {
        "models": {
            "fp32_bytes": fp32_size,
            "int8_bytes": int8_size,
            "size_reduction_ratio": round(fp32_size / max(1, int8_size), 3),
        },
        "unlabeled_100_agreement": {
            "fp32_total_detections": fp32_total_dets,
            "int8_total_detections": int8_total_dets,
            "per_image_count_match_rate": round(count_match / max(1, len(web_imgs)), 4),
            "matched_pairs": len(matched_ious),
            "recall_vs_fp32": round(len(matched_ious) / max(1, fp32_total_dets), 4),
            "matched_mean_iou": round(sum(matched_ious) / max(1, len(matched_ious)), 4),
            "mean_abs_conf_diff": round(sum(conf_diffs) / max(1, len(conf_diffs)), 4),
        },
        "labeled_99_accuracy": {
            "fp32": fp32_acc,
            "int8": int8_acc,
            "f1_delta": round(int8_acc["f1"] - fp32_acc["f1"], 4),
            "ap50_delta": round(int8_acc["ap50"] - fp32_acc["ap50"], 4),
        },
        "benchmarks": bench_results,
    }

    out_path = root / "evidence" / "latest" / "fp32_vs_int8.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
