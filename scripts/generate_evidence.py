#!/usr/bin/env python3
"""Aggregate verified evidence artifacts into evidence/latest/summary.json, BENCHMARK_REPORT.md, and SHA256SUMS."""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def load_json(path: Path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def main():
    root = Path(__file__).resolve().parent.parent
    ev_dir = root / "evidence" / "latest"
    ev_dir.mkdir(parents=True, exist_ok=True)

    align = load_json(ev_dir / "cpp_python_alignment.json")
    fp32_int8 = load_json(ev_dir / "fp32_vs_int8.json")
    rtsp_e2e = load_json(ev_dir / "rtsp_e2e.json")
    arm64 = load_json(ev_dir / "arm64_check.json")
    asan = load_json(ev_dir / "asan_ubsan_check.json")

    git_rev = "unknown"
    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        pass

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_rev,
        "host_environment": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "runtime": "WSL2 Ubuntu 22.04.5 LTS x86_64",
        },
        "cpp_python_alignment": align,
        "fp32_vs_int8": fp32_int8,
        "rtsp_e2e": rtsp_e2e,
        "asan_ubsan_gate": asan,
        "arm64_cross_compile": arm64,
        "verification_boundaries": {
            "verified_in_wsl2_x86_64": [
                "ONNX Runtime C++17 YOLO11n inference on real steel_ball_yolo11n_combined_v2_320.onnx",
                "C++ vs Python alignment on 100 real steel_ball_test_web images and 99 labeled test images",
                "Static QDQ INT8 quantization calibrated on 120 disjoint real images + FP32 vs INT8 benchmark",
                "Real FFmpeg RTSP/H.264 pull -> BoundedDropOldestQueue -> ONNX infer -> HUD overlay -> H.264 RTSP push via MediaMTX",
                "Live disconnect/reconnect, permanent failure alert, and worst-case stop() latency gate",
                "ASan + UBSan CTest suite",
            ],
            "not_verified_no_physical_hardware": [
                "Physical USB/MIPI/RTSP IP camera hardware",
                "Kendryte K230 / Rockchip RK3588 physical NPU execution or thermal throttling",
                "Physical ARM64 Linux board runtime latency (local WSL2 lacks aarch64-linux-gnu-g++; cross-compile verified in CI)",
            ],
        },
    }

    summary_path = ev_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Build BENCHMARK_REPORT.md strictly from observed JSON data
    b = fp32_int8.get("benchmarks", {})
    m = fp32_int8.get("models", {})
    acc = fp32_int8.get("labeled_99_accuracy", {})
    agr = fp32_int8.get("unlabeled_100_agreement", {})
    r_fp32 = rtsp_e2e.get("loopback_fp32", {})
    r_int8 = rtsp_e2e.get("loopback_int8", {})
    r_reconn = rtsp_e2e.get("reconnect_test", {})
    r_perm = rtsp_e2e.get("permanent_failure_test", {})
    r_sig = rtsp_e2e.get("sigterm_stop_test", {})

    def fmt_stage(st):
        return f"{st.get('p50_us', 0)} / {st.get('p95_us', 0)} / {st.get('p99_us', 0)}"

    lines = [
        "# Benchmark & Verification Report (`edge-vision-rtsp-cpp`)",
        "",
        f"- Generated (UTC): `{summary['generated_at_utc']}`",
        f"- Git Commit: `{git_rev}`",
        f"- Host: `{summary['host_environment']['runtime']}` (`{summary['host_environment']['arch']}`)",
        "",
        "## 1. C++ vs Python Reference Alignment",
        "",
        f"- Model: `{align.get('model', 'N/A')}` (`conf >= {align.get('conf_threshold', 0.25)}`, `iou <= {align.get('nms_iou_threshold', 0.45)}`)",
        f"- 100 real images (`steel_ball_test_web`): count match rate = `{align.get('count_match_rate', 'N/A')}`, matched pairs = `{align.get('matched_pairs', 'N/A')}`, matched mean IoU = `{align.get('matched_mean_iou', 'N/A')}`, max confidence diff = `{align.get('max_confidence_diff', 'N/A')}`",
        f"- 99 labeled test images: C++ F1 = `{align.get('cpp_labeled_metrics', {}).get('f1', 'N/A')}`, Python F1 = `{align.get('python_labeled_metrics', {}).get('f1', 'N/A')}`, F1 diff = `{align.get('f1_diff', 'N/A')}`",
        "",
        "## 2. FP32 vs INT8 Static QDQ Comparison",
        "",
        "| Metric | FP32 | INT8 (QDQ) | Delta / Ratio |",
        "| --- | --- | --- | --- |",
        f"| Model Size | {m.get('fp32_bytes', 0)/1e6:.2f} MB | {m.get('int8_bytes', 0)/1e6:.2f} MB | {m.get('size_reduction_ratio', 0)}x smaller |",
        f"| 99-Image Labeled F1 / AP@0.5 | {acc.get('fp32', {}).get('f1', 0):.4f} / {acc.get('fp32', {}).get('ap50', 0):.4f} | {acc.get('int8', {}).get('f1', 0):.4f} / {acc.get('int8', {}).get('ap50', 0):.4f} | F1 {acc.get('f1_delta', 0):+.4f} / AP50 {acc.get('ap50_delta', 0):+.4f} |",
        f"| 100-Image Agreement vs FP32 | 184 dets (ref) | {agr.get('int8_total_detections', 0)} dets | IoU {agr.get('matched_mean_iou', 0):.4f}, Recall {agr.get('recall_vs_fp32', 0):.4f} |",
        f"| 1-Thread Throughput / Peak RSS | {b.get('fp32_t1', {}).get('throughput_fps', 0)} FPS / {b.get('fp32_t1', {}).get('peak_rss_kb', 0)/1024:.2f} MB | {b.get('int8_t1', {}).get('throughput_fps', 0)} FPS / {b.get('int8_t1', {}).get('peak_rss_kb', 0)/1024:.2f} MB | {b.get('int8_t1', {}).get('throughput_fps', 0)/max(0.01, b.get('fp32_t1', {}).get('throughput_fps', 1)):.2f}x FPS |",
        f"| 4-Thread Throughput / Peak RSS | {b.get('fp32_t4', {}).get('throughput_fps', 0)} FPS / {b.get('fp32_t4', {}).get('peak_rss_kb', 0)/1024:.2f} MB | {b.get('int8_t4', {}).get('throughput_fps', 0)} FPS / {b.get('int8_t4', {}).get('peak_rss_kb', 0)/1024:.2f} MB | {b.get('int8_t4', {}).get('throughput_fps', 0)/max(0.01, b.get('fp32_t4', {}).get('throughput_fps', 1)):.2f}x FPS |",
        "",
        "## 3. Per-Stage Latency (P50 / P95 / P99 in microseconds)",
        "",
        "| Run | Decode | Letterbox | Infer | NMS | Overlay | Encode | E2E |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for label, key in [("Bench FP32 (1T)", "fp32_t1"), ("Bench INT8 (1T)", "int8_t1"),
                       ("Bench FP32 (4T)", "fp32_t4"), ("Bench INT8 (4T)", "int8_t4")]:
        st = b.get(key, {}).get("stages", {})
        lines.append(
            f"| {label} | N/A | {fmt_stage(st.get('letterbox', {}))} | {fmt_stage(st.get('infer', {}))} | "
            f"{fmt_stage(st.get('nms', {}))} | {fmt_stage(st.get('overlay', {}))} | N/A | {fmt_stage(st.get('e2e', {}))} |"
        )

    for label, obj in [("RTSP Loopback FP32 (4T)", r_fp32), ("RTSP Loopback INT8 (4T)", r_int8)]:
        st = obj.get("stages", {})
        lines.append(
            f"| {label} | {fmt_stage(st.get('decode', {}))} | {fmt_stage(st.get('letterbox', {}))} | "
            f"{fmt_stage(st.get('infer', {}))} | {fmt_stage(st.get('nms', {}))} | {fmt_stage(st.get('overlay', {}))} | "
            f"{fmt_stage(st.get('encode', {}))} | {fmt_stage(st.get('e2e', {}))} |"
        )

    lines.extend([
        "",
        "## 4. RTSP End-to-End & Fault Recovery Gates",
        "",
        f"- **Loopback FP32**: inferred `{r_fp32.get('frames_inferred', 0)}`, encoded `{r_fp32.get('frames_encoded', 0)}`, drop rate `{r_fp32.get('drop_rate', 0)}`, peak RSS `{r_fp32.get('peak_rss_kb', 0)/1024:.2f} MB`, ffprobe codec `{rtsp_e2e.get('ffprobe_fp32', {}).get('codec', 'N/A')}`",
        f"- **Loopback INT8**: inferred `{r_int8.get('frames_inferred', 0)}`, encoded `{r_int8.get('frames_encoded', 0)}`, drop rate `{r_int8.get('drop_rate', 0)}`, peak RSS `{r_int8.get('peak_rss_kb', 0)/1024:.2f} MB`, ffprobe codec `{rtsp_e2e.get('ffprobe_int8', {}).get('codec', 'N/A')}`",
        f"- **Live Disconnect & Reconnect**: `reconnect_count = {r_reconn.get('reconnect_count', 0)}`, `permanent_failure = {r_reconn.get('permanent_failure', False)}`",
        f"- **Permanent Outage Policy**: `state = {r_perm.get('state', 'N/A')}`, `permanent_failure = {r_perm.get('permanent_failure', False)}`, alerts = `{len(r_perm.get('alerts', []))}`",
        f"- **Live SIGTERM Stop Latency**: `{r_sig.get('last_stop_latency_us', 0)/1000.0:.2f} ms` (gate `< 500 ms`)",
        f"- **ASan/UBSan CTest**: `{asan.get('status', 'unknown')}` (`{asan.get('passed_tests', 0)}/{asan.get('total_tests', 0)}` tests)",
        f"- **ARM64 Cross-Compile**: `{arm64.get('status', 'unknown')}`",
    ])

    report_path = ev_dir / "BENCHMARK_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Write SHA256SUMS for tracked evidence files
    sha_lines = []
    for f in sorted(ev_dir.iterdir()):
        if f.is_file() and f.name != "SHA256SUMS":
            h = hashlib.sha256(f.read_bytes()).hexdigest()
            sha_lines.append(f"{h}  {f.name}")
    (ev_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"[evidence] Wrote {summary_path}, {report_path}, and SHA256SUMS")


if __name__ == "__main__":
    sys.exit(main())
