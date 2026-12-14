# Evidence & Verification Boundaries

This document strictly separates what has been **empirically verified in WSL2 x86_64** from what **cannot be claimed without physical embedded hardware**.

## 1. Verified in WSL2 x86_64 (Real Model + Real Images + Loopback RTSP)

- **Real ONNX Model Execution**: `OnnxRuntimeYoloDetector` loads `steel_ball_yolo11n_combined_v2_320.onnx` (and its static QDQ INT8 quantized counterpart) via ONNX Runtime C++ API v1.19.2.
- **C++ vs Python Reference Alignment**: Verified on 100 real images (`steel_ball_test_web`) and 99 labeled real test images (`steel_ball_all_sources_v1_20260727`).
- **INT8 Quantization & Per-Stage Profiling**: Static QDQ INT8 calibration on 120 disjoint real images; measured model size, Peak RSS (`VmHWM`), 1T/4T FPS, and P50/P95/P99 per-stage latencies.
- **Real RTSP/H.264 Loopback**: FFmpeg `libavformat`/`libavcodec`/`libswscale` + `libx264` pulling from and pushing to a live local MediaMTX v1.9.3 RTSP server on `127.0.0.1:18554`, verified with `ffprobe` and live annotated PNG capture.
- **Fault Recovery & Shutdown**: Live publisher kill/restart (`reconnect_count >= 1`), permanent outage (`PipelineState::FailedPermanent` + `AlertType::PermanentFailure`), and live `SIGTERM` teardown (`last_stop_latency_us < 500,000`).
- **Memory & UB Hygiene**: Full CTest suite compiled and executed under `-fsanitize=address,undefined` (`ASAN_OPTIONS=detect_leaks=1`).

## 2. Unverified Boundaries (No Physical Hardware)

- **Physical Cameras**: No USB UVC, MIPI-CSI, or hardware RTSP IP camera was connected.
- **Embedded NPU Acceleration**: No Kendryte K230 (nncase kmodel), Rockchip RK3588 (RKNN), or Jetson (TensorRT) hardware execution was performed.
- **Physical ARM64 Board Runtime & Thermal**: `aarch64-linux-gnu-g++` is not installed in the local WSL2 environment (ARM64 cross-compilation is configured in `cmake/toolchains/aarch64-linux-gnu.cmake` and `.github/workflows/ci.yml`); on-device ARM64 latency, NEON throughput, and thermal throttling are not measured here.
