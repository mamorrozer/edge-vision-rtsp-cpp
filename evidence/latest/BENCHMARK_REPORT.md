# Benchmark & Verification Report (`edge-vision-rtsp-cpp`)

- Generated (UTC): `2026-12-14T04:55:54.551667+00:00`
- Git Commit: `3df5c16`
- Host: `WSL2 Ubuntu 22.04.5 LTS x86_64` (`x86_64`)

## 1. C++ vs Python Reference Alignment

- Model: `steel_ball_yolo11n_combined_v2_320.onnx` (`conf >= 0.25`, `iou <= 0.45`)
- 100 real images (`steel_ball_test_web`): count match rate = `0.97`, matched pairs = `183`, matched mean IoU = `0.997109`, max confidence diff = `0.01908`
- 99 labeled test images: C++ F1 = `0.135104`, Python F1 = `0.133949`, F1 diff = `0.001155`

## 2. FP32 vs INT8 Static QDQ Comparison

| Metric | FP32 | INT8 (QDQ) | Delta / Ratio |
| --- | --- | --- | --- |
| Model Size | 10.48 MB | 2.99 MB | 3.503x smaller |
| 99-Image Labeled F1 / AP@0.5 | 0.1351 / 0.0507 | 0.1384 / 0.0491 | F1 +0.0033 / AP50 -0.0016 |
| 100-Image Agreement vs FP32 | 184 dets (ref) | 182 dets | IoU 0.9032, Recall 0.8587 |
| 1-Thread Throughput / Peak RSS | 55.38 FPS / 93.00 MB | 112.15 FPS / 72.71 MB | 2.03x FPS |
| 4-Thread Throughput / Peak RSS | 105.55 FPS / 93.02 MB | 154.2 FPS / 73.55 MB | 1.46x FPS |

## 3. Per-Stage Latency (P50 / P95 / P99 in microseconds)

| Run | Decode | Letterbox | Infer | NMS | Overlay | Encode | E2E |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bench FP32 (1T) | N/A | 1028 / 1113 / 1193 | 16951 / 17752 / 18320 | 17 / 23 / 31 | 21 / 31 / 41 | N/A | 18027 / 18891 / 19442 |
| Bench INT8 (1T) | N/A | 931 / 988 / 1078 | 7777 / 8384 / 8904 | 14 / 20 / 27 | 16 / 29 / 42 | N/A | 8742 / 9345 / 9897 |
| Bench FP32 (4T) | N/A | 1017 / 1137 / 1196 | 8895 / 10909 / 11414 | 16 / 22 / 34 | 20 / 31 / 40 | N/A | 9937 / 12080 / 12596 |
| Bench INT8 (4T) | N/A | 996 / 1105 / 1193 | 5293 / 6389 / 6736 | 16 / 25 / 33 | 18 / 34 / 41 | N/A | 6372 / 7420 / 7865 |
| RTSP Loopback FP32 (4T) | 66618 / 66913 / 67259 | 945 / 1371 / 1685 | 10330 / 13221 / 13616 | 15 / 18 / 26 | 28 / 52 / 69 | 3385 / 3874 / 4059 | 81631 / 83987 / 85414 |
| RTSP Loopback INT8 (4T) | 66608 / 66924 / 67212 | 998 / 1392 / 1446 | 5705 / 6770 / 7196 | 14 / 17 / 19 | 30 / 51 / 60 | 3366 / 3904 / 4214 | 76816 / 78072 / 79079 |

## 4. RTSP End-to-End & Fault Recovery Gates

- **Loopback FP32**: inferred `107`, encoded `107`, drop rate `0.0`, peak RSS `97.73 MB`, ffprobe codec `h264`
- **Loopback INT8**: inferred `108`, encoded `108`, drop rate `0.0`, peak RSS `74.77 MB`, ffprobe codec `h264`
- **Live Disconnect & Reconnect**: `reconnect_count = 1`, `permanent_failure = False`
- **Permanent Outage Policy**: `state = FailedPermanent`, `permanent_failure = True`, alerts = `4`
- **Live SIGTERM Stop Latency**: `47.54 ms` (gate `< 500 ms`)
- **ASan/UBSan CTest**: `passed` (`5/5` tests)
- **ARM64 Cross-Compile**: `skipped_missing_aarch64_toolchain_in_wsl2`
