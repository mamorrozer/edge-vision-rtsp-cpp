# Benchmark & Verification Report (`edge-vision-rtsp-cpp`)

- Generated (UTC): `2026-12-14T04:15:53.696009+00:00`
- Git Commit: `47cdc0f`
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
| 1-Thread Throughput / Peak RSS | 62.17 FPS / 92.61 MB | 125.7 FPS / 72.79 MB | 2.02x FPS |
| 4-Thread Throughput / Peak RSS | 103.99 FPS / 92.86 MB | 153.6 FPS / 73.20 MB | 1.48x FPS |

## 3. Per-Stage Latency (P50 / P95 / P99 in microseconds)

| Run | Decode | Letterbox | Infer | NMS | Overlay | Encode | E2E |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bench FP32 (1T) | N/A | 887 / 948 / 980 | 15137 / 15764 / 16166 | 12 / 17 / 26 | 15 / 25 / 36 | N/A | 16061 / 16741 / 17140 |
| Bench INT8 (1T) | N/A | 853 / 931 / 954 | 6930 / 7551 / 7681 | 11 / 16 / 20 | 11 / 18 / 25 | N/A | 7803 / 8534 / 8631 |
| Bench FP32 (4T) | N/A | 942 / 980 / 1023 | 8372 / 9411 / 9644 | 13 / 18 / 27 | 14 / 23 / 32 | N/A | 9356 / 10401 / 10653 |
| Bench INT8 (4T) | N/A | 968 / 996 / 1016 | 5448 / 5597 / 6062 | 10 / 13 / 23 | 10 / 15 / 22 | N/A | 6443 / 6609 / 7075 |
| RTSP Loopback FP32 (4T) | 66630 / 67039 / 67439 | 1000 / 1712 / 1821 | 9647 / 31718 / 41101 | 14 / 23 / 25 | 29 / 50 / 56 | 3314 / 4075 / 7394 | 80608 / 107774 / 121140 |
| RTSP Loopback INT8 (4T) | 66629 / 67086 / 71294 | 1185 / 1703 / 1797 | 6707 / 23344 / 27574 | 16 / 23 / 26 | 28 / 49 / 63 | 3433 / 7719 / 9800 | 77901 / 99274 / 107671 |

## 4. RTSP End-to-End & Fault Recovery Gates

- **Loopback FP32**: inferred `107`, encoded `107`, drop rate `0.0`, peak RSS `97.91 MB`, ffprobe codec `h264`
- **Loopback INT8**: inferred `107`, encoded `107`, drop rate `0.0`, peak RSS `74.74 MB`, ffprobe codec `h264`
- **Live Disconnect & Reconnect**: `reconnect_count = 1`, `permanent_failure = False`
- **Permanent Outage Policy**: `state = FailedPermanent`, `permanent_failure = True`, alerts = `4`
- **Live SIGTERM Stop Latency**: `65.02 ms` (gate `< 500 ms`)
- **ASan/UBSan CTest**: `passed` (`5/5` tests)
- **ARM64 Cross-Compile**: `skipped_missing_aarch64_toolchain_in_wsl2`
