# Embedded Deployment Checklist: `edge-vision-rtsp-cpp`

Pre-deployment and tuning checklist for deploying `VisionPipeline` on embedded Linux targets.

---

## 1. Thread Sizing & Scheduling

`VisionPipeline` spawns 2 core threads (`ingest_thread_`, `infer_thread_`) plus an optional 3rd thread (`sink_thread_`) when RTSP output publishing is enabled.

- [ ] **Cap ONNX Runtime internal thread pools**
  - Configure `OnnxDetectorConfig::intra_op_threads` and `inter_op_threads` so `(pipeline_threads + intra_op_threads) <= physical_cores` (e.g., `intra_op_threads = 2`, `inter_op_threads = 1` on a 4-core ARM Cortex-A55/A76).
  - Reserve at least 1 core for OS/network interrupts; optionally pin `infer_thread_` via `taskset` or `pthread_setaffinity_np`, and consider `SCHED_FIFO` only with CPU quota guards (`sched_rt_runtime_us`).
- [ ] **Keep `DetectionCallback` non-blocking**
  - `DetectionCallback` runs synchronously on `infer_thread_`; offload HTTP/MQTT/disk I/O to a separate worker.
- [ ] **Verify worst-case `stop()` latency gate**
  - Ensure `IRtspFrameSource::request_abort()` and `IRtspFrameSink::request_abort()` interrupt blocking network I/O via `AVIOInterruptCB`, `connect_timeout_ms` (`2000 ms`), and `read_timeout_ms` (`2000 ms`).
  - Gate requirement: `PipelineMetrics::last_stop_latency_us < 500,000` (500 ms) even under a stalled network, slow inference, or slow callback.

---

## 2. Drop-Oldest Queue & Peak RSS Budget

- [ ] **Use concrete low-latency defaults**
  - `queue_capacity = 2`, `sink_queue_capacity = 2`, `pop_timeout_ms = 50`.
  - Maximum frame staleness in ingest queue is bounded by `queue_capacity * frame_period` (e.g., `2 * 66.7 ms = 133 ms` at 15 FPS).
- [ ] **Budget complete peak RSS**
  - Account for all active frame copies plus backend & codec buffers:
    `Peak Frame RAM = (queue_capacity + sink_queue_capacity + 3) * (width * height * 3 bytes + Frame metadata)`
    plus ONNX Runtime arena (`~40-60 MB` for YOLO11n INT8/FP32) and FFmpeg codec buffers.
  - At `640x480 RGB888` (`0.92 MB/frame`) with `queue_capacity = 2, sink_queue_capacity = 2`, frame slots use `~6.45 MB`; at `1920x1080` (`6.22 MB/frame`), frame slots use `~43.5 MB`.
  - Monitor `PipelineMetrics::peak_rss_kb` (from `/proc/self/status` `VmHWM`).
- [ ] **Monitor public `PipelineMetrics` fields**
  - Track `frames_captured` (`ingest_queue.pushed_count()`), `frames_dropped` (`ingest_queue.dropped_count()`), `frames_inferred`, `frames_encoded`, `sink_frames_dropped`, `drop_rate`, `avg_infer_latency_us`, `max_infer_latency_us`, and `StageLatencyStats` (`p50_us`, `p95_us`, `p99_us`, `max_us`) for `decode`, `letterbox`, `infer`, `nms`, `overlay`, `encode`, and `e2e`.
  - Target `drop_rate < 0.05` (5%) under nominal load.

---

## 3. Reconnect, Permanent Failure & Field Supervision

- [ ] **Tune `RtspReconnectPolicy`**
  - Concrete defaults: `initial_backoff_ms = 100`, `max_backoff_ms = 2000`, `max_consecutive_failures = 5`.
  - Prefer `rtsp_transport = tcp` for lossless packet delivery over congested links; switch to `udp` only if jitter/latency requires it and packet loss is acceptable.
  - All timestamps (`pts_us`, latency) use `std::chrono::steady_clock` (`CLOCK_MONOTONIC`) to remain immune to NTP wall-clock jumps.
- [ ] **Handle `PipelineState::FailedPermanent` via supervisor**
  - When `max_consecutive_failures` is exhausted, `VisionPipeline` sets `PipelineMetrics::permanent_failure = true`, transitions `state` to `PipelineState::FailedPermanent`, emits `AlertType::PermanentFailure` via `AlertCallback`, and exits (`is_running() == false`).
  - Deploy under `systemd` (`Restart=on-failure`, `RestartSec=5`, `WatchdogSec=30`) with `journald` / `logrotate` size caps and thermal throttling monitoring (`/sys/class/thermal/thermal_zone*/temp`).

---

## 4. Cross-Compile & Build Hygiene

- [ ] **Use `-Werror` in pinned CI only**
  - Keep `-DEDGE_VISION_WERROR=ON` in CI with a pinned compiler (`g++ 11.4.0`) to catch format widths (`-Wformat` under `-Wall`) and unused/shadowed variables.
  - Keep `-DEDGE_VISION_WERROR=OFF` in vendor/cross-SDK builds (`cmake/toolchains/aarch64-linux-gnu.cmake` sets this automatically).
- [ ] **Avoid conflicting ARM architecture flags**
  - Specify EITHER `-march=armv8-a` OR `-mcpu=<target>` (e.g., `-DEDGE_VISION_ARM_TARGET_CPU=cortex-a55`), never both.
  - Point `EDGE_VISION_SYSROOT` to the target rootfs so host headers never leak in.
  - Link `-latomic` only conditionally when CMake's `CheckCXXSourceCompiles` probe detects missing native 64-bit atomics.
  - Prefer `-O2` (or `-Os` for tight flash budgets).
- [ ] **Single standard debug-symbol strip workflow**
  - Build with `-DCMAKE_BUILD_TYPE=RelWithDebInfo`, then split symbols:
    ```bash
    aarch64-linux-gnu-objcopy --only-keep-debug edge_vision_cli edge_vision_cli.debug
    aarch64-linux-gnu-objcopy --strip-unneeded edge_vision_cli
    aarch64-linux-gnu-objcopy --add-gnu-debuglink=edge_vision_cli.debug edge_vision_cli
    ```

---

## 5. Pre-Deployment Verification Gates

- [ ] **Host Release + `-Werror`**: `cmake --build build && ctest --test-dir build --output-on-failure` passes 100%.
- [ ] **ASan + UBSan**: `ctest --test-dir build-asan --output-on-failure` passes 100% with zero leaks/UB.
- [ ] **RTSP Loopback & Fault Suite**: `bash scripts/run_rtsp_e2e.sh` passes `ffprobe`, reconnect, permanent failure, and `last_stop_latency_us < 500000`.
- [ ] **Target smoke run (if cross-compiled)**: QEMU user-mode validates functionality only, not real-time latency or thermal behaviour.
