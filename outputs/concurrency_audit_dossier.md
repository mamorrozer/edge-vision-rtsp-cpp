# Concurrency, Memory Ownership & Lifecycle Audit Dossier: `edge-vision-rtsp-cpp`

**Scope:** Static audit of `inputs/include/edge_vision/{pipeline.hpp,ring_buffer.hpp,types.hpp,ffmpeg_rtsp_source.hpp,ffmpeg_rtsp_sink.hpp}`, `inputs/src/{pipeline.cpp,ffmpeg_rtsp_source.cpp,ffmpeg_rtsp_sink.cpp}`, and `inputs/docs/ARCHITECTURE.md`.  
**Note on Unstaged Headers:** `edge_vision/inference_engine.hpp`, `edge_vision/metrics.hpp`, `edge_vision/overlay.hpp`, and `edge_vision/rtsp_source.hpp` are not present in `inputs/`; thread-safety of `LatencyRecorder`, `IInferenceBackend`, and custom `IRtspFrameSource`/`IRtspFrameSink` implementations cannot be verified from the staged files and is flagged where relevant.

---

## 1. Lock Acquisition Order, Deadlocks & Visibility

### 1.1 Synchronization Inventory & Lock Hierarchy

| Component | Mutex / Atomic | Acquired / Accessed By | Nested Locks Held |
| :--- | :--- | :--- | :--- |
| `VisionPipeline` | `lifecycle_mu_` (`pipeline.hpp:72`) | `start()`, `stop()` | `queue_.mu_`, `sink_queue_.mu_`, `FfmpegRtspSource::Impl::io_mu`, `FfmpegRtspSink::Impl::io_mu`, `metrics_mu_` |
| `VisionPipeline` | `metrics_mu_` (`pipeline.hpp:77`) | `stop()`, `metrics()`, `ingest_loop()`, `infer_loop()`, `sink_loop()` | None (leaf lock) |
| `BoundedDropOldestQueue` | `mu_` (`ring_buffer.hpp:113`) | `push()`, `try_pop()`, `pop_for()`, `close()`, `reset()`, `is_closed()`, `size()`, `pushed_count()`, `dropped_count()` | None (leaf lock) |
| `FfmpegRtspSource::Impl` | `io_mu` (`ffmpeg_rtsp_source.cpp:32`) | `connect()`, `disconnect()`, `read_frame()`, `stats()` | None (leaf lock; blocks on FFmpeg I/O inside `avformat_open_input`, `avformat_find_stream_info`, `av_read_frame`) |
| `FfmpegRtspSink::Impl` | `io_mu` (`ffmpeg_rtsp_sink.cpp:32`) | `open()`, `write_frame()`, `close()` | None (leaf lock; blocks on FFmpeg I/O inside `avformat_write_header`, `av_interleaved_write_frame`, `av_write_trailer`) |
| Atomics | `running_`, `stop_requested_`, `state_` (`pipeline.hpp:69-71`) | `start()`, `stop()`, `is_running()`, `metrics()`, worker loops | N/A (`seq_cst` default) |
| FFmpeg Atomics | `abort_requested`, `deadline_ms`, `last_decode_us`/`last_encode_us`, `state` (`ffmpeg_rtsp_source.cpp:43-46`, `ffmpeg_rtsp_sink.cpp:44-46`) | `connect()`, `open()`, `read_frame()`, `write_frame()`, `disconnect()`, `close()`, `request_abort()`, `interrupt_cb()` | `interrupt_cb()` uses `memory_order_relaxed` for `abort_requested` and `deadline_ms` |

### 1.2 Lock Ordering & Deadlock Analysis
- **No static AB-BA lock-order inversion** exists among `lifecycle_mu_`, `metrics_mu_`, `queue_.mu_`, `sink_queue_.mu_`, and `io_mu`: `metrics_mu_`, `queue_.mu_`, and `sink_queue_.mu_` are strictly leaf locks. `lifecycle_mu_` is only acquired in `start()` (`pipeline.cpp:72`) and `stop()` (`pipeline.cpp:116`), and it never nests in the reverse direction.
- **Callback-induced self-deadlock / use-after-free risk:** `VisionPipeline::infer_loop()` invokes `callback_(fd)` (`pipeline.cpp:425`) and `VisionPipeline::ingest_loop()` invokes `emit_alert(...)` -> `alert_callback_(ev)` (`pipeline.cpp:66, 283, 320, 336`). Neither holds `metrics_mu_` during the callback, so calling `metrics()` from a callback is safe. However, if a user callback invokes `VisionPipeline::stop()`:
  - `stop()` acquires `lifecycle_mu_` (`pipeline.cpp:116`) and detects `self_id` on `ingest_thread_` / `infer_thread_` (`pipeline.cpp:142-154`), calling **`detach()` instead of `join()`**.
  - Detaching a still-executing worker thread allows `stop()` (and subsequently `~VisionPipeline()`) to return while the detached thread continues executing `ingest_loop()` or `infer_loop()` and dereferencing `this`, `queue_`, `sink_queue_`, and `metrics_mu_` (**use-after-free**).
  - If another thread simultaneously calls `stop()` and holds `lifecycle_mu_`, the callback thread blocks on `lifecycle_mu_` while the `stop()` thread blocks on `join()` of the callback thread -> **deadlock**.

### 1.3 Visibility & Data Races
- **Non-atomic data race on `FfmpegRtspSource` metadata (`ffmpeg_rtsp_source.cpp:313-323`):** `width()`, `height()`, and `fps()` read `impl_->width`, `impl_->height`, and `impl_->fps` without locking `impl_->io_mu`. Meanwhile, `connect()` writes all three under `io_mu` (`170-174`), and `read_frame()` updates `impl_->width` and `impl_->height` on dynamic resolution changes under `io_mu` (`258-259`). Concurrent calls from another thread cause a **C++17 data race (UB)**.
- **Non-atomic snapshot in `VisionPipeline::metrics()` (`pipeline.cpp:181-220`):** `metrics()` reads `queue_.pushed_count()` (`183`), `queue_.dropped_count()` (`184`), `sink_queue_.dropped_count()` (`185`), `state_.load()` (`186`), `metrics_mu_`-guarded counters (`191-201`), and `LatencyRecorder::summary()` (`212-218`) under separate locks. Concurrent updates in `ingest_loop`/`infer_loop`/`sink_loop` can produce slightly skewed cross-field ratios (e.g., `drop_rate = frames_dropped / frames_captured` computed from two separate `queue_.mu_` acquisitions).
- **`LatencyRecorder` thread-safety (unverified):** `decode_rec_`, `letterbox_rec_`, `infer_rec_`, `nms_rec_`, `overlay_rec_`, `encode_rec_`, and `e2e_rec_` are written from worker threads (`pipeline.cpp:248, 395-397, 414, 485, 489, 493`) and read concurrently in `metrics()` (`212-218`) without `metrics_mu_`. Their safety depends on internal synchronization in `metrics.hpp` (not in staged `inputs/`).
- **`AVIOInterruptCB` `memory_order_relaxed`:** `interrupt_cb()` reads `abort_requested` and `deadline_ms` with `memory_order_relaxed` (`ffmpeg_rtsp_source.cpp:54,57`, `ffmpeg_rtsp_sink.cpp:53,56`). Since `interrupt_cb()` performs no dependent memory reads through those flags, `relaxed` is sufficient for eventual visibility of the abort flag, though `seq_cst` on the writer side (`request_abort()`, `disconnect()`, `close()`) provides no extra ordering benefit over `release`/`relaxed` here.

---

## 2. `VisionPipeline::stop()`, `~VisionPipeline()`, `request_abort()` & State-Machine Correctness

### 2.1 Teardown Sequence & `request_abort()` Propagation
In `VisionPipeline::stop()` (`pipeline.cpp:115-175`):
1. Acquires `lifecycle_mu_`, sets `stop_requested_.store(true)`, and if `state_.load() != PipelineState::FailedPermanent`, sets `state_.store(PipelineState::Stopping)` (`118-121`).
2. Calls `source_->request_abort()` (`124`) and `sink_->request_abort()` (`129`), flipping `abort_requested` to `true` so FFmpeg's `interrupt_cb` unblocks `avformat_open_input`, `avformat_find_stream_info`, `av_read_frame`, `avformat_write_header`, and `av_interleaved_write_frame`.
3. Calls `queue_.close()` and `sink_queue_.close()` (`134-135`), waking `pop_for()` in `infer_loop()` and `sink_loop()`.
4. **Calls `source_->disconnect()` (`138`) BEFORE joining `ingest_thread_` (`144`).**
   - For `FfmpegRtspSource`, `disconnect()` sets `abort_requested = true` and blocks on `io_mu` until `read_frame()` / `connect()` returns, then cleans up FFmpeg contexts.
   - However, for any `IRtspFrameSource` implementation whose `disconnect()` is not mutually exclusive with `read_frame()`/`connect()`, calling `disconnect()` before `ingest_thread_.join()` is a concurrency hazard. Joining `ingest_thread_` first (after `request_abort()`) is strictly safer.
5. Joins `ingest_thread_`, `infer_thread_`, `sink_thread_` (`143-154`), then calls `sink_->close()` (`158`).
6. Sets `running_.store(false)` (`163`), transitions `state_` to `Stopped` unless `FailedPermanent` (`164-166`), and records `last_stop_latency_us_` (`173`).

### 2.2 State-Machine & Restart Bugs

1. **`start()` permanently fails after `stop()`, `FailedPermanent`, or `SourceState::Stopped` (`pipeline.cpp:73`):**
   - `start()` checks:
     ```cpp
     if (running_.load() || queue_.is_closed()) {
         return false;
     }
     ```
   - `stop()` closes `queue_` and `sink_queue_` (`134-135`), and `ingest_loop()`'s `QueueCloseGuard` (`225`) / `infer_loop()`'s `InferCleanupGuard` (`350`) also close them on exit.
   - Neither `stop()` nor `start()` ever calls `queue_.reset()` or `sink_queue_.reset()` (despite `BoundedDropOldestQueue::reset()` existing in `ring_buffer.hpp:79-85`).
   - Additionally, `source_->abort_requested_` and `sink_->abort_requested_` are never reset, and `permanent_failure_` / `last_error_` are never cleared. Consequently, **a `VisionPipeline` instance can never be restarted once stopped or failed**.
2. **`state_` remains `PipelineState::Running` when `source_->state() == SourceState::Stopped` (`pipeline.cpp:260-268`):**
   - If `ingest_loop()` exits because `source_->state() == SourceState::Stopped` (EOF/natural stop without `stop()` being called), `QueueCloseGuard` closes `queue_`, `infer_loop()` and `sink_loop()` drain and exit, and `running_` becomes `false` (`352` or `447`).
   - `state_` is **never updated** from `PipelineState::Running` to `PipelineState::Stopped`, leaving `is_running() == false` while `metrics().state == PipelineState::Running`.
3. **TOCTOU / Overwrite Race on `state_` between `stop()` and `ingest_loop()` (`pipeline.cpp:119-121, 164-166, 270, 319, 335`):**
   - `stop()` checks `state_.load() != PipelineState::FailedPermanent` and stores `Stopping` (`119-120`).
   - Concurrently, `ingest_loop()` can execute `state_.store(PipelineState::Reconnecting)` (`270`) or `state_.store(PipelineState::Running)` (`319`) before observing `stop_requested_`, temporarily overwriting `Stopping`.
4. **Idempotent `stop()` / `~VisionPipeline()` overwrites `last_stop_latency_us_` (`pipeline.cpp:45-50, 171-174`):**
   - Calling `stop()` on an already-stopped pipeline (including automatically in `~VisionPipeline()`) overwrites `last_stop_latency_us_` with the near-zero second-call duration.
   - Calling `stop()` from `Idle` (before `start()`) transitions `state_` to `Stopped` and closes `queue_`/`sink_queue_`, permanently blocking `start()`.

---

## 3. `FfmpegRtspSource` & `FfmpegRtspSink` Lifecycle & FFmpeg Error Paths

### 3.1 `abort_requested_` Never Reset on Reconnect / Reopen
- **`FfmpegRtspSource` (`ffmpeg_rtsp_source.cpp:95, 199, 208`):** `disconnect()` and `request_abort()` set `abort_requested = true`. `connect()` checks `if (impl_->abort_requested.load()) return false;` (`95`) and **never resets it to `false`**. Transient reconnects inside `ingest_loop()` work only because `ingest_loop()` does not call `disconnect()` between retries; once `disconnect()` or `request_abort()` is called, `connect()` is permanently disabled.
- **`FfmpegRtspSink` (`ffmpeg_rtsp_sink.cpp:102, 254, 260`):** `close()` and `request_abort()` set `abort_requested = true`. `open()` checks `if (impl_->abort_requested.load() ...)` (`102`) and **never resets it**.

### 3.2 `AVIOInterruptCB` & `av_write_trailer` Behavior
- **`interrupt_cb` safety:** Both `FfmpegRtspSource::Impl::interrupt_cb` (`ffmpeg_rtsp_source.cpp:49-62`) and `FfmpegRtspSink::Impl::interrupt_cb` (`ffmpeg_rtsp_sink.cpp:48-61`) only read `abort_requested` and `deadline_ms` atomics and call `steady_now_ms()`. `impl_` outlives all FFmpeg contexts because `~FfmpegRtspSource()` / `~FfmpegRtspSink()` call `request_abort()` + `disconnect()`/`close()` (which lock `io_mu` and free `fmt_ctx`) before `impl_` is destroyed.
- **`av_write_trailer()` aborted or unbounded in `FfmpegRtspSink::cleanup()` (`ffmpeg_rtsp_sink.cpp:64-67`):**
  - `close()` sets `abort_requested = true` (`254`) *before* calling `cleanup()` (`256`). Because `fmt_ctx->interrupt_callback` checks `abort_requested`, `av_write_trailer(fmt_ctx)` (`65`) is immediately interrupted on every `close()`, preventing clean RTSP `TEARDOWN` / trailer flush.
  - Conversely, if `cleanup()` is called from `open()` (`105`) when `abort_requested` is `false` and `header_written` was `true` (e.g., reopening after a failed `write_frame()`), `deadline_ms` is `0`, so `av_write_trailer(fmt_ctx)` has **no timeout** and can block indefinitely on a dead socket.

### 3.3 Error Paths, Memory & FD Leak Safety
- **`FfmpegRtspSource::connect()` (`ffmpeg_rtsp_source.cpp:93-196`):**
  - `avformat_open_input` (`122`) frees `fmt_ctx` and nulls it on failure; `av_dict_free(&opts)` (`123`) is always called; all subsequent failures (`134-192`) call `cleanup_ffmpeg()`, freeing `sws_ctx`, `av_frame`, `av_pkt`, `codec_ctx`, and `fmt_ctx`. No memory or FD leaks observed on `connect()` failure paths.
  - Minor inconsistency: `avformat_open_input` / `avformat_find_stream_info` failures set `state = Reconnecting` (`127, 136`), while codec/stream/swscale failures set `state = Disconnected` (`145-190`).
- **`FfmpegRtspSource::read_frame()` (`ffmpeg_rtsp_source.cpp:211-298`):**
  - `av_packet_unref(impl_->av_pkt)` is called on non-video packets (`233`) and after `avcodec_send_packet` (`238`).
  - **Missing `av_frame_unref` / state update:** On `w <= 0 || h <= 0` (`254-256`), `av_frame_unref` is skipped before `continue`. On `!impl_->sws_ctx` (`265-267`), `av_frame_unref` is skipped and `read_frame()` returns `false` while leaving `state` as `SourceState::Streaming` instead of `Reconnecting`/`Disconnected`.
  - **Pixel format change unhandled:** `read_frame()` recreates `sws_ctx` only when `w != impl_->width || h != impl_->height` (`257`), not if `av_frame->format` changes at the same resolution.
  - **Single `avcodec_receive_frame()` per packet (`243`):** Only one frame is drained per `avcodec_send_packet()`, which can delay or drop frames if a packet yields multiple frames.
- **`FfmpegRtspSink::open()` & `write_frame()` (`ffmpeg_rtsp_sink.cpp:100-251`):**
  - `open()` calls `cleanup()` on every error path and frees `opts` (`191`). No leaks observed.
  - `write_frame()` unrefs `impl_->pkt` (`241`) even when `av_interleaved_write_frame` fails (`242-244`).
  - **Silent permanent sink failure (`pipeline.cpp:467-496`, `ffmpeg_rtsp_sink.cpp:242-244`):** When `av_interleaved_write_frame` fails, `write_frame()` returns `false` without closing/resetting `header_written`, and `sink_loop()` ignores the `false` return (`487`)—continuing to encode and fail on every subsequent frame without attempting `close()`/`open()` recovery or recording `last_error_`.
  - **Buffer over-read risk in `write_frame()` (`types.hpp:25-27`, `ffmpeg_rtsp_sink.cpp:203, 218`):** `Frame::is_valid()` only checks `stride >= width && !data.empty()`. For `PixelFormat::RGB888`, `sws_scale` reads `height` rows of `stride` bytes (requiring `stride >= width * 3` and `data.size() >= static_cast<size_t>(stride) * height`). Passing an undersized `Frame` causes a heap buffer over-read.

---

## 4. Prioritized Risk Register

| Severity | Location | Symbol(s) | Summary & Impact |
| :--- | :--- | :--- | :--- |
| **High** | `inputs/src/pipeline.cpp:73, 134-135` | `VisionPipeline::start()`, `VisionPipeline::stop()` | `stop()` closes `queue_` and `sink_queue_` (and `source_`/`sink_` set `abort_requested_ = true`), but `start()` never calls `reset()` and fails immediately whenever `queue_.is_closed()`. A stopped or failed pipeline can never be restarted. |
| **High** | `inputs/src/pipeline.cpp:142-154, 425, 66` | `VisionPipeline::stop()`, `infer_loop()`, `ingest_loop()` | Calling `stop()` from `DetectionCallback` or `AlertCallback` triggers `detach()` on the active worker thread, allowing `stop()` / `~VisionPipeline()` to destroy `this` while the detached thread is still running (**use-after-free**). |
| **High** | `inputs/src/ffmpeg_rtsp_source.cpp:95, 199, 208, 258-259, 313-323` | `FfmpegRtspSource::width()`, `height()`, `fps()`, `connect()`, `read_frame()` | `width()`, `height()`, and `fps()` read non-atomic fields without `io_mu` while `connect()` and `read_frame()` mutate them under `io_mu` (**C++17 data race / UB**). Additionally, `abort_requested_` is never cleared in `connect()`/`open()` (`ffmpeg_rtsp_sink.cpp:102`). |
| **High** | `inputs/include/edge_vision/types.hpp:25-27`, `inputs/src/ffmpeg_rtsp_sink.cpp:203, 218` | `Frame::is_valid()`, `FfmpegRtspSink::write_frame()` | `is_valid()` checks `stride >= width` rather than `stride >= width * 3` (for RGB888) and `data.size() >= stride * height`, allowing `sws_scale()` to read out of bounds on malformed frames. |
| **Medium** | `inputs/src/pipeline.cpp:260-268` | `VisionPipeline::ingest_loop()` | Natural source stop (`SourceState::Stopped`) exits `ingest_loop()` without transitioning `state_` from `Running` to `Stopped`, leaving `is_running() == false` with `metrics().state == Running`. |
| **Medium** | `inputs/src/pipeline.cpp:119-121, 270, 319` | `VisionPipeline::stop()`, `VisionPipeline::ingest_loop()` | `ingest_loop()` writes `Reconnecting`/`Running` unconditionally without checking `stop_requested_` atomically, allowing it to overwrite `PipelineState::Stopping` during teardown. |
| **Medium** | `inputs/src/pipeline.cpp:138-146` | `VisionPipeline::stop()` | `source_->disconnect()` is called before `ingest_thread_.join()`, creating a hazard for any `IRtspFrameSource` whose `disconnect()` is not thread-safe with `read_frame()`/`connect()`. |
| **Medium** | `inputs/src/ffmpeg_rtsp_sink.cpp:64-67, 254` | `FfmpegRtspSink::Impl::cleanup()`, `close()` | `close()` sets `abort_requested = true` before `cleanup()`, causing `av_write_trailer()` to abort immediately via `interrupt_cb`; conversely, `cleanup()` from `open()` runs `av_write_trailer()` with `deadline_ms == 0` (unbounded block risk). |
| **Medium** | `inputs/src/pipeline.cpp:487-496`, `inputs/src/ffmpeg_rtsp_sink.cpp:242-244` | `VisionPipeline::sink_loop()`, `FfmpegRtspSink::write_frame()` | `sink_loop()` ignores `write_frame() == false`, never reopening the sink or recording `last_error_` after a broken RTSP write. |
| **Medium** | `inputs/src/pipeline.cpp:181-220` | `VisionPipeline::metrics()` | Reads `queue_`, `sink_queue_`, `state_`, `metrics_mu_`, and `LatencyRecorder`s under separate locks/atomics; `LatencyRecorder` thread-safety is unverified because `metrics.hpp` is not in `inputs/`. |
| **Low** | `inputs/src/pipeline.cpp:45-50, 171-174` | `VisionPipeline::~VisionPipeline()`, `VisionPipeline::stop()` | Idempotent `stop()` (and `~VisionPipeline()`) overwrites `last_stop_latency_us_` with ~0 us; `stop()` from `Idle` permanently blocks future `start()`. |
| **Low** | `inputs/src/ffmpeg_rtsp_source.cpp:243-267` | `FfmpegRtspSource::read_frame()` | Skips `av_frame_unref()` on invalid dimensions / `sws_ctx` failure, does not check `av_frame->format` changes at identical resolution, and drains at most one frame per `avcodec_send_packet()`. |
