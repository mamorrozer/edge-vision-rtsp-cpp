# Architecture: `edge-vision-rtsp-cpp`

## 1. 3-Thread Decoupled Pipeline & Anti-Backpressure

```
+--------------------+     BoundedDropOldestQueue<IngestItem>     +--------------------+
|   Ingest Thread    | -----------------------------------------> |  Inference Thread  |
| FfmpegRtspSource   |   capacity = 2 (evicts oldest on full)     | OnnxRuntimeYolo    |
| reconnect backoff  |                                            | letterbox+infer+nms|
+--------------------+                                            +--------------------+
                                                                             |
                                    BoundedDropOldestQueue<SinkItem>         v
                                 +-------------------------------------------+
                                 |   capacity = 2 (evicts oldest on full)
                                 v
                      +--------------------+
                      |    Sink Thread     |
                      | HUD overlay + x264 |
                      | FfmpegRtspSink     |
                      +--------------------+
```

1. **Ingest Thread (`VisionPipeline::ingest_loop`)**
   - Polls `IRtspFrameSource::read_frame(frame)` with per-call `AVIOInterruptCB` read deadlines (`read_timeout_ms = 2000`).
   - On stream drop, transitions `PipelineState::Reconnecting`, sleeps in 5 ms interruptible chunks using capped exponential backoff `compute_backoff_ms()`, and retries `connect()`.
   - After exhausting `max_consecutive_failures`, sets `permanent_failure = true`, transitions to `PipelineState::FailedPermanent`, fires `AlertType::PermanentFailure`, and closes the ingest queue so downstream threads drain and exit cleanly.
2. **Inference Thread (`VisionPipeline::infer_loop`)**
   - Pops the latest frame via `pop_for(pop_timeout_ms)` (`50 ms` default).
   - Executes `IInferenceBackend::infer_detailed(frame)` (bilinear letterbox, ONNX Runtime CPU inference, class-aware NMS) and records per-stage latencies.
   - Invokes `DetectionCallback` and pushes `SinkItem` into `sink_queue_` (drop-oldest) so slow H.264 encoding never stalls inference.
3. **Sink Thread (`VisionPipeline::sink_loop`)**
   - Optional (spawned only when `IRtspFrameSink` is provided).
   - Renders bounding boxes and top HUD banner (`draw_detections_hud`) and encodes/publishes H.264 over RTSP TCP (`FfmpegRtspSink`).

## 2. Non-Blocking Teardown (`stop()`)

To eliminate blocking hangs during teardown:
1. `VisionPipeline::stop()` sets `stop_requested_ = true` and `PipelineState::Stopping`.
2. Calls `source_->request_abort()` and `sink_->request_abort()`, which flip `std::atomic<bool> abort_requested` checked by FFmpeg's `AVIOInterruptCB` (interrupting blocked `avformat_open_input`, `av_read_frame`, and `av_interleaved_write_frame` calls immediately).
3. Closes both `BoundedDropOldestQueue` instances (`queue_.close()`, `sink_queue_.close()`) to wake blocked consumers.
4. Joins `ingest_thread_`, `infer_thread_`, and `sink_thread_`, disconnects source/sink, and records `last_stop_latency_us`.

## 3. Peak Memory Budget

Total steady-state frame buffer memory is bounded by:

```
Frame RAM = (queue_capacity + sink_queue_capacity + 3) * (width * height * 3 bytes + Frame metadata)
            + ONNX Runtime input/output tensors & arena
            + FFmpeg decode/encode AVFrame & SwsContext buffers
```

The `+ 3` accounts for the active frame in ingest, the frame currently undergoing inference, and the frame being encoded in `sink_loop`.

## 4. Coordinate Systems

- **Source Normalized Coordinates**: `[0.0, 1.0]` (`x`, `y` top-left, `width`, `height`).
- **Model Letterbox Space**: `320 x 320` RGB float32 `[0.0, 1.0]` with symmetric `(114/255)` padding and half-pixel-center bilinear resampling (`src = (dst + 0.5) * src_dim / scaled_dim - 0.5`), matching the Python reference pipeline.
- **Unprojection**: `unproject_letterbox_box()` reverses `pad_x`, `pad_y`, and `scale`, clamping boxes cleanly to `[0.0, 1.0]`.
