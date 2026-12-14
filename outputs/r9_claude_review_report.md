# R9 Review Report: pipeline / ffmpeg_rtsp_source / ffmpeg_rtsp_sink

Scope: `inputs/src/pipeline.cpp`, `inputs/src/ffmpeg_rtsp_source.cpp`, `inputs/src/ffmpeg_rtsp_sink.cpp`, and the claims in `concurrency_audit_dossier.md`. Static review only. Headers (`types.hpp`, `ring_buffer.hpp`, `metrics.hpp`, `pipeline.hpp`) were not staged, so anything depending on them is marked unverified.

## Executive Verdict

The lock design is sound. I found no AB-BA inversion: `queue_.mu_`, `metrics_mu_` and `io_mu` are leaves, and `lifecycle_mu_` is outermost. Abort-before-lock in `disconnect()` and `close()` correctly unblocks FFmpeg I/O.

The dossier is mostly accurate on facts and line numbers, but it has two problems:
- It overstates severity. Several of its "High" items are Medium or Low.
- It misses the most dangerous defect in the files, a null `sws_ctx` dereference in `read_frame()` (High 1 below).

Real High issues:
1. `read_frame()` can crash on a null `sws_ctx` after a failed rescale.
2. `stop()` called from a callback can deadlock or leave a detached thread running.

Everything else is lifecycle or robustness (no restart, no sink recovery, abort flag never reset).

## High

1. **Null `sws_ctx` use after failed rescale (missed by the dossier)**
   - File: `ffmpeg_rtsp_source.cpp`, symbol `FfmpegRtspSource::read_frame`, lines 257-268, with the crash at 284.
   - Scenario:
     - On a resolution change, `impl_->width` and `impl_->height` are updated (258-259) and the old `sws_ctx` is freed (260) *before* `sws_getContext()` is called.
     - If `sws_getContext()` fails (for example, an unsupported `av_frame->format`), `sws_ctx` stays null and `read_frame()` returns false.
     - The pipeline reconnects with `connect()`, which rebuilds `sws_ctx`, so that path is fine.
     - The failure is when `read_frame()` is called again without `connect()`. The next frame has the same `w` and `h`, so the `if` at 257 is skipped and `sws_scale(nullptr, ...)` at 284 segfaults.
     - The state also stays `Streaming`, because state is not updated at 266.
     - The same applies to a mid-stream pixel format change at the same resolution: `sws_ctx` is never rebuilt, which gives wrong colour or a garbage conversion.
   - Fix:
     - Create the new context first.
     - Only on success, free the old one and commit the new width and height.
     - On failure, set `state = Reconnecting`, call `cleanup_ffmpeg()` or return false.
     - Track `last_pix_fmt` and rebuild on format change too.
     - Better still, use `sws_getCachedContext()`.

2. **`stop()` from a callback: self-detach and a deadlock window**
   - File: `pipeline.cpp`, symbol `VisionPipeline::stop`, lines 142-154. The callbacks are at 66 and 425.
   - Scenario A (deadlock):
     - Thread T1 calls `stop()` and holds `lifecycle_mu_` while joining `infer_thread_`.
     - The infer thread is inside `callback_` and also calls `stop()`.
     - It blocks on `lifecycle_mu_` (116), and T1 blocks forever in `join()`.
     - The same applies to the `alert_callback_` path on the ingest thread.
   - Scenario B (use-after-free):
     - A lone self-call detaches the thread (`detach()` at 145/149/153).
     - `stop()` returns, and the owner can destroy `VisionPipeline`.
     - The detached thread resumes after the callback returns and touches `stop_requested_`, `queue_`, `metrics_mu_` and the guards.
   - Dossier claim "stop() from a callback → UAF" is confirmed but conditional: it needs the owner to destroy the object, plus a callback that calls `stop()`.
   - Fix:
     - Document and enforce that callbacks must not call `stop()`. For example, detect `this_thread::get_id()` against the worker ids and only set `stop_requested_`, then let a non-worker thread join.
     - Or hold the worker state in a `shared_ptr` captured by the threads, so detached threads outlive the pipeline safely.
     - Never `detach()` against `this`-captured state.

## Medium

1. **Sink never recovers from write failure; failures are silent**
   - File: `pipeline.cpp`, symbol `sink_loop`, lines 487-496, with `ffmpeg_rtsp_sink.cpp:write_frame` at 242-244.
   - Scenario:
     - A broken RTSP connection makes `write_frame()` return false every time.
     - `sink_loop()` ignores the result, never sets `last_error_`, never closes and reopens, and `sink_opened` stays true. Frames are encoded and discarded forever.
   - Fix:
     - On false, record `last_error_`, set `sink_opened = false` and call `sink_->close()`. This needs a way to clear the sink's abort flag; see item 2.
     - Add a retry with backoff.

2. **`abort_requested` is never cleared, so the source and sink are one-shot**
   - Files: `ffmpeg_rtsp_source.cpp:95` (set at 199 and 208), and `ffmpeg_rtsp_sink.cpp:102` (set at 254 and 260).
   - Scenario: after `disconnect()`, `close()` or `request_abort()`, `connect()` and `open()` return false permanently. This blocks sink recovery (item 1). It also breaks restart together with the closed queues.
   - Fix: add an explicit `reset_abort()` or reset it at the start of a fresh `start()`. Separate "abort in-flight I/O" from "permanently shut down" if one-shot is not intended.

3. **Pipeline cannot restart after `stop()` or a failure**
   - File: `pipeline.cpp`, symbols `start` (line 73) and `stop` (134-135).
   - Scenario:
     - `start()` rejects any pipeline whose `queue_` is closed. The `QueueCloseGuard` and `InferCleanupGuard` also close the queues at thread exit.
     - Nothing calls `reset()`.
     - Also, `stop()` before `start()` closes the queues, so `start()` is then impossible.
   - The dossier rates this High, but it may be intended one-shot behaviour. It is only a defect if a restart contract exists.
   - Fix: either document one-shot behaviour, or call `queue_.reset()` and `sink_queue_.reset()` plus an abort reset in `start()` (under `lifecycle_mu_`, after the joins).

4. **`close()` aborts the RTSP trailer and TEARDOWN**
   - File: `ffmpeg_rtsp_sink.cpp`, symbol `close`, lines 254-256, with `cleanup()` at 64-67.
   - Scenario:
     - `abort_requested` is set before `av_write_trailer()` runs.
     - `interrupt_cb` fires immediately, so there is no graceful TEARDOWN.
     - The server holds the session until its timeout.
   - Fix:
     - In `close()` for the normal case, set a short `deadline_ms` and call `cleanup()` without abort.
     - Keep abort-first only for `stop()` / `request_abort()` urgency.
     - Rely on `deadline_ms` so a dead socket cannot block.

5. **Sink timestamps and frame rate are synthetic**
   - Files: `pipeline.cpp:468` (hard-coded `open(..., 15)`) and `ffmpeg_rtsp_sink.cpp:221` (`frame_pts++`).
   - Scenario:
     - The encoder `pts` counts frames at a nominal 15 fps, but inference may run at 5 or 30 fps.
     - Playback speed is wrong and drifts.
     - `frame_pts` also increments when `avcodec_send_frame` fails.
   - Fix: pass the source `fps()` or derive `pts` from `item.ingest_tp_us`. Do not increment `pts` on a failed send.

6. **`width()`, `height()` and `fps()` data race**
   - File: `ffmpeg_rtsp_source.cpp`, symbols `width`, `height`, `fps`, lines 313-323. The writes are at 170-174 and 258-259.
   - Scenario: these getters are `noexcept` and unlocked, while `connect()` and `read_frame()` write the fields under `io_mu`. Any cross-thread caller gets UB.
   - Severity: `pipeline.cpp` never calls them, so the race is only reachable by an external caller. That is Medium, not High.
   - Fix: make the fields atomic, or lock `io_mu`. A lock would block for up to the read timeout, so atomics are better.

7. **Sink `open()` failure path blocks the sink thread and drops frames**
   - File: `pipeline.cpp`, symbol `sink_loop`, lines 467-473.
   - Scenario: every popped frame retries `open()`, which can block for `open_timeout_ms` each time. The failed frame is dropped, `sink_queue_` fills and overflows, and only `last_error_` is recorded. There is no backoff and no alert.
   - Fix: add a retry interval and emit an `AlertEvent` on repeated failure.

8. **Unvalidated frame can cause an `sws_scale` over-read (unverified)**
   - File: `ffmpeg_rtsp_sink.cpp`, symbol `write_frame`, lines 203 and 216-219.
   - Scenario:
     - The sink trusts `Frame::is_valid()`, which is not staged.
     - If `is_valid()` only checks `stride >= width`, a frame with `stride < width*3` or too little data over-reads in `sws_scale`.
     - The dossier asserts this; I could not verify it. In the pipeline the frames come from the source, which builds them correctly, so exposure is only for external users.
   - Fix: add an explicit check that `stride >= 3*width` and `data.size() >= stride*height` in `write_frame`.

## Low

- State transitions:
  - `state_` stores at `pipeline.cpp:270` and `319` can transiently overwrite `Stopping`.
  - `stop()` rewrites to `Stopped` after the joins, so the final state is correct.
  - The check-then-store at 119-121 can also swallow a concurrent `FailedPermanent`.
- Teardown order: `stop()` calls `source_->disconnect()` before joining ingest. That is safe for `FfmpegRtspSource`, because `io_mu` plus the abort flag serialise it. It is only a hazard for other `IRtspFrameSource` implementations.
- `last_stop_latency_us_` is overwritten by an idempotent second `stop()` or by the destructor. Guard it with an "already stopped" check.
- `read_frame()`:
  - Single `avcodec_receive_frame()` per packet. It is mostly harmless with `low_delay`, since the next iteration drains the decoder.
  - The `if (EOF) … else …` branches at 224-228 are identical.
  - `pts_us` uses wall-clock arrival time rather than stream PTS.
  - It is `thread_count = 2` frame-threaded, which adds latency.
- Sink encoder:
  - There is no encoder flush or drain on `close()`.
  - The `preset` and `tune` options only apply to libx264; other H.264 encoders silently ignore them.
  - If `write_frame()` returns early after abort mid-loop at 226, it still reports `true`.
- `VisionPipeline::start()` holds `lifecycle_mu_` during `source_->connect()`. A `stop()` from another thread therefore waits for the connect timeout, even though `request_abort()` is only called after taking the lock.

## Dossier Verification

**Confirmed (accurate facts and line numbers):**
- Lock hierarchy and absence of lock-order inversion (§1.2). `lifecycle_mu_` is the outermost lock and everything else is a leaf.
- `stop()` from a callback detaches the worker thread (pipeline.cpp:142-154), and the two-thread `stop()` deadlock scenario. Both are conditional on misuse (High 2).
- `width()`, `height()` and `fps()` are unsynchronised against writes under `io_mu` (§1.3).
- `abort_requested` is never reset in either `connect()` or `open()` (§3.1). The lines 95, 102, 199, 208, 254 and 260 are all correct.
- `close()` sets abort before `av_write_trailer()` (§3.2, Medium 4).
- `sink_loop()` ignores a false `write_frame()` and never records an error (§3.3).
- `start()` fails after `stop()` because the queues stay closed (§2.2.1). This is true, but "High" is overstated.
- `metrics()` is a non-atomic snapshot across locks (§1.3). Confirmed and benign.
- `relaxed` atomics in `interrupt_cb` are sufficient (§1.3).
- Error-path cleanup in `connect()` and `open()` leaves no leaks. I found none either.
- `LatencyRecorder` thread-safety is correctly flagged as unverifiable.

**Overstated or partly false:**
- **"`state_` stays Running when source reaches `Stopped`" (§2.2.2).**
  - `FfmpegRtspSource` never stores `SourceState::Stopped`. `disconnect()` only preserves it, and the non-FFmpeg stub returns `Stopped` but throws in its constructor.
  - So the path is unreachable with the shipped sources. It is latent only for custom sources.
- **"Missing `av_frame_unref` on `w<=0` or `sws_ctx` failure" (§3.3).** It is harmless: `avcodec_receive_frame()` unrefs the destination frame on entry, so there is no leak. The real defect on that path is the null `sws_ctx` (High 1), which the dossier did not identify. The related claim that the state stays `Streaming` is correct.
- **"`av_write_trailer` has no timeout in `cleanup()` called from `open()`" (§3.2).**
  - It is technically true (`deadline_ms == 0`), but `sink_loop()` calls `open()` only once per `sink_opened` cycle. `sink_opened` is never reset, so the reopen path is effectively unreachable today.
  - Treat it as a latent risk, not a Medium.
- **`width()`, `height()` and `fps()` race rated High.** It is real UB, but the pipeline never calls the getters. Medium at most.
- **Pipeline not restartable rated High.** This looks like a design choice (one-shot lifecycle), not a defect, unless a restart contract exists.
- **State TOCTOU (§2.2.3, Medium in the register).** Only transient: the final `Stopped` store after the joins corrects it. The `FailedPermanent` swallow is a narrow race. Low.
- **Register High #3 conflates two unrelated issues.** It merges the `width()`, `height()` and `fps()` race with the sink's `abort_requested` reset (`ffmpeg_rtsp_sink.cpp:102`).
- **"`disconnect()` before `join()` is a hazard" (§2.1, Medium in the register).** It is not for the in-tree source, since `io_mu` and the abort flag serialise it. It only matters for hypothetical sources. Low.
- **"Single `avcodec_receive_frame` per packet can drop frames" (§3.3).** Not shown. The next loop iteration drains the decoder (`send_ret < 0` just retries). It is minor latency at worst.
- **`Frame::is_valid()` over-read (register High #4).** Unverifiable from the staged files (`types.hpp` not provided). Its severity is likely overstated for pipeline-internal frames.

**Missed by the dossier:**
- Null `sws_ctx` crash after failed rescale (High 1).
- Hard-coded 15 fps and synthetic sink PTS (Medium 5).
- Sink `open()` retry cost per frame and lack of alerting (Medium 7).
- Lock held across `connect()` in `start()` delaying `stop()` (Low).
