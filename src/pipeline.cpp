#include "edge_vision/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace edge_vision {
namespace {

int64_t now_us() noexcept {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace

VisionPipeline::VisionPipeline(std::shared_ptr<IRtspFrameSource> source,
                               std::shared_ptr<IInferenceBackend> backend,
                               PipelineConfig config,
                               DetectionCallback callback,
                               std::shared_ptr<IRtspFrameSink> sink,
                               AlertCallback alert_callback)
    : source_(std::move(source)),
      backend_(std::move(backend)),
      sink_(std::move(sink)),
      config_(std::move(config)),
      callback_(std::move(callback)),
      alert_callback_(std::move(alert_callback)),
      queue_(config_.queue_capacity),
      sink_queue_(config_.sink_queue_capacity) {
    if (!source_) {
        throw std::invalid_argument("VisionPipeline source must not be null");
    }
    if (!backend_) {
        throw std::invalid_argument("VisionPipeline backend must not be null");
    }
    config_.pop_timeout_ms = std::max<uint32_t>(config_.pop_timeout_ms, 1U);
}

VisionPipeline::~VisionPipeline() {
    try {
        stop();
    } catch (...) {
    }
}

void VisionPipeline::emit_alert(AlertType type,
                                const std::string& msg,
                                uint64_t reconnect_cnt,
                                uint32_t failures) {
    if (!alert_callback_) {
        return;
    }
    AlertEvent ev;
    ev.type = type;
    ev.message = msg;
    ev.reconnect_count = reconnect_cnt;
    ev.consecutive_failures = failures;
    ev.timestamp_us = now_us();
    try {
        alert_callback_(ev);
    } catch (...) {
    }
}

bool VisionPipeline::start() {
    std::lock_guard<std::mutex> lock(lifecycle_mu_);
    if (running_.load()) {
        return false;
    }

    if (ingest_thread_.joinable()) ingest_thread_.join();
    if (infer_thread_.joinable()) infer_thread_.join();
    if (sink_thread_.joinable()) sink_thread_.join();

    queue_.reset();
    sink_queue_.reset();
    {
        std::lock_guard<std::mutex> mlock(metrics_mu_);
        permanent_failure_ = false;
        last_error_.clear();
    }

    stop_requested_.store(false);
    source_->prepare_start();
    if (sink_) {
        sink_->prepare_start();
    }
    if (!source_->connect()) {
        state_.store(PipelineState::Stopped);
        return false;
    }

    state_.store(PipelineState::Running);
    running_.store(true);
    try {
        ingest_thread_ = std::thread(&VisionPipeline::ingest_loop, this);
        ingest_tid_.store(ingest_thread_.get_id());
        infer_thread_ = std::thread(&VisionPipeline::infer_loop, this);
        infer_tid_.store(infer_thread_.get_id());
        if (sink_) {
            sink_thread_ = std::thread(&VisionPipeline::sink_loop, this);
            sink_tid_.store(sink_thread_.get_id());
        }
    } catch (...) {
        stop_requested_.store(true);
        state_.store(PipelineState::Stopping);
        source_->request_abort();
        if (sink_) sink_->request_abort();
        queue_.close();
        sink_queue_.close();
        if (ingest_thread_.joinable()) ingest_thread_.join();
        if (infer_thread_.joinable()) infer_thread_.join();
        if (sink_thread_.joinable()) sink_thread_.join();
        ingest_tid_.store(std::thread::id{});
        infer_tid_.store(std::thread::id{});
        sink_tid_.store(std::thread::id{});
        try { source_->disconnect(); } catch (...) {}
        try { if (sink_) sink_->close(); } catch (...) {}
        running_.store(false);
        state_.store(PipelineState::Stopped);
        throw;
    }

    return true;
}

void VisionPipeline::stop() {
    const auto self_id = std::this_thread::get_id();
    if (self_id == ingest_tid_.load() || self_id == infer_tid_.load() || self_id == sink_tid_.load()) {
        // Invoked from a user callback on a worker thread: signal abort without self-detach or deadlock.
        stop_requested_.store(true);
        try { source_->request_abort(); } catch (...) {}
        if (sink_) {
            try { sink_->request_abort(); } catch (...) {}
        }
        queue_.close();
        sink_queue_.close();
        return;
    }

    std::lock_guard<std::mutex> lock(lifecycle_mu_);
    if (state_.load() == PipelineState::Idle) {
        return;
    }
    if (!running_.load() && !ingest_thread_.joinable() &&
        !infer_thread_.joinable() && !sink_thread_.joinable()) {
        return;
    }

    const auto t_stop0 = std::chrono::steady_clock::now();
    stop_requested_.store(true);
    if (state_.load() != PipelineState::FailedPermanent) {
        state_.store(PipelineState::Stopping);
    }

    try {
        source_->request_abort();
    } catch (...) {
    }
    if (sink_) {
        try {
            sink_->request_abort();
        } catch (...) {
        }
    }

    queue_.close();
    sink_queue_.close();

    if (ingest_thread_.joinable()) ingest_thread_.join();
    if (infer_thread_.joinable()) infer_thread_.join();
    if (sink_thread_.joinable()) sink_thread_.join();
    ingest_tid_.store(std::thread::id{});
    infer_tid_.store(std::thread::id{});
    sink_tid_.store(std::thread::id{});

    try {
        source_->disconnect();
    } catch (...) {
    }
    if (sink_) {
        try {
            sink_->close();
        } catch (...) {
        }
    }

    running_.store(false);
    if (state_.load() != PipelineState::FailedPermanent) {
        state_.store(PipelineState::Stopped);
    }

    const auto t_stop1 = std::chrono::steady_clock::now();
    const int64_t stop_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t_stop1 - t_stop0).count();
    {
        std::lock_guard<std::mutex> mlock(metrics_mu_);
        last_stop_latency_us_ = stop_us;
    }
}

bool VisionPipeline::is_running() const noexcept {
    return running_.load();
}

PipelineMetrics VisionPipeline::metrics() const {
    PipelineMetrics out{};
    out.frames_captured = queue_.pushed_count();
    out.frames_dropped = queue_.dropped_count();
    out.sink_frames_dropped = sink_queue_.dropped_count();
    out.state = state_.load();
    out.peak_rss_kb = read_process_peak_rss_kb();

    int64_t total_latency_us = 0;
    {
        std::lock_guard<std::mutex> lock(metrics_mu_);
        out.frames_inferred = frames_inferred_;
        out.frames_encoded = frames_encoded_;
        out.detections_total = detections_total_;
        out.reconnect_count = reconnect_count_;
        out.permanent_failure = permanent_failure_;
        out.last_error = last_error_;
        out.max_infer_latency_us = max_infer_latency_us_;
        out.last_stop_latency_us = last_stop_latency_us_;
        total_latency_us = total_infer_latency_us_;
    }

    if (out.frames_inferred > 0) {
        out.avg_infer_latency_us =
            static_cast<double>(total_latency_us) / static_cast<double>(out.frames_inferred);
    }
    if (out.frames_captured > 0) {
        out.drop_rate =
            static_cast<double>(out.frames_dropped) / static_cast<double>(out.frames_captured);
    }

    out.decode_stats = decode_rec_.summary();
    out.letterbox_stats = letterbox_rec_.summary();
    out.infer_stats = infer_rec_.summary();
    out.nms_stats = nms_rec_.summary();
    out.overlay_stats = overlay_rec_.summary();
    out.encode_stats = encode_rec_.summary();
    out.e2e_stats = e2e_rec_.summary();
    return out;
}

void VisionPipeline::ingest_loop() {
    struct QueueCloseGuard {
        BoundedDropOldestQueue<IngestItem>& queue;
        ~QueueCloseGuard() { queue.close(); }
    };
    QueueCloseGuard close_guard{queue_};

    uint32_t consecutive_failures = 0;

    while (!stop_requested_.load()) {
        Frame frame;
        bool read_ok = false;
        try {
            read_ok = source_->read_frame(frame);
        } catch (...) {
            read_ok = false;
        }

        if (read_ok) {
            consecutive_failures = 0;
            if (stop_requested_.load()) break;

            IngestItem item;
            item.frame = std::move(frame);
            item.decode_us = source_->last_decode_us();
            item.ingest_tp_us = now_us();
            decode_rec_.record(item.decode_us);

            if (!queue_.push(std::move(item))) {
                break;
            }
            continue;
        }

        if (stop_requested_.load()) {
            break;
        }

        bool is_stopped = false;
        try {
            is_stopped = (source_->state() == SourceState::Stopped);
        } catch (...) {
            is_stopped = false;
        }
        if (is_stopped) {
            if (!stop_requested_.load() && state_.load() != PipelineState::FailedPermanent) {
                state_.store(PipelineState::Stopped);
            }
            break;
        }

        if (!stop_requested_.load()) {
            state_.store(PipelineState::Reconnecting);
        }
        bool reconnected = false;
        while (!stop_requested_.load() &&
               consecutive_failures < config_.reconnect_policy.max_consecutive_failures) {
            const uint32_t backoff_ms =
                compute_backoff_ms(consecutive_failures, config_.reconnect_policy);
            ++consecutive_failures;

            uint64_t rec_cnt = 0;
            {
                std::lock_guard<std::mutex> lock(metrics_mu_);
                rec_cnt = reconnect_count_;
            }
            emit_alert(AlertType::ReconnectAttempt,
                       "RTSP read failed; attempting reconnect after backoff",
                       rec_cnt, consecutive_failures);

            if (backoff_ms > 0) {
                const auto deadline =
                    std::chrono::steady_clock::now() + std::chrono::milliseconds(backoff_ms);
                while (!stop_requested_.load()) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now >= deadline) break;
                    const auto remaining =
                        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
                    const auto chunk = std::min(remaining, std::chrono::milliseconds(5));
                    std::this_thread::sleep_for(chunk.count() > 0 ? chunk : std::chrono::milliseconds(1));
                }
            }

            if (stop_requested_.load()) {
                break;
            }

            bool connected = false;
            try {
                connected = source_->connect();
            } catch (...) {
                connected = false;
            }

            if (connected) {
                reconnected = true;
                uint64_t new_cnt = 0;
                {
                    std::lock_guard<std::mutex> lock(metrics_mu_);
                    ++reconnect_count_;
                    new_cnt = reconnect_count_;
                }
                if (!stop_requested_.load()) {
                    state_.store(PipelineState::Running);
                }
                emit_alert(AlertType::ReconnectRecovered,
                           "RTSP source reconnected",
                           new_cnt, consecutive_failures);
                break;
            }
        }

        if (!reconnected && !stop_requested_.load()) {
            uint64_t rec_cnt = 0;
            {
                std::lock_guard<std::mutex> lock(metrics_mu_);
                permanent_failure_ = true;
                last_error_ = "Exhausted max_consecutive_failures during RTSP reconnect";
                rec_cnt = reconnect_count_;
            }
            state_.store(PipelineState::FailedPermanent);
            emit_alert(AlertType::PermanentFailure,
                       "RTSP reconnect exhausted max_consecutive_failures",
                       rec_cnt, consecutive_failures);
            break;
        }
    }
}

void VisionPipeline::infer_loop() {
    struct InferCleanupGuard {
        BoundedDropOldestQueue<SinkItem>& sink_queue;
        std::atomic<bool>& running;
        std::shared_ptr<IRtspFrameSink>& sink;
        ~InferCleanupGuard() {
            sink_queue.close();
            if (!sink) {
                running.store(false);
            }
        }
    };
    InferCleanupGuard guard{sink_queue_, running_, sink_};

    const auto pop_timeout = std::chrono::milliseconds(
        std::max<int64_t>(1, static_cast<int64_t>(config_.pop_timeout_ms)));
    const auto start_tp = std::chrono::steady_clock::now();

    while (!stop_requested_.load()) {
        IngestItem item;
        if (!queue_.pop_for(pop_timeout, item)) {
            if (stop_requested_.load() || queue_.is_closed()) {
                break;
            }
            continue;
        }
        if (stop_requested_.load()) {
            break;
        }

        const auto t_start = std::chrono::steady_clock::now();
        InferResult res;
        bool infer_ok = false;
        try {
            res = backend_->infer_detailed(item.frame);
            infer_ok = true;
        } catch (...) {
            infer_ok = false;
        }
        const auto t_end = std::chrono::steady_clock::now();
        if (!infer_ok) {
            continue;
        }

        const int64_t total_infer_us =
            std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count();
        res.timing.decode_us = item.decode_us;
        if (res.timing.infer_us == 0 && total_infer_us > 0) {
            res.timing.infer_us = total_infer_us;
        }

        letterbox_rec_.record(res.timing.letterbox_us);
        infer_rec_.record(res.timing.infer_us);
        nms_rec_.record(res.timing.nms_us);

        uint64_t cur_inferred = 0;
        {
            std::lock_guard<std::mutex> lock(metrics_mu_);
            ++frames_inferred_;
            cur_inferred = frames_inferred_;
            detections_total_ += static_cast<uint64_t>(res.detections.size());
            total_infer_latency_us_ += total_infer_us;
            if (total_infer_us > max_infer_latency_us_) {
                max_infer_latency_us_ = total_infer_us;
            }
        }

        const int64_t cur_e2e_us =
            res.timing.decode_us + res.timing.letterbox_us + res.timing.infer_us + res.timing.nms_us;
        if (!sink_) {
            e2e_rec_.record(cur_e2e_us);
        }

        if (callback_) {
            FrameDetections fd;
            fd.frame_id = item.frame.frame_id;
            fd.pts_us = item.frame.pts_us;
            fd.infer_latency_us = total_infer_us;
            fd.stage_timing = res.timing;
            fd.detections = sink_ ? res.detections : std::move(res.detections);
            try {
                callback_(fd);
            } catch (...) {
            }
        }

        if (sink_ && !stop_requested_.load()) {
            const double elapsed_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start_tp).count();
            SinkItem sitem;
            sitem.frame = std::move(item.frame);
            sitem.detections = std::move(res.detections);
            sitem.timing = res.timing;
            sitem.ingest_tp_us = item.ingest_tp_us;
            sitem.fps_hint = elapsed_s > 0.05 ? static_cast<float>(cur_inferred / elapsed_s) : 0.0f;
            sink_queue_.push(std::move(sitem));
        }
    }
}

void VisionPipeline::sink_loop() {
    struct RunningGuard {
        std::atomic<bool>& running;
        ~RunningGuard() { running.store(false); }
    };
    RunningGuard guard{running_};

    const auto pop_timeout = std::chrono::milliseconds(
        std::max<int64_t>(1, static_cast<int64_t>(config_.pop_timeout_ms)));
    bool sink_opened = false;

    while (!stop_requested_.load()) {
        SinkItem item;
        if (!sink_queue_.pop_for(pop_timeout, item)) {
            if (stop_requested_.load() || sink_queue_.is_closed()) {
                break;
            }
            continue;
        }
        if (stop_requested_.load()) {
            break;
        }

        if (!sink_opened) {
            if (!sink_->open(item.frame.width, item.frame.height, 15)) {
                {
                    std::lock_guard<std::mutex> lock(metrics_mu_);
                    last_error_ = "Failed to open RTSP sink";
                }
                for (int k = 0; k < 10 && !stop_requested_.load(); ++k) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
                continue;
            }
            sink_opened = true;
        }

        const auto t_ov0 = std::chrono::steady_clock::now();
        HudOverlayOptions hud;
        hud.fps = item.fps_hint;
        hud.e2e_latency_us =
            item.timing.decode_us + item.timing.letterbox_us + item.timing.infer_us + item.timing.nms_us;
        draw_detections_hud(item.frame, item.detections, hud);
        const auto t_ov1 = std::chrono::steady_clock::now();
        const int64_t overlay_us =
            std::chrono::duration_cast<std::chrono::microseconds>(t_ov1 - t_ov0).count();
        overlay_rec_.record(overlay_us);

        if (sink_->write_frame(item.frame)) {
            const int64_t enc_us = sink_->last_encode_us();
            encode_rec_.record(enc_us);
            const int64_t full_e2e_us =
                item.timing.decode_us + item.timing.letterbox_us + item.timing.infer_us +
                item.timing.nms_us + overlay_us + enc_us;
            e2e_rec_.record(full_e2e_us);
            std::lock_guard<std::mutex> lock(metrics_mu_);
            ++frames_encoded_;
        } else if (!stop_requested_.load()) {
            {
                std::lock_guard<std::mutex> lock(metrics_mu_);
                last_error_ = "RTSP sink write_frame failed; scheduling reopen";
            }
            sink_->close();
            sink_->prepare_start();
            sink_opened = false;
            for (int k = 0; k < 10 && !stop_requested_.load(); ++k) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        }
    }
}

}  // namespace edge_vision
