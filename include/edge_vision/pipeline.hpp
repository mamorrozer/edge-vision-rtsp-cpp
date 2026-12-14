#pragma once

#include "edge_vision/inference_engine.hpp"
#include "edge_vision/metrics.hpp"
#include "edge_vision/overlay.hpp"
#include "edge_vision/ring_buffer.hpp"
#include "edge_vision/rtsp_source.hpp"
#include "edge_vision/types.hpp"

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

namespace edge_vision {

using DetectionCallback = std::function<void(const FrameDetections&)>;
using AlertCallback = std::function<void(const AlertEvent&)>;

class VisionPipeline {
public:
    VisionPipeline(std::shared_ptr<IRtspFrameSource> source,
                   std::shared_ptr<IInferenceBackend> backend,
                   PipelineConfig config = {},
                   DetectionCallback callback = nullptr,
                   std::shared_ptr<IRtspFrameSink> sink = nullptr,
                   AlertCallback alert_callback = nullptr);
    ~VisionPipeline();

    VisionPipeline(const VisionPipeline&) = delete;
    VisionPipeline& operator=(const VisionPipeline&) = delete;

    bool start();
    void stop();
    bool is_running() const noexcept;
    PipelineMetrics metrics() const;

private:
    struct IngestItem {
        Frame frame;
        int64_t decode_us = 0;
        int64_t ingest_tp_us = 0;
    };

    struct SinkItem {
        Frame frame;
        std::vector<Detection> detections;
        StageTimingUs timing;
        int64_t ingest_tp_us = 0;
        float fps_hint = 0.0f;
    };

    void ingest_loop();
    void infer_loop();
    void sink_loop();
    void emit_alert(AlertType type, const std::string& msg, uint64_t reconnect_cnt, uint32_t failures);

    std::shared_ptr<IRtspFrameSource> source_;
    std::shared_ptr<IInferenceBackend> backend_;
    std::shared_ptr<IRtspFrameSink> sink_;
    PipelineConfig config_;
    DetectionCallback callback_;
    AlertCallback alert_callback_;

    BoundedDropOldestQueue<IngestItem> queue_;
    BoundedDropOldestQueue<SinkItem> sink_queue_;

    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<PipelineState> state_{PipelineState::Idle};
    mutable std::mutex lifecycle_mu_;
    std::thread ingest_thread_;
    std::thread infer_thread_;
    std::thread sink_thread_;
    std::atomic<std::thread::id> ingest_tid_{};
    std::atomic<std::thread::id> infer_tid_{};
    std::atomic<std::thread::id> sink_tid_{};

    mutable std::mutex metrics_mu_;
    uint64_t frames_inferred_ = 0;
    uint64_t frames_encoded_ = 0;
    uint64_t detections_total_ = 0;
    uint64_t reconnect_count_ = 0;
    bool permanent_failure_ = false;
    std::string last_error_;
    int64_t total_infer_latency_us_ = 0;
    int64_t max_infer_latency_us_ = 0;
    int64_t last_stop_latency_us_ = 0;

    LatencyRecorder decode_rec_;
    LatencyRecorder letterbox_rec_;
    LatencyRecorder infer_rec_;
    LatencyRecorder nms_rec_;
    LatencyRecorder overlay_rec_;
    LatencyRecorder encode_rec_;
    LatencyRecorder e2e_rec_;
};

}  // namespace edge_vision
