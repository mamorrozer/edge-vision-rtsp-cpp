#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace edge_vision {

enum class PixelFormat {
    NV12,
    RGB888,
    BGR888
};

struct Frame {
    uint64_t frame_id = 0;
    std::string stream_id;
    int64_t pts_us = 0;
    int width = 0;
    int height = 0;
    int stride = 0;
    PixelFormat format = PixelFormat::RGB888;
    std::vector<uint8_t> data;

    bool is_valid() const noexcept {
        return width > 0 && height > 0 && stride >= width && !data.empty();
    }
};

struct BoundingBox {
    float x = 0.0f;       // Normalized top-left X in [0.0, 1.0]
    float y = 0.0f;       // Normalized top-left Y in [0.0, 1.0]
    float width = 0.0f;   // Normalized width in [0.0, 1.0]
    float height = 0.0f;  // Normalized height in [0.0, 1.0]

    float area() const noexcept {
        return (width > 0.0f && height > 0.0f) ? (width * height) : 0.0f;
    }
};

struct Detection {
    int class_id = 0;
    std::string label;
    float confidence = 0.0f;
    BoundingBox box;
};

struct StageTimingUs {
    int64_t decode_us = 0;
    int64_t letterbox_us = 0;
    int64_t infer_us = 0;
    int64_t nms_us = 0;
    int64_t overlay_us = 0;
    int64_t encode_us = 0;
    int64_t e2e_us = 0;
};

struct InferResult {
    std::vector<Detection> detections;
    StageTimingUs timing{};
};

struct FrameDetections {
    uint64_t frame_id = 0;
    int64_t pts_us = 0;
    int64_t infer_latency_us = 0;
    StageTimingUs stage_timing{};
    std::vector<Detection> detections;
};

struct RtspReconnectPolicy {
    uint32_t initial_backoff_ms = 100;
    uint32_t max_backoff_ms = 2000;
    uint32_t max_consecutive_failures = 5;
};

enum class PipelineState {
    Idle,
    Running,
    Reconnecting,
    Stopping,
    Stopped,
    FailedPermanent
};

enum class AlertType {
    ReconnectAttempt,
    ReconnectRecovered,
    PermanentFailure
};

struct AlertEvent {
    AlertType type = AlertType::ReconnectAttempt;
    std::string message;
    uint64_t reconnect_count = 0;
    uint32_t consecutive_failures = 0;
    int64_t timestamp_us = 0;
};

struct PipelineConfig {
    std::size_t queue_capacity = 2;
    std::size_t sink_queue_capacity = 2;
    int model_input_width = 320;
    int model_input_height = 320;
    float conf_threshold = 0.25f;
    float nms_iou_threshold = 0.45f;
    uint32_t pop_timeout_ms = 50;
    uint32_t connect_timeout_ms = 2000;
    uint32_t read_timeout_ms = 2000;
    RtspReconnectPolicy reconnect_policy{};
};

struct StageLatencyStats {
    uint64_t samples = 0;
    double avg_us = 0.0;
    int64_t p50_us = 0;
    int64_t p95_us = 0;
    int64_t p99_us = 0;
    int64_t max_us = 0;
};

struct PipelineMetrics {
    uint64_t frames_captured = 0;      // Total frames pushed into ingest_queue
    uint64_t frames_dropped = 0;       // Total frames evicted by ingest_queue (drop-oldest)
    uint64_t frames_inferred = 0;
    uint64_t frames_encoded = 0;
    uint64_t sink_frames_dropped = 0;  // Total frames evicted by sink_queue
    uint64_t detections_total = 0;
    uint64_t reconnect_count = 0;
    bool permanent_failure = false;
    PipelineState state = PipelineState::Idle;
    std::string last_error;
    double drop_rate = 0.0;
    double avg_infer_latency_us = 0.0;
    int64_t max_infer_latency_us = 0;
    int64_t last_stop_latency_us = 0;
    uint64_t peak_rss_kb = 0;

    StageLatencyStats decode_stats{};
    StageLatencyStats letterbox_stats{};
    StageLatencyStats infer_stats{};
    StageLatencyStats nms_stats{};
    StageLatencyStats overlay_stats{};
    StageLatencyStats encode_stats{};
    StageLatencyStats e2e_stats{};
};

}  // namespace edge_vision
