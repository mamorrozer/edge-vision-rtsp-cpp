#pragma once

#include "edge_vision/types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>

namespace edge_vision {

enum class SourceState {
    Disconnected,
    Connecting,
    Streaming,
    Reconnecting,
    Stopped
};

struct RtpJitterStats {
    uint64_t packets_received = 0;
    uint64_t packets_lost = 0;
    uint32_t last_seq = 0;
    double jitter_ms = 0.0;
};

bool is_valid_rtsp_uri(std::string_view uri);
uint32_t compute_backoff_ms(uint32_t attempt, const RtspReconnectPolicy& policy);

class IRtspFrameSource {
public:
    virtual ~IRtspFrameSource() = default;
    virtual void prepare_start() {}
    virtual bool connect() = 0;
    virtual void disconnect() = 0;
    virtual void request_abort() = 0;
    virtual bool read_frame(Frame& out) = 0;
    virtual SourceState state() const = 0;
    virtual RtpJitterStats stats() const = 0;
    virtual int64_t last_decode_us() const noexcept { return 0; }
};

class IRtspFrameSink {
public:
    virtual ~IRtspFrameSink() = default;
    virtual void prepare_start() {}
    virtual bool open(int width, int height, int fps) = 0;
    virtual bool write_frame(const Frame& frame) = 0;
    virtual void close() = 0;
    virtual void request_abort() = 0;
    virtual int64_t last_encode_us() const noexcept { return 0; }
};

class SyntheticRtspSource final : public IRtspFrameSource {
public:
    SyntheticRtspSource(std::string uri,
                        std::string stream_id,
                        int width = 320,
                        int height = 240,
                        uint32_t frame_interval_ms = 5,
                        uint64_t max_frames = 0);

    void prepare_start() override;
    bool connect() override;
    void disconnect() override;
    void request_abort() override;
    bool read_frame(Frame& out) override;
    SourceState state() const override;
    RtpJitterStats stats() const override;

    // Fault injection helpers
    void inject_disconnect_at_frame(uint64_t frame_idx);
    void inject_disconnects_at_frames(std::initializer_list<uint64_t> frame_indices);
    void inject_outage(uint64_t start_frame_idx, uint32_t failed_connect_attempts);
    void set_stall_ms(uint32_t stall_ms);

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::string uri_;
    std::string stream_id_;
    int width_;
    int height_;
    uint32_t frame_interval_ms_;
    uint64_t max_frames_;
    uint64_t next_frame_id_ = 0;
    std::set<uint64_t> fault_frames_;
    std::set<uint64_t> triggered_faults_;
    std::optional<uint64_t> outage_start_frame_;
    uint32_t remaining_failed_connects_ = 0;
    bool outage_active_ = false;
    uint32_t stall_ms_ = 0;
    std::atomic<bool> abort_requested_{false};
    SourceState state_ = SourceState::Disconnected;
    RtpJitterStats stats_{};
};

}  // namespace edge_vision
