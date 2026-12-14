#pragma once

#include "edge_vision/rtsp_source.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

namespace edge_vision {

struct FfmpegSourceConfig {
    std::string uri;
    std::string stream_id = "rtsp_in";
    uint32_t connect_timeout_ms = 2000;
    uint32_t read_timeout_ms = 2000;
    bool tcp_transport = true;
};

class FfmpegRtspSource final : public IRtspFrameSource {
public:
    explicit FfmpegRtspSource(FfmpegSourceConfig config);
    ~FfmpegRtspSource() override;

    FfmpegRtspSource(const FfmpegRtspSource&) = delete;
    FfmpegRtspSource& operator=(const FfmpegRtspSource&) = delete;

    void prepare_start() override;
    bool connect() override;
    void disconnect() override;
    void request_abort() override;
    bool read_frame(Frame& out) override;
    SourceState state() const override;
    RtpJitterStats stats() const override;
    int64_t last_decode_us() const noexcept override;

    int width() const noexcept;
    int height() const noexcept;
    double fps() const noexcept;

private:
    struct Impl;
    FfmpegSourceConfig config_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace edge_vision
