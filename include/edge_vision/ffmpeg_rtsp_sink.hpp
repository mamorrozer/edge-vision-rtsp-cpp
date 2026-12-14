#pragma once

#include "edge_vision/rtsp_source.hpp"

#include <memory>
#include <string>

namespace edge_vision {

struct FfmpegSinkConfig {
    std::string uri;
    uint32_t open_timeout_ms = 3000;
    uint32_t write_timeout_ms = 2000;
    int bitrate_kbps = 1200;
    bool tcp_transport = true;
};

class FfmpegRtspSink final : public IRtspFrameSink {
public:
    explicit FfmpegRtspSink(FfmpegSinkConfig config);
    ~FfmpegRtspSink() override;

    FfmpegRtspSink(const FfmpegRtspSink&) = delete;
    FfmpegRtspSink& operator=(const FfmpegRtspSink&) = delete;

    void prepare_start() override;
    bool open(int width, int height, int fps) override;
    bool write_frame(const Frame& frame) override;
    void close() override;
    void request_abort() override;
    int64_t last_encode_us() const noexcept override;

private:
    struct Impl;
    FfmpegSinkConfig config_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace edge_vision
