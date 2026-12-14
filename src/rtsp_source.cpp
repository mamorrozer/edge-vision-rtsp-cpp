#include "edge_vision/rtsp_source.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string_view>
#include <utility>

namespace edge_vision {
namespace {

constexpr std::size_t kMaxFrameDimension = 16384;

bool starts_with_ci(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) {
        return false;
    }
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        const unsigned char a = static_cast<unsigned char>(s[i]);
        const unsigned char b = static_cast<unsigned char>(prefix[i]);
        if (std::tolower(a) != std::tolower(b)) {
            return false;
        }
    }
    return true;
}

bool is_valid_port(std::string_view port_str) {
    if (port_str.empty()) {
        return false;
    }
    uint32_t port = 0;
    for (const char ch : port_str) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        port = port * 10U + static_cast<uint32_t>(ch - '0');
        if (port > 65535U) {
            return false;
        }
    }
    return port >= 1U;
}

bool is_valid_dimensions(int width, int height) {
    if (width <= 0 || height <= 0) {
        return false;
    }
    const std::size_t w = static_cast<std::size_t>(width);
    const std::size_t h = static_cast<std::size_t>(height);
    return w <= kMaxFrameDimension && h <= kMaxFrameDimension;
}

}  // namespace

bool is_valid_rtsp_uri(std::string_view uri) {
    if (uri.empty()) {
        return false;
    }
    for (const char ch : uri) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        if (uc <= 0x20U || uc == 0x7FU) {
            return false;
        }
    }

    constexpr std::string_view kRtspScheme = "rtsp://";
    constexpr std::string_view kRtspsScheme = "rtsps://";

    std::size_t scheme_len = 0;
    if (starts_with_ci(uri, kRtspsScheme)) {
        scheme_len = kRtspsScheme.size();
    } else if (starts_with_ci(uri, kRtspScheme)) {
        scheme_len = kRtspScheme.size();
    } else {
        return false;
    }

    const std::string_view rest = uri.substr(scheme_len);
    if (rest.empty()) {
        return false;
    }

    const std::size_t authority_end = rest.find_first_of("/?#");
    const std::string_view authority =
        (authority_end == std::string_view::npos) ? rest : rest.substr(0, authority_end);
    if (authority.empty()) {
        return false;
    }

    const std::size_t at_pos = authority.rfind('@');
    if (at_pos == 0) {
        return false;
    }
    const std::string_view hostport =
        (at_pos == std::string_view::npos) ? authority : authority.substr(at_pos + 1);
    if (hostport.empty()) {
        return false;
    }

    if (hostport.front() == '[') {
        const std::size_t close_bracket = hostport.find(']');
        if (close_bracket == std::string_view::npos || close_bracket <= 1) {
            return false;
        }
        const std::string_view after_bracket = hostport.substr(close_bracket + 1);
        if (!after_bracket.empty()) {
            if (after_bracket.front() != ':' || !is_valid_port(after_bracket.substr(1))) {
                return false;
            }
        }
        return true;
    }

    if (hostport.find('[') != std::string_view::npos ||
        hostport.find(']') != std::string_view::npos) {
        return false;
    }

    const std::size_t colon_pos = hostport.find(':');
    if (colon_pos == std::string_view::npos) {
        return true;
    }
    if (colon_pos == 0) {
        return false;
    }
    return is_valid_port(hostport.substr(colon_pos + 1));
}

uint32_t compute_backoff_ms(uint32_t attempt, const RtspReconnectPolicy& policy) {
    if (policy.initial_backoff_ms == 0 || policy.max_backoff_ms == 0) {
        return 0;
    }

    uint64_t backoff = policy.initial_backoff_ms;
    const uint64_t cap = policy.max_backoff_ms;
    if (backoff >= cap) {
        return policy.max_backoff_ms;
    }

    for (uint32_t i = 0; i < attempt; ++i) {
        if (backoff >= cap) {
            return policy.max_backoff_ms;
        }
        backoff *= 2ULL;
    }
    return static_cast<uint32_t>(std::min(backoff, cap));
}

SyntheticRtspSource::SyntheticRtspSource(std::string uri,
                                         std::string stream_id,
                                         int width,
                                         int height,
                                         uint32_t frame_interval_ms,
                                         uint64_t max_frames)
    : uri_(std::move(uri)),
      stream_id_(std::move(stream_id)),
      width_(width),
      height_(height),
      frame_interval_ms_(frame_interval_ms),
      max_frames_(max_frames) {}

void SyntheticRtspSource::prepare_start() {
    std::lock_guard<std::mutex> lock(mu_);
    abort_requested_.store(false);
    if (state_ == SourceState::Stopped) {
        state_ = SourceState::Disconnected;
    }
}

bool SyntheticRtspSource::connect() {
    std::lock_guard<std::mutex> lock(mu_);
    if (abort_requested_.load() || state_ == SourceState::Stopped) {
        return false;
    }
    if (!is_valid_rtsp_uri(uri_) || !is_valid_dimensions(width_, height_)) {
        state_ = SourceState::Disconnected;
        return false;
    }
    if (outage_active_ && remaining_failed_connects_ > 0) {
        --remaining_failed_connects_;
        state_ = SourceState::Reconnecting;
        return false;
    }

    state_ = SourceState::Connecting;
    state_ = SourceState::Streaming;
    return true;
}

void SyntheticRtspSource::disconnect() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        abort_requested_.store(true);
        if (state_ != SourceState::Stopped) {
            state_ = SourceState::Disconnected;
        }
    }
    cv_.notify_all();
}

void SyntheticRtspSource::request_abort() {
    abort_requested_.store(true);
    cv_.notify_all();
}

bool SyntheticRtspSource::read_frame(Frame& out) {
    std::unique_lock<std::mutex> lock(mu_);
    if (abort_requested_.load() || state_ != SourceState::Streaming) {
        return false;
    }

    if (max_frames_ > 0 && next_frame_id_ >= max_frames_) {
        state_ = SourceState::Stopped;
        return false;
    }

    if (outage_start_frame_.has_value() && next_frame_id_ == *outage_start_frame_) {
        outage_start_frame_.reset();
        outage_active_ = true;
        state_ = SourceState::Reconnecting;
        return false;
    }

    if (fault_frames_.count(next_frame_id_) > 0 &&
        triggered_faults_.count(next_frame_id_) == 0) {
        triggered_faults_.insert(next_frame_id_);
        state_ = SourceState::Reconnecting;
        return false;
    }

    const uint32_t wait_ms = stall_ms_ > 0 ? stall_ms_ : frame_interval_ms_;
    if (wait_ms > 0) {
        cv_.wait_for(lock, std::chrono::milliseconds(wait_ms), [this]() {
            return abort_requested_.load() || state_ != SourceState::Streaming;
        });
        if (abort_requested_.load() || state_ != SourceState::Streaming) {
            return false;
        }
        if (max_frames_ > 0 && next_frame_id_ >= max_frames_) {
            state_ = SourceState::Stopped;
            return false;
        }
    }

    if (!is_valid_dimensions(width_, height_)) {
        state_ = SourceState::Disconnected;
        return false;
    }

    const std::size_t w = static_cast<std::size_t>(width_);
    const std::size_t h = static_cast<std::size_t>(height_);
    const std::size_t stride_sz = w * 3U;
    if (stride_sz > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        state_ = SourceState::Disconnected;
        return false;
    }
    const int stride = static_cast<int>(stride_sz);
    const std::size_t total_bytes = stride_sz * h;

    out.frame_id = next_frame_id_;
    out.stream_id = stream_id_;
    const int64_t step_ms = static_cast<int64_t>(std::max<uint32_t>(frame_interval_ms_, 1U));
    out.pts_us = static_cast<int64_t>(next_frame_id_) * step_ms * 1000LL;
    out.width = width_;
    out.height = height_;
    out.stride = stride;
    out.format = PixelFormat::RGB888;
    out.data.assign(total_bytes, 16U);

    const int box_w = std::min(width_, std::max(8, width_ / 6));
    const int box_h = std::min(height_, std::max(8, height_ / 6));
    const int travel_x = std::max(1, width_ - box_w);
    const int box_x = static_cast<int>((next_frame_id_ * 7ULL) % static_cast<uint64_t>(travel_x));
    const int box_y = std::max(0, (height_ - box_h) / 2);

    for (int y = box_y; y < box_y + box_h; ++y) {
        const std::size_t row_offset = static_cast<std::size_t>(y) * stride_sz;
        for (int x = box_x; x < box_x + box_w; ++x) {
            const std::size_t pixel_offset =
                row_offset + static_cast<std::size_t>(x) * 3U;
            out.data[pixel_offset] = 245U;
            out.data[pixel_offset + 1U] = 245U;
            out.data[pixel_offset + 2U] = 245U;
        }
    }

    ++next_frame_id_;
    ++stats_.packets_received;
    stats_.last_seq = static_cast<uint32_t>(stats_.packets_received);
    return true;
}

SourceState SyntheticRtspSource::state() const {
    std::lock_guard<std::mutex> lock(mu_);
    return state_;
}

RtpJitterStats SyntheticRtspSource::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

void SyntheticRtspSource::inject_disconnect_at_frame(uint64_t frame_idx) {
    std::lock_guard<std::mutex> lock(mu_);
    fault_frames_.insert(frame_idx);
    triggered_faults_.erase(frame_idx);
}

void SyntheticRtspSource::inject_disconnects_at_frames(std::initializer_list<uint64_t> frame_indices) {
    std::lock_guard<std::mutex> lock(mu_);
    for (uint64_t idx : frame_indices) {
        fault_frames_.insert(idx);
        triggered_faults_.erase(idx);
    }
}

void SyntheticRtspSource::inject_outage(uint64_t start_frame_idx, uint32_t failed_connect_attempts) {
    std::lock_guard<std::mutex> lock(mu_);
    outage_start_frame_ = start_frame_idx;
    remaining_failed_connects_ = failed_connect_attempts;
    outage_active_ = false;
}

void SyntheticRtspSource::set_stall_ms(uint32_t stall_ms) {
    std::lock_guard<std::mutex> lock(mu_);
    stall_ms_ = stall_ms;
}

}  // namespace edge_vision
