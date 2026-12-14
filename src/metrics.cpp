#include "edge_vision/metrics.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>

#if defined(__linux__) || defined(__unix__)
#include <sys/resource.h>
#endif

namespace edge_vision {

LatencyRecorder::LatencyRecorder(std::size_t max_samples)
    : max_samples_(std::max<std::size_t>(1, max_samples)) {
    ring_.reserve(std::min<std::size_t>(max_samples_, 4096));
}

void LatencyRecorder::record(int64_t latency_us) {
    const int64_t clamped = std::max<int64_t>(0, latency_us);
    std::lock_guard<std::mutex> lock(mu_);
    ++total_samples_;
    sum_us_ += clamped;
    if (clamped > max_us_) {
        max_us_ = clamped;
    }
    if (ring_.size() < max_samples_) {
        ring_.push_back(clamped);
    } else {
        ring_[write_idx_] = clamped;
        write_idx_ = (write_idx_ + 1) % max_samples_;
    }
}

void LatencyRecorder::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    total_samples_ = 0;
    sum_us_ = 0;
    max_us_ = 0;
    ring_.clear();
    write_idx_ = 0;
}

StageLatencyStats LatencyRecorder::summary() const {
    StageLatencyStats stats{};
    std::vector<int64_t> sorted;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (total_samples_ == 0 || ring_.empty()) {
            return stats;
        }
        stats.samples = total_samples_;
        stats.avg_us = static_cast<double>(sum_us_) / static_cast<double>(total_samples_);
        stats.max_us = max_us_;
        sorted = ring_;
    }

    std::sort(sorted.begin(), sorted.end());
    auto pct = [&sorted](double q) -> int64_t {
        const std::size_t n = sorted.size();
        const std::size_t idx = static_cast<std::size_t>(q * static_cast<double>(n - 1));
        return sorted[std::min(idx, n - 1)];
    };
    stats.p50_us = pct(0.50);
    stats.p95_us = pct(0.95);
    stats.p99_us = pct(0.99);
    return stats;
}

uint64_t read_process_peak_rss_kb() {
#if defined(__linux__)
    std::ifstream status_file("/proc/self/status");
    std::string line;
    while (std::getline(status_file, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            uint64_t kb = 0;
            if (iss >> kb) {
                return kb;
            }
        }
    }
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        return static_cast<uint64_t>(ru.ru_maxrss);
    }
#elif defined(__unix__)
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        return static_cast<uint64_t>(ru.ru_maxrss);
    }
#endif
    return 0;
}

const char* to_string(PipelineState state) noexcept {
    switch (state) {
        case PipelineState::Idle:
            return "Idle";
        case PipelineState::Running:
            return "Running";
        case PipelineState::Reconnecting:
            return "Reconnecting";
        case PipelineState::Stopping:
            return "Stopping";
        case PipelineState::Stopped:
            return "Stopped";
        case PipelineState::FailedPermanent:
            return "FailedPermanent";
    }
    return "Unknown";
}

const char* to_string(AlertType type) noexcept {
    switch (type) {
        case AlertType::ReconnectAttempt:
            return "ReconnectAttempt";
        case AlertType::ReconnectRecovered:
            return "ReconnectRecovered";
        case AlertType::PermanentFailure:
            return "PermanentFailure";
    }
    return "Unknown";
}

}  // namespace edge_vision
