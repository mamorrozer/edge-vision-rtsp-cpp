#pragma once

#include "edge_vision/types.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace edge_vision {

class LatencyRecorder {
public:
    explicit LatencyRecorder(std::size_t max_samples = 4096);

    void record(int64_t latency_us);
    void reset();
    StageLatencyStats summary() const;

private:
    std::size_t max_samples_;
    mutable std::mutex mu_;
    uint64_t total_samples_ = 0;
    int64_t sum_us_ = 0;
    int64_t max_us_ = 0;
    std::vector<int64_t> ring_;
    std::size_t write_idx_ = 0;
};

uint64_t read_process_peak_rss_kb();
const char* to_string(PipelineState state) noexcept;
const char* to_string(AlertType type) noexcept;

}  // namespace edge_vision
