#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace edge_vision {

// Thread-safe bounded queue that drops the oldest item when full.
// Keeps edge-vision inference latency bounded without blocking ingest.
template <typename T>
class BoundedDropOldestQueue {
public:
    explicit BoundedDropOldestQueue(std::size_t capacity)
        : capacity_(capacity) {
        if (capacity_ == 0) {
            throw std::invalid_argument("BoundedDropOldestQueue capacity must be > 0");
        }
    }

    BoundedDropOldestQueue(const BoundedDropOldestQueue&) = delete;
    BoundedDropOldestQueue& operator=(const BoundedDropOldestQueue&) = delete;

    bool push(T item, bool* evicted_out = nullptr) {
        std::lock_guard<std::mutex> lock(mu_);
        if (evicted_out) {
            *evicted_out = false;
        }
        if (closed_) {
            return false;
        }
        if (queue_.size() >= capacity_) {
            queue_.pop_front();
            ++dropped_count_;
            if (evicted_out) {
                *evicted_out = true;
            }
        }
        queue_.push_back(std::move(item));
        ++pushed_count_;
        cv_.notify_one();
        return true;
    }

    bool try_pop(T& out) {
        std::lock_guard<std::mutex> lock(mu_);
        if (queue_.empty()) {
            return false;
        }
        out = std::move(queue_.front());
        queue_.pop_front();
        return true;
    }

    bool pop_for(std::chrono::milliseconds timeout, T& out) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait_for(lock, timeout, [this]() {
            return closed_ || !queue_.empty();
        });
        if (queue_.empty()) {
            return false;
        }
        out = std::move(queue_.front());
        queue_.pop_front();
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lock(mu_);
        closed_ = true;
        cv_.notify_all();
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mu_);
        queue_.clear();
        closed_ = false;
        pushed_count_ = 0;
        dropped_count_ = 0;
    }

    bool is_closed() const {
        std::lock_guard<std::mutex> lock(mu_);
        return closed_;
    }

    std::size_t size() const {
        std::lock_guard<std::mutex> lock(mu_);
        return queue_.size();
    }

    std::size_t capacity() const noexcept {
        return capacity_;
    }

    uint64_t pushed_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return pushed_count_;
    }

    uint64_t dropped_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return dropped_count_;
    }

private:
    std::size_t capacity_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<T> queue_;
    bool closed_ = false;
    uint64_t pushed_count_ = 0;
    uint64_t dropped_count_ = 0;
};

}  // namespace edge_vision
