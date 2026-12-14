#include "edge_vision/ring_buffer.hpp"
#include "test_common.hpp"

#include <chrono>
#include <stdexcept>
#include <thread>

int main() {
    using edge_vision::BoundedDropOldestQueue;

    bool threw = false;
    try {
        BoundedDropOldestQueue<int> bad(0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    EV_ASSERT_TRUE(threw);

    BoundedDropOldestQueue<int> q(2);
    bool evicted = false;
    EV_ASSERT_TRUE(q.push(1, &evicted));
    EV_ASSERT_TRUE(!evicted);
    EV_ASSERT_TRUE(q.push(2, &evicted));
    EV_ASSERT_TRUE(!evicted);
    EV_ASSERT_TRUE(q.push(3, &evicted));
    EV_ASSERT_TRUE(evicted);

    EV_ASSERT_EQ(q.pushed_count(), 3ULL);
    EV_ASSERT_EQ(q.dropped_count(), 1ULL);
    EV_ASSERT_EQ(q.size(), static_cast<std::size_t>(2));

    int v = 0;
    EV_ASSERT_TRUE(q.try_pop(v));
    EV_ASSERT_EQ(v, 2);
    EV_ASSERT_TRUE(q.try_pop(v));
    EV_ASSERT_EQ(v, 3);
    EV_ASSERT_TRUE(!q.try_pop(v));

    // pop_for wakes immediately when closed
    std::thread closer([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        q.close();
    });
    const auto t0 = std::chrono::steady_clock::now();
    EV_ASSERT_TRUE(!q.pop_for(std::chrono::milliseconds(500), v));
    const auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    EV_ASSERT_TRUE(dt < 200);
    closer.join();

    EV_ASSERT_TRUE(!q.push(4));
    q.reset();
    EV_ASSERT_TRUE(q.push(42));
    EV_ASSERT_TRUE(q.try_pop(v));
    EV_ASSERT_EQ(v, 42);
    return 0;
}
