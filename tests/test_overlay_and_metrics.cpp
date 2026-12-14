#include "edge_vision/metrics.hpp"
#include "edge_vision/overlay.hpp"
#include "test_common.hpp"

int main() {
    using namespace edge_vision;

    LatencyRecorder rec(16);
    for (int i = 1; i <= 10; ++i) {
        rec.record(i * 100);
    }
    const auto st = rec.summary();
    EV_ASSERT_EQ(st.samples, 10ULL);
    EV_ASSERT_EQ(st.max_us, 1000LL);
    EV_ASSERT_NEAR(st.avg_us, 550.0, 1e-6);
    EV_ASSERT_TRUE(st.p50_us >= 500 && st.p50_us <= 600);
    EV_ASSERT_TRUE(st.p95_us >= 900);

    const uint64_t rss_kb = read_process_peak_rss_kb();
    EV_ASSERT_TRUE(rss_kb > 0);

    Frame frame;
    frame.width = 160;
    frame.height = 120;
    frame.stride = 160 * 3;
    frame.format = PixelFormat::RGB888;
    frame.data.assign(static_cast<std::size_t>(frame.stride) * frame.height, 20);

    std::vector<Detection> dets;
    dets.push_back({0, "steel_ball", 0.91f, {0.2f, 0.25f, 0.3f, 0.3f}});
    dets.push_back({0, "oob", 0.50f, {-0.5f, -0.5f, 2.0f, 2.0f}});  // stress bounds check

    HudOverlayOptions opt;
    opt.fps = 24.5f;
    opt.e2e_latency_us = 12340;
    draw_detections_hud(frame, dets, opt);

    // Verify HUD banner modified top-left pixels without OOB
    EV_ASSERT_TRUE(frame.data[0] != 20 || frame.data[1] != 20 || frame.data[2] != 20);
    return 0;
}
