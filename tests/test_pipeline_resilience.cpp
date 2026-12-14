#include "edge_vision/ffmpeg_rtsp_source.hpp"
#include "edge_vision/pipeline.hpp"
#include "edge_vision/rtsp_source.hpp"
#include "test_common.hpp"

#include <atomic>
#include <chrono>
#include <memory>
#include <thread>
#include <vector>

using namespace edge_vision;

namespace {

void test_uri_and_backoff() {
    EV_ASSERT_TRUE(is_valid_rtsp_uri("rtsp://127.0.0.1:18554/input"));
    EV_ASSERT_TRUE(is_valid_rtsp_uri("rtsps://user:pass@[::1]:8554/stream"));
    EV_ASSERT_TRUE(!is_valid_rtsp_uri("http://127.0.0.1/stream"));
    EV_ASSERT_TRUE(!is_valid_rtsp_uri("rtsp://127.0.0.1:99999/stream"));

    RtspReconnectPolicy pol;
    pol.initial_backoff_ms = 20;
    pol.max_backoff_ms = 100;
    EV_ASSERT_EQ(compute_backoff_ms(0, pol), 20U);
    EV_ASSERT_EQ(compute_backoff_ms(1, pol), 40U);
    EV_ASSERT_EQ(compute_backoff_ms(2, pol), 80U);
    EV_ASSERT_EQ(compute_backoff_ms(3, pol), 100U);
    EV_ASSERT_EQ(compute_backoff_ms(10, pol), 100U);
}

void test_multi_fault_reconnect() {
    auto src = std::make_shared<SyntheticRtspSource>("rtsp://127.0.0.1:8554/test", "cam0", 160, 120, 2, 30);
    src->inject_disconnects_at_frames({5, 12, 20});
    auto backend = std::make_shared<MockEdgeDetector>(320, 320, 0.25f, 0.45f, 0);

    PipelineConfig cfg;
    cfg.queue_capacity = 2;
    cfg.reconnect_policy.initial_backoff_ms = 5;
    cfg.reconnect_policy.max_backoff_ms = 20;
    cfg.reconnect_policy.max_consecutive_failures = 3;

    std::atomic<int> recovered_alerts{0};
    VisionPipeline pipe(src, backend, cfg, nullptr, nullptr, [&](const AlertEvent& ev) {
        if (ev.type == AlertType::ReconnectRecovered) {
            ++recovered_alerts;
        }
    });
    EV_ASSERT_TRUE(pipe.start());
    for (int i = 0; i < 200 && pipe.is_running(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    pipe.stop();
    const auto m = pipe.metrics();
    EV_ASSERT_EQ(m.reconnect_count, 3ULL);
    EV_ASSERT_EQ(recovered_alerts.load(), 3);
    EV_ASSERT_TRUE(!m.permanent_failure);
    EV_ASSERT_EQ(m.frames_inferred, 30ULL);
}

void test_permanent_failure_policy() {
    auto src = std::make_shared<SyntheticRtspSource>("rtsp://127.0.0.1:8554/outage", "cam1", 160, 120, 2, 100);
    src->inject_outage(4, 10);  // fail 10 consecutive connects > max_consecutive_failures=3
    auto backend = std::make_shared<MockEdgeDetector>(320, 320, 0.25f, 0.45f, 0);

    PipelineConfig cfg;
    cfg.reconnect_policy.initial_backoff_ms = 5;
    cfg.reconnect_policy.max_backoff_ms = 15;
    cfg.reconnect_policy.max_consecutive_failures = 3;

    std::atomic<int> perm_alerts{0};
    VisionPipeline pipe(src, backend, cfg, nullptr, nullptr, [&](const AlertEvent& ev) {
        if (ev.type == AlertType::PermanentFailure) {
            ++perm_alerts;
        }
    });
    EV_ASSERT_TRUE(pipe.start());
    for (int i = 0; i < 200 && pipe.is_running(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const auto m_before_stop = pipe.metrics();
    EV_ASSERT_TRUE(!pipe.is_running());
    EV_ASSERT_TRUE(m_before_stop.permanent_failure);
    EV_ASSERT_EQ(m_before_stop.state, PipelineState::FailedPermanent);
    EV_ASSERT_EQ(perm_alerts.load(), 1);
    pipe.stop();
}

void test_backpressure_drop_oldest() {
    auto src = std::make_shared<SyntheticRtspSource>("rtsp://127.0.0.1:8554/fast", "cam2", 160, 120, 1, 40);
    auto backend = std::make_shared<MockEdgeDetector>(320, 320, 0.25f, 0.45f, 15);

    PipelineConfig cfg;
    cfg.queue_capacity = 2;
    VisionPipeline pipe(src, backend, cfg);
    EV_ASSERT_TRUE(pipe.start());
    for (int i = 0; i < 200 && pipe.is_running(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    pipe.stop();
    const auto m = pipe.metrics();
    EV_ASSERT_TRUE(m.frames_captured >= 35);
    EV_ASSERT_TRUE(m.frames_dropped > 0);
    EV_ASSERT_TRUE(m.frames_inferred < m.frames_captured);
}

void test_worst_case_stop_latency_gate() {
    // 1. Stalled source (5000ms) must abort immediately on stop() (<150ms)
    {
        auto src = std::make_shared<SyntheticRtspSource>("rtsp://127.0.0.1:8554/stall", "cam3", 160, 120, 2, 0);
        src->set_stall_ms(5000);
        auto backend = std::make_shared<MockEdgeDetector>(320, 320, 0.25f, 0.45f, 0);
        VisionPipeline pipe(src, backend);
        EV_ASSERT_TRUE(pipe.start());
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        const auto t0 = std::chrono::steady_clock::now();
        pipe.stop();
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        EV_ASSERT_TRUE(dt_ms < 150);
        EV_ASSERT_TRUE(pipe.metrics().last_stop_latency_us < 150000);
    }

    // 2. Slow backend (60ms) + slow callback (30ms) must join cleanly (<250ms)
    {
        auto src = std::make_shared<SyntheticRtspSource>("rtsp://127.0.0.1:8554/slow", "cam4", 160, 120, 2, 0);
        auto backend = std::make_shared<MockEdgeDetector>(320, 320, 0.25f, 0.45f, 60);
        VisionPipeline pipe(src, backend, {}, [](const FrameDetections&) {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
        });
        EV_ASSERT_TRUE(pipe.start());
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        const auto t0 = std::chrono::steady_clock::now();
        pipe.stop();
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        EV_ASSERT_TRUE(dt_ms < 250);
    }

#ifdef EDGE_VISION_HAVE_FFMPEG
    // 3. Real FFmpeg connect abort on unused local port
    {
        FfmpegSourceConfig scfg;
        scfg.uri = "rtsp://127.0.0.1:19999/dead";
        scfg.connect_timeout_ms = 3000;
        FfmpegRtspSource ff_src(scfg);
        std::thread aborter([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            ff_src.request_abort();
        });
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = ff_src.connect();
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        aborter.join();
        EV_ASSERT_TRUE(!ok);
        EV_ASSERT_TRUE(dt_ms < 500);
    }
#endif
}

void test_restart_idempotent_stop_and_callback_stop() {
    // 1. stop() from Idle + start() -> stop() -> start() -> stop() + idempotent second stop()
    {
        auto src = std::make_shared<SyntheticRtspSource>("rtsp://127.0.0.1:8554/restart", "cam5", 160, 120, 2, 0);
        auto backend = std::make_shared<MockEdgeDetector>(320, 320, 0.25f, 0.45f, 0);
        VisionPipeline pipe(src, backend);

        pipe.stop();  // from Idle: must not block future start()
        EV_ASSERT_TRUE(pipe.start());
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        pipe.stop();
        const int64_t first_stop_us = pipe.metrics().last_stop_latency_us;
        EV_ASSERT_TRUE(first_stop_us > 0);

        // Idempotent second stop() must not clobber last_stop_latency_us
        pipe.stop();
        EV_ASSERT_EQ(pipe.metrics().last_stop_latency_us, first_stop_us);

        // Restartable after stop()
        EV_ASSERT_TRUE(pipe.start());
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        pipe.stop();
        EV_ASSERT_EQ(pipe.metrics().state, PipelineState::Stopped);
    }

    // 2. Natural SourceState::Stopped transitions state to Stopped
    {
        auto src = std::make_shared<SyntheticRtspSource>("rtsp://127.0.0.1:8554/eof", "cam6", 160, 120, 2, 5);
        auto backend = std::make_shared<MockEdgeDetector>(320, 320, 0.25f, 0.45f, 0);
        VisionPipeline pipe(src, backend);
        EV_ASSERT_TRUE(pipe.start());
        for (int i = 0; i < 200 && pipe.is_running(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        EV_ASSERT_TRUE(!pipe.is_running());
        EV_ASSERT_EQ(pipe.metrics().state, PipelineState::Stopped);
        pipe.stop();
    }

    // 3. stop() called from DetectionCallback must not deadlock or detach UAF
    {
        auto src = std::make_shared<SyntheticRtspSource>("rtsp://127.0.0.1:8554/cbstop", "cam7", 160, 120, 2, 0);
        auto backend = std::make_shared<MockEdgeDetector>(320, 320, 0.25f, 0.45f, 0);
        VisionPipeline* pipe_ptr = nullptr;
        std::atomic<int> cb_count{0};
        VisionPipeline pipe(src, backend, {}, [&](const FrameDetections&) {
            if (++cb_count == 2 && pipe_ptr) {
                pipe_ptr->stop();
            }
        });
        pipe_ptr = &pipe;
        EV_ASSERT_TRUE(pipe.start());
        for (int i = 0; i < 200 && pipe.is_running(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        pipe.stop();
        EV_ASSERT_TRUE(cb_count.load() >= 2);
        EV_ASSERT_EQ(pipe.metrics().state, PipelineState::Stopped);
    }

    // 4. has_valid_frame_buffer rejects undersized RGB888 frames
    {
        Frame bad_stride;
        bad_stride.width = 64;
        bad_stride.height = 64;
        bad_stride.stride = 64;  // invalid for RGB888 (needs >= 192)
        bad_stride.format = PixelFormat::RGB888;
        bad_stride.data.assign(64u * 64u, 0u);
        EV_ASSERT_TRUE(!has_valid_frame_buffer(bad_stride));

        Frame bad_size;
        bad_size.width = 64;
        bad_size.height = 64;
        bad_size.stride = 64 * 3;
        bad_size.format = PixelFormat::RGB888;
        bad_size.data.assign(100u, 0u);
        EV_ASSERT_TRUE(!has_valid_frame_buffer(bad_size));
    }
}

}  // namespace

int main() {
    test_uri_and_backoff();
    test_multi_fault_reconnect();
    test_permanent_failure_policy();
    test_backpressure_drop_oldest();
    test_worst_case_stop_latency_gate();
    test_restart_idempotent_stop_and_callback_stop();
    return 0;
}
