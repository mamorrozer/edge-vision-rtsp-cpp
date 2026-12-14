#include "edge_vision/ffmpeg_rtsp_source.hpp"

#include <chrono>
#include <cstring>
#include <stdexcept>

#ifdef EDGE_VISION_HAVE_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}
#endif

namespace edge_vision {

#ifdef EDGE_VISION_HAVE_FFMPEG

namespace {

int64_t steady_now_ms() noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace

struct FfmpegRtspSource::Impl {
    mutable std::mutex io_mu;
    AVFormatContext* fmt_ctx = nullptr;
    AVCodecContext* codec_ctx = nullptr;
    SwsContext* sws_ctx = nullptr;
    AVFrame* av_frame = nullptr;
    AVPacket* av_pkt = nullptr;
    int video_stream_idx = -1;
    std::atomic<int> width{0};
    std::atomic<int> height{0};
    std::atomic<double> fps{15.0};
    AVPixelFormat pix_fmt = AV_PIX_FMT_NONE;
    uint64_t next_frame_id = 0;
    std::atomic<bool> abort_requested{false};
    std::atomic<int64_t> deadline_ms{0};
    std::atomic<int64_t> last_decode_us{0};
    std::atomic<SourceState> state{SourceState::Disconnected};
    RtpJitterStats stats{};

    static int interrupt_cb(void* opaque) noexcept {
        auto* self = static_cast<Impl*>(opaque);
        if (!self) {
            return 0;
        }
        if (self->abort_requested.load(std::memory_order_relaxed)) {
            return 1;
        }
        const int64_t dl = self->deadline_ms.load(std::memory_order_relaxed);
        if (dl > 0 && steady_now_ms() > dl) {
            return 1;
        }
        return 0;
    }

    void cleanup_ffmpeg() noexcept {
        if (sws_ctx) {
            sws_freeContext(sws_ctx);
            sws_ctx = nullptr;
        }
        if (av_frame) {
            av_frame_free(&av_frame);
        }
        if (av_pkt) {
            av_packet_free(&av_pkt);
        }
        if (codec_ctx) {
            avcodec_free_context(&codec_ctx);
        }
        if (fmt_ctx) {
            avformat_close_input(&fmt_ctx);
        }
        pix_fmt = AV_PIX_FMT_NONE;
        video_stream_idx = -1;
    }
};

FfmpegRtspSource::FfmpegRtspSource(FfmpegSourceConfig config)
    : config_(std::move(config)), impl_(std::make_unique<Impl>()) {}

FfmpegRtspSource::~FfmpegRtspSource() {
    request_abort();
    disconnect();
}

void FfmpegRtspSource::prepare_start() {
    impl_->abort_requested.store(false);
}

bool FfmpegRtspSource::connect() {
    std::lock_guard<std::mutex> lock(impl_->io_mu);
    if (impl_->abort_requested.load()) {
        return false;
    }

    impl_->cleanup_ffmpeg();
    impl_->state.store(SourceState::Connecting);

    impl_->fmt_ctx = avformat_alloc_context();
    if (!impl_->fmt_ctx) {
        impl_->state.store(SourceState::Disconnected);
        return false;
    }

    impl_->fmt_ctx->interrupt_callback.callback = &Impl::interrupt_cb;
    impl_->fmt_ctx->interrupt_callback.opaque = impl_.get();
    impl_->deadline_ms.store(steady_now_ms() + static_cast<int64_t>(config_.connect_timeout_ms));

    AVDictionary* opts = nullptr;
    if (config_.uri.rfind("rtsp://", 0) == 0 || config_.uri.rfind("rtsps://", 0) == 0) {
        av_dict_set(&opts, "rtsp_transport", config_.tcp_transport ? "tcp" : "udp", 0);
        const std::string timeout_us =
            std::to_string(static_cast<uint64_t>(config_.connect_timeout_ms) * 1000ULL);
        av_dict_set(&opts, "timeout", timeout_us.c_str(), 0);
        av_dict_set(&opts, "fflags", "nobuffer", 0);
        av_dict_set(&opts, "flags", "low_delay", 0);
    }

    int ret = avformat_open_input(&impl_->fmt_ctx, config_.uri.c_str(), nullptr, &opts);
    av_dict_free(&opts);
    impl_->deadline_ms.store(0);
    if (ret < 0 || impl_->abort_requested.load()) {
        impl_->cleanup_ffmpeg();
        impl_->state.store(SourceState::Reconnecting);
        return false;
    }

    impl_->deadline_ms.store(steady_now_ms() + static_cast<int64_t>(config_.connect_timeout_ms));
    ret = avformat_find_stream_info(impl_->fmt_ctx, nullptr);
    impl_->deadline_ms.store(0);
    if (ret < 0 || impl_->abort_requested.load()) {
        impl_->cleanup_ffmpeg();
        impl_->state.store(SourceState::Reconnecting);
        return false;
    }

#if LIBAVFORMAT_VERSION_MAJOR >= 59
    const AVCodec* decoder = nullptr;
#else
    AVCodec* decoder = nullptr;
#endif
    impl_->video_stream_idx =
        av_find_best_stream(impl_->fmt_ctx, AVMEDIA_TYPE_VIDEO, -1, -1, &decoder, 0);
    if (impl_->video_stream_idx < 0 || !decoder) {
        impl_->cleanup_ffmpeg();
        impl_->state.store(SourceState::Disconnected);
        return false;
    }

    impl_->codec_ctx = avcodec_alloc_context3(decoder);
    if (!impl_->codec_ctx) {
        impl_->cleanup_ffmpeg();
        impl_->state.store(SourceState::Disconnected);
        return false;
    }

    AVStream* vst = impl_->fmt_ctx->streams[impl_->video_stream_idx];
    if (avcodec_parameters_to_context(impl_->codec_ctx, vst->codecpar) < 0) {
        impl_->cleanup_ffmpeg();
        impl_->state.store(SourceState::Disconnected);
        return false;
    }
    impl_->codec_ctx->thread_count = 2;

    if (avcodec_open2(impl_->codec_ctx, decoder, nullptr) < 0) {
        impl_->cleanup_ffmpeg();
        impl_->state.store(SourceState::Disconnected);
        return false;
    }

    const int init_w = impl_->codec_ctx->width;
    const int init_h = impl_->codec_ctx->height;
    impl_->width.store(init_w);
    impl_->height.store(init_h);
    if (vst->avg_frame_rate.den > 0 && vst->avg_frame_rate.num > 0) {
        impl_->fps.store(av_q2d(vst->avg_frame_rate));
    }

    impl_->av_frame = av_frame_alloc();
    impl_->av_pkt = av_packet_alloc();
    if (!impl_->av_frame || !impl_->av_pkt || init_w <= 0 || init_h <= 0) {
        impl_->cleanup_ffmpeg();
        impl_->state.store(SourceState::Disconnected);
        return false;
    }

    impl_->pix_fmt = impl_->codec_ctx->pix_fmt;
    impl_->sws_ctx = sws_getContext(
        init_w, init_h, impl_->pix_fmt,
        init_w, init_h, AV_PIX_FMT_RGB24,
        SWS_BILINEAR, nullptr, nullptr, nullptr);
    if (!impl_->sws_ctx) {
        impl_->cleanup_ffmpeg();
        impl_->state.store(SourceState::Disconnected);
        return false;
    }

    impl_->state.store(SourceState::Streaming);
    return true;
}

void FfmpegRtspSource::disconnect() {
    impl_->abort_requested.store(true);
    std::lock_guard<std::mutex> lock(impl_->io_mu);
    impl_->cleanup_ffmpeg();
    if (impl_->state.load() != SourceState::Stopped) {
        impl_->state.store(SourceState::Disconnected);
    }
}

void FfmpegRtspSource::request_abort() {
    impl_->abort_requested.store(true);
}

bool FfmpegRtspSource::read_frame(Frame& out) {
    std::lock_guard<std::mutex> lock(impl_->io_mu);
    if (impl_->abort_requested.load() || !impl_->fmt_ctx || !impl_->codec_ctx) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    while (!impl_->abort_requested.load()) {
        impl_->deadline_ms.store(steady_now_ms() + static_cast<int64_t>(config_.read_timeout_ms));
        const int ret = av_read_frame(impl_->fmt_ctx, impl_->av_pkt);
        impl_->deadline_ms.store(0);

        if (ret < 0) {
            if (ret == AVERROR_EOF) {
                impl_->state.store(SourceState::Reconnecting);
            } else {
                impl_->state.store(SourceState::Reconnecting);
            }
            return false;
        }

        if (impl_->av_pkt->stream_index != impl_->video_stream_idx) {
            av_packet_unref(impl_->av_pkt);
            continue;
        }

        const int send_ret = avcodec_send_packet(impl_->codec_ctx, impl_->av_pkt);
        av_packet_unref(impl_->av_pkt);
        if (send_ret < 0) {
            continue;
        }

        const int recv_ret = avcodec_receive_frame(impl_->codec_ctx, impl_->av_frame);
        if (recv_ret == AVERROR(EAGAIN)) {
            continue;
        }
        if (recv_ret < 0) {
            impl_->state.store(SourceState::Reconnecting);
            return false;
        }

        const int w = impl_->av_frame->width;
        const int h = impl_->av_frame->height;
        const auto frame_fmt = static_cast<AVPixelFormat>(impl_->av_frame->format);
        if (w <= 0 || h <= 0 || frame_fmt == AV_PIX_FMT_NONE) {
            av_frame_unref(impl_->av_frame);
            continue;
        }
        if (w != impl_->width.load() || h != impl_->height.load() ||
            frame_fmt != impl_->pix_fmt || !impl_->sws_ctx) {
            SwsContext* next_sws = sws_getContext(
                w, h, frame_fmt,
                w, h, AV_PIX_FMT_RGB24,
                SWS_BILINEAR, nullptr, nullptr, nullptr);
            if (!next_sws) {
                av_frame_unref(impl_->av_frame);
                impl_->state.store(SourceState::Reconnecting);
                return false;
            }
            if (impl_->sws_ctx) {
                sws_freeContext(impl_->sws_ctx);
            }
            impl_->sws_ctx = next_sws;
            impl_->width.store(w);
            impl_->height.store(h);
            impl_->pix_fmt = frame_fmt;
        }

        out.frame_id = impl_->next_frame_id++;
        out.stream_id = config_.stream_id;
        out.pts_us = static_cast<int64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
        out.width = w;
        out.height = h;
        out.stride = w * 3;
        out.format = PixelFormat::RGB888;
        out.data.resize(static_cast<std::size_t>(out.stride) * static_cast<std::size_t>(h));

        uint8_t* dst_data[4] = {out.data.data(), nullptr, nullptr, nullptr};
        int dst_linesize[4] = {out.stride, 0, 0, 0};
        sws_scale(impl_->sws_ctx,
                  impl_->av_frame->data, impl_->av_frame->linesize,
                  0, h, dst_data, dst_linesize);
        av_frame_unref(impl_->av_frame);

        const auto t1 = std::chrono::steady_clock::now();
        impl_->last_decode_us.store(
            std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
        ++impl_->stats.packets_received;
        impl_->stats.last_seq = static_cast<uint32_t>(impl_->stats.packets_received);
        return true;
    }

    return false;
}

SourceState FfmpegRtspSource::state() const {
    return impl_->state.load();
}

RtpJitterStats FfmpegRtspSource::stats() const {
    std::lock_guard<std::mutex> lock(impl_->io_mu);
    return impl_->stats;
}

int64_t FfmpegRtspSource::last_decode_us() const noexcept {
    return impl_->last_decode_us.load();
}

int FfmpegRtspSource::width() const noexcept {
    return impl_->width;
}

int FfmpegRtspSource::height() const noexcept {
    return impl_->height;
}

double FfmpegRtspSource::fps() const noexcept {
    return impl_->fps;
}

#else

struct FfmpegRtspSource::Impl {};

FfmpegRtspSource::FfmpegRtspSource(FfmpegSourceConfig config)
    : config_(std::move(config)) {
    throw std::runtime_error("FfmpegRtspSource built without FFmpeg support");
}
FfmpegRtspSource::~FfmpegRtspSource() = default;
void FfmpegRtspSource::prepare_start() {}
bool FfmpegRtspSource::connect() { return false; }
void FfmpegRtspSource::disconnect() {}
void FfmpegRtspSource::request_abort() {}
bool FfmpegRtspSource::read_frame(Frame&) { return false; }
SourceState FfmpegRtspSource::state() const { return SourceState::Stopped; }
RtpJitterStats FfmpegRtspSource::stats() const { return {}; }
int64_t FfmpegRtspSource::last_decode_us() const noexcept { return 0; }
int FfmpegRtspSource::width() const noexcept { return 0; }
int FfmpegRtspSource::height() const noexcept { return 0; }
double FfmpegRtspSource::fps() const noexcept { return 0.0; }

#endif

}  // namespace edge_vision
