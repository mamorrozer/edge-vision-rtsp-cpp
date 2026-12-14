#include "edge_vision/ffmpeg_rtsp_sink.hpp"
#include "edge_vision/inference_engine.hpp"

#include <atomic>
#include <chrono>
#include <mutex>
#include <stdexcept>

#ifdef EDGE_VISION_HAVE_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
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

struct FfmpegRtspSink::Impl {
    std::mutex io_mu;
    AVFormatContext* fmt_ctx = nullptr;
    AVCodecContext* codec_ctx = nullptr;
    AVStream* stream = nullptr;
    SwsContext* sws_ctx = nullptr;
    AVFrame* yuv_frame = nullptr;
    AVPacket* pkt = nullptr;
    int width = 0;
    int height = 0;
    int fps = 15;
    int64_t frame_pts = 0;
    bool header_written = false;
    std::atomic<bool> abort_requested{false};
    std::atomic<int64_t> deadline_ms{0};
    std::atomic<int64_t> last_encode_us{0};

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

    void cleanup() noexcept {
        if (header_written && fmt_ctx) {
            if (!abort_requested.load(std::memory_order_relaxed)) {
                deadline_ms.store(steady_now_ms() + 300, std::memory_order_relaxed);
                av_write_trailer(fmt_ctx);
                deadline_ms.store(0, std::memory_order_relaxed);
            }
            header_written = false;
        }
        if (sws_ctx) {
            sws_freeContext(sws_ctx);
            sws_ctx = nullptr;
        }
        if (yuv_frame) {
            av_frame_free(&yuv_frame);
        }
        if (pkt) {
            av_packet_free(&pkt);
        }
        if (codec_ctx) {
            avcodec_free_context(&codec_ctx);
        }
        if (fmt_ctx) {
            if (!(fmt_ctx->oformat->flags & AVFMT_NOFILE) && fmt_ctx->pb) {
                avio_closep(&fmt_ctx->pb);
            }
            avformat_free_context(fmt_ctx);
            fmt_ctx = nullptr;
        }
        stream = nullptr;
    }
};

FfmpegRtspSink::FfmpegRtspSink(FfmpegSinkConfig config)
    : config_(std::move(config)), impl_(std::make_unique<Impl>()) {}

FfmpegRtspSink::~FfmpegRtspSink() {
    request_abort();
    close();
}

void FfmpegRtspSink::prepare_start() {
    impl_->abort_requested.store(false);
}

bool FfmpegRtspSink::open(int width, int height, int fps) {
    std::lock_guard<std::mutex> lock(impl_->io_mu);
    if (impl_->abort_requested.load() || width <= 0 || height <= 0) {
        return false;
    }
    impl_->cleanup();
    impl_->width = width;
    impl_->height = height;
    impl_->fps = std::max(1, fps);
    impl_->frame_pts = 0;

    if (avformat_alloc_output_context2(&impl_->fmt_ctx, nullptr, "rtsp", config_.uri.c_str()) < 0 ||
        !impl_->fmt_ctx) {
        impl_->cleanup();
        return false;
    }

    impl_->fmt_ctx->interrupt_callback.callback = &Impl::interrupt_cb;
    impl_->fmt_ctx->interrupt_callback.opaque = impl_.get();

    const AVCodec* encoder = avcodec_find_encoder(AV_CODEC_ID_H264);
    if (!encoder) {
        impl_->cleanup();
        return false;
    }

    impl_->stream = avformat_new_stream(impl_->fmt_ctx, nullptr);
    if (!impl_->stream) {
        impl_->cleanup();
        return false;
    }

    impl_->codec_ctx = avcodec_alloc_context3(encoder);
    if (!impl_->codec_ctx) {
        impl_->cleanup();
        return false;
    }

    impl_->codec_ctx->codec_id = AV_CODEC_ID_H264;
    impl_->codec_ctx->width = width;
    impl_->codec_ctx->height = height;
    impl_->codec_ctx->pix_fmt = AV_PIX_FMT_YUV420P;
    impl_->codec_ctx->time_base = AVRational{1, impl_->fps};
    impl_->codec_ctx->framerate = AVRational{impl_->fps, 1};
    impl_->codec_ctx->gop_size = impl_->fps;
    impl_->codec_ctx->max_b_frames = 0;
    impl_->codec_ctx->bit_rate = static_cast<int64_t>(config_.bitrate_kbps) * 1000LL;
    if (impl_->fmt_ctx->oformat->flags & AVFMT_GLOBALHEADER) {
        impl_->codec_ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    }

    av_opt_set(impl_->codec_ctx->priv_data, "preset", "ultrafast", 0);
    av_opt_set(impl_->codec_ctx->priv_data, "tune", "zerolatency", 0);

    if (avcodec_open2(impl_->codec_ctx, encoder, nullptr) < 0) {
        impl_->cleanup();
        return false;
    }
    if (avcodec_parameters_from_context(impl_->stream->codecpar, impl_->codec_ctx) < 0) {
        impl_->cleanup();
        return false;
    }
    impl_->stream->time_base = impl_->codec_ctx->time_base;

    impl_->yuv_frame = av_frame_alloc();
    impl_->pkt = av_packet_alloc();
    if (!impl_->yuv_frame || !impl_->pkt) {
        impl_->cleanup();
        return false;
    }
    impl_->yuv_frame->format = AV_PIX_FMT_YUV420P;
    impl_->yuv_frame->width = width;
    impl_->yuv_frame->height = height;
    if (av_frame_get_buffer(impl_->yuv_frame, 32) < 0) {
        impl_->cleanup();
        return false;
    }

    impl_->sws_ctx = sws_getContext(
        width, height, AV_PIX_FMT_RGB24,
        width, height, AV_PIX_FMT_YUV420P,
        SWS_BILINEAR, nullptr, nullptr, nullptr);
    if (!impl_->sws_ctx) {
        impl_->cleanup();
        return false;
    }

    AVDictionary* opts = nullptr;
    av_dict_set(&opts, "rtsp_transport", config_.tcp_transport ? "tcp" : "udp", 0);
    impl_->deadline_ms.store(steady_now_ms() + static_cast<int64_t>(config_.open_timeout_ms));
    const int hdr_ret = avformat_write_header(impl_->fmt_ctx, &opts);
    av_dict_free(&opts);
    impl_->deadline_ms.store(0);
    if (hdr_ret < 0) {
        impl_->cleanup();
        return false;
    }
    impl_->header_written = true;
    return true;
}

bool FfmpegRtspSink::write_frame(const Frame& frame) {
    std::lock_guard<std::mutex> lock(impl_->io_mu);
    if (impl_->abort_requested.load() || !impl_->header_written ||
        !has_valid_frame_buffer(frame) || frame.format != PixelFormat::RGB888) {
        return false;
    }
    if (frame.width != impl_->width || frame.height != impl_->height) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (av_frame_make_writable(impl_->yuv_frame) < 0) {
        return false;
    }

    const uint8_t* src_data[4] = {frame.data.data(), nullptr, nullptr, nullptr};
    int src_linesize[4] = {frame.stride, 0, 0, 0};
    sws_scale(impl_->sws_ctx, src_data, src_linesize, 0, frame.height,
              impl_->yuv_frame->data, impl_->yuv_frame->linesize);

    impl_->yuv_frame->pts = impl_->frame_pts;
    if (avcodec_send_frame(impl_->codec_ctx, impl_->yuv_frame) < 0) {
        return false;
    }
    ++impl_->frame_pts;

    while (!impl_->abort_requested.load()) {
        const int ret = avcodec_receive_packet(impl_->codec_ctx, impl_->pkt);
        if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) {
            break;
        }
        if (ret < 0) {
            return false;
        }

        av_packet_rescale_ts(impl_->pkt, impl_->codec_ctx->time_base, impl_->stream->time_base);
        impl_->pkt->stream_index = impl_->stream->index;

        impl_->deadline_ms.store(steady_now_ms() + static_cast<int64_t>(config_.write_timeout_ms));
        const int wret = av_interleaved_write_frame(impl_->fmt_ctx, impl_->pkt);
        impl_->deadline_ms.store(0);
        av_packet_unref(impl_->pkt);
        if (wret < 0) {
            return false;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    impl_->last_encode_us.store(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    return true;
}

void FfmpegRtspSink::close() {
    std::lock_guard<std::mutex> lock(impl_->io_mu);
    impl_->cleanup();
    impl_->abort_requested.store(true);
}

void FfmpegRtspSink::request_abort() {
    impl_->abort_requested.store(true);
}

int64_t FfmpegRtspSink::last_encode_us() const noexcept {
    return impl_->last_encode_us.load();
}

#else

struct FfmpegRtspSink::Impl {};

FfmpegRtspSink::FfmpegRtspSink(FfmpegSinkConfig config)
    : config_(std::move(config)) {
    throw std::runtime_error("FfmpegRtspSink built without FFmpeg support");
}
FfmpegRtspSink::~FfmpegRtspSink() = default;
void FfmpegRtspSink::prepare_start() {}
bool FfmpegRtspSink::open(int, int, int) { return false; }
bool FfmpegRtspSink::write_frame(const Frame&) { return false; }
void FfmpegRtspSink::close() {}
void FfmpegRtspSink::request_abort() {}
int64_t FfmpegRtspSink::last_encode_us() const noexcept { return 0; }

#endif

}  // namespace edge_vision
