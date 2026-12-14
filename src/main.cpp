#include "edge_vision/ffmpeg_rtsp_sink.hpp"
#include "edge_vision/ffmpeg_rtsp_source.hpp"
#include "edge_vision/image_io.hpp"
#include "edge_vision/inference_engine.hpp"
#include "edge_vision/metrics.hpp"
#include "edge_vision/onnx_detector.hpp"
#include "edge_vision/overlay.hpp"
#include "edge_vision/pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::atomic<bool> g_sig_stop{false};

void handle_signal(int) {
    g_sig_stop.store(true);
}

struct CliArgs {
    std::string mode = "eval";
    std::string model_path;
    std::string images_dir;
    std::string image_list_file;
    std::string out_json;
    std::string save_annotated_dir;
    std::string rtsp_in;
    std::string rtsp_out;
    float conf = 0.25f;
    float iou = 0.45f;
    int threads = 2;
    int iters = 100;
    int warmup = 10;
    int limit = 0;
    int duration_sec = 0;
    int max_failures = 5;
    int initial_backoff_ms = 100;
    int max_backoff_ms = 2000;
    int connect_timeout_ms = 2000;
    int read_timeout_ms = 2000;
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out += c;
    }
    return out;
}

void write_stage_json(std::ostream& os, const edge_vision::StageLatencyStats& st) {
    os << "{\"samples\":" << st.samples
       << ",\"avg_us\":" << std::fixed << std::setprecision(2) << st.avg_us
       << ",\"p50_us\":" << st.p50_us
       << ",\"p95_us\":" << st.p95_us
       << ",\"p99_us\":" << st.p99_us
       << ",\"max_us\":" << st.max_us << "}";
}

bool is_image_ext(const fs::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

bool parse_args(int argc, char** argv, CliArgs& args) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                return "";
            }
            return argv[++i];
        };
        if (k == "--mode") args.mode = need_val("--mode");
        else if (k == "--model") args.model_path = need_val("--model");
        else if (k == "--images-dir") args.images_dir = need_val("--images-dir");
        else if (k == "--image-list") args.image_list_file = need_val("--image-list");
        else if (k == "--out-json") args.out_json = need_val("--out-json");
        else if (k == "--save-annotated-dir") args.save_annotated_dir = need_val("--save-annotated-dir");
        else if (k == "--rtsp-in") args.rtsp_in = need_val("--rtsp-in");
        else if (k == "--rtsp-out") args.rtsp_out = need_val("--rtsp-out");
        else if (k == "--conf") args.conf = std::stof(need_val("--conf"));
        else if (k == "--iou") args.iou = std::stof(need_val("--iou"));
        else if (k == "--threads") args.threads = std::stoi(need_val("--threads"));
        else if (k == "--iters") args.iters = std::stoi(need_val("--iters"));
        else if (k == "--warmup") args.warmup = std::stoi(need_val("--warmup"));
        else if (k == "--limit") args.limit = std::stoi(need_val("--limit"));
        else if (k == "--duration-sec") args.duration_sec = std::stoi(need_val("--duration-sec"));
        else if (k == "--max-failures") args.max_failures = std::stoi(need_val("--max-failures"));
        else if (k == "--initial-backoff-ms") args.initial_backoff_ms = std::stoi(need_val("--initial-backoff-ms"));
        else if (k == "--max-backoff-ms") args.max_backoff_ms = std::stoi(need_val("--max-backoff-ms"));
        else if (k == "--connect-timeout-ms") args.connect_timeout_ms = std::stoi(need_val("--connect-timeout-ms"));
        else if (k == "--read-timeout-ms") args.read_timeout_ms = std::stoi(need_val("--read-timeout-ms"));
        else if (k == "-h" || k == "--help") {
            std::cout << "Usage: edge_vision_cli --mode <eval|bench|rtsp> --model <onnx> [options]\n";
            return false;
        }
    }
    return true;
}

std::vector<std::string> collect_images(const CliArgs& args) {
    std::vector<std::string> paths;
    if (!args.image_list_file.empty()) {
        std::ifstream ifs(args.image_list_file);
        std::string line;
        while (std::getline(ifs, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
                line.pop_back();
            }
            if (!line.empty()) paths.push_back(line);
        }
    } else if (!args.images_dir.empty()) {
        for (const auto& entry : fs::directory_iterator(args.images_dir)) {
            if (entry.is_regular_file() && is_image_ext(entry.path())) {
                paths.push_back(entry.path().string());
            }
        }
        std::sort(paths.begin(), paths.end());
    }
    if (args.limit > 0 && static_cast<int>(paths.size()) > args.limit) {
        paths.resize(static_cast<std::size_t>(args.limit));
    }
    return paths;
}

int run_eval(const CliArgs& args) {
    edge_vision::OnnxDetectorConfig cfg;
    cfg.model_path = args.model_path;
    cfg.conf_threshold = args.conf;
    cfg.nms_iou_threshold = args.iou;
    cfg.intra_op_threads = args.threads;
    cfg.inter_op_threads = 1;

    auto detector = std::make_unique<edge_vision::OnnxRuntimeYoloDetector>(cfg);
    const auto image_paths = collect_images(args);
    if (image_paths.empty()) {
        std::cerr << "No images found to evaluate.\n";
        return 2;
    }

    if (!args.save_annotated_dir.empty()) {
        fs::create_directories(args.save_annotated_dir);
    }

    edge_vision::LatencyRecorder decode_rec, lb_rec, infer_rec, nms_rec, overlay_rec, e2e_rec;

    std::ostringstream json;
    json << "{\n  \"mode\": \"eval\",\n  \"model\": \"" << json_escape(args.model_path) << "\",\n"
         << "  \"conf\": " << args.conf << ",\n  \"iou\": " << args.iou << ",\n"
         << "  \"threads\": " << args.threads << ",\n  \"images\": [\n";

    uint64_t total_dets = 0;
    for (std::size_t idx = 0; idx < image_paths.size(); ++idx) {
        const std::string& path = image_paths[idx];
        edge_vision::Frame frame;
        const auto t_dec0 = std::chrono::steady_clock::now();
        const bool loaded = edge_vision::load_image_rgb(path, frame, static_cast<uint64_t>(idx));
        const auto t_dec1 = std::chrono::steady_clock::now();
        if (!loaded) {
            std::cerr << "Failed to load image: " << path << "\n";
            return 3;
        }
        const int64_t decode_us =
            std::chrono::duration_cast<std::chrono::microseconds>(t_dec1 - t_dec0).count();

        auto res = detector->infer_detailed(frame);

        int64_t overlay_us = 0;
        if (!args.save_annotated_dir.empty()) {
            const auto t_ov0 = std::chrono::steady_clock::now();
            edge_vision::HudOverlayOptions hud;
            hud.e2e_latency_us = decode_us + res.timing.letterbox_us + res.timing.infer_us + res.timing.nms_us;
            edge_vision::draw_detections_hud(frame, res.detections, hud);
            const auto t_ov1 = std::chrono::steady_clock::now();
            overlay_us = std::chrono::duration_cast<std::chrono::microseconds>(t_ov1 - t_ov0).count();
            const fs::path out_png =
                fs::path(args.save_annotated_dir) / (fs::path(path).stem().string() + ".png");
            edge_vision::save_image_png(out_png.string(), frame);
        }

        const int64_t e2e_us =
            decode_us + res.timing.letterbox_us + res.timing.infer_us + res.timing.nms_us + overlay_us;
        decode_rec.record(decode_us);
        lb_rec.record(res.timing.letterbox_us);
        infer_rec.record(res.timing.infer_us);
        nms_rec.record(res.timing.nms_us);
        overlay_rec.record(overlay_us);
        e2e_rec.record(e2e_us);
        total_dets += res.detections.size();

        if (idx > 0) json << ",\n";
        json << "    {\"file\":\"" << json_escape(fs::path(path).filename().string())
             << "\",\"width\":" << frame.width << ",\"height\":" << frame.height
             << ",\"detections\":[";
        for (std::size_t d = 0; d < res.detections.size(); ++d) {
            const auto& det = res.detections[d];
            if (d > 0) json << ",";
            json << std::fixed << std::setprecision(6)
                 << "{\"class_id\":" << det.class_id
                 << ",\"label\":\"" << json_escape(det.label) << "\""
                 << ",\"confidence\":" << det.confidence
                 << ",\"x\":" << det.box.x
                 << ",\"y\":" << det.box.y
                 << ",\"width\":" << det.box.width
                 << ",\"height\":" << det.box.height << "}";
        }
        json << "]}";
    }

    const uint64_t peak_rss_kb = edge_vision::read_process_peak_rss_kb();
    json << "\n  ],\n"
         << "  \"summary\": {\n"
         << "    \"image_count\": " << image_paths.size() << ",\n"
         << "    \"total_detections\": " << total_dets << ",\n"
         << "    \"peak_rss_kb\": " << peak_rss_kb << ",\n"
         << "    \"stages\": {\n"
         << "      \"decode\": "; write_stage_json(json, decode_rec.summary()); json << ",\n"
         << "      \"letterbox\": "; write_stage_json(json, lb_rec.summary()); json << ",\n"
         << "      \"infer\": "; write_stage_json(json, infer_rec.summary()); json << ",\n"
         << "      \"nms\": "; write_stage_json(json, nms_rec.summary()); json << ",\n"
         << "      \"overlay\": "; write_stage_json(json, overlay_rec.summary()); json << ",\n"
         << "      \"e2e\": "; write_stage_json(json, e2e_rec.summary()); json << "\n"
         << "    }\n"
         << "  }\n}\n";

    if (!args.out_json.empty()) {
        fs::create_directories(fs::path(args.out_json).parent_path());
        std::ofstream ofs(args.out_json);
        ofs << json.str();
    } else {
        std::cout << json.str();
    }
    return 0;
}

int run_bench(const CliArgs& args) {
    edge_vision::OnnxDetectorConfig cfg;
    cfg.model_path = args.model_path;
    cfg.conf_threshold = args.conf;
    cfg.nms_iou_threshold = args.iou;
    cfg.intra_op_threads = args.threads;
    cfg.inter_op_threads = 1;

    auto detector = std::make_unique<edge_vision::OnnxRuntimeYoloDetector>(cfg);
    auto image_paths = collect_images(args);
    if (image_paths.empty()) {
        std::cerr << "No images found for bench.\n";
        return 2;
    }

    std::vector<edge_vision::Frame> frames;
    frames.reserve(image_paths.size());
    for (std::size_t i = 0; i < image_paths.size(); ++i) {
        edge_vision::Frame f;
        if (edge_vision::load_image_rgb(image_paths[i], f, static_cast<uint64_t>(i))) {
            frames.push_back(std::move(f));
        }
    }
    if (frames.empty()) {
        std::cerr << "Failed to load any bench frames.\n";
        return 3;
    }

    for (int w = 0; w < args.warmup; ++w) {
        detector->infer_detailed(frames[static_cast<std::size_t>(w) % frames.size()]);
    }

    edge_vision::LatencyRecorder lb_rec, infer_rec, nms_rec, overlay_rec, e2e_rec;
    const auto t_bench0 = std::chrono::steady_clock::now();
    uint64_t total_dets = 0;

    for (int i = 0; i < args.iters; ++i) {
        edge_vision::Frame frame = frames[static_cast<std::size_t>(i) % frames.size()];
        const auto res = detector->infer_detailed(frame);
        const auto t_ov0 = std::chrono::steady_clock::now();
        edge_vision::draw_detections_hud(frame, res.detections, {});
        const auto t_ov1 = std::chrono::steady_clock::now();
        const int64_t overlay_us =
            std::chrono::duration_cast<std::chrono::microseconds>(t_ov1 - t_ov0).count();
        const int64_t e2e_us =
            res.timing.letterbox_us + res.timing.infer_us + res.timing.nms_us + overlay_us;

        lb_rec.record(res.timing.letterbox_us);
        infer_rec.record(res.timing.infer_us);
        nms_rec.record(res.timing.nms_us);
        overlay_rec.record(overlay_us);
        e2e_rec.record(e2e_us);
        total_dets += res.detections.size();
    }
    const auto t_bench1 = std::chrono::steady_clock::now();
    const double wall_sec = std::chrono::duration<double>(t_bench1 - t_bench0).count();
    const double fps = (wall_sec > 0.0) ? (static_cast<double>(args.iters) / wall_sec) : 0.0;
    const uint64_t peak_rss_kb = edge_vision::read_process_peak_rss_kb();

    std::ostringstream json;
    json << "{\n  \"mode\": \"bench\",\n  \"model\": \"" << json_escape(args.model_path) << "\",\n"
         << "  \"threads\": " << args.threads << ",\n  \"iters\": " << args.iters << ",\n"
         << "  \"total_detections\": " << total_dets << ",\n"
         << "  \"throughput_fps\": " << std::fixed << std::setprecision(2) << fps << ",\n"
         << "  \"peak_rss_kb\": " << peak_rss_kb << ",\n"
         << "  \"stages\": {\n"
         << "    \"letterbox\": "; write_stage_json(json, lb_rec.summary()); json << ",\n"
         << "    \"infer\": "; write_stage_json(json, infer_rec.summary()); json << ",\n"
         << "    \"nms\": "; write_stage_json(json, nms_rec.summary()); json << ",\n"
         << "    \"overlay\": "; write_stage_json(json, overlay_rec.summary()); json << ",\n"
         << "    \"e2e\": "; write_stage_json(json, e2e_rec.summary()); json << "\n"
         << "  }\n}\n";

    if (!args.out_json.empty()) {
        fs::create_directories(fs::path(args.out_json).parent_path());
        std::ofstream ofs(args.out_json);
        ofs << json.str();
    } else {
        std::cout << json.str();
    }
    return 0;
}

int run_rtsp(const CliArgs& args) {
    if (args.rtsp_in.empty()) {
        std::cerr << "--rtsp-in is required for --mode rtsp\n";
        return 1;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    edge_vision::OnnxDetectorConfig det_cfg;
    det_cfg.model_path = args.model_path;
    det_cfg.conf_threshold = args.conf;
    det_cfg.nms_iou_threshold = args.iou;
    det_cfg.intra_op_threads = args.threads;
    det_cfg.inter_op_threads = 1;
    auto backend = std::make_shared<edge_vision::OnnxRuntimeYoloDetector>(det_cfg);

    edge_vision::FfmpegSourceConfig src_cfg;
    src_cfg.uri = args.rtsp_in;
    src_cfg.connect_timeout_ms = static_cast<uint32_t>(args.connect_timeout_ms);
    src_cfg.read_timeout_ms = static_cast<uint32_t>(args.read_timeout_ms);
    auto source = std::make_shared<edge_vision::FfmpegRtspSource>(src_cfg);

    std::shared_ptr<edge_vision::IRtspFrameSink> sink;
    if (!args.rtsp_out.empty()) {
        edge_vision::FfmpegSinkConfig sink_cfg;
        sink_cfg.uri = args.rtsp_out;
        sink_cfg.open_timeout_ms = static_cast<uint32_t>(args.connect_timeout_ms + 1000);
        sink_cfg.write_timeout_ms = static_cast<uint32_t>(args.read_timeout_ms);
        sink = std::make_shared<edge_vision::FfmpegRtspSink>(sink_cfg);
    }

    edge_vision::PipelineConfig pcfg;
    pcfg.queue_capacity = 2;
    pcfg.sink_queue_capacity = 2;
    pcfg.conf_threshold = args.conf;
    pcfg.nms_iou_threshold = args.iou;
    pcfg.reconnect_policy.initial_backoff_ms = static_cast<uint32_t>(args.initial_backoff_ms);
    pcfg.reconnect_policy.max_backoff_ms = static_cast<uint32_t>(args.max_backoff_ms);
    pcfg.reconnect_policy.max_consecutive_failures = static_cast<uint32_t>(args.max_failures);

    std::vector<std::string> alerts;
    auto alert_cb = [&](const edge_vision::AlertEvent& ev) {
        std::ostringstream oss;
        oss << edge_vision::to_string(ev.type) << ": " << ev.message
            << " (reconnects=" << ev.reconnect_count
            << ", failures=" << ev.consecutive_failures << ")";
        alerts.push_back(oss.str());
        std::cerr << "[ALERT] " << oss.str() << "\n";
    };

    edge_vision::VisionPipeline pipeline(source, backend, pcfg, nullptr, sink, alert_cb);
    if (!pipeline.start()) {
        std::cerr << "Failed to start VisionPipeline for " << args.rtsp_in << "\n";
        return 4;
    }

    const auto t_start = std::chrono::steady_clock::now();
    while (!g_sig_stop.load() && pipeline.is_running()) {
        if (args.duration_sec > 0) {
            const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - t_start).count();
            if (elapsed >= args.duration_sec) {
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    pipeline.stop();
    const auto t_end = std::chrono::steady_clock::now();
    const double wall_sec = std::chrono::duration<double>(t_end - t_start).count();
    const auto m = pipeline.metrics();
    const double fps = wall_sec > 0.0 ? static_cast<double>(m.frames_inferred) / wall_sec : 0.0;

    std::ostringstream json;
    json << "{\n  \"mode\": \"rtsp\",\n"
         << "  \"model\": \"" << json_escape(args.model_path) << "\",\n"
         << "  \"rtsp_in\": \"" << json_escape(args.rtsp_in) << "\",\n"
         << "  \"rtsp_out\": \"" << json_escape(args.rtsp_out) << "\",\n"
         << "  \"wall_sec\": " << std::fixed << std::setprecision(3) << wall_sec << ",\n"
         << "  \"throughput_fps\": " << std::fixed << std::setprecision(2) << fps << ",\n"
         << "  \"state\": \"" << edge_vision::to_string(m.state) << "\",\n"
         << "  \"permanent_failure\": " << (m.permanent_failure ? "true" : "false") << ",\n"
         << "  \"frames_captured\": " << m.frames_captured << ",\n"
         << "  \"frames_dropped\": " << m.frames_dropped << ",\n"
         << "  \"frames_inferred\": " << m.frames_inferred << ",\n"
         << "  \"frames_encoded\": " << m.frames_encoded << ",\n"
         << "  \"sink_frames_dropped\": " << m.sink_frames_dropped << ",\n"
         << "  \"detections_total\": " << m.detections_total << ",\n"
         << "  \"reconnect_count\": " << m.reconnect_count << ",\n"
         << "  \"drop_rate\": " << std::fixed << std::setprecision(4) << m.drop_rate << ",\n"
         << "  \"last_stop_latency_us\": " << m.last_stop_latency_us << ",\n"
         << "  \"peak_rss_kb\": " << m.peak_rss_kb << ",\n"
         << "  \"alerts\": [";
    for (std::size_t i = 0; i < alerts.size(); ++i) {
        if (i > 0) json << ",";
        json << "\"" << json_escape(alerts[i]) << "\"";
    }
    json << "],\n  \"stages\": {\n"
         << "    \"decode\": "; write_stage_json(json, m.decode_stats); json << ",\n"
         << "    \"letterbox\": "; write_stage_json(json, m.letterbox_stats); json << ",\n"
         << "    \"infer\": "; write_stage_json(json, m.infer_stats); json << ",\n"
         << "    \"nms\": "; write_stage_json(json, m.nms_stats); json << ",\n"
         << "    \"overlay\": "; write_stage_json(json, m.overlay_stats); json << ",\n"
         << "    \"encode\": "; write_stage_json(json, m.encode_stats); json << ",\n"
         << "    \"e2e\": "; write_stage_json(json, m.e2e_stats); json << "\n"
         << "  }\n}\n";

    if (!args.out_json.empty()) {
        fs::create_directories(fs::path(args.out_json).parent_path());
        std::ofstream ofs(args.out_json);
        ofs << json.str();
    } else {
        std::cout << json.str();
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    CliArgs args;
    if (!parse_args(argc, argv, args)) {
        return 0;
    }
    if (args.model_path.empty()) {
        std::cerr << "--model is required\n";
        return 1;
    }
    if (args.mode == "eval") return run_eval(args);
    if (args.mode == "bench") return run_bench(args);
    if (args.mode == "rtsp") return run_rtsp(args);
    std::cerr << "Unknown mode: " << args.mode << "\n";
    return 1;
}
