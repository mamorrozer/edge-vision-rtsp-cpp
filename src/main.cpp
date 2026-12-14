#include "edge_vision/image_io.hpp"
#include "edge_vision/inference_engine.hpp"
#include "edge_vision/metrics.hpp"
#include "edge_vision/onnx_detector.hpp"
#include "edge_vision/overlay.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct CliArgs {
    std::string mode = "eval";
    std::string model_path;
    std::string images_dir;
    std::string image_list_file;
    std::string out_json;
    std::string save_annotated_dir;
    float conf = 0.25f;
    float iou = 0.45f;
    int threads = 2;
    int iters = 100;
    int warmup = 10;
    int limit = 0;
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
        else if (k == "--conf") args.conf = std::stof(need_val("--conf"));
        else if (k == "--iou") args.iou = std::stof(need_val("--iou"));
        else if (k == "--threads") args.threads = std::stoi(need_val("--threads"));
        else if (k == "--iters") args.iters = std::stoi(need_val("--iters"));
        else if (k == "--warmup") args.warmup = std::stoi(need_val("--warmup"));
        else if (k == "--limit") args.limit = std::stoi(need_val("--limit"));
        else if (k == "-h" || k == "--help") {
            std::cout << "Usage: edge_vision_cli --mode <eval|bench> --model <onnx> [options]\n";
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
            if (!line.empty()) {
                paths.push_back(line);
            }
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
    const double wall_sec =
        std::chrono::duration<double>(t_bench1 - t_bench0).count();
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
    if (args.mode == "eval") {
        return run_eval(args);
    }
    if (args.mode == "bench") {
        return run_bench(args);
    }
    std::cerr << "Unknown mode: " << args.mode << "\n";
    return 1;
}
