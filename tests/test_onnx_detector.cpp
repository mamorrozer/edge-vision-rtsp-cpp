#include "edge_vision/image_io.hpp"
#include "edge_vision/onnx_detector.hpp"
#include "test_common.hpp"

#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;

int main() {
    using namespace edge_vision;

#ifndef EDGE_VISION_HAVE_ONNXRUNTIME
    std::cout << "[SKIP] ONNX Runtime not enabled in this build.\n";
    return 0;
#else
    const fs::path root(EDGE_VISION_SOURCE_DIR);
    const fs::path model_path = root / "models" / "steel_ball_yolo11n_combined_v2_320.onnx";
    const fs::path sample_img = root / "assets" / "samples" / "0001.jpg";

    if (!fs::exists(model_path) || !fs::exists(sample_img)) {
        std::cout << "[SKIP] Real model or sample image not present.\n";
        return 0;
    }

    OnnxDetectorConfig cfg;
    cfg.model_path = model_path.string();
    cfg.conf_threshold = 0.25f;
    cfg.nms_iou_threshold = 0.45f;
    cfg.intra_op_threads = 2;

    OnnxRuntimeYoloDetector det(cfg);

    Frame img;
    EV_ASSERT_TRUE(load_image_rgb(sample_img.string(), img, 1));
    const auto res = det.infer_detailed(img);
    EV_ASSERT_TRUE(!res.detections.empty());
    EV_ASSERT_TRUE(res.timing.letterbox_us >= 0);
    EV_ASSERT_TRUE(res.timing.infer_us > 0);
    for (const auto& d : res.detections) {
        EV_ASSERT_TRUE(d.confidence >= 0.25f);
        EV_ASSERT_TRUE(d.box.area() > 0.0f);
    }

    // Blank frame should return 0 detections
    Frame blank;
    blank.width = 320;
    blank.height = 320;
    blank.stride = 320 * 3;
    blank.format = PixelFormat::RGB888;
    blank.data.assign(320u * 320u * 3u, 0u);
    const auto blank_dets = det.infer(blank);
    EV_ASSERT_EQ(blank_dets.size(), static_cast<std::size_t>(0));
    return 0;
#endif
}
