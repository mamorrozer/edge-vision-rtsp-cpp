#pragma once

#include "edge_vision/inference_engine.hpp"

#include <memory>
#include <string>
#include <vector>

namespace edge_vision {

struct OnnxDetectorConfig {
    std::string model_path;
    int input_width = 320;
    int input_height = 320;
    float conf_threshold = 0.25f;
    float nms_iou_threshold = 0.45f;
    int max_detections = 100;
    int intra_op_threads = 2;
    int inter_op_threads = 1;
    std::vector<std::string> class_names = {"steel_ball"};
};

class OnnxRuntimeYoloDetector final : public IInferenceBackend {
public:
    explicit OnnxRuntimeYoloDetector(OnnxDetectorConfig config);
    ~OnnxRuntimeYoloDetector() override;

    OnnxRuntimeYoloDetector(const OnnxRuntimeYoloDetector&) = delete;
    OnnxRuntimeYoloDetector& operator=(const OnnxRuntimeYoloDetector&) = delete;

    std::string name() const override;
    std::vector<Detection> infer(const Frame& frame) override;
    InferResult infer_detailed(const Frame& frame) override;

    const OnnxDetectorConfig& config() const noexcept { return config_; }

private:
    struct Impl;
    OnnxDetectorConfig config_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace edge_vision
