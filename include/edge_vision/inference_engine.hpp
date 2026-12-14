#pragma once

#include "edge_vision/types.hpp"

#include <string>
#include <vector>

namespace edge_vision {

struct LetterboxParams {
    int src_w = 0;
    int src_h = 0;
    int dst_w = 0;
    int dst_h = 0;
    float scale = 0.0f;
    int pad_x = 0;
    int pad_y = 0;
};

bool has_valid_frame_buffer(const Frame& frame) noexcept;

LetterboxParams compute_letterbox(int src_w, int src_h, int dst_w, int dst_h);

BoundingBox unproject_letterbox_box(const BoundingBox& model_box,
                                    const LetterboxParams& params);

float compute_iou(const BoundingBox& a, const BoundingBox& b);

std::vector<Detection> apply_nms(std::vector<Detection> detections,
                                 float iou_threshold,
                                 float conf_threshold,
                                 int max_detections = 100);

// Resizes and pads `frame` into NCHW RGB float32 tensor in [0.0f, 1.0f]
// with symmetric 114/255.0f gray padding, matching Python reference alignment.
LetterboxParams letterbox_to_nchw_rgb(const Frame& frame,
                                      int dst_w,
                                      int dst_h,
                                      std::vector<float>& out_nchw);

// Decodes YOLO11/YOLOv8 output tensor ([1, 4+C, N] or [1, N, 4+C]) into
// unprojected normalized detections (prior to NMS).
std::vector<Detection> decode_yolo_output(const float* data,
                                          const std::vector<int64_t>& shape,
                                          const LetterboxParams& lb,
                                          float conf_threshold,
                                          const std::vector<std::string>& class_names);

class IInferenceBackend {
public:
    virtual ~IInferenceBackend() = default;
    virtual std::string name() const = 0;
    virtual std::vector<Detection> infer(const Frame& frame) = 0;

    virtual InferResult infer_detailed(const Frame& frame) {
        InferResult res;
        res.detections = infer(frame);
        return res;
    }
};

class MockEdgeDetector final : public IInferenceBackend {
public:
    explicit MockEdgeDetector(int input_width = 320,
                              int input_height = 320,
                              float conf_threshold = 0.25f,
                              float nms_iou_threshold = 0.45f,
                              uint32_t simulated_infer_ms = 0);

    std::string name() const override;
    std::vector<Detection> infer(const Frame& frame) override;
    InferResult infer_detailed(const Frame& frame) override;

private:
    int input_width_;
    int input_height_;
    float conf_threshold_;
    float nms_iou_threshold_;
    uint32_t simulated_infer_ms_;
};

}  // namespace edge_vision
