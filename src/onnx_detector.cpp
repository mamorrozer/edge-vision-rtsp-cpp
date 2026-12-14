#include "edge_vision/onnx_detector.hpp"

#include <chrono>
#include <mutex>
#include <stdexcept>
#include <utility>

#ifdef EDGE_VISION_HAVE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace edge_vision {

#ifdef EDGE_VISION_HAVE_ONNXRUNTIME

struct OnnxRuntimeYoloDetector::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "edge_vision"};
    Ort::SessionOptions session_options;
    Ort::Session session{nullptr};
    Ort::MemoryInfo mem_info{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
    std::string input_name;
    std::string output_name;
    std::vector<int64_t> input_shape;
    std::vector<float> input_tensor_buf;
    std::mutex infer_mu;

    explicit Impl(const OnnxDetectorConfig& cfg) {
        if (cfg.model_path.empty()) {
            throw std::invalid_argument("ONNX model_path must not be empty");
        }
        session_options.SetIntraOpNumThreads(std::max(1, cfg.intra_op_threads));
        session_options.SetInterOpNumThreads(std::max(1, cfg.inter_op_threads));
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        session = Ort::Session(env, cfg.model_path.c_str(), session_options);
        if (session.GetInputCount() < 1 || session.GetOutputCount() < 1) {
            throw std::runtime_error("ONNX model must have at least 1 input and 1 output");
        }

        Ort::AllocatorWithDefaultOptions allocator;
        auto in_name_alloc = session.GetInputNameAllocated(0, allocator);
        auto out_name_alloc = session.GetOutputNameAllocated(0, allocator);
        input_name = in_name_alloc.get();
        output_name = out_name_alloc.get();

        auto type_info = session.GetInputTypeInfo(0);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        input_shape = tensor_info.GetShape();
        if (input_shape.size() != 4) {
            throw std::runtime_error("Expected 4D NCHW input tensor");
        }
        if (input_shape[0] <= 0) input_shape[0] = 1;
        if (input_shape[1] <= 0) input_shape[1] = 3;
        if (input_shape[2] <= 0) input_shape[2] = cfg.input_height;
        if (input_shape[3] <= 0) input_shape[3] = cfg.input_width;

        const std::size_t elem_count = static_cast<std::size_t>(input_shape[0]) *
                                       static_cast<std::size_t>(input_shape[1]) *
                                       static_cast<std::size_t>(input_shape[2]) *
                                       static_cast<std::size_t>(input_shape[3]);
        input_tensor_buf.resize(elem_count);
    }
};

OnnxRuntimeYoloDetector::OnnxRuntimeYoloDetector(OnnxDetectorConfig config)
    : config_(std::move(config)), impl_(std::make_unique<Impl>(config_)) {
    config_.input_height = static_cast<int>(impl_->input_shape[2]);
    config_.input_width = static_cast<int>(impl_->input_shape[3]);
}

OnnxRuntimeYoloDetector::~OnnxRuntimeYoloDetector() = default;

std::string OnnxRuntimeYoloDetector::name() const {
    return "OnnxRuntimeYoloDetector";
}

std::vector<Detection> OnnxRuntimeYoloDetector::infer(const Frame& frame) {
    return infer_detailed(frame).detections;
}

InferResult OnnxRuntimeYoloDetector::infer_detailed(const Frame& frame) {
    InferResult res;
    if (!has_valid_frame_buffer(frame)) {
        return res;
    }

    std::lock_guard<std::mutex> lock(impl_->infer_mu);

    const auto t0 = std::chrono::steady_clock::now();
    const LetterboxParams lb = letterbox_to_nchw_rgb(
        frame, config_.input_width, config_.input_height, impl_->input_tensor_buf);
    if (lb.scale <= 0.0f) {
        return res;
    }
    const auto t1 = std::chrono::steady_clock::now();

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        impl_->mem_info,
        impl_->input_tensor_buf.data(),
        impl_->input_tensor_buf.size(),
        impl_->input_shape.data(),
        impl_->input_shape.size());

    const char* input_names[] = {impl_->input_name.c_str()};
    const char* output_names[] = {impl_->output_name.c_str()};

    auto output_tensors = impl_->session.Run(
        Ort::RunOptions{nullptr},
        input_names,
        &input_tensor,
        1,
        output_names,
        1);
    const auto t2 = std::chrono::steady_clock::now();

    if (!output_tensors.empty() && output_tensors[0].IsTensor()) {
        auto out_info = output_tensors[0].GetTensorTypeAndShapeInfo();
        auto out_shape = out_info.GetShape();
        const float* out_data = output_tensors[0].GetTensorData<float>();

        auto raw = decode_yolo_output(
            out_data, out_shape, lb, config_.conf_threshold, config_.class_names);
        res.detections = apply_nms(
            std::move(raw),
            config_.nms_iou_threshold,
            config_.conf_threshold,
            config_.max_detections);
    }
    const auto t3 = std::chrono::steady_clock::now();

    res.timing.letterbox_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    res.timing.infer_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();
    res.timing.nms_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t3 - t2).count();
    return res;
}

#else

struct OnnxRuntimeYoloDetector::Impl {};

OnnxRuntimeYoloDetector::OnnxRuntimeYoloDetector(OnnxDetectorConfig config)
    : config_(std::move(config)) {
    throw std::runtime_error("OnnxRuntimeYoloDetector built without ONNX Runtime support");
}

OnnxRuntimeYoloDetector::~OnnxRuntimeYoloDetector() = default;

std::string OnnxRuntimeYoloDetector::name() const {
    return "OnnxRuntimeYoloDetector(disabled)";
}

std::vector<Detection> OnnxRuntimeYoloDetector::infer(const Frame&) {
    return {};
}

InferResult OnnxRuntimeYoloDetector::infer_detailed(const Frame&) {
    return {};
}

#endif

}  // namespace edge_vision
