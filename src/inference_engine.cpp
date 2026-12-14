#include "edge_vision/inference_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <utility>

namespace edge_vision {
namespace {

float clamp01(float value) noexcept {
    if (!std::isfinite(value)) {
        return 0.0f;
    }
    return std::clamp(value, 0.0f, 1.0f);
}

bool is_finite_box(const BoundingBox& box) noexcept {
    return std::isfinite(box.x) && std::isfinite(box.y) &&
           std::isfinite(box.width) && std::isfinite(box.height);
}

inline void nv12_to_rgb(uint8_t y_val, uint8_t u_val, uint8_t v_val,
                        uint8_t& r, uint8_t& g, uint8_t& b) noexcept {
    const int c = static_cast<int>(y_val) - 16;
    const int d = static_cast<int>(u_val) - 128;
    const int e = static_cast<int>(v_val) - 128;
    const int r_i = (298 * c + 409 * e + 128) >> 8;
    const int g_i = (298 * c - 100 * d - 208 * e + 128) >> 8;
    const int b_i = (298 * c + 516 * d + 128) >> 8;
    r = static_cast<uint8_t>(std::clamp(r_i, 0, 255));
    g = static_cast<uint8_t>(std::clamp(g_i, 0, 255));
    b = static_cast<uint8_t>(std::clamp(b_i, 0, 255));
}

inline void read_rgb_pixel(const Frame& frame, int x, int y,
                           float& r, float& g, float& b) noexcept {
    const std::size_t row_bytes = static_cast<std::size_t>(frame.stride);
    const std::size_t ux = static_cast<std::size_t>(x);
    const std::size_t uy = static_cast<std::size_t>(y);
    if (frame.format == PixelFormat::RGB888) {
        const std::size_t off = uy * row_bytes + ux * 3u;
        r = static_cast<float>(frame.data[off]);
        g = static_cast<float>(frame.data[off + 1u]);
        b = static_cast<float>(frame.data[off + 2u]);
    } else if (frame.format == PixelFormat::BGR888) {
        const std::size_t off = uy * row_bytes + ux * 3u;
        b = static_cast<float>(frame.data[off]);
        g = static_cast<float>(frame.data[off + 1u]);
        r = static_cast<float>(frame.data[off + 2u]);
    } else {
        const std::size_t y_off = uy * row_bytes + ux;
        const std::size_t uv_base = static_cast<std::size_t>(frame.height) * row_bytes;
        const std::size_t uv_off = uv_base + (uy / 2u) * row_bytes + (ux & ~1u);
        uint8_t r8 = 0, g8 = 0, b8 = 0;
        nv12_to_rgb(frame.data[y_off], frame.data[uv_off], frame.data[uv_off + 1u], r8, g8, b8);
        r = static_cast<float>(r8);
        g = static_cast<float>(g8);
        b = static_cast<float>(b8);
    }
}

}  // namespace

bool has_valid_frame_buffer(const Frame& frame) noexcept {
    if (!frame.is_valid()) {
        return false;
    }

    constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();
    const std::size_t width = static_cast<std::size_t>(frame.width);
    const std::size_t height = static_cast<std::size_t>(frame.height);
    const std::size_t row_bytes = static_cast<std::size_t>(frame.stride);

    if (frame.format == PixelFormat::NV12) {
        if (row_bytes == 0 || height > kMaxSize / row_bytes) {
            return false;
        }
        const std::size_t y_plane_bytes = height * row_bytes;
        const std::size_t uv_rows = (height + 1u) / 2u;
        if (uv_rows > kMaxSize / row_bytes) {
            return false;
        }
        const std::size_t uv_plane_bytes = uv_rows * row_bytes;
        if (y_plane_bytes > kMaxSize - uv_plane_bytes) {
            return false;
        }
        const std::size_t required = y_plane_bytes + uv_plane_bytes;
        return frame.data.size() >= required;
    }

    if (frame.format == PixelFormat::RGB888 || frame.format == PixelFormat::BGR888) {
        if (width > kMaxSize / 3u) {
            return false;
        }
        const std::size_t min_row_bytes = width * 3u;
        if (row_bytes < min_row_bytes) {
            return false;
        }
        if (height > kMaxSize / row_bytes) {
            return false;
        }
        const std::size_t required = height * row_bytes;
        return frame.data.size() >= required;
    }

    return false;
}

LetterboxParams compute_letterbox(int src_w, int src_h, int dst_w, int dst_h) {
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return LetterboxParams{};
    }

    const float scale_x = static_cast<float>(dst_w) / static_cast<float>(src_w);
    const float scale_y = static_cast<float>(dst_h) / static_cast<float>(src_h);
    const float scale = std::min(scale_x, scale_y);

    const int scaled_w = std::clamp(
        static_cast<int>(std::round(static_cast<float>(src_w) * scale)), 0, dst_w);
    const int scaled_h = std::clamp(
        static_cast<int>(std::round(static_cast<float>(src_h) * scale)), 0, dst_h);

    LetterboxParams params;
    params.src_w = src_w;
    params.src_h = src_h;
    params.dst_w = dst_w;
    params.dst_h = dst_h;
    params.scale = scale;
    params.pad_x = (dst_w - scaled_w) / 2;
    params.pad_y = (dst_h - scaled_h) / 2;
    return params;
}

BoundingBox unproject_letterbox_box(const BoundingBox& model_box,
                                    const LetterboxParams& params) {
    if (params.scale <= 0.0f || params.src_w <= 0 || params.src_h <= 0 ||
        params.dst_w <= 0 || params.dst_h <= 0) {
        return BoundingBox{};
    }

    const float dst_w_f = static_cast<float>(params.dst_w);
    const float dst_h_f = static_cast<float>(params.dst_h);
    const float src_w_f = static_cast<float>(params.src_w);
    const float src_h_f = static_cast<float>(params.src_h);
    const float pad_x_f = static_cast<float>(params.pad_x);
    const float pad_y_f = static_cast<float>(params.pad_y);

    const float mx1 = model_box.x * dst_w_f;
    const float my1 = model_box.y * dst_h_f;
    const float mx2 = (model_box.x + model_box.width) * dst_w_f;
    const float my2 = (model_box.y + model_box.height) * dst_h_f;

    const float sx1 = (mx1 - pad_x_f) / params.scale;
    const float sy1 = (my1 - pad_y_f) / params.scale;
    const float sx2 = (mx2 - pad_x_f) / params.scale;
    const float sy2 = (my2 - pad_y_f) / params.scale;

    const float nx1 = clamp01(sx1 / src_w_f);
    const float ny1 = clamp01(sy1 / src_h_f);
    const float nx2 = clamp01(sx2 / src_w_f);
    const float ny2 = clamp01(sy2 / src_h_f);

    BoundingBox result;
    result.x = nx1;
    result.y = ny1;
    result.width = std::max(0.0f, nx2 - nx1);
    result.height = std::max(0.0f, ny2 - ny1);
    return result;
}

float compute_iou(const BoundingBox& a, const BoundingBox& b) {
    if (!is_finite_box(a) || !is_finite_box(b)) {
        return 0.0f;
    }

    const float area_a = a.area();
    const float area_b = b.area();
    if (!std::isfinite(area_a) || !std::isfinite(area_b) ||
        area_a <= 0.0f || area_b <= 0.0f) {
        return 0.0f;
    }

    const float inter_x1 = std::max(a.x, b.x);
    const float inter_y1 = std::max(a.y, b.y);
    const float inter_x2 = std::min(a.x + a.width, b.x + b.width);
    const float inter_y2 = std::min(a.y + a.height, b.y + b.height);

    const float inter_w = std::max(0.0f, inter_x2 - inter_x1);
    const float inter_h = std::max(0.0f, inter_y2 - inter_y1);
    const float inter_area = inter_w * inter_h;
    if (!std::isfinite(inter_area) || inter_area <= 0.0f) {
        return 0.0f;
    }

    const float union_area = area_a + area_b - inter_area;
    if (!std::isfinite(union_area) || union_area <= 0.0f) {
        return 0.0f;
    }

    return std::clamp(inter_area / union_area, 0.0f, 1.0f);
}

std::vector<Detection> apply_nms(std::vector<Detection> detections,
                                 float iou_threshold,
                                 float conf_threshold,
                                 int max_detections) {
    if (max_detections <= 0 || !std::isfinite(iou_threshold) ||
        !std::isfinite(conf_threshold)) {
        return {};
    }

    detections.erase(
        std::remove_if(detections.begin(), detections.end(),
                       [conf_threshold](const Detection& det) {
                           if (!std::isfinite(det.confidence) ||
                               det.confidence < conf_threshold) {
                               return true;
                           }
                           if (!is_finite_box(det.box)) {
                               return true;
                           }
                           const float area = det.box.area();
                           return !std::isfinite(area) || area <= 0.0f;
                       }),
        detections.end());

    std::stable_sort(detections.begin(), detections.end(),
                     [](const Detection& lhs, const Detection& rhs) {
                         return lhs.confidence > rhs.confidence;
                     });

    const std::size_t max_det_count = static_cast<std::size_t>(max_detections);
    std::vector<Detection> kept;
    kept.reserve(std::min(detections.size(), max_det_count));

    for (const auto& candidate : detections) {
        bool suppressed = false;
        for (const auto& existing : kept) {
            if (existing.class_id == candidate.class_id &&
                compute_iou(existing.box, candidate.box) > iou_threshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            kept.push_back(candidate);
            if (kept.size() >= max_det_count) {
                break;
            }
        }
    }

    return kept;
}

LetterboxParams letterbox_to_nchw_rgb(const Frame& frame,
                                      int dst_w,
                                      int dst_h,
                                      std::vector<float>& out_nchw) {
    if (!has_valid_frame_buffer(frame) || dst_w <= 0 || dst_h <= 0) {
        return LetterboxParams{};
    }

    const LetterboxParams lb = compute_letterbox(frame.width, frame.height, dst_w, dst_h);
    if (lb.scale <= 0.0f) {
        return LetterboxParams{};
    }

    const int scaled_w = std::clamp(
        static_cast<int>(std::round(static_cast<float>(frame.width) * lb.scale)), 0, dst_w);
    const int scaled_h = std::clamp(
        static_cast<int>(std::round(static_cast<float>(frame.height) * lb.scale)), 0, dst_h);

    const std::size_t plane_size = static_cast<std::size_t>(dst_w) * static_cast<std::size_t>(dst_h);
    constexpr float kPadVal = 114.0f / 255.0f;
    out_nchw.assign(plane_size * 3u, kPadVal);

    if (scaled_w <= 0 || scaled_h <= 0) {
        return lb;
    }

    float* dst_r = out_nchw.data();
    float* dst_g = dst_r + plane_size;
    float* dst_b = dst_g + plane_size;

    const float scale_x = static_cast<float>(frame.width) / static_cast<float>(scaled_w);
    const float scale_y = static_cast<float>(frame.height) / static_cast<float>(scaled_h);
    const float inv255 = 1.0f / 255.0f;

    for (int dy = 0; dy < scaled_h; ++dy) {
        const float gy = std::clamp(((static_cast<float>(dy) + 0.5f) * scale_y) - 0.5f,
                                    0.0f, static_cast<float>(frame.height - 1));
        const int y0 = static_cast<int>(std::floor(gy));
        const int y1 = std::min(y0 + 1, frame.height - 1);
        const float wy1 = gy - static_cast<float>(y0);
        const float wy0 = 1.0f - wy1;

        const std::size_t dst_row =
            static_cast<std::size_t>(lb.pad_y + dy) * static_cast<std::size_t>(dst_w) +
            static_cast<std::size_t>(lb.pad_x);

        for (int dx = 0; dx < scaled_w; ++dx) {
            const float gx = std::clamp(((static_cast<float>(dx) + 0.5f) * scale_x) - 0.5f,
                                        0.0f, static_cast<float>(frame.width - 1));
            const int x0 = static_cast<int>(std::floor(gx));
            const int x1 = std::min(x0 + 1, frame.width - 1);
            const float wx1 = gx - static_cast<float>(x0);
            const float wx0 = 1.0f - wx1;

            float r00 = 0.0f, g00 = 0.0f, b00 = 0.0f;
            float r01 = 0.0f, g01 = 0.0f, b01 = 0.0f;
            float r10 = 0.0f, g10 = 0.0f, b10 = 0.0f;
            float r11 = 0.0f, g11 = 0.0f, b11 = 0.0f;

            read_rgb_pixel(frame, x0, y0, r00, g00, b00);
            read_rgb_pixel(frame, x1, y0, r01, g01, b01);
            read_rgb_pixel(frame, x0, y1, r10, g10, b10);
            read_rgb_pixel(frame, x1, y1, r11, g11, b11);

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;

            const std::size_t out_idx = dst_row + static_cast<std::size_t>(dx);
            dst_r[out_idx] = (w00 * r00 + w01 * r01 + w10 * r10 + w11 * r11) * inv255;
            dst_g[out_idx] = (w00 * g00 + w01 * g01 + w10 * g10 + w11 * g11) * inv255;
            dst_b[out_idx] = (w00 * b00 + w01 * b01 + w10 * b10 + w11 * b11) * inv255;
        }
    }

    return lb;
}

std::vector<Detection> decode_yolo_output(const float* data,
                                          const std::vector<int64_t>& shape,
                                          const LetterboxParams& lb,
                                          float conf_threshold,
                                          const std::vector<std::string>& class_names) {
    if (!data || shape.size() != 3 || lb.dst_w <= 0 || lb.dst_h <= 0 || lb.scale <= 0.0f) {
        return {};
    }

    const int64_t d1 = shape[1];
    const int64_t d2 = shape[2];
    if (d1 <= 0 || d2 <= 0) {
        return {};
    }

    // Standard Ultralytics YOLO11 export is [1, 4+C, N], e.g. [1, 5, 2100].
    // Also support transposed [1, N, 4+C] if d2 < d1 and d2 >= 5.
    bool channels_first = true;
    int64_t num_attrs = d1;
    int64_t num_anchors = d2;
    if (d2 < d1 && d2 >= 5 && d1 > 16) {
        channels_first = false;
        num_attrs = d2;
        num_anchors = d1;
    }

    if (num_attrs < 5) {
        return {};
    }

    const int num_classes = static_cast<int>(num_attrs - 4);
    const float inv_dst_w = 1.0f / static_cast<float>(lb.dst_w);
    const float inv_dst_h = 1.0f / static_cast<float>(lb.dst_h);

    std::vector<Detection> raw;
    raw.reserve(64);

    for (int64_t a = 0; a < num_anchors; ++a) {
        auto read_attr = [&](int attr_idx) -> float {
            if (channels_first) {
                return data[static_cast<std::size_t>(attr_idx) * static_cast<std::size_t>(num_anchors) +
                            static_cast<std::size_t>(a)];
            }
            return data[static_cast<std::size_t>(a) * static_cast<std::size_t>(num_attrs) +
                        static_cast<std::size_t>(attr_idx)];
        };

        int best_cls = 0;
        float best_score = read_attr(4);
        for (int c = 1; c < num_classes; ++c) {
            const float s = read_attr(4 + c);
            if (s > best_score) {
                best_score = s;
                best_cls = c;
            }
        }

        if (!std::isfinite(best_score) || best_score < conf_threshold) {
            continue;
        }

        const float cx = read_attr(0);
        const float cy = read_attr(1);
        const float w = read_attr(2);
        const float h = read_attr(3);
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h) ||
            w <= 0.0f || h <= 0.0f) {
            continue;
        }

        BoundingBox model_box;
        model_box.x = (cx - 0.5f * w) * inv_dst_w;
        model_box.y = (cy - 0.5f * h) * inv_dst_h;
        model_box.width = w * inv_dst_w;
        model_box.height = h * inv_dst_h;

        BoundingBox unprojected = unproject_letterbox_box(model_box, lb);
        if (unprojected.area() <= 0.0f) {
            continue;
        }

        Detection det;
        det.class_id = best_cls;
        if (best_cls >= 0 && static_cast<std::size_t>(best_cls) < class_names.size()) {
            det.label = class_names[static_cast<std::size_t>(best_cls)];
        } else {
            det.label = "class_" + std::to_string(best_cls);
        }
        det.confidence = best_score;
        det.box = unprojected;
        raw.push_back(std::move(det));
    }

    return raw;
}

MockEdgeDetector::MockEdgeDetector(int input_width,
                                   int input_height,
                                   float conf_threshold,
                                   float nms_iou_threshold,
                                   uint32_t simulated_infer_ms)
    : input_width_(input_width),
      input_height_(input_height),
      conf_threshold_(conf_threshold),
      nms_iou_threshold_(nms_iou_threshold),
      simulated_infer_ms_(simulated_infer_ms) {}

std::string MockEdgeDetector::name() const {
    return "MockEdgeDetector";
}

std::vector<Detection> MockEdgeDetector::infer(const Frame& frame) {
    return infer_detailed(frame).detections;
}

InferResult MockEdgeDetector::infer_detailed(const Frame& frame) {
    InferResult res;
    if (!has_valid_frame_buffer(frame)) {
        return res;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const LetterboxParams lb =
        compute_letterbox(frame.width, frame.height, input_width_, input_height_);
    if (lb.scale <= 0.0f) {
        return res;
    }
    const auto t1 = std::chrono::steady_clock::now();

    if (simulated_infer_ms_ > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(simulated_infer_ms_));
    }

    int min_x = frame.width;
    int min_y = frame.height;
    int max_x = -1;
    int max_y = -1;
    std::size_t bright_pixels = 0;

    constexpr uint8_t kBrightThreshold = 200;
    const std::size_t row_bytes = static_cast<std::size_t>(frame.stride);

    if (frame.format == PixelFormat::NV12) {
        for (int y = 0; y < frame.height; ++y) {
            const std::size_t row_offset = static_cast<std::size_t>(y) * row_bytes;
            for (int x = 0; x < frame.width; ++x) {
                const uint8_t luma = frame.data[row_offset + static_cast<std::size_t>(x)];
                if (luma > kBrightThreshold) {
                    min_x = std::min(min_x, x);
                    min_y = std::min(min_y, y);
                    max_x = std::max(max_x, x);
                    max_y = std::max(max_y, y);
                    ++bright_pixels;
                }
            }
        }
    } else {
        for (int y = 0; y < frame.height; ++y) {
            const std::size_t row_offset = static_cast<std::size_t>(y) * row_bytes;
            for (int x = 0; x < frame.width; ++x) {
                const std::size_t px_offset = row_offset + static_cast<std::size_t>(x) * 3u;
                const uint8_t c0 = frame.data[px_offset];
                const uint8_t c1 = frame.data[px_offset + 1u];
                const uint8_t c2 = frame.data[px_offset + 2u];
                if (std::max({c0, c1, c2}) > kBrightThreshold) {
                    min_x = std::min(min_x, x);
                    min_y = std::min(min_y, y);
                    max_x = std::max(max_x, x);
                    max_y = std::max(max_y, y);
                    ++bright_pixels;
                }
            }
        }
    }
    const auto t2 = std::chrono::steady_clock::now();

    if (bright_pixels > 0 && max_x >= min_x && max_y >= min_y) {
        const float dst_w_f = static_cast<float>(lb.dst_w);
        const float dst_h_f = static_cast<float>(lb.dst_h);
        const float pad_x_f = static_cast<float>(lb.pad_x);
        const float pad_y_f = static_cast<float>(lb.pad_y);

        const float mx1 = (static_cast<float>(min_x) * lb.scale + pad_x_f) / dst_w_f;
        const float my1 = (static_cast<float>(min_y) * lb.scale + pad_y_f) / dst_h_f;
        const float mx2 = (static_cast<float>(max_x + 1) * lb.scale + pad_x_f) / dst_w_f;
        const float my2 = (static_cast<float>(max_y + 1) * lb.scale + pad_y_f) / dst_h_f;

        BoundingBox model_box;
        model_box.x = mx1;
        model_box.y = my1;
        model_box.width = std::max(0.0f, mx2 - mx1);
        model_box.height = std::max(0.0f, my2 - my1);

        Detection det;
        det.class_id = 0;
        det.label = "target";
        det.confidence = 0.95f;
        det.box = unproject_letterbox_box(model_box, lb);

        std::vector<Detection> detections;
        detections.push_back(std::move(det));
        res.detections = apply_nms(std::move(detections), nms_iou_threshold_, conf_threshold_);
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

}  // namespace edge_vision
