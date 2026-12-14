#include "edge_vision/inference_engine.hpp"
#include "test_common.hpp"

#include <limits>
#include <vector>

int main() {
    using namespace edge_vision;

    const auto lb = compute_letterbox(640, 480, 320, 320);
    EV_ASSERT_NEAR(lb.scale, 0.5, 1e-6);
    EV_ASSERT_EQ(lb.pad_x, 0);
    EV_ASSERT_EQ(lb.pad_y, 40);

    // Model box covering centered 640x480 region inside 320x320 -> [0, 40/320, 1, 240/320]
    BoundingBox mbox{0.25f, 40.0f / 320.0f, 0.5f, 120.0f / 320.0f};
    BoundingBox sbox = unproject_letterbox_box(mbox, lb);
    EV_ASSERT_NEAR(sbox.x, 0.25f, 1e-4);
    EV_ASSERT_NEAR(sbox.y, 0.0f, 1e-4);
    EV_ASSERT_NEAR(sbox.width, 0.5f, 1e-4);
    EV_ASSERT_NEAR(sbox.height, 0.5f, 1e-4);

    // IoU sanity
    BoundingBox a{0.1f, 0.1f, 0.4f, 0.4f};
    BoundingBox b{0.1f, 0.1f, 0.4f, 0.4f};
    EV_ASSERT_NEAR(compute_iou(a, b), 1.0f, 1e-6);
    BoundingBox c{0.6f, 0.6f, 0.2f, 0.2f};
    EV_ASSERT_NEAR(compute_iou(a, c), 0.0f, 1e-6);

    // Class-aware NMS + NaN guard
    std::vector<Detection> dets;
    dets.push_back({0, "steel_ball", 0.90f, {0.1f, 0.1f, 0.2f, 0.2f}});
    dets.push_back({0, "steel_ball", 0.70f, {0.11f, 0.11f, 0.2f, 0.2f}});
    dets.push_back({1, "other", 0.80f, {0.1f, 0.1f, 0.2f, 0.2f}});
    dets.push_back({0, "nan", std::numeric_limits<float>::quiet_NaN(), {0.2f, 0.2f, 0.1f, 0.1f}});
    auto kept = apply_nms(dets, 0.45f, 0.25f);
    EV_ASSERT_EQ(kept.size(), static_cast<std::size_t>(2));
    EV_ASSERT_EQ(kept[0].class_id, 0);
    EV_ASSERT_EQ(kept[1].class_id, 1);

    // Synthetic YOLO output [1, 5, 2]
    std::vector<int64_t> shape{1, 5, 2};
    // 2 anchors: anchor 0 at (160, 160, 64, 64) conf=0.88; anchor 1 conf=0.10
    std::vector<float> tensor{
        160.0f, 50.0f,   // cx
        160.0f, 50.0f,   // cy
        64.0f,  20.0f,   // w
        64.0f,  20.0f,   // h
        0.88f,  0.10f    // score
    };
    auto decoded = decode_yolo_output(tensor.data(), shape, lb, 0.25f, {"steel_ball"});
    EV_ASSERT_EQ(decoded.size(), static_cast<std::size_t>(1));
    EV_ASSERT_NEAR(decoded[0].confidence, 0.88f, 1e-5);
    EV_ASSERT_EQ(decoded[0].label, std::string("steel_ball"));
    return 0;
}
