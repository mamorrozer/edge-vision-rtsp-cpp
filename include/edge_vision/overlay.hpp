#pragma once

#include "edge_vision/types.hpp"

#include <vector>

namespace edge_vision {

struct HudOverlayOptions {
    bool draw_hud_banner = true;
    float fps = 0.0f;
    int64_t e2e_latency_us = 0;
    int box_thickness = 2;
};

// Draws bounding boxes, class+confidence labels, and optional top HUD bar
// directly onto an RGB888 Frame in-place.
void draw_detections_hud(Frame& frame,
                         const std::vector<Detection>& detections,
                         const HudOverlayOptions& options = {});

}  // namespace edge_vision
