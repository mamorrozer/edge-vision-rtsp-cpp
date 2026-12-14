#pragma once

#include "edge_vision/types.hpp"

#include <string>

namespace edge_vision {

bool load_image_rgb(const std::string& path, Frame& out_frame, uint64_t frame_id = 0);
bool save_image_png(const std::string& path, const Frame& frame);

}  // namespace edge_vision
