#include "edge_vision/image_io.hpp"

#ifdef EDGE_VISION_HAVE_STB
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#endif

#include <cstring>

namespace edge_vision {

bool load_image_rgb(const std::string& path, Frame& out_frame, uint64_t frame_id) {
#ifdef EDGE_VISION_HAVE_STB
    int w = 0, h = 0, ch = 0;
    unsigned char* pixels = stbi_load(path.c_str(), &w, &h, &ch, 3);
    if (!pixels || w <= 0 || h <= 0) {
        if (pixels) stbi_image_free(pixels);
        return false;
    }

    out_frame.frame_id = frame_id;
    out_frame.stream_id = path;
    out_frame.pts_us = 0;
    out_frame.width = w;
    out_frame.height = h;
    out_frame.stride = w * 3;
    out_frame.format = PixelFormat::RGB888;
    const std::size_t total = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u;
    out_frame.data.resize(total);
    std::memcpy(out_frame.data.data(), pixels, total);
    stbi_image_free(pixels);
    return true;
#else
    (void)path;
    (void)out_frame;
    (void)frame_id;
    return false;
#endif
}

bool save_image_png(const std::string& path, const Frame& frame) {
#ifdef EDGE_VISION_HAVE_STB
    if (!frame.is_valid() || frame.format != PixelFormat::RGB888) {
        return false;
    }
    return stbi_write_png(path.c_str(), frame.width, frame.height, 3,
                          frame.data.data(), frame.stride) != 0;
#else
    (void)path;
    (void)frame;
    return false;
#endif
}

}  // namespace edge_vision
