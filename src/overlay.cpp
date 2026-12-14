#include "edge_vision/overlay.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>

namespace edge_vision {
namespace {

struct Rgb {
    uint8_t r;
    uint8_t g;
    uint8_t b;
};

void set_pixel(Frame& frame, int x, int y, Rgb c) noexcept {
    if (x < 0 || y < 0 || x >= frame.width || y >= frame.height) {
        return;
    }
    const std::size_t off = static_cast<std::size_t>(y) * static_cast<std::size_t>(frame.stride) +
                            static_cast<std::size_t>(x) * 3u;
    if (off + 2u >= frame.data.size()) {
        return;
    }
    frame.data[off] = c.r;
    frame.data[off + 1u] = c.g;
    frame.data[off + 2u] = c.b;
}

void fill_rect(Frame& frame, int x0, int y0, int w, int h, Rgb c) noexcept {
    const int x1 = std::min(frame.width, x0 + w);
    const int y1 = std::min(frame.height, y0 + h);
    const int sx = std::max(0, x0);
    const int sy = std::max(0, y0);
    for (int y = sy; y < y1; ++y) {
        for (int x = sx; x < x1; ++x) {
            set_pixel(frame, x, y, c);
        }
    }
}

void draw_rect(Frame& frame, int x0, int y0, int x1, int y1, int thickness, Rgb c) noexcept {
    const int t = std::max(1, thickness);
    fill_rect(frame, x0, y0, x1 - x0 + 1, t, c);
    fill_rect(frame, x0, y1 - t + 1, x1 - x0 + 1, t, c);
    fill_rect(frame, x0, y0, t, y1 - y0 + 1, c);
    fill_rect(frame, x1 - t + 1, y0, t, y1 - y0 + 1, c);
}

// Minimal 5x7 bitmap font (5 columns x 7 rows, MSB at top)
const uint8_t* glyph_5x7(char ch) noexcept {
    static const uint8_t kBlank[5] = {0x00, 0x00, 0x00, 0x00, 0x00};
    static const uint8_t kDot[5]   = {0x00, 0x60, 0x60, 0x00, 0x00};
    static const uint8_t kColon[5] = {0x00, 0x36, 0x36, 0x00, 0x00};
    static const uint8_t kDash[5]  = {0x08, 0x08, 0x08, 0x08, 0x08};
    static const uint8_t kSlash[5] = {0x20, 0x10, 0x08, 0x04, 0x02};
    static const uint8_t kUnder[5] = {0x40, 0x40, 0x40, 0x40, 0x40};
    static const uint8_t kDigits[10][5] = {
        {0x3E, 0x51, 0x49, 0x45, 0x3E}, // 0
        {0x00, 0x42, 0x7F, 0x40, 0x00}, // 1
        {0x42, 0x61, 0x51, 0x49, 0x46}, // 2
        {0x21, 0x41, 0x45, 0x4B, 0x31}, // 3
        {0x18, 0x14, 0x12, 0x7F, 0x10}, // 4
        {0x27, 0x45, 0x45, 0x45, 0x39}, // 5
        {0x3C, 0x4A, 0x49, 0x49, 0x30}, // 6
        {0x01, 0x71, 0x09, 0x05, 0x03}, // 7
        {0x36, 0x49, 0x49, 0x49, 0x36}, // 8
        {0x06, 0x49, 0x49, 0x29, 0x1E}, // 9
    };
    static const uint8_t kUpper[26][5] = {
        {0x7E, 0x11, 0x11, 0x11, 0x7E}, // A
        {0x7F, 0x49, 0x49, 0x49, 0x36}, // B
        {0x3E, 0x41, 0x41, 0x41, 0x22}, // C
        {0x7F, 0x41, 0x41, 0x22, 0x1C}, // D
        {0x7F, 0x49, 0x49, 0x49, 0x41}, // E
        {0x7F, 0x09, 0x09, 0x09, 0x01}, // F
        {0x3E, 0x41, 0x49, 0x49, 0x7A}, // G
        {0x7F, 0x08, 0x08, 0x08, 0x7F}, // H
        {0x00, 0x41, 0x7F, 0x41, 0x00}, // I
        {0x20, 0x40, 0x41, 0x3F, 0x01}, // J
        {0x7F, 0x08, 0x14, 0x22, 0x41}, // K
        {0x7F, 0x40, 0x40, 0x40, 0x40}, // L
        {0x7F, 0x02, 0x0C, 0x02, 0x7F}, // M
        {0x7F, 0x04, 0x08, 0x10, 0x7F}, // N
        {0x3E, 0x41, 0x41, 0x41, 0x3E}, // O
        {0x7F, 0x09, 0x09, 0x09, 0x06}, // P
        {0x3E, 0x41, 0x51, 0x21, 0x5E}, // Q
        {0x7F, 0x09, 0x19, 0x29, 0x46}, // R
        {0x46, 0x49, 0x49, 0x49, 0x31}, // S
        {0x01, 0x01, 0x7F, 0x01, 0x01}, // T
        {0x3F, 0x40, 0x40, 0x40, 0x3F}, // U
        {0x1F, 0x20, 0x40, 0x20, 0x1F}, // V
        {0x3F, 0x40, 0x38, 0x40, 0x3F}, // W
        {0x63, 0x14, 0x08, 0x14, 0x63}, // X
        {0x07, 0x08, 0x70, 0x08, 0x07}, // Y
        {0x61, 0x51, 0x49, 0x45, 0x43}, // Z
    };

    if (ch >= '0' && ch <= '9') return kDigits[ch - '0'];
    const char up = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    if (up >= 'A' && up <= 'Z') return kUpper[up - 'A'];
    if (ch == '.') return kDot;
    if (ch == ':') return kColon;
    if (ch == '-') return kDash;
    if (ch == '/') return kSlash;
    if (ch == '_') return kUnder;
    return kBlank;
}

void draw_text(Frame& frame, int x, int y, const std::string& text, Rgb fg, int scale = 1) noexcept {
    const int s = std::max(1, scale);
    int cx = x;
    for (char ch : text) {
        const uint8_t* col = glyph_5x7(ch);
        for (int i = 0; i < 5; ++i) {
            const uint8_t bits = col[i];
            for (int r = 0; r < 7; ++r) {
                if ((bits >> r) & 1u) {
                    fill_rect(frame, cx + i * s, y + r * s, s, s, fg);
                }
            }
        }
        cx += 6 * s;
    }
}

}  // namespace

void draw_detections_hud(Frame& frame,
                         const std::vector<Detection>& detections,
                         const HudOverlayOptions& options) {
    if (!frame.is_valid() || frame.format != PixelFormat::RGB888 || frame.data.empty()) {
        return;
    }

    constexpr Rgb kBoxColor{0, 230, 118};
    constexpr Rgb kLabelBg{0, 140, 70};
    constexpr Rgb kTextColor{255, 255, 255};
    constexpr Rgb kHudBg{18, 22, 28};

    for (const auto& det : detections) {
        if (!std::isfinite(det.box.x) || !std::isfinite(det.box.y) ||
            !std::isfinite(det.box.width) || !std::isfinite(det.box.height)) {
            continue;
        }
        const int x0 = std::clamp(static_cast<int>(std::round(det.box.x * frame.width)), 0, frame.width - 1);
        const int y0 = std::clamp(static_cast<int>(std::round(det.box.y * frame.height)), 0, frame.height - 1);
        const int x1 = std::clamp(static_cast<int>(std::round((det.box.x + det.box.width) * frame.width)), 0, frame.width - 1);
        const int y1 = std::clamp(static_cast<int>(std::round((det.box.y + det.box.height) * frame.height)), 0, frame.height - 1);
        if (x1 <= x0 || y1 <= y0) {
            continue;
        }

        draw_rect(frame, x0, y0, x1, y1, options.box_thickness, kBoxColor);

        char buf[64];
        std::snprintf(buf, sizeof(buf), "%s %.2f",
                      det.label.empty() ? "OBJ" : det.label.c_str(),
                      static_cast<double>(det.confidence));
        const std::string tag(buf);
        const int tag_w = static_cast<int>(tag.size()) * 6 + 4;
        const int tag_y = (y0 >= 12) ? (y0 - 11) : y0;
        fill_rect(frame, x0, tag_y, tag_w, 11, kLabelBg);
        draw_text(frame, x0 + 2, tag_y + 2, tag, kTextColor, 1);
    }

    if (options.draw_hud_banner && frame.height >= 20) {
        char hud[96];
        const double e2e_ms = static_cast<double>(options.e2e_latency_us) / 1000.0;
        std::snprintf(hud, sizeof(hud), "EDGE-VISION  DET:%zu  FPS:%.1f  E2E:%.1fMS",
                      detections.size(), static_cast<double>(options.fps), e2e_ms);
        const std::string hud_str(hud);
        const int banner_w = std::min(frame.width, static_cast<int>(hud_str.size()) * 6 + 10);
        fill_rect(frame, 0, 0, banner_w, 15, kHudBg);
        draw_text(frame, 4, 4, hud_str, kTextColor, 1);
    }
}

}  // namespace edge_vision
