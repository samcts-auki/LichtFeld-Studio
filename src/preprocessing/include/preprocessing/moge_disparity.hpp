#pragma once

#include "core/camera_types.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace lfs::preprocessing {
    inline void require_disparity_camera_z(core::CameraModelType model, const std::string& image) {
        if (model != core::CameraModelType::PINHOLE && model != core::CameraModelType::ORTHO)
            throw std::runtime_error("Disparity requires camera-Z depth; non-pinhole lens priors provide ray distance: " + image);
    }

    template <typename PixelT>
    std::vector<PixelT> build_disparity_png(const std::vector<float>& z,
                                            const std::vector<float>& mask) {
        static_assert(std::is_same_v<PixelT, std::uint8_t> || std::is_same_v<PixelT, std::uint16_t>);
        if (z.size() != mask.size())
            throw std::invalid_argument("Z and mask sizes differ");
        constexpr double max_code = std::numeric_limits<PixelT>::max();
        std::vector<float> disparity(z.size(), 0.0f);
        float max_value = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < z.size(); ++i) {
            if (std::isfinite(mask[i]) && mask[i] >= 0.5f && std::isfinite(z[i]) && z[i] > 0.0f) {
                disparity[i] = 1.0f / z[i];
                if (std::isfinite(disparity[i])) {
                    max_value = std::max(max_value, disparity[i]);
                }
            }
        }
        std::vector<PixelT> result(z.size(), 0);
        if (!std::isfinite(max_value)) return result;
        for (std::size_t i = 0; i < z.size(); ++i) {
            if (std::isfinite(disparity[i]) && disparity[i] > 0.0f)
                result[i] = static_cast<PixelT>(std::clamp(std::lround(disparity[i] / max_value * max_code), 1l, static_cast<long>(max_code)));
        }
        return result;
    }

    template <typename PixelT>
    std::vector<PixelT> build_disparity_png(const std::vector<float>& z,
                                            const std::vector<float>& mask,
                                            int source_width,
                                            int source_height,
                                            int output_width,
                                            int output_height) {
        if (source_width <= 0 || source_height <= 0 || output_width <= 0 || output_height <= 0 ||
            z.size() != static_cast<std::size_t>(source_width) * source_height || mask.size() != z.size())
            throw std::invalid_argument("Invalid disparity source or output dimensions");
        std::vector<float> resized_z(static_cast<std::size_t>(output_width) * output_height);
        std::vector<float> resized_mask(resized_z.size());
        for (int y = 0; y < output_height; ++y) {
            const int sy = std::min(source_height - 1, static_cast<int>((static_cast<int64_t>(y) * source_height) / output_height));
            for (int x = 0; x < output_width; ++x) {
                const int sx = std::min(source_width - 1, static_cast<int>((static_cast<int64_t>(x) * source_width) / output_width));
                const auto source = static_cast<std::size_t>(sy) * source_width + sx;
                const auto target = static_cast<std::size_t>(y) * output_width + x;
                resized_z[target] = z[source];
                resized_mask[target] = mask[source];
            }
        }
        return build_disparity_png<PixelT>(resized_z, resized_mask);
    }
}