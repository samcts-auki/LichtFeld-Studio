/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

namespace lfs::training::kernels {
    struct SpatialAffine {
        float scale = 1.0f;
        float shift = 0.0f;
    };

    namespace detail {
        inline std::vector<float> box_mean(
            const std::vector<float>& input, const int width, const int height, const int radius) {
            const int stride = width + 1;
            std::vector<double> integral(static_cast<std::size_t>(width + 1) * (height + 1), 0.0);
            for (int y = 0; y < height; ++y) {
                double row_sum = 0.0;
                for (int x = 0; x < width; ++x) {
                    row_sum += input[static_cast<std::size_t>(y) * width + x];
                    integral[static_cast<std::size_t>(y + 1) * stride + x + 1] =
                        integral[static_cast<std::size_t>(y) * stride + x + 1] + row_sum;
                }
            }

            std::vector<float> output(input.size());
            for (int y = 0; y < height; ++y) {
                const int y0 = std::max(0, y - radius);
                const int y1 = std::min(height, y + radius + 1);
                for (int x = 0; x < width; ++x) {
                    const int x0 = std::max(0, x - radius);
                    const int x1 = std::min(width, x + radius + 1);
                    const auto at = [&integral, stride](const int px, const int py) {
                        return integral[static_cast<std::size_t>(py) * stride + px];
                    };
                    const double sum = at(x1, y1) - at(x0, y1) - at(x1, y0) + at(x0, y0);
                    output[static_cast<std::size_t>(y) * width + x] =
                        static_cast<float>(sum / ((x1 - x0) * (y1 - y0)));
                }
            }
            return output;
        }

        inline std::vector<float> guided_filter(
            const std::vector<float>& guide, const std::vector<float>& source,
            const int width, const int height, const int radius, const float epsilon) {
            if (radius == 0) {
                return source;
            }
            const auto mean_guide = box_mean(guide, width, height, radius);
            const auto mean_source = box_mean(source, width, height, radius);
            std::vector<float> guide_sq(guide.size());
            std::vector<float> guide_source(guide.size());
            for (std::size_t i = 0; i < guide.size(); ++i) {
                guide_sq[i] = guide[i] * guide[i];
                guide_source[i] = guide[i] * source[i];
            }
            const auto mean_guide_sq = box_mean(guide_sq, width, height, radius);
            const auto mean_guide_source = box_mean(guide_source, width, height, radius);
            std::vector<float> a(guide.size());
            std::vector<float> b(guide.size());
            for (std::size_t i = 0; i < guide.size(); ++i) {
                const float variance = std::max(0.0f, mean_guide_sq[i] - mean_guide[i] * mean_guide[i]);
                a[i] = (mean_guide_source[i] - mean_guide[i] * mean_source[i]) / (variance + epsilon);
                b[i] = mean_source[i] - a[i] * mean_guide[i];
            }
            const auto mean_a = box_mean(a, width, height, radius);
            const auto mean_b = box_mean(b, width, height, radius);
            std::vector<float> result(guide.size());
            for (std::size_t i = 0; i < guide.size(); ++i) {
                result[i] = mean_a[i] * guide[i] + mean_b[i];
            }
            return result;
        }

        inline float quantile(std::vector<float> values, const float q) {
            if (values.empty()) {
                return 0.0f;
            }
            const auto index = static_cast<std::size_t>(q * static_cast<float>(values.size() - 1));
            std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(index), values.end());
            return values[index];
        }

        inline bool valid_pair(const float disparity, const float depth) {
            return std::isfinite(disparity) && std::isfinite(depth) && disparity > 0.0f && depth > 0.0f;
        }
    } // namespace detail

    // Estimate the AffineGS per-pixel fields for 1/disparity = alpha * depth + beta.
    // The scale estimate follows the paper's finite-difference relation
    // alpha = |grad(disparity)| / (disparity^2 * |grad(depth)| + eps).
    // A disparity-guided filter smooths fields within surfaces while retaining
    // discontinuities at disparity edges. This host helper is intended for
    // host computation when the opt-in experimental AffineGS mode is enabled.
    inline std::vector<SpatialAffine> estimate_spatial_affine_fields(
        const std::vector<float>& disparity, const std::vector<float>& depth,
        const int width, const int height, const int guided_radius, const float guided_eps) {
        if (width <= 0 || height <= 0 || guided_radius < 0 ||
            !std::isfinite(guided_eps) || guided_eps <= 0.0f ||
            disparity.size() != static_cast<std::size_t>(width) * static_cast<std::size_t>(height) ||
            depth.size() != disparity.size()) {
            return {};
        }

        std::vector<float> guide(disparity.size());
        std::vector<float> valid_disparities;
        std::vector<float> scales(disparity.size(), 1.0f);
        std::vector<float> shifts(disparity.size(), 0.0f);
        std::vector<float> valid_scales;
        valid_scales.reserve(disparity.size());
        valid_disparities.reserve(disparity.size());
        double sum_depth = 0.0;
        double sum_depth_sq = 0.0;
        double sum_inverse_disparity = 0.0;
        double sum_depth_inverse_disparity = 0.0;
        size_t valid_count = 0;
        for (std::size_t i = 0; i < disparity.size(); ++i) {
            if (!detail::valid_pair(disparity[i], depth[i])) {
                continue;
            }
            const double inverse_disparity = 1.0 / static_cast<double>(disparity[i]);
            const double z = depth[i];
            valid_disparities.push_back(disparity[i]);
            sum_depth += z;
            sum_depth_sq += z * z;
            sum_inverse_disparity += inverse_disparity;
            sum_depth_inverse_disparity += z * inverse_disparity;
            ++valid_count;
        }
        const float guide_fallback = detail::quantile(valid_disparities, 0.5f);
        for (std::size_t i = 0; i < disparity.size(); ++i) {
            guide[i] = detail::valid_pair(disparity[i], depth[i]) ? disparity[i] : guide_fallback;
        }
        if (valid_count == 0) {
            const float invalid = std::numeric_limits<float>::quiet_NaN();
            return std::vector<SpatialAffine>(disparity.size(), SpatialAffine{invalid, invalid});
        }
        const double n = static_cast<double>(valid_count);
        const double mean_depth = sum_depth / n;
        const double mean_inverse_disparity = sum_inverse_disparity / n;
        const double depth_variance = sum_depth_sq / n - mean_depth * mean_depth;
        double global_scale = 1.0;
        double global_shift = mean_inverse_disparity - mean_depth;
        if (depth_variance > 1e-12) {
            const double covariance = sum_depth_inverse_disparity / n -
                                      mean_depth * mean_inverse_disparity;
            const double fit_scale = covariance / depth_variance;
            if (std::isfinite(fit_scale) && fit_scale > 1e-6) {
                global_scale = fit_scale;
                global_shift = mean_inverse_disparity - global_scale * mean_depth;
            }
        }
        if (!std::isfinite(global_shift)) {
            global_scale = 1.0;
            global_shift = 0.0;
        }
        std::fill(scales.begin(), scales.end(), static_cast<float>(global_scale));
        std::fill(shifts.begin(), shifts.end(), static_cast<float>(global_shift));

        const auto sample_or = [&](const std::vector<float>& image, const int x, const int y,
                                   const float fallback) {
            const auto i = static_cast<std::size_t>(y) * width + x;
            return detail::valid_pair(disparity[i], depth[i]) ? image[i] : fallback;
        };

        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const auto i = static_cast<std::size_t>(y) * width + x;
                if (!detail::valid_pair(disparity[i], depth[i])) {
                    continue;
                }
                const int xl = std::max(0, x - 1);
                const int xr = std::min(width - 1, x + 1);
                const int yt = std::max(0, y - 1);
                const int yb = std::min(height - 1, y + 1);
                const float d = disparity[i];
                const float D = depth[i];
                const float ddx = (sample_or(disparity, xr, y, d) - sample_or(disparity, xl, y, d)) /
                                   static_cast<float>(std::max(1, xr - xl));
                const float ddy = (sample_or(disparity, x, yb, d) - sample_or(disparity, x, yt, d)) /
                                   static_cast<float>(std::max(1, yb - yt));
                const float dDx = (sample_or(depth, xr, y, D) - sample_or(depth, xl, y, D)) /
                                  static_cast<float>(std::max(1, xr - xl));
                const float dDy = (sample_or(depth, x, yb, D) - sample_or(depth, x, yt, D)) /
                                  static_cast<float>(std::max(1, yb - yt));
                const float disparity_gradient = std::hypot(ddx, ddy);
                const float depth_gradient = std::hypot(dDx, dDy);
                // The finite-difference ratio is ill-conditioned when either
                // local gradient is near zero. Keep the global-fit fallback
                // instead of turning quantization noise into a tiny scale.
                constexpr float min_reliable_gradient = 1e-5f;
                if (disparity_gradient > min_reliable_gradient &&
                    depth_gradient > min_reliable_gradient) {
                    const float alpha = disparity_gradient / (d * d * depth_gradient);
                    if (std::isfinite(alpha) && alpha > 0.0f) {
                        scales[i] = alpha;
                        shifts[i] = 1.0f / d - alpha * D;
                        valid_scales.push_back(alpha);
                    }
                }
            }
        }

        float lower = static_cast<float>(global_scale);
        float upper = static_cast<float>(global_scale);
        if (!valid_scales.empty()) {
            lower = std::max(1e-6f, detail::quantile(valid_scales, 0.05f));
            upper = std::max(lower, detail::quantile(valid_scales, 0.95f));
        }
        for (float& alpha : scales) {
            alpha = std::clamp(alpha, lower, upper);
        }
        scales = detail::guided_filter(guide, scales, width, height, guided_radius, guided_eps);
        shifts = detail::guided_filter(guide, shifts, width, height, guided_radius, guided_eps);
        for (float& alpha : scales) {
            alpha = std::clamp(alpha, lower, upper);
        }

        std::vector<SpatialAffine> fields(disparity.size());
        for (std::size_t i = 0; i < fields.size(); ++i) {
            const float alpha = std::isfinite(scales[i]) && scales[i] > 0.0f
                                    ? scales[i]
                                    : static_cast<float>(global_scale);
            const float beta = std::isfinite(shifts[i]) ? shifts[i] : static_cast<float>(global_shift);
            fields[i] = {alpha, beta};
        }
        return fields;
    }

    // Convert the estimated disparity-space affine fields into fixed depth
    // targets. The fields are computed from the current render and then treated
    // as detached constants by the trainer's depth-loss kernel.
    inline std::vector<float> build_affinegs_target_depth(
        const std::vector<float>& disparity, const std::vector<SpatialAffine>& fields) {
        if (disparity.size() != fields.size()) {
            return {};
        }
        const float invalid = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> target_depth(disparity.size(), invalid);
        for (std::size_t i = 0; i < disparity.size(); ++i) {
            const float d = disparity[i];
            const float alpha = fields[i].scale;
            const float beta = fields[i].shift;
            if (!std::isfinite(d) || d <= 0.0f || !std::isfinite(alpha) || alpha <= 0.0f ||
                !std::isfinite(beta)) {
                continue;
            }
            const float depth = (1.0f / d - beta) / alpha;
            if (std::isfinite(depth) && depth > 0.0f) {
                target_depth[i] = depth;
            }
        }
        return target_depth;
    }
} // namespace lfs::training::kernels
