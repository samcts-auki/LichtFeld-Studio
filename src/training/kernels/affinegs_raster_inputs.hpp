#pragma once

#include "affinegs_objective.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lfs::training::kernels {
    inline std::filesystem::path affinegs_prior_path(const std::filesystem::path& root,
                                                     std::filesystem::path name) {
        if (root.empty() || name.has_root_path() || !name.has_filename() || name.filename() == "." ||
            std::find(name.begin(), name.end(), "..") != name.end())
            throw std::invalid_argument("AffineGS requires a dataset-relative image name");
        return root / "disparity" / name.replace_extension(".png");
    }

    inline std::vector<float> affinegs_sample_prior(std::vector<float> prior, int w, int h, int ow, int oh) {
        if (w <= 0 || h <= 0 || ow <= 0 || oh <= 0 || prior.size() != size_t(w) * h)
            throw std::invalid_argument("AffineGS invalid disparity raster dimensions");
        if (w == ow && h == oh) return prior;
        std::vector<float> result(size_t(ow) * oh);
        for (int y = 0; y < oh; ++y) {
            const size_t sy = ((2ULL * y + 1) * h) / (2ULL * oh);
            for (int x = 0; x < ow; ++x) {
                const size_t sx = ((2ULL * x + 1) * w) / (2ULL * ow);
                result[size_t(y) * ow + x] = prior[sy * w + sx];
            }
        }
        return result;
    }

    struct AffineGSRasterInputs {
        std::vector<float> z, normal, inv_normal_length;
    };
    struct AffineGSRasterGrad {
        std::vector<float> depth, alpha, normal;
    };

    // FastGS blends camera z and camera-facing OpenCV normals with the same
    // visibility weights. dn_model uses expected depth and unit normals.
    inline AffineGSRasterInputs affinegs_raster_inputs(std::span<const float> depth,
                                                       std::span<const float> alpha,
                                                       std::span<const float> normals) {
        const size_t n = depth.size();
        if (!n || alpha.size() != n || normals.size() != 3 * n)
            throw std::invalid_argument("AffineGS raster shape mismatch");
        AffineGSRasterInputs out{std::vector<float>(n, std::numeric_limits<float>::quiet_NaN()),
                                 std::vector<float>(3 * n, std::numeric_limits<float>::quiet_NaN()), std::vector<float>(n)};
        for (size_t i = 0; i < n; ++i) {
            if (!(alpha[i] > 0) || !std::isfinite(alpha[i])) continue;
            const float z = depth[i] / alpha[i];
            if (!(z > 0) || !std::isfinite(z)) continue;
            out.z[i] = z;
            // dn_model orients the minor axis to nonnegative dot(n, ray),
            // opposite FastGS. gsplat 1.0's legacy rasterize_gaussians uses
            // background=ones when omitted. Apply both before unit normalization.
            const float bg = 1.f - alpha[i];
            const float len = std::hypot(bg - normals[i], bg - normals[n + i], bg - normals[2 * n + i]);
            if (!(len > 0) || !std::isfinite(len)) continue;
            out.inv_normal_length[i] = 1.f / len;
            for (size_t c = 0; c < 3; ++c) out.normal[c * n + i] = (bg - normals[c * n + i]) / len;
        }
        return out;
    }

    inline AffineGSRasterGrad affinegs_raster_backward(const AffineGSRasterInputs& v,
                                                       std::span<const float> alpha,
                                                       std::span<const float> gz,
                                                       std::span<const float> gn) {
        const size_t n = v.z.size();
        if (alpha.size() != n || gz.size() != n || gn.size() != 3 * n)
            throw std::invalid_argument("AffineGS objective gradient shape mismatch");
        AffineGSRasterGrad out{std::vector<float>(n), std::vector<float>(n), std::vector<float>(3 * n)};
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(v.z[i])) continue;
            out.depth[i] = gz[i] / alpha[i];
            out.alpha[i] = -out.depth[i] * v.z[i];
            if (!v.inv_normal_length[i]) continue;
            float parallel = 0;
            for (size_t c = 0; c < 3; ++c) parallel += gn[c * n + i] * v.normal[c * n + i];
            for (size_t c = 0; c < 3; ++c) {
                size_t j = c * n + i;
                out.normal[j] = -(gn[j] - parallel * v.normal[j]) * v.inv_normal_length[i];
                out.alpha[i] += out.normal[j]; // d[(1-A)-N_c]/dA = d/dN_c = -1
            }
        }
        return out;
    }

    struct AffineGSFastGSLoss {
        float loss;
        AffineGSRasterGrad grad;
    };
    inline AffineGSFastGSLoss affinegs_fastgs_loss(const std::vector<float>& depth, const std::vector<float>& alpha,
                                                   const std::vector<float>& normal, const std::vector<float>& prior,
                                                   int w, int h, float fx, float fy, float cx, float cy) {
        const auto v = affinegs_raster_inputs(depth, alpha, normal);
        const auto obj = affinegs_objective(v.z, prior, v.normal, w, h, fx, fy, cx, cy);
        auto grad = affinegs_raster_backward(v, alpha, obj.grad_z, obj.grad_normals_chw);
        const auto finite = [](const auto& values) {
            return std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
        };
        if (!std::isfinite(obj.loss) || !finite(grad.depth) || !finite(grad.alpha) || !finite(grad.normal))
            throw std::runtime_error("Non-finite AffineGS loss or raster gradient");
        return {obj.loss, std::move(grad)};
    }

    // MoGe PNG reserves code zero for invalid. Preserve that mask across the
    // positive-sample P1/P99 clip: the *valid* low tail maps to numeric zero.
    inline void affinegs_normalize_png(std::vector<float>& disparity) {
        std::vector<float> values;
        for (float d : disparity) if (d > 0 && std::isfinite(d)) values.push_back(d);
        if (values.empty()) {
            if (disparity.empty() || !std::all_of(disparity.begin(), disparity.end(), [](float d) { return d == 0; }))
                throw std::invalid_argument("AffineGS disparity PNG has no positive pixels");
            std::fill(disparity.begin(), disparity.end(), std::numeric_limits<float>::quiet_NaN());
            return;
        }
        std::sort(values.begin(), values.end());
        const auto percentile = [&](double q) {
            const double pos = (values.size() - 1) * q;
            return std::lerp(double(values[size_t(std::floor(pos))]), double(values[size_t(std::ceil(pos))]), pos - std::floor(pos));
        };
        const double lo = percentile(0.01), hi = percentile(0.99);
        for (float& d : disparity) {
            d = d > 0 && std::isfinite(d) ? float((std::clamp(double(d), lo, hi) - lo) / (hi - lo + 1e-8))
                                          : std::numeric_limits<float>::quiet_NaN();
        }
    }
} // namespace lfs::training::kernels
