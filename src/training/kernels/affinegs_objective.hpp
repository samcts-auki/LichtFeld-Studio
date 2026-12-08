/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace lfs::training::kernels {
    struct AffineGSResult {
        float loss = 0, depth_loss = 0, normal_loss = 0, l1_loss = 0; // weighted terms
        std::vector<float> grad_z, grad_normals_chw;
    };

    namespace affinegs_detail {
        using Image = std::vector<float>;
        using Indices = std::vector<std::size_t>;
        struct UV {
            float u = 0, v = 0;
        };
        using Field = std::vector<UV>;
        inline float norm(UV a) { return std::sqrt(a.u * a.u + a.v * a.v + 1e-8f); }
        inline UV scale(UV a, float k) { return {a.u * k, a.v * k}; }
        inline float dot(UV a, UV b) { return a.u * b.u + a.v * b.v; }

        // torch.quantile(..., interpolation="linear"). Remember both order
        // statistics: a clamped outlier sends its adjoint to the bound, not zero.
        struct Bound {
            std::size_t lo, hi;
            float t, value;
            void backward(Image& g, float upstream) const {
                g[lo] += (1 - t) * upstream;
                g[hi] += t * upstream;
            }
        };
        struct Cuts {
            Bound low, high;
            float clamp(float x) const { return std::clamp(x, low.value, high.value); }
        };
        inline Cuts quantiles(const Image& x, Indices order) {
            auto less = [&](std::size_t i, std::size_t j) { return x[i] == x[j] ? i < j : x[i] < x[j]; };
            auto at = [&](float q) -> Bound {
                const float rank = q * static_cast<float>(order.size() - 1);
                const auto k = static_cast<std::size_t>(rank);
                std::nth_element(order.begin(), order.begin() + k, order.end(), less);
                const auto i = order[k];
                const float t = rank - static_cast<float>(k);
                const auto j = t == 0 ? i : *std::min_element(order.begin() + k + 1, order.end(), less);
                return {i, j, t, std::lerp(x[i], x[j], t)};
            };
            return {at(.05f), at(.95f)};
        }

        // OpenCV ximgproc guidedFilter uses BORDER_REFLECT (duplicates the
        // edge pixel). Integrate one reflected period; even r >> width/height
        // costs O(HW), without allocating an 800-pixel halo around each image.
        inline void box_axis(const Image& src, Image& dst, int lines, int len,
                             std::size_t line_step, std::size_t step, int radius) {
            std::vector<double> prefix(static_cast<std::size_t>(len) + 1);
            const auto period = 2LL * len;
            for (int l = 0; l < lines; ++l) {
                const auto base = l * line_step;
                for (int x = 0; x < len; ++x)
                    prefix[x + 1] = prefix[x] + src[base + x * step];
                const auto integral = [&](std::int64_t end) {
                    auto rem = end % period;
                    if (rem < 0)
                        rem += period;
                    return ((end - rem) / period) * (2 * prefix[len]) +
                           (rem <= len ? prefix[rem] : 2 * prefix[len] - prefix[period - rem]);
                };
                for (int x = 0; x < len; ++x)
                    dst[base + x * step] = static_cast<float>((integral(x + 1LL + radius) - integral(x - 1LL * radius)) / (2LL * radius + 1));
            }
        }
        inline Image box(const Image& x, int w, int h, int r) {
            Image tmp(x.size()), y(x.size());
            box_axis(x, tmp, h, w, w, 1, r);
            box_axis(tmp, y, w, h, 1, w, r);
            return y;
        }
        inline void guided(Image& alpha, Image& beta, const Image& d, const Image& mask,
                           const Indices& valid, int w, int h, int r, float eps) {
            if (r == 0)
                return;
            const auto support = box(mask, w, h, r);
            auto mean = [&](const Image& x) {
                auto y = box(x, w, h, r);
                for (auto i : valid)
                    y[i] /= support[i];
                return y;
            };
            const auto mu = mean(d);
            Image product(d.size());
            for (auto i : valid)
                product[i] = d[i] * d[i];
            auto var = mean(product);
            for (auto i : valid)
                var[i] = std::max(0.f, var[i] - mu[i] * mu[i]) + eps;
            for (auto* src : {&alpha, &beta}) {
                for (auto i : valid)
                    product[i] = d[i] * (*src)[i];
                auto cov = mean(product), intercept = mean(*src);
                // Only fit centres in support participate in the second mean.
                for (std::size_t i = 0; i < d.size(); ++i) {
                    if (!mask[i]) {
                        cov[i] = intercept[i] = 0;
                        continue;
                    }
                    cov[i] = (cov[i] - mu[i] * intercept[i]) / var[i];
                    intercept[i] -= cov[i] * mu[i];
                }
                auto a = mean(cov), b = mean(intercept);
                for (auto i : valid)
                    (*src)[i] = a[i] * d[i] + b[i];
            }
        }

        // Forward + adjoints for the shared magnitude-MSE and direction loss.
        // Cosine uses the *unclipped* vectors. Only the magnitude MSE clips.
        inline float gradient_loss(const Field& p, const Field& target, const Indices& valid,
                                   float weight, Field& gp, Field& gt) {
            if (valid.empty())
                return 0;
            Image pn(p.size()), tn(p.size()), dp(p.size()), dt(p.size());
            for (auto i : valid) {
                pn[i] = norm(p[i]);
                tn[i] = norm(target[i]);
            }
            auto pc = quantiles(pn, valid), tc = quantiles(tn, valid);
            const float k = weight / static_cast<float>(valid.size());
            double loss = 0;
            auto propagate = [](float x, float g, const Cuts& c, float& gx, float& gl, float& gh) {
                if (x < c.low.value)
                    gl += g;
                else if (x > c.high.value)
                    gh += g;
                else
                    gx += g;
            };
            float pl = 0, ph = 0, tl = 0, th = 0;
            for (auto i : valid) {
                float delta = pc.clamp(pn[i]) - tc.clamp(tn[i]);
                UV a = scale(p[i], 1 / pn[i]), b = scale(target[i], 1 / tn[i]);
                float cos = dot(a, b);
                loss += delta * delta + (1 - cos);
                propagate(pn[i], 2 * k * delta, pc, dp[i], pl, ph);
                propagate(tn[i], -2 * k * delta, tc, dt[i], tl, th);
                gp[i] = scale({cos * a.u - b.u, cos * a.v - b.v}, k / pn[i]);
                gt[i].u += (cos * b.u - a.u) * k / tn[i];
                gt[i].v += (cos * b.v - a.v) * k / tn[i];
            }
            pc.low.backward(dp, pl);
            pc.high.backward(dp, ph);
            tc.low.backward(dt, tl);
            tc.high.backward(dt, th);
            for (auto i : valid) {
                auto a = scale(p[i], dp[i] / pn[i]), b = scale(target[i], dt[i] / tn[i]);
                gp[i].u += a.u;
                gp[i].v += a.v;
                gt[i].u += b.u;
                gt[i].v += b.v;
            }
            return static_cast<float>(loss * k);
        }
    } // namespace affinegs_detail

    // Guided/both objective at eldentse/AffineGS@0989802. z is expected
    // camera Z, not accumulated Z. disparity01 is the already-normalized prior
    // (0 and 1 are VALID); holes must be NaN. Normals are signed, unit,
    // camera-space OpenCV (+X right, +Y down, +Z forward), CHW, not encoded
    // RGB or world-space normals. Gradients are wrt these inputs, before any
    // caller-side depth division, normal normalization or frame conversion.
    inline AffineGSResult affinegs_objective(const std::vector<float>& z,
                                             const std::vector<float>& disparity01,
                                             const std::vector<float>& normals_chw,
                                             int width, int height, float fx, float fy, float cx, float cy,
                                             int radius = 800, float eps = 1.f) {
        using namespace affinegs_detail;
        const auto n = z.size();
        if (width <= 0 || height <= 0 || n != static_cast<std::size_t>(width) * height ||
            disparity01.size() != n || (!normals_chw.empty() && normals_chw.size() != 3 * n) ||
            radius < 0 || !(eps > 0 && std::isfinite(eps)) || !(fx > 0 && fy > 0) ||
            !std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) || !std::isfinite(cy))
            throw std::invalid_argument("Invalid AffineGS image shape, intrinsics or filter parameters");
        AffineGSResult out;
        out.grad_z.resize(n);
        out.grad_normals_chw.resize(normals_chw.size());
        Image mask(n), d(n);
        Indices valid, normal_valid;
        float low = std::numeric_limits<float>::infinity(), high = 0;
        std::size_t nlow = 0, nhigh = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (!(disparity01[i] >= 0 && disparity01[i] <= 1 && z[i] > 0 && std::isfinite(z[i])))
                continue;
            float inv = 1 / z[i];
            if (!std::isfinite(inv))
                continue;
            valid.push_back(i);
            mask[i] = 1;
            if (inv < low) {
                low = inv;
                nlow = 0;
            }
            if (inv > high) {
                high = inv;
                nhigh = 0;
            }
            nlow += (inv == low);
            nhigh += (inv == high);
            if (!normals_chw.empty() && std::isfinite(normals_chw[i]) &&
                std::isfinite(normals_chw[i + n]) && std::isfinite(normals_chw[i + 2 * n]))
                normal_valid.push_back(i);
        }
        if (!(low < high))
            return out;
        for (auto i : valid)
            d[i] = disparity01[i] * (high - low) + low;

        // A missing neighbour disables that central difference, as at an image
        // boundary. Use the identical stencil in reverse (scatter-add).
        auto stencil = [&](std::size_t i, auto op) {
            auto x = i % width;
            if (x > 0 && x + 1 < static_cast<std::size_t>(width) && mask[i - 1] && mask[i + 1])
                op(i - 1, i + 1, &UV::u);
            if (i >= static_cast<std::size_t>(width) && i + width < n && mask[i - width] && mask[i + width])
                op(i - width, i + width, &UV::v);
        };
        Field dz(n), dd(n);
        Image raw(n), a(n), b(n);
        for (auto i : valid) {
            stencil(i, [&](auto l, auto r, auto axis) {
                dz[i].*axis = (z[r] - z[l]) * .5f;
                dd[i].*axis = (d[r] - d[l]) * .5f;
            });
            raw[i] = norm(dd[i]) / (d[i] * d[i] * norm(dz[i]) + 1e-5f);
        }
        auto cuts = quantiles(raw, valid);
        for (auto i : valid) {
            a[i] = cuts.clamp(raw[i]);
            b[i] = 1 / d[i] - a[i] * z[i];
        }
        guided(a, b, d, mask, valid, width, height, radius, eps); // detached in upstream
        const auto filtered = a;                                  // the *second* clamp's bounds are still live
        Image reconstructed(n);
        double mean_x = 0, mean_z = 0;
        for (auto i : valid) {
            a[i] = cuts.clamp(a[i]);
            reconstructed[i] = (1 - b[i] * d[i]) / (a[i] * d[i]);
            mean_x += reconstructed[i];
            mean_z += z[i];
        }
        mean_x /= valid.size();
        mean_z /= valid.size();
        double xx = 0, xz = 0;
        for (auto i : valid) {
            const double x = reconstructed[i] - mean_x;
            xx += x * x;
            xz += x * (z[i] - mean_z);
        }
        // Centred form of the detached LS solve. A rank-deficient fit has
        // no depth anchor: omit that term, not its independent gradient terms.
        const bool fit = xx > 1e-14 * mean_x * mean_x * valid.size();
        const double slope = fit ? xz / xx : 0;
        const float wl1 = .4f / static_cast<float>(valid.size());
        Image gd(n), ga(n);
        Field p(n), gp(n), gt(n);
        double abs_sum = 0;
        for (auto i : valid) {
            if (fit) {
                double residual = slope * (reconstructed[i] - mean_x) + mean_z - z[i];
                abs_sum += std::abs(residual);
                float g = wl1 * ((residual > 0) - (residual < 0));
                out.grad_z[i] -= g;
                gd[i] -= static_cast<float>(g * slope / (a[i] * d[i] * d[i]));
                ga[i] -= static_cast<float>(g * slope * reconstructed[i] / a[i]);
            }
            p[i] = scale(dz[i], -a[i] * d[i] * d[i]);
        }
        out.l1_loss = static_cast<float>(abs_sum * wl1);
        out.depth_loss = gradient_loss(p, dd, valid, .1f, gp, gt);
        Field gzuv(n);
        for (auto i : valid) {
            float g = -dot(gp[i], dz[i]);
            ga[i] += g * d[i] * d[i];
            gd[i] += g * 2 * a[i] * d[i];
            gzuv[i] = scale(gp[i], -a[i] * d[i] * d[i]);
        }

        // Normal-derived slope uses the ray through the pixel CENTRE. Keep
        // the signs of grazing nz and of the ray/normal denominator on clamp.
        auto signed_floor = [](float x, float floor) { return x < 0 ? -std::max(-x, floor) : std::max(x, floor); };
        auto ray = [&](auto i) -> UV { return {(static_cast<float>(i % width) + .5f - cx) / fx,
                                               (static_cast<float>(i / width) + .5f - cy) / fy}; };
        Image denom(n);
        for (auto i : normal_valid) {
            auto r = ray(i);
            float nx = normals_chw[i], ny = normals_chw[i + n];
            denom[i] = signed_floor(normals_chw[i + 2 * n], 1e-4f) + nx * r.u + ny * r.v;
            float k = a[i] * d[i] * d[i] * z[i] / signed_floor(denom[i], 1e-6f);
            p[i] = {k * nx / fx, k * ny / fy};
        }
        out.normal_loss = gradient_loss(p, dd, normal_valid, .08f, gp, gt);
        for (auto i : normal_valid) {
            auto r = ray(i);
            float ng = dot(gp[i], p[i]);
            ga[i] += ng / a[i];
            gd[i] += 2 * ng / d[i];
            out.grad_z[i] += ng / z[i];
            float den = signed_floor(denom[i], 1e-6f);
            float gden = std::abs(denom[i]) >= 1e-6f ? -ng / den : 0;
            float k = a[i] * d[i] * d[i] * z[i] / den;
            out.grad_normals_chw[i] = gp[i].u * k / fx + gden * r.u;
            out.grad_normals_chw[i + n] = gp[i].v * k / fy + gden * r.v;
            out.grad_normals_chw[i + 2 * n] = std::abs(normals_chw[i + 2 * n]) >= 1e-4f ? gden : 0;
        }

        float gl = 0, gh = 0;
        for (auto i : valid) {
            if (filtered[i] < cuts.low.value)
                gl += ga[i];
            else if (filtered[i] > cuts.high.value)
                gh += ga[i];
        }
        if (gl != 0 || gh != 0) {
            Image gr(n);
            cuts.low.backward(gr, gl);
            cuts.high.backward(gr, gh);
            for (auto i : valid) {
                if (gr[i] == 0)
                    continue;
                float zn = norm(dz[i]), dn = norm(dd[i]), den = d[i] * d[i] * zn + 1e-5f;
                float gden = -gr[i] * raw[i] / den;
                gd[i] += gden * 2 * d[i] * zn;
                auto t = scale(dd[i], gr[i] / (den * dn)), s = scale(dz[i], gden * d[i] * d[i] / zn);
                gt[i].u += t.u;
                gt[i].v += t.v;
                gzuv[i].u += s.u;
                gzuv[i].v += s.v;
            }
        }
        for (auto i : valid)
            stencil(i, [&](auto l, auto r, auto axis) {
                float s = .5f * (gzuv[i].*axis), t = .5f * (gt[i].*axis);
                out.grad_z[r] += s;
                out.grad_z[l] -= s;
                gd[r] += t;
                gd[l] -= t;
            });
        double gmin = 0, gmax = 0;
        for (auto i : valid) {
            gmin += gd[i] * (1 - disparity01[i]);
            gmax += gd[i] * disparity01[i];
        }
        // torch.min/max over all pixels share the adjoint among equal extrema.
        for (auto i : valid) {
            float inv = 1 / z[i];
            if (inv == low)
                out.grad_z[i] -= static_cast<float>((gmin / nlow) * inv * inv);
            if (inv == high)
                out.grad_z[i] -= static_cast<float>((gmax / nhigh) * inv * inv);
        }
        out.loss = out.depth_loss + out.normal_loss + out.l1_loss;
        return out;
    }
} // namespace lfs::training::kernels
