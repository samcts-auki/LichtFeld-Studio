// Standalone CPU test of the FastGS/objective boundary (no trainer or GPU required).
#include "../src/training/kernels/affinegs_raster_inputs.hpp"
#include <cmath>
#include <cstdio>
#include <stdexcept>

using namespace lfs::training::kernels;

int main() {
    std::vector<float> d{1.2f, 1.7f}, a{0.4f, 0.8f};
    // Two non-collinear, camera-facing normals in signed OpenCV CHW order.
    std::vector<float> n{0.13f, -0.16f, -0.24f, 0.48f, -0.25f, -0.31f};
    const std::vector<float> gz{0.34f, -0.7f}, gn{1, -2, 3, -4, 5, -6};
    auto check = [](bool ok, const char* why) { if (!ok) throw std::runtime_error(why); };
    auto view = affinegs_raster_inputs(d, a, n);
    check(std::abs(view.z[0] - 3.f) < 1e-6f, "expected camera depth must be D/A");
    // dn_model aligns normals to +dot(ray,axis), opposite FastGS, then
    // gsplat 1.0 legacy blends over a unit background *before* normalization.
    const float bx = 1.f - a[1] - n[1], by = 1.f - a[1] - n[3], bz = 1.f - a[1] - n[5];
    check(std::abs(view.normal[3] - by/std::hypot(bx, by, bz)) < 1e-6f, "expected signed OpenCV normal over unit background");
    auto grad = affinegs_raster_backward(view, a, gz, gn);
    auto loss = [&] {
        auto v = affinegs_raster_inputs(d, a, n);
        double l = 0;
        for (size_t i = 0; i < gz.size(); ++i) l += double(v.z[i]) * gz[i];
        for (size_t i = 0; i < gn.size(); ++i) l += double(v.normal[i]) * gn[i];
        return l;
    };
    auto differentiate = [&](auto& x, const auto& deriv) {
        for (size_t i = 0; i < x.size(); ++i) {
            float old = x[i]; x[i] = old + 0.0002f; double plus = loss();
            x[i] = old - 0.0002f; double minus = loss(); x[i] = old;
            check(std::abs((plus-minus)/0.0004 - deriv[i]) < 0.003, "raster pullback differs from finite difference");
        }
    };
    differentiate(d, grad.depth); differentiate(a, grad.alpha); differentiate(n, grad.normal);
    a[0] = 0;
    view = affinegs_raster_inputs(d, a, n);
    grad = affinegs_raster_backward(view, a, gz, gn);
    check(std::isnan(view.z[0]) && grad.depth[0] == 0 && grad.alpha[0] == 0 && grad.normal[0] == 0, "empty pixel must not contribute");
    std::vector<float> prior{0, 1, 3, 7, 101};
    affinegs_normalize_png(prior);
    check(std::isnan(prior[0]) && prior[1] == 0 && prior[4] == 1 && std::abs(prior[2] - (3.-1.06)/(98.18-1.06)) < 1e-6, "positive percentile interpolation and invalid-mask preservation");
    check(affinegs_prior_path("/dataset", "left/frame.jpg") == "/dataset/disparity/left/frame.png", "dedicated nested prior path");
    for (const auto* name : {"/absolute/file.jpg", "../depth/a.jpg", ""}) {
        bool rejected = false;
        try { (void)affinegs_prior_path("/dataset", name); } catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "unsafe image name");
    }
    auto resized = affinegs_sample_prior({0, 1, 2, 3, 4, 5, 6, 7}, 4, 2, 2, 1);
    check(resized == std::vector<float>({5, 7}), "sample at scaled pixel centers");
    // Compare the fused adapter to the objective at its own inputs. Its VJP
    // intentionally detaches the field/fit, so do not finite-difference a refit.
    constexpr int w = 7, h = 5, pixels = w*h;
    d.resize(pixels); a.resize(pixels); n.resize(3*pixels); prior.resize(pixels);
    for (int i=0; i<pixels; ++i) {
        a[i] = .4f + .01f*i; d[i] = a[i]*(2.f + .005f*i*i);
        n[i] = .02f*i; n[i+pixels] = -.1f; n[i+2*pixels] = -.5f;
        prior[i] = float(i%9) / 8.f;
    }
    auto native = affinegs_fastgs_loss(d, a, n, prior, w, h, 5, 8, 2, 3);
    auto v = affinegs_raster_inputs(d, a, n);
    auto reference = affinegs_objective(v.z, prior, v.normal, w, h, 5, 8, 2, 3);
    check(native.loss == reference.loss && native.loss > 0, "do not reweight or decay native objective");
    auto refgrad = affinegs_raster_backward(v, a, reference.grad_z, reference.grad_normals_chw);
    check(native.grad.depth == refgrad.depth && native.grad.alpha == refgrad.alpha && native.grad.normal == refgrad.normal, "pass weighted gradients exactly once");
    auto nonzero = [](const auto& values) { return std::any_of(values.begin(), values.end(), [](float g){ return std::isfinite(g) && std::abs(g) > 1e-5f; }); };
    check(nonzero(native.grad.depth) && nonzero(native.grad.alpha) && nonzero(native.grad.normal), "all three native gradient channels active");
    // An all-masked MoGe frame is a full grayscale PNG of zero codes, not a missing raster.
    prior.assign(pixels, 0.f);
    affinegs_normalize_png(prior);
    check(std::all_of(prior.begin(), prior.end(), [](float x) { return std::isnan(x); }), "all zero codes must remain holes");
    auto unsupported = affinegs_fastgs_loss(d, a, n, prior, w, h, 5, 8, 2, 3);
    const std::vector<float> zero_hw(pixels), zero_chw(3 * pixels);
    check(unsupported.loss == 0 && unsupported.grad.depth == zero_hw && unsupported.grad.alpha == zero_hw &&
          unsupported.grad.normal == zero_chw, "empty support must add no geometry loss or raster gradients");
    for (auto bad : {std::vector<float>{}, std::vector<float>{0.f, -1.f}}) {
        bool rejected = false;
        try { affinegs_normalize_png(bad); } catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "an empty or malformed raster is not an all-zero PNG");
    }
    std::puts("AffineGS raster/PNG boundary passed");
}
