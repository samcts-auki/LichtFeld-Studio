#include "core/parameters.hpp"
#include "training/kernels/affine_field.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

TEST(AffineField, RecoversLocallyVaryingScaleAndShiftFromDisparityDepthGradients) {
    constexpr int width = 20;
    constexpr int height = 12;
    std::vector<float> disparity(static_cast<std::size_t>(width * height));
    std::vector<float> depth(disparity.size());

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto i = static_cast<std::size_t>(y * width + x);
            const float D = 1.0f + 0.03f * static_cast<float>(x) + 0.02f * static_cast<float>(y);
            const float alpha = x < width / 2 ? 0.8f : 1.7f;
            const float beta = x < width / 2 ? 0.4f : -0.2f;
            depth[i] = D;
            disparity[i] = 1.0f / (alpha * D + beta);
        }
    }

    const auto fields = lfs::training::kernels::estimate_spatial_affine_fields(
        disparity, depth, width, height, /*guided_radius=*/1, /*guided_eps=*/1e-4f);

    ASSERT_EQ(fields.size(), disparity.size());
    const auto left = static_cast<std::size_t>(6 * width + 4);
    const auto right = static_cast<std::size_t>(6 * width + 15);
    EXPECT_NEAR(fields[left].scale, 0.8f, 0.08f);
    EXPECT_NEAR(fields[left].shift, 0.4f, 0.12f);
    EXPECT_NEAR(fields[right].scale, 1.7f, 0.12f);
    EXPECT_NEAR(fields[right].shift, -0.2f, 0.15f);
}

TEST(AffineField, NearFlatGradientsFallBackToStableGlobalFit) {
    constexpr int width = 40;
    constexpr int height = 20;
    constexpr float expected_scale = 0.8f;
    constexpr float expected_shift = 0.4f;
    std::vector<float> disparity(static_cast<std::size_t>(width * height));
    std::vector<float> depth(disparity.size());

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto i = static_cast<std::size_t>(y * width + x);
            const float D = 2.0f + 1e-6f * static_cast<float>(x) + 2e-7f * static_cast<float>(y);
            depth[i] = D;
            disparity[i] = 1.0f / (expected_scale * D + expected_shift);
        }
    }

    const auto fields = lfs::training::kernels::estimate_spatial_affine_fields(
        disparity, depth, width, height, /*guided_radius=*/0, /*guided_eps=*/1e-4f);

    ASSERT_EQ(fields.size(), disparity.size());
    const auto flat_region = static_cast<std::size_t>(10 * width + 30);
    EXPECT_NEAR(fields[flat_region].scale, expected_scale, 0.05f);
    EXPECT_NEAR(fields[flat_region].shift, expected_shift, 0.12f);
}

TEST(AffineField, DoesNotCreateTargetsWithoutValidRenderedDepthSupport) {
    const float invalid = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> disparity{0.5f, 0.25f};
    const auto fields = lfs::training::kernels::estimate_spatial_affine_fields(
        disparity, {invalid, invalid}, 2, 1, /*guided_radius=*/0, /*guided_eps=*/1e-4f);

    ASSERT_EQ(fields.size(), disparity.size());
    const auto targets = lfs::training::kernels::build_affinegs_target_depth(disparity, fields);
    ASSERT_EQ(targets.size(), disparity.size());
    EXPECT_FALSE(std::isfinite(targets[0]));
    EXPECT_FALSE(std::isfinite(targets[1]));
}

TEST(AffineField, RejectsInvalidShapesAndIgnoresInvalidSamples) {
    EXPECT_TRUE(lfs::training::kernels::estimate_spatial_affine_fields(
                    {1.0f}, {1.0f, 2.0f}, 2, 1, /*guided_radius=*/0, /*guided_eps=*/1e-3f).empty());

    const auto fields = lfs::training::kernels::estimate_spatial_affine_fields(
        {0.5f, std::nanf(""), 0.4f, 0.3f}, {2.0f, 2.0f, 2.5f, 3.0f}, 2, 2,
        /*guided_radius=*/0, /*guided_eps=*/1e-3f);
    ASSERT_EQ(fields.size(), 4u);
    EXPECT_TRUE(std::isfinite(fields[0].scale));
    EXPECT_TRUE(std::isfinite(fields[1].scale));
}

TEST(AffineField, GuidedFilteringToleratesInvalidDisparityPixels) {
    const float invalid = std::numeric_limits<float>::quiet_NaN();
    const auto fields = lfs::training::kernels::estimate_spatial_affine_fields(
        {0.5f, invalid, 0.25f, 0.2f}, {1.0f, 1.0f, 2.0f, 2.5f}, 4, 1,
        /*guided_radius=*/1, /*guided_eps=*/1e-4f);

    ASSERT_EQ(fields.size(), 4u);
    EXPECT_TRUE(std::isfinite(fields[0].scale));
    EXPECT_TRUE(std::isfinite(fields[2].scale));
    EXPECT_TRUE(std::isfinite(fields[3].scale));
}

TEST(AffineField, ReconstructsDetachedDepthTargetsAndMasksInvalidPixels) {
    const auto targets = lfs::training::kernels::build_affinegs_target_depth(
        {0.5f, 0.0f, 0.25f}, {{2.0f, 0.5f}, {1.0f, 0.0f}, {-1.0f, 0.0f}});

    ASSERT_EQ(targets.size(), 3u);
    EXPECT_NEAR(targets[0], 0.75f, 1e-6f);
    EXPECT_FALSE(std::isfinite(targets[1]));
    EXPECT_FALSE(std::isfinite(targets[2]));
    EXPECT_TRUE(lfs::training::kernels::build_affinegs_target_depth({0.5f}, {}).empty());
}

TEST(AffineField, OptInRequiresDepthLossAndExplicitPrecomputedDisparity) {
    using lfs::core::param::OptimizationParameters;
    OptimizationParameters params;
    EXPECT_FALSE(params.use_affinegs_loss);

    params.use_affinegs_loss = true;
    EXPECT_NE(params.validate().find("use_depth_loss"), std::string::npos);

    params.use_depth_loss = true;
    params.depth_loss_weight = 1.0f;
    params.depth_loss_mode = "ssi";
    EXPECT_NE(params.validate().find("ssi-disparity"), std::string::npos);

    params.depth_loss_mode = "ssi-disparity";
    EXPECT_NE(params.validate().find("depth_auto_generate"), std::string::npos);

    params.depth_auto_generate = false;
    ASSERT_TRUE(params.validate().empty());
    const auto restored = OptimizationParameters::from_json(params.to_json());
    EXPECT_TRUE(restored.use_affinegs_loss);
    EXPECT_TRUE(restored.use_depth_loss);
    EXPECT_EQ(restored.depth_loss_mode, "ssi-disparity");
    EXPECT_FALSE(restored.depth_auto_generate);
}
