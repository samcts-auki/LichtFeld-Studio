#include "preprocessing/moge_disparity.hpp"
#include "preprocessing/disparity_output.hpp"
#include "core/image_io.hpp"

#include "preprocessing/preprocess.hpp"
#include "io/atomic_output_path.hpp"

#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

TEST(MogeDisparity, EncodesInverseDepthAndInvalidSupportForBothBitDepths) {
    const std::vector<float> z{1.0f, 2.0f, 4.0f, 0.0f,
                               std::numeric_limits<float>::quiet_NaN(), 8.0f};
    const std::vector<float> mask{1, 1, 1, 1, 1, 0};
    const auto eight = lfs::preprocessing::build_disparity_png<std::uint8_t>(z, mask);
    const auto sixteen = lfs::preprocessing::build_disparity_png<std::uint16_t>(z, mask);
    ASSERT_EQ(eight.size(), z.size());
    EXPECT_NEAR(static_cast<double>(eight[1]) / eight[0], 0.5, 0.01);
    EXPECT_NEAR(static_cast<double>(eight[2]) / eight[0], 0.25, 0.01);
    EXPECT_NEAR(static_cast<double>(sixteen[1]) / sixteen[0], 0.5, 0.001);
    EXPECT_NEAR(static_cast<double>(sixteen[2]) / sixteen[0], 0.25, 0.001);
    EXPECT_EQ((std::vector<std::uint8_t>{eight[3], eight[4], eight[5]}), (std::vector<std::uint8_t>{0, 0, 0}));
    EXPECT_EQ((std::vector<std::uint16_t>{sixteen[3], sixteen[4], sixteen[5]}), (std::vector<std::uint16_t>{0, 0, 0}));
    EXPECT_EQ(eight[0], 255);
    EXPECT_EQ(eight[1], 128);
    EXPECT_EQ(eight[2], 64);
    EXPECT_EQ(sixteen[0], 65535);
    EXPECT_EQ(sixteen[1], 32768);
    EXPECT_EQ(sixteen[2], 16384);
}

TEST(MogeDisparity, ResizesInferenceMapsToOriginalImageBeforeEncoding) {
    // 2x2 inference maps expanded to 4x3 using build_depth_png's floor mapping.
    const std::vector<float> z{1.0f, 2.0f, 4.0f, 8.0f};
    const std::vector<float> mask{1, 1, 0, 1};
    const auto encoded = lfs::preprocessing::build_disparity_png<std::uint16_t>(z, mask, 2, 2, 4, 3);
    ASSERT_EQ(encoded.size(), 12);
    EXPECT_EQ(encoded[0], 65535); // x 0,1 map to source x 0
    EXPECT_EQ(encoded[1], 65535);
    EXPECT_EQ(encoded[2], 32768); // source z=2; ratio preserved
    EXPECT_EQ(encoded[3], 32768);
    EXPECT_EQ(encoded[4], 65535); // floor-mapped to source row 0, z=1
    EXPECT_EQ(encoded[5], 65535);
    EXPECT_EQ(encoded[8], 0); // invalid source support remains zero
    EXPECT_EQ(encoded[9], 0);
    EXPECT_EQ(encoded[10], 8192); // valid source z=8
    EXPECT_EQ(encoded[11], 8192);
    EXPECT_NEAR(static_cast<double>(encoded[2]) / encoded[0], 0.5, 0.001);
    EXPECT_NEAR(static_cast<double>(encoded[10]) / encoded[0], 0.125, 0.001);
    EXPECT_NEAR(static_cast<double>(encoded[11]) / encoded[10], 1.0, 0.001);
}

TEST(MogeDisparity, NonFiniteReciprocalIsEncodedAsInvalid) {
    const auto encoded = lfs::preprocessing::build_disparity_png<std::uint8_t>(
        std::vector<float>{std::numeric_limits<float>::denorm_min(), 2.0f},
        std::vector<float>{1, 1});
    EXPECT_EQ(encoded[0], 0);
    EXPECT_EQ(encoded[1], 255);
}

namespace {
    namespace fs = std::filesystem;
    class DisparityOutput : public ::testing::Test {
    protected:
        fs::path root = lfs::io::make_atomic_temp_output_path(fs::temp_directory_path() / "moge-test");
        lfs::core::param::PreprocessParameters params;

        void SetUp() override {
            ASSERT_TRUE(fs::create_directory(root));
            fs::create_directories(root / "images");
            std::ofstream(root / "images/view.jpg").put('x');
            params.dataset_path = root;
            params.model_path = root / "unused.lfw";
            params.mode = lfs::core::param::PreprocessOutputMode::Disparity;
        }
        void TearDown() override { fs::remove_all(root); }
    };
}

TEST_F(DisparityOutput, DetectsDuplicateNamesEvenWhenExistingPriorWouldBeSkipped) {
    std::ofstream(root / "images/view.png").put('x');
    for (bool existing : {false, true}) {
        if (existing) {
            fs::create_directory(root / "disparity");
            std::ofstream(root / "disparity/view.png").put('x');
        }
        const auto result = lfs::preprocessing::run_preprocess_ex(params);
        EXPECT_FALSE(result.ok);
        EXPECT_NE(result.error.find("collision"), std::string::npos) << result.error;
    }
}

TEST(MogeDisparity, DegenerateValidRangeUsesMaximumCode) {
    const auto encoded = lfs::preprocessing::build_disparity_png<std::uint16_t>(
        std::vector<float>{3, 3}, std::vector<float>{1, 1});
    EXPECT_EQ(encoded, (std::vector<std::uint16_t>{65535, 65535}));
}

TEST_F(DisparityOutput, DistinctSubdirectoriesCanShareAStem) {
    for (const auto* name : {"left", "right"}) {
        fs::create_directories(root / "images" / name);
        std::ofstream(root / "images" / name / "view.jpg").put('i');
        fs::create_directories(root / "disparity" / name);
        std::ofstream(root / "disparity" / name / "view.png").put('p');
    }
    std::ofstream(root / "disparity/view.png").put('p');
    const auto result = lfs::preprocessing::run_preprocess_ex(params);
    EXPECT_TRUE(result.ok) << result.error;
    EXPECT_EQ(result.skipped, 3u);
}

TEST_F(DisparityOutput, RequiresDatasetRelativeFolder) {
    for (const fs::path& folder : {root / "absolute", fs::path("nested/../out")}) {
        params.disparity_folder = folder.string();
        const auto result = lfs::preprocessing::run_preprocess_ex(params);
        EXPECT_FALSE(result.ok);
        EXPECT_NE(result.error.find("dataset-relative"), std::string::npos) << result.error;
    }
    EXPECT_FALSE(fs::exists(root / "absolute"));
    EXPECT_FALSE(fs::exists(root / "nested"));
}

TEST_F(DisparityOutput, LinkedDirectoryOrLeafIsNotAnOutputOrSkippablePrior) {
    fs::create_directory(root / "fixture");
    const auto sample = root / "fixture/view.png";
    std::ofstream(sample).put('p');
    std::error_code ec;
    fs::create_directory_symlink(root / "fixture", root / "disparity", ec);
    if (ec) GTEST_SKIP() << ec.message();
    for (bool linked_directory : {true, false}) {
        if (!linked_directory) {
            fs::remove(root / "disparity");
            fs::create_directory(root / "disparity");
            fs::create_symlink(sample, root / "disparity/view.png");
        }
        for (bool overwrite : {false, true}) {
            params.overwrite = overwrite;
            const auto result = lfs::preprocessing::run_preprocess_ex(params);
            EXPECT_FALSE(result.ok);
            EXPECT_NE(result.error.find("disparity output"), std::string::npos) << result.error;
        }
        EXPECT_EQ(std::ifstream(sample).get(), 'p');
    }
}

TEST_F(DisparityOutput, PublishesFreshInodeAndPreservesPreviousFileOnFailure) {
    using lfs::preprocessing::detail::publish_disparity;
    const fs::path output("disparity/sub/view.png");
    const auto write = [](const fs::path& p) { std::ofstream(p).put('a'); };
    ASSERT_NO_THROW(publish_disparity(root, output, false, write));
    fs::create_hard_link(root / output, root / "saved-copy");
    EXPECT_THROW(publish_disparity(root, output, false, write), std::runtime_error);
    EXPECT_THROW(publish_disparity(root, output, true, [](const fs::path&) {
        throw std::runtime_error("encoder failed");
    }), std::runtime_error);
    EXPECT_TRUE(fs::equivalent(root / "saved-copy", root / output));
    EXPECT_EQ(std::distance(fs::directory_iterator((root / output).parent_path()), fs::directory_iterator()), 1);
    ASSERT_NO_THROW(publish_disparity(root, output, true, [](const fs::path& p) { std::ofstream(p).put('b'); }));
    EXPECT_EQ(std::ifstream(root / output).get(), 'b');
    EXPECT_EQ(std::ifstream(root / "saved-copy").get(), 'a');
}

TEST_F(DisparityOutput, PublishesReadableEightAndSixteenBitPngs) {
    const fs::path output("disparity/nested/view.png");
    const uint8_t eight[]{255, 64};
    const uint16_t sixteen[]{65535, 16384};
    for (int bits : {8, 16}) {
        const void* pixels = bits == 8 ? static_cast<const void*>(eight) : static_cast<const void*>(sixteen);
        lfs::preprocessing::detail::publish_disparity(root, output, bits == 16, [&](const fs::path& fresh_file) {
            ASSERT_TRUE(lfs::core::save_png(fresh_file, pixels, 2, 1, 1, bits, 1));
        });
        const auto [width, height, channels] = lfs::core::probe_image_info(root / output);
        EXPECT_EQ(width, 2);
        EXPECT_EQ(height, 1);
        EXPECT_EQ(channels, 1);
        EXPECT_FLOAT_EQ(lfs::core::image_quantization_step(root / output), bits == 8 ? 1.f / 255 : 1.f / 65535);
    }
}

TEST(MogeDisparity, RejectsRayDistanceCameraModels) {
    using lfs::core::CameraModelType;
    using lfs::preprocessing::require_disparity_camera_z;
    EXPECT_NO_THROW(require_disparity_camera_z(CameraModelType::PINHOLE, "view"));
    EXPECT_NO_THROW(require_disparity_camera_z(CameraModelType::ORTHO, "view"));
    for (const auto model : {CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE,
                             CameraModelType::EQUIRECTANGULAR}) {
        EXPECT_THROW(require_disparity_camera_z(model, "view"), std::runtime_error);
    }
}

TEST_F(DisparityOutput, UnreadableCameraMetadataDoesNotFallBackToPinhole) {
    std::ofstream(root / "cameras.txt") << "# no camera records\n";
    const auto result = lfs::preprocessing::run_preprocess_ex(params);
    EXPECT_FALSE(result.ok);
    EXPECT_NE(result.error.find("camera-Z"), std::string::npos) << result.error;
    EXPECT_FALSE(fs::exists(root / "disparity"));
}