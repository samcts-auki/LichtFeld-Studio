#include "training/kernels/affinegs_objective.hpp"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

namespace {
    using lfs::training::kernels::affinegs_objective;
    using lfs::training::kernels::AffineGSResult;
#include "fixtures/affinegs/oracle.inc"

    void check_vector(const std::vector<float>& got, const std::vector<float>& want) {
        ASSERT_EQ(got.size(), want.size());
        for (size_t i = 0; i < want.size(); ++i)
            EXPECT_NEAR(got[i], want[i], 4e-5f + 2e-4f * std::abs(want[i])) << "element " << i;
    }

    void check_oracle(const AffineGSResult& r, const std::vector<float>& terms,
                      const std::vector<float>& dz, const std::vector<float>& dn) {
        ASSERT_EQ(terms.size(), 3u);
        EXPECT_NEAR(r.depth_loss, terms[0], 2e-5f);
        EXPECT_NEAR(r.normal_loss, terms[1], 2e-5f);
        EXPECT_NEAR(r.l1_loss, terms[2], 2e-5f);
        EXPECT_NEAR(r.loss, terms[0] + terms[1] + terms[2], 3e-5f);
        check_vector(r.grad_z, dz);
        check_vector(r.grad_normals_chw, dn);
    }

    TEST(AffineGSObjective, CanonicalDefaultsMatchPinnedGuidedForwardAndBackward) {
        using namespace canonical;
        check_oracle(affinegs_objective(z, prior, n, 6, 5, 7.25f, 5.75f, 2.1f, 3.2f), terms, dz, dn);
    }

    TEST(AffineGSObjective, SmallReflectWindowMatchesPinnedGuidedForwardAndBackward) {
        using namespace local;
        check_oracle(affinegs_objective(z, prior, n, 7, 6, 7.25f, 5.75f, 2.1f, 3.2f, 1, 1e-4f), terms, dz, dn);
    }

    TEST(AffineGSObjective, HolesDoNotEnterStatisticsOrReceiveGradients) {
        using namespace canonical;
        auto z1 = z, p1 = prior, n1 = n;
        z1[1] = std::numeric_limits<float>::quiet_NaN();
        p1[3] = std::numeric_limits<float>::quiet_NaN();
        auto run = [&]() { return affinegs_objective(z1, p1, n1, 6, 5, 7.25f, 5.75f, 2.1f, 3.2f); };
        auto a = run();
        ASSERT_TRUE(std::isfinite(a.loss));
        EXPECT_GT(a.loss, 0.f);
        ASSERT_EQ(a.grad_z.size(), z.size());
        ASSERT_EQ(a.grad_normals_chw.size(), n.size());
        for (auto i : {1u, 3u}) {
            EXPECT_EQ(a.grad_z[i], 0.f);
            for (size_t c = 0; c < 3; ++c) {
                EXPECT_EQ(a.grad_normals_chw[i + c * z.size()], 0.f);
                n1[i + c * z.size()] = 123.f;
            }
        }
        p1[1] = .75f;
        z1[3] = 100000.f;
        auto b = run();
        EXPECT_EQ(a.loss, b.loss);
        EXPECT_EQ(a.grad_z, b.grad_z);
        EXPECT_EQ(a.grad_normals_chw, b.grad_normals_chw);
    }

    TEST(AffineGSObjective, EmptySupportOrConstantRenderIsFiniteNoOp) {
        using namespace canonical;
        for (auto value : {0.f, 2.f, std::numeric_limits<float>::quiet_NaN()}) {
            auto r = affinegs_objective(std::vector<float>(z.size(), value), prior, n, 6, 5, 7, 6, 2, 3);
            EXPECT_EQ(r.loss, 0.f);
            EXPECT_EQ(r.grad_z, std::vector<float>(z.size(), 0.f));
            EXPECT_EQ(r.grad_normals_chw, std::vector<float>(n.size(), 0.f));
        }
    }
} // namespace
