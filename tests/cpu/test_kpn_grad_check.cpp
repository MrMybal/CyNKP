// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/core/kpn.hpp"
#include "cynkp/core/math.hpp"
#include "cynkp/core/types.hpp"
#include "cynnl/core/network.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

void runGradCheckSuite(bool useWideBlend) {
    constexpr uint32_t kW = 5u;
    constexpr uint32_t kH = 4u;
    constexpr uint32_t kN = kW * kH;

    cynnl::Rng rng(useWideBlend ? 8888ull : 4444ull);
    std::vector<float> logits(kN * cynkp::kKpnOutputDim);
    std::vector<cynkp::KpnPixelContext> contexts(kN);
    std::vector<cynkp::Vec3> gt(kN);
    std::vector<cynkp::Vec3> prevGt(kN);

    for (uint32_t p = 0u; p < kN; ++p) {
        for (uint32_t k = 0u; k < cynkp::kKpnOutputDim; ++k) {
            logits[p * cynkp::kKpnOutputDim + k] = rng.nextUniform(-1.5f, 1.5f);
        }
        auto& ctx = contexts[p];
        cynkp::Vec3 sumYcc{0.0f}, sumYcc2{0.0f};
        for (uint32_t j = 0u; j < 9u; ++j) {
            ctx.neighbors[j] = {
                rng.nextUniform(0.05f, 0.90f),
                rng.nextUniform(0.05f, 0.90f),
                rng.nextUniform(0.05f, 0.90f)
            };
            const auto ycc = cynkp::rgbToYCoCg(ctx.neighbors[j]);
            sumYcc += ycc;
            sumYcc2 += ycc * ycc;
        }
        ctx.boxMeanYCoCg = sumYcc * (1.0f / 9.0f);
        ctx.boxStdYCoCg = {
            std::max(0.02f, std::sqrt(std::max(0.0f, sumYcc2.x / 9.0f - ctx.boxMeanYCoCg.x * ctx.boxMeanYCoCg.x))),
            std::max(0.02f, std::sqrt(std::max(0.0f, sumYcc2.y / 9.0f - ctx.boxMeanYCoCg.y * ctx.boxMeanYCoCg.y))),
            std::max(0.02f, std::sqrt(std::max(0.0f, sumYcc2.z / 9.0f - ctx.boxMeanYCoCg.z * ctx.boxMeanYCoCg.z)))
        };
        ctx.histRgb = {
            rng.nextUniform(0.02f, 0.95f),
            rng.nextUniform(0.02f, 0.95f),
            rng.nextUniform(0.02f, 0.95f)
        };
        ctx.wideOrDetail = useWideBlend
            ? cynkp::Vec3{rng.nextUniform(0.1f, 0.8f), rng.nextUniform(0.1f, 0.8f), rng.nextUniform(0.1f, 0.8f)}
            : cynkp::Vec3{rng.nextUniform(-0.15f, 0.15f), rng.nextUniform(-0.15f, 0.15f), rng.nextUniform(-0.15f, 0.15f)};
        ctx.histValid = (p % 5u == 0u) ? 0.0f : rng.nextUniform(0.35f, 1.0f);

        gt[p] = {
            rng.nextUniform(0.05f, 0.85f),
            rng.nextUniform(0.05f, 0.85f),
            rng.nextUniform(0.05f, 0.85f)
        };
        prevGt[p] = {
            rng.nextUniform(0.05f, 0.85f),
            rng.nextUniform(0.05f, 0.85f),
            rng.nextUniform(0.05f, 0.85f)
        };
    }

    cynkp::KpnHyperParams hp{};
    hp.useWideBlend = useWideBlend;
    hp.charbEpsilon = 1e-2f;
    hp.gradLossWeight = 0.25f;
    hp.tempLossWeight = 0.15f;

    const auto check = cynkp::checkKpnGradientsFiniteDiff(
        kW, kH, logits, contexts, gt, prevGt, hp, 2e-3f, 2e-3);

    INFO("useWideBlend=", useWideBlend,
         " maxAbsError=", check.maxAbsError,
         " maxRelError=", check.maxRelError,
         " worstPixel=", check.worstPixel,
         " worstLogit=", check.worstLogit);
    CHECK(check.passed);
    CHECK(check.maxRelError < 2e-3);

    // CyNNL >= 0.3 split training: one CpuNetwork::trainStepFromOutputGrad(g, lossGradScale / N)
    // must match the CyNKP 0.1 pseudo-target trick (trainStep with L2 on t = z - (D/2) * g), which it
    // replaces. The gradients stay far below the old +-10 clip here, so both are the same update.
    cynnl::NetworkConfig ncfg = cynkp::makeKpnNetworkConfig(cynkp::Preset::Tiny, 3e-3f, 7ull);
    auto netARes = cynnl::CpuNetwork::create(ncfg);            // LossType::External (split training)
    ncfg.loss = cynnl::LossType::L2;
    auto netBRes = cynnl::CpuNetwork::create(ncfg);            // legacy pseudo-target path
    REQUIRE(netARes.ok());
    REQUIRE(netBRes.ok());
    auto& netA = netARes.value();
    auto& netB = netBRes.value();
    REQUIRE(netA.mlpMasterParams() == netB.mlpMasterParams());

    std::vector<float> features(kN * cynkp::kKpnInputDim);
    for (float& f : features) f = rng.nextUniform(-1.0f, 1.0f);
    std::vector<float> netLogits(kN * cynkp::kKpnOutputDim);
    netA.infer(features, netLogits, kN, false);

    std::vector<float> grads(kN * cynkp::kKpnOutputDim);
    const float loss = cynkp::computeKpnLossAndGrads(kW, kH, netLogits, contexts, gt, prevGt, hp, grads);
    std::vector<float> pseudoTargets(grads.size());
    float maxAbsGrad = 0.0f;
    for (size_t i = 0; i < grads.size(); ++i) {
        maxAbsGrad = std::max(maxAbsGrad, std::fabs(grads[i]));
        pseudoTargets[i] = netLogits[i] - 0.5f * static_cast<float>(cynkp::kKpnOutputDim) * grads[i];
    }
    REQUIRE(maxAbsGrad < 10.0f);

    // CyNNL 0.4: parameters live in cynnl::Vector<T> (host allocator), copied explicitly.
    const std::vector<float> before(netA.mlpMasterParams().begin(), netA.mlpMasterParams().end());
    auto stepA = netA.trainStepFromOutputGrad(features, grads, kN, 0u, cynkp::kpnTrainGradScale(hp, kN), loss);
    REQUIRE(stepA.ok());
    CHECK(stepA.value() == loss);
    (void)netB.trainStep(features, pseudoTargets, kN, 0u);

    const auto& pa = netA.mlpMasterParams();
    const auto& pb = netB.mlpMasterParams();
    double maxUpdateDiff = 0.0;
    double maxUpdate = 0.0;
    for (size_t i = 0; i < pa.size(); ++i) {
        maxUpdateDiff = std::max(maxUpdateDiff, static_cast<double>(std::fabs(pa[i] - pb[i])));
        maxUpdate = std::max(maxUpdate, static_cast<double>(std::fabs(pa[i] - before[i])));
    }
    INFO("split-training vs pseudo-target: maxUpdate=", maxUpdate, " maxUpdateDiff=", maxUpdateDiff);
    CHECK(maxUpdate > 0.0);
    CHECK(maxUpdateDiff < 1e-2 * maxUpdate);
}

} // namespace

TEST_CASE("Finite-difference gradient check: Mode 1 (Upscale KPN + sharpen + soft YCoCg clamp + 2D grad + temporal)") {
    runGradCheckSuite(false);
}

TEST_CASE("Finite-difference gradient check: Modes 2 & 3 (Denoise/Joint KPN + wide-blend + soft YCoCg clamp + 2D grad + temporal)") {
    runGradCheckSuite(true);
}
