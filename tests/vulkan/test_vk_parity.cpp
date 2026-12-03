// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/core/metrics.hpp"
#include "cynkp/core/session_cpu.hpp"
#include "cynkp/core/synthetic_scene.hpp"
#include "cynkp/vk/session_vk.hpp"
#include "cynkp/vk/trainer_vk.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

namespace {

cynkp::vk::StandaloneVkDevice& sharedVkDevice() {
    static auto res = cynkp::vk::StandaloneVkDevice::create(0u);
    REQUIRE_MESSAGE(res.ok(), res.status().message);
    return res.value();
}

float maxRgbDiff(std::span<const cynkp::Vec4> a, std::span<const cynkp::Vec4> b) {
    float md = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        md = std::max(md, std::fabs(a[i].x - b[i].x));
        md = std::max(md, std::fabs(a[i].y - b[i].y));
        md = std::max(md, std::fabs(a[i].z - b[i].z));
    }
    return md;
}

float meanRgbDiff(std::span<const cynkp::Vec4> a, std::span<const cynkp::Vec4> b) {
    double sum = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        sum += std::fabs(a[i].x - b[i].x) + std::fabs(a[i].y - b[i].y) + std::fabs(a[i].z - b[i].z);
    }
    return (n > 0u) ? static_cast<float>(sum / (3.0 * static_cast<double>(n))) : 0.0f;
}

} // namespace

TEST_CASE("Vulkan CPU vs GPU parity: Analytical Mode 1 (Upscale) & Mode 2 (Denoise + A-Trous)") {
    auto& dev = sharedVkDevice();
    MESSAGE("Vulkan Device: ", dev.context.capabilities().deviceName);

    for (cynkp::Mode mode : {cynkp::Mode::UpscaleRaster, cynkp::Mode::DenoiseNative}) {
        cynkp::SyntheticSceneConfig scfg{};
        scfg.inputWidth = 32u;
        scfg.inputHeight = 32u;
        scfg.outputWidth = (mode == cynkp::Mode::DenoiseNative) ? 32u : 64u;
        scfg.outputHeight = scfg.outputWidth;
        scfg.numFrames = 4u;
        scfg.noisySpp = 1u;
        scfg.generateGt = false;
        const auto seq = cynkp::generateSyntheticSequence(mode, scfg);

        cynkp::CpuSessionConfig ccfg{};
        ccfg.mode = mode;
        ccfg.backend = cynkp::Backend::Analytical;
        ccfg.outputWidth = scfg.outputWidth;
        ccfg.outputHeight = scfg.outputHeight;
        auto cpuRes = cynkp::CpuNkpSession::create(ccfg, nullptr);
        REQUIRE(cpuRes.ok());

        cynkp::vk::VkSessionConfig vcfg{};
        vcfg.mode = mode;
        vcfg.backend = cynkp::Backend::Analytical;
        vcfg.inputWidth = scfg.inputWidth;
        vcfg.inputHeight = scfg.inputHeight;
        vcfg.outputWidth = scfg.outputWidth;
        vcfg.outputHeight = scfg.outputHeight;
        auto vkRes = cynkp::vk::VkNkpSession::create(dev.context, vcfg, nullptr);
        REQUIRE(vkRes.ok());

        cynkp::FrameOutputs cpuOut{}, vkOut{};
        for (uint32_t f = 0u; f < seq.size(); ++f) {
            const auto fi = seq[f].asFrameInputs(f == 0u);
            REQUIRE(cpuRes.value().processFrame(fi, cpuOut).ok());
            REQUIRE(vkRes.value().runFrameSync(dev.computeQueue, dev.commandPool, fi, vkOut).ok());
        }

        const float meanD = meanRgbDiff(cpuOut.colorHdr, vkOut.colorHdr);
        const float maxD  = maxRgbDiff(cpuOut.colorHdr, vkOut.colorHdr);
        MESSAGE("Analytical parity mode=", std::string(cynkp::modeName(mode)), " meanDiff=", meanD, " maxDiff=", maxD);
        CHECK(meanD < 2e-4f);
        CHECK(maxD < 5e-3f);
    }
}

TEST_CASE("Vulkan CPU vs GPU parity: Neural KPN backends (FP16, DP4a, CoopMat, CoopVec inline zero-copy)") {
    auto& dev = sharedVkDevice();
    const auto& caps = dev.context.capabilities();

    cynkp::SyntheticSceneConfig scfg{};
    scfg.inputWidth = 32u;
    scfg.inputHeight = 32u;
    scfg.outputWidth = 64u;
    scfg.outputHeight = 64u;
    scfg.numFrames = 3u;
    scfg.generateGt = false;
    const auto seq = cynkp::generateSyntheticSequence(cynkp::Mode::UpscaleRaster, scfg);

    auto mRes = cynkp::NkpModel::createUntrained(cynkp::Mode::UpscaleRaster, cynkp::Preset::Balanced, 3e-3f, 555ull);
    REQUIRE(mRes.ok());
    auto& model = mRes.value();

    auto runCpuRef = [&](cynnl::CpuPrecisionMode prec) {
        cynkp::CpuSessionConfig ccfg{};
        ccfg.mode = cynkp::Mode::UpscaleRaster;
        ccfg.backend = cynkp::Backend::NeuralCpu;
        ccfg.outputWidth = scfg.outputWidth;
        ccfg.outputHeight = scfg.outputHeight;
        ccfg.cpuPrecision = prec;
        auto s = cynkp::CpuNkpSession::create(ccfg, &model);
        REQUIRE(s.ok());
        cynkp::FrameOutputs out{};
        for (uint32_t f = 0u; f < seq.size(); ++f) {
            REQUIRE(s.value().processFrame(seq[f].asFrameInputs(f == 0u), out).ok());
        }
        return out;
    };

    const auto cpuFp16 = runCpuRef(cynnl::CpuPrecisionMode::Fp16Emulated);
    const auto cpuDp4a = runCpuRef(cynnl::CpuPrecisionMode::Int8Dp4aEmulated);

    struct BackendCheck {
        cynkp::Backend backend;
        bool supported;
        const cynkp::FrameOutputs* cpuRef;
        float maxMeanDiff;
    };

    const std::vector<BackendCheck> checks = {
        {cynkp::Backend::NeuralGpuFp16,    true,                          &cpuFp16, 1e-3f},
        {cynkp::Backend::NeuralGpuDp4a,    caps.supportsDp4a,             &cpuDp4a, 2e-3f},
        {cynkp::Backend::NeuralGpuCoopMat, caps.canUseCoopMat16x16x16,    &cpuFp16, 2e-3f},
        {cynkp::Backend::NeuralGpuCoopVec, caps.supportsCoopVec,          &cpuFp16, 2e-3f}
    };

    for (const auto& ck : checks) {
        if (!ck.supported) {
            MESSAGE("Skipping unsupported backend on ", caps.deviceName, ": ", cynkp::backendName(ck.backend));
            continue;
        }
        cynkp::vk::VkSessionConfig vcfg{};
        vcfg.mode = cynkp::Mode::UpscaleRaster;
        vcfg.backend = ck.backend;
        vcfg.inputWidth = scfg.inputWidth;
        vcfg.inputHeight = scfg.inputHeight;
        vcfg.outputWidth = scfg.outputWidth;
        vcfg.outputHeight = scfg.outputHeight;

        auto vkRes = cynkp::vk::VkNkpSession::create(
            dev.context, vcfg, &model, dev.computeQueue, dev.commandPool);
        REQUIRE(vkRes.ok());
        CHECK(vkRes.value().activeBackend() == ck.backend);

        cynkp::FrameOutputs vkOut{};
        for (uint32_t f = 0u; f < seq.size(); ++f) {
            REQUIRE(vkRes.value().runFrameSync(dev.computeQueue, dev.commandPool, seq[f].asFrameInputs(f == 0u), vkOut).ok());
        }

        const float meanD = meanRgbDiff(ck.cpuRef->colorHdr, vkOut.colorHdr);
        const float maxD  = maxRgbDiff(ck.cpuRef->colorHdr, vkOut.colorHdr);
        MESSAGE("Neural parity backend=", std::string(cynkp::backendName(ck.backend)),
                " coopVecOpt=", vkRes.value().isCoopVecOptimalLayoutActive(),
                " meanDiff=", meanD, " maxDiff=", maxD);
        CHECK(meanD < ck.maxMeanDiff);
    }
}

TEST_CASE("Vulkan CPU vs GPU parity: KPN loss gradients for split training (Mode 1 & Mode 2/3)") {
    auto& dev = sharedVkDevice();

    // 1 frame: no history. 3 frames of a moving sequence: reprojected history, training history
    // rule and temporal loss against the reprojected previous GT (audit C5 / C6).
    for (uint32_t numFrames : {1u, 3u})
    for (bool wide : {false, true}) {
        cynkp::SyntheticSceneConfig scfg{};
        scfg.inputWidth = 32u;
        scfg.inputHeight = 32u;
        scfg.outputWidth = wide ? 32u : 64u;
        scfg.outputHeight = scfg.outputWidth;
        scfg.numFrames = numFrames;
        scfg.noisySpp = 1u;
        scfg.gtSpp = 16u;
        const auto seq = cynkp::generateSyntheticSequence(
            wide ? cynkp::Mode::DenoiseNative : cynkp::Mode::UpscaleRaster, scfg);

        auto res = cynkp::vk::verifyGpuLossGradsParity(dev.context, dev.computeQueue, seq, wide);
        REQUIRE_MESSAGE(res.ok(), res.status().message);
        const auto& p = res.value();
        MESSAGE("Loss-gradient parity frames=", numFrames, " useWideBlend=", wide,
                " maxPredDiff=", p.maxPredDiff,
                " maxGradDiff=", p.maxGradDiff,
                " maxAbsCpuGrad=", p.maxAbsCpuGrad,
                " cpuLoss=", p.cpuLoss, " gpuLoss=", p.gpuLoss);
        CHECK(p.maxPredDiff < 1e-4f);
        CHECK(p.maxGradDiff < 2e-3f);
        CHECK(p.maxAbsCpuGrad > 0.0f);
        CHECK(std::fabs(p.cpuLoss - p.gpuLoss) < 1e-3f);
    }
}

TEST_CASE("Vulkan CoopMat: row-chunked inference (frame larger than one chunk) matches the CPU reference") {
    auto& dev = sharedVkDevice();
    const auto& caps = dev.context.capabilities();
    if (!caps.canUseCoopMat16x16x16) {
        MESSAGE("Skipping: cooperative matrix unsupported on ", caps.deviceName);
        return;
    }

    // 1024 x 576 = 589824 output pixels > 524288 (one CoopMat chunk): two chunks of 512 and 64 rows.
    cynkp::SyntheticSceneConfig scfg{};
    scfg.inputWidth = 512u;
    scfg.inputHeight = 288u;
    scfg.outputWidth = 1024u;
    scfg.outputHeight = 576u;
    scfg.numFrames = 2u;
    scfg.generateGt = false;
    const auto seq = cynkp::generateSyntheticSequence(cynkp::Mode::UpscaleRaster, scfg);

    auto mRes = cynkp::NkpModel::createUntrained(cynkp::Mode::UpscaleRaster, cynkp::Preset::Balanced, 3e-3f, 777ull);
    REQUIRE(mRes.ok());
    auto& model = mRes.value();

    cynkp::CpuSessionConfig ccfg{};
    ccfg.mode = cynkp::Mode::UpscaleRaster;
    ccfg.backend = cynkp::Backend::NeuralCpu;
    ccfg.outputWidth = scfg.outputWidth;
    ccfg.outputHeight = scfg.outputHeight;
    ccfg.cpuPrecision = cynnl::CpuPrecisionMode::Fp16Emulated;
    auto cpuRes = cynkp::CpuNkpSession::create(ccfg, &model);
    REQUIRE(cpuRes.ok());
    cynkp::FrameOutputs cpuOut{};

    cynkp::vk::VkSessionConfig vcfg{};
    vcfg.mode = cynkp::Mode::UpscaleRaster;
    vcfg.backend = cynkp::Backend::NeuralGpuCoopMat;
    vcfg.inputWidth = scfg.inputWidth;
    vcfg.inputHeight = scfg.inputHeight;
    vcfg.outputWidth = scfg.outputWidth;
    vcfg.outputHeight = scfg.outputHeight;
    auto vkRes = cynkp::vk::VkNkpSession::create(dev.context, vcfg, &model, dev.computeQueue, dev.commandPool);
    REQUIRE_MESSAGE(vkRes.ok(), vkRes.status().message);
    REQUIRE(vkRes.value().activeBackend() == cynkp::Backend::NeuralGpuCoopMat);
    cynkp::FrameOutputs vkOut{};

    for (uint32_t f = 0u; f < seq.size(); ++f) {
        const auto fi = seq[f].asFrameInputs(f == 0u);
        REQUIRE(cpuRes.value().processFrame(fi, cpuOut).ok());
        REQUIRE(vkRes.value().runFrameSync(dev.computeQueue, dev.commandPool, fi, vkOut).ok());
    }

    // Worst row: a chunk that skipped or misplaced rows shows up as a row far off the reference.
    const uint32_t w = scfg.outputWidth;
    float worstRowMean = 0.0f;
    uint32_t worstRow = 0u;
    for (uint32_t y = 0u; y < scfg.outputHeight; ++y) {
        const auto a = std::span<const cynkp::Vec4>(cpuOut.colorHdr).subspan(static_cast<size_t>(y) * w, w);
        const auto b = std::span<const cynkp::Vec4>(vkOut.colorHdr).subspan(static_cast<size_t>(y) * w, w);
        const float m = meanRgbDiff(a, b);
        if (m > worstRowMean) {
            worstRowMean = m;
            worstRow = y;
        }
    }
    const float meanD = meanRgbDiff(cpuOut.colorHdr, vkOut.colorHdr);
    MESSAGE("CoopMat chunked parity 1024x576: meanDiff=", meanD, " worstRowMean=", worstRowMean, " (row ", worstRow, ")");
    CHECK(meanD < 2e-3f);
    CHECK(worstRowMean < 5e-3f);
}
