// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/core/math.hpp"
#include "cynkp/core/metrics.hpp"
#include "cynkp/core/synthetic_scene.hpp"
#include "cynkp/vk/session_vk.hpp"
#include "cynkp/vk/trainer_vk.hpp"

#include <doctest/doctest.h>

#include <vector>

namespace {

cynkp::vk::StandaloneVkDevice& sharedVkDeviceQual() {
    static auto res = cynkp::vk::StandaloneVkDevice::create(0u);
    REQUIRE_MESSAGE(res.ok(), res.status().message);
    return res.value();
}

cynkp::QualityMetrics evalBilinearBaseline(std::span<const cynkp::SyntheticFrame> seq, uint32_t warmup) {
    cynkp::QualityMetrics avg{};
    uint32_t cnt = 0u;
    for (uint32_t f = warmup; f < seq.size(); ++f) {
        const auto& fr = seq[f];
        const uint32_t ow = fr.outputWidth;
        const uint32_t oh = fr.outputHeight;
        std::vector<cynkp::Vec4> up(static_cast<size_t>(ow) * oh);
        for (uint32_t y = 0u; y < oh; ++y) {
            for (uint32_t x = 0u; x < ow; ++x) {
                const cynkp::Vec2 uv{(static_cast<float>(x) + 0.5f) / ow, (static_cast<float>(y) + 0.5f) / oh};
                up[static_cast<size_t>(y) * ow + x] = cynkp::Vec4{
                    cynkp::sampleBilinearRgb(fr.colorHdr, fr.inputWidth, fr.inputHeight, uv), 1.0f
                };
            }
        }
        const auto m = cynkp::computeImageMetrics(up, fr.gtColorHdr, ow, oh, fr.disocclusionMask);
        avg.psnrDb += m.psnrDb;
        avg.ssim += m.ssim;
        avg.mae += m.mae;
        avg.disocclusionMae += m.disocclusionMae;
        ++cnt;
    }
    if (cnt > 0u) {
        const double inv = 1.0 / static_cast<double>(cnt);
        avg.psnrDb *= inv; avg.ssim *= inv; avg.mae *= inv; avg.disocclusionMae *= inv;
    }
    return avg;
}

} // namespace

TEST_CASE("Vulkan Mode 1 Quality (UpscaleRaster 128->256): Bilinear vs Analytical TAAU vs CyNKP Neural") {
    auto& dev = sharedVkDeviceQual();

    cynkp::SyntheticSceneConfig scfg{};
    scfg.inputWidth = 128u; scfg.inputHeight = 128u;
    scfg.outputWidth = 256u; scfg.outputHeight = 256u;
    scfg.numFrames = 10u;
    scfg.seed = 1001ull;
    const auto seq = cynkp::generateSyntheticSequence(cynkp::Mode::UpscaleRaster, scfg);
    // Held-out validation (audit C10): other noise seed, later part of the animation.
    const auto valSeq = cynkp::generateSyntheticSequence(cynkp::Mode::UpscaleRaster, cynkp::makeValidationSceneConfig(scfg));

    const auto bilin = evalBilinearBaseline(valSeq, 3u);

    cynkp::TrainConfig tcfg{};
    tcfg.mode = cynkp::Mode::UpscaleRaster;
    tcfg.preset = cynkp::Preset::Balanced;
    tcfg.backend = cynkp::TrainBackend::Gpu;
    tcfg.epochs = 14u;
    tcfg.learningRate = 5e-3f;
    tcfg.seed = 42ull;

    auto res = cynkp::vk::trainNkpModelOnContext(dev.context, dev.computeQueue, dev.commandPool, tcfg, seq, valSeq);
    REQUIRE_MESSAGE(res.ok(), res.status().message);
    const auto& rep = res.value();

    MESSAGE("Mode 1 UpscaleRaster (128->256) on ", dev.context.capabilities().deviceName,
            "\n  Bilinear        : PSNR=", bilin.psnrDb, " dB | SSIM=", bilin.ssim, " | DisoccMAE=", bilin.disocclusionMae,
            "\n  Analytical TAAU : PSNR=", rep.analyticalMetrics.psnrDb, " dB | SSIM=", rep.analyticalMetrics.ssim, " | DisoccMAE=", rep.analyticalMetrics.disocclusionMae,
            "\n  CyNKP Neural    : PSNR=", rep.neuralMetrics.psnrDb, " dB | SSIM=", rep.neuralMetrics.ssim, " | DisoccMAE=", rep.neuralMetrics.disocclusionMae);

    CHECK(rep.heldOutValidation);
    CHECK(rep.finalLoss < rep.initialLoss);
    CHECK(rep.neuralMetrics.psnrDb > bilin.psnrDb + 1.0);
    // Held-out thresholds (audit C10): the +0.5 dB of the 0.1 tests was measured on the training
    // frames; on unseen frames the Mode 1 PSNR gain is smaller while the SSIM gain stays large.
    CHECK(rep.neuralMetrics.psnrDb > rep.analyticalMetrics.psnrDb + 0.2);
    CHECK(rep.neuralMetrics.ssim > rep.analyticalMetrics.ssim + 0.02);
}

TEST_CASE("Vulkan Mode 2 Quality (DenoiseNative 128x128 1 SPP PT): Noisy vs Analytical SVGF vs CyNKP Neural") {
    auto& dev = sharedVkDeviceQual();

    cynkp::SyntheticSceneConfig scfg{};
    scfg.inputWidth = 128u; scfg.inputHeight = 128u;
    scfg.outputWidth = 128u; scfg.outputHeight = 128u;
    scfg.numFrames = 10u;
    scfg.noisySpp = 1u;
    scfg.gtSpp = 64u;
    scfg.seed = 2002ull;
    const auto seq = cynkp::generateSyntheticSequence(cynkp::Mode::DenoiseNative, scfg);
    // Held-out validation (audit C10): other noise seed, later part of the animation.
    const auto valSeq = cynkp::generateSyntheticSequence(cynkp::Mode::DenoiseNative, cynkp::makeValidationSceneConfig(scfg));

    const auto noisy = evalBilinearBaseline(valSeq, 3u);

    cynkp::TrainConfig tcfg{};
    tcfg.mode = cynkp::Mode::DenoiseNative;
    tcfg.preset = cynkp::Preset::Balanced;
    tcfg.backend = cynkp::TrainBackend::Gpu;
    tcfg.epochs = 14u;
    tcfg.learningRate = 5e-3f;
    tcfg.seed = 43ull;

    auto res = cynkp::vk::trainNkpModelOnContext(dev.context, dev.computeQueue, dev.commandPool, tcfg, seq, valSeq);
    REQUIRE_MESSAGE(res.ok(), res.status().message);
    const auto& rep = res.value();

    MESSAGE("Mode 2 DenoiseNative (128x128 1 SPP) on ", dev.context.capabilities().deviceName,
            "\n  Noisy 1 SPP     : PSNR=", noisy.psnrDb, " dB | SSIM=", noisy.ssim,
            "\n  Analytical SVGF : PSNR=", rep.analyticalMetrics.psnrDb, " dB | SSIM=", rep.analyticalMetrics.ssim,
            "\n  CyNKP Neural    : PSNR=", rep.neuralMetrics.psnrDb, " dB | SSIM=", rep.neuralMetrics.ssim);

    CHECK(rep.heldOutValidation);
    CHECK(rep.finalLoss < rep.initialLoss);
    CHECK(rep.neuralMetrics.psnrDb > noisy.psnrDb + 5.0);
    CHECK(rep.neuralMetrics.psnrDb > rep.analyticalMetrics.psnrDb + 0.5);
    CHECK(rep.neuralMetrics.ssim >= rep.analyticalMetrics.ssim);
}

TEST_CASE("Vulkan Mode 3 Quality (JointDenoiseUpscale 128x128 1 SPP -> 256x256): Single-Loop Ray Reconstruction") {
    auto& dev = sharedVkDeviceQual();

    cynkp::SyntheticSceneConfig scfg{};
    scfg.inputWidth = 128u; scfg.inputHeight = 128u;
    scfg.outputWidth = 256u; scfg.outputHeight = 256u;
    scfg.numFrames = 10u;
    scfg.noisySpp = 1u;
    scfg.gtSpp = 64u;
    scfg.seed = 3003ull;
    const auto seq = cynkp::generateSyntheticSequence(cynkp::Mode::JointDenoiseUpscale, scfg);
    // Held-out validation (audit C10): other noise seed, later part of the animation.
    const auto valSeq = cynkp::generateSyntheticSequence(cynkp::Mode::JointDenoiseUpscale, cynkp::makeValidationSceneConfig(scfg));

    const auto noisyUp = evalBilinearBaseline(valSeq, 3u);

    cynkp::TrainConfig tcfg{};
    tcfg.mode = cynkp::Mode::JointDenoiseUpscale;
    tcfg.preset = cynkp::Preset::Balanced;
    tcfg.backend = cynkp::TrainBackend::Gpu;
    tcfg.epochs = 14u;
    tcfg.learningRate = 5e-3f;
    tcfg.seed = 44ull;

    auto res = cynkp::vk::trainNkpModelOnContext(dev.context, dev.computeQueue, dev.commandPool, tcfg, seq, valSeq);
    REQUIRE_MESSAGE(res.ok(), res.status().message);
    const auto& rep = res.value();

    MESSAGE("Mode 3 JointDenoiseUpscale (128->256 1 SPP) on ", dev.context.capabilities().deviceName,
            "\n  Noisy Upscaled  : PSNR=", noisyUp.psnrDb, " dB | SSIM=", noisyUp.ssim,
            "\n  Analytical Joint: PSNR=", rep.analyticalMetrics.psnrDb, " dB | SSIM=", rep.analyticalMetrics.ssim,
            "\n  CyNKP Neural    : PSNR=", rep.neuralMetrics.psnrDb, " dB | SSIM=", rep.neuralMetrics.ssim);

    CHECK(rep.heldOutValidation);
    CHECK(rep.finalLoss < rep.initialLoss);
    CHECK(rep.neuralMetrics.psnrDb > noisyUp.psnrDb + 5.0);
    CHECK(rep.neuralMetrics.psnrDb > rep.analyticalMetrics.psnrDb + 0.5);
    CHECK(rep.neuralMetrics.ssim >= rep.analyticalMetrics.ssim);
}
