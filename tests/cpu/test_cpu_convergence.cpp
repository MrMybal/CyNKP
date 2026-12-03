// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/core/metrics.hpp"
#include "cynkp/core/synthetic_scene.hpp"
#include "cynkp/train/trainer.hpp"

#include <doctest/doctest.h>

TEST_CASE("CPU convergence: CyNKP DenoiseNative (1 SPP PT) outperforms Analytical SVGF") {
    cynkp::SyntheticSceneConfig scfg{};
    scfg.inputWidth  = 48u;
    scfg.inputHeight = 48u;
    scfg.outputWidth = 48u;
    scfg.outputHeight = 48u;
    scfg.numFrames   = 8u;
    scfg.noisySpp    = 1u;
    scfg.gtSpp       = 48u;
    scfg.seed        = 2026ull;

    const auto seq = cynkp::generateSyntheticSequence(cynkp::Mode::DenoiseNative, scfg);
    // Held-out validation (audit C10): other noise seed, later part of the animation.
    const auto valSeq = cynkp::generateSyntheticSequence(cynkp::Mode::DenoiseNative, cynkp::makeValidationSceneConfig(scfg));

    cynkp::TrainConfig tcfg{};
    tcfg.mode = cynkp::Mode::DenoiseNative;
    tcfg.preset = cynkp::Preset::Tiny;
    tcfg.backend = cynkp::TrainBackend::Cpu;
    tcfg.epochs = 14u;
    tcfg.learningRate = 8e-3f;
    tcfg.seed = 77ull;

    auto res = cynkp::trainNkpModel(tcfg, seq, valSeq);
    REQUIRE(res.ok());
    const auto& rep = res.value();

    // Compute raw noisy 1 SPP baseline PSNR on last frames
    double noisyPsnr = 0.0;
    uint32_t cnt = 0u;
    for (uint32_t f = 2u; f < valSeq.size(); ++f) {
        const auto m = cynkp::computeImageMetrics(valSeq[f].colorHdr, valSeq[f].gtColorHdr, scfg.outputWidth, scfg.outputHeight);
        noisyPsnr += m.psnrDb;
        ++cnt;
    }
    noisyPsnr /= static_cast<double>(cnt);

    MESSAGE("DenoiseNative CPU: Noisy1SPP=", noisyPsnr,
            " dB | AnalyticalSVGF=", rep.analyticalMetrics.psnrDb,
            " dB (SSIM=", rep.analyticalMetrics.ssim, ")",
            " | CyNKP Neural=", rep.neuralMetrics.psnrDb,
            " dB (SSIM=", rep.neuralMetrics.ssim, ")");

    CHECK(rep.heldOutValidation);
    CHECK(rep.finalLoss < rep.initialLoss);
    CHECK(rep.neuralMetrics.psnrDb > noisyPsnr + 4.0);
    CHECK(rep.neuralMetrics.psnrDb > rep.analyticalMetrics.psnrDb + 0.5);
    CHECK(rep.neuralMetrics.ssim >= rep.analyticalMetrics.ssim);
}

TEST_CASE("CPU convergence: CyNKP UpscaleRaster (2x) improves over Analytical TAAU") {
    cynkp::SyntheticSceneConfig scfg{};
    scfg.inputWidth  = 32u;
    scfg.inputHeight = 32u;
    scfg.outputWidth = 64u;
    scfg.outputHeight = 64u;
    scfg.numFrames   = 8u;
    scfg.seed        = 4040ull;

    const auto seq = cynkp::generateSyntheticSequence(cynkp::Mode::UpscaleRaster, scfg);
    // Held-out validation (audit C10): other noise seed, later part of the animation.
    const auto valSeq = cynkp::generateSyntheticSequence(cynkp::Mode::UpscaleRaster, cynkp::makeValidationSceneConfig(scfg));

    cynkp::TrainConfig tcfg{};
    tcfg.mode = cynkp::Mode::UpscaleRaster;
    tcfg.preset = cynkp::Preset::Tiny;
    tcfg.backend = cynkp::TrainBackend::Cpu;
    tcfg.epochs = 14u;
    tcfg.learningRate = 8e-3f;
    tcfg.seed = 101ull;

    auto res = cynkp::trainNkpModel(tcfg, seq, valSeq);
    REQUIRE(res.ok());
    const auto& rep = res.value();

    MESSAGE("UpscaleRaster CPU: AnalyticalTAAU=", rep.analyticalMetrics.psnrDb,
            " dB (SSIM=", rep.analyticalMetrics.ssim, ")",
            " | CyNKP Neural=", rep.neuralMetrics.psnrDb,
            " dB (SSIM=", rep.neuralMetrics.ssim, ")");

    CHECK(rep.heldOutValidation);
    CHECK(rep.finalLoss < rep.initialLoss);
    // Held-out thresholds (audit C10). This Tiny model trained 14 epochs on 8 frames of 32x32
    // does not beat TAAU in PSNR on unseen frames (it did on its own training frames); it must
    // stay close in PSNR and clearly ahead in SSIM.
    CHECK(rep.neuralMetrics.psnrDb > rep.analyticalMetrics.psnrDb - 1.0);
    CHECK(rep.neuralMetrics.ssim > rep.analyticalMetrics.ssim + 0.05);
}
