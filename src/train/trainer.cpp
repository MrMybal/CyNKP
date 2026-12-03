// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/train/trainer.hpp"
#include "cynkp/core/metrics.hpp"
#include "cynkp/core/session_cpu.hpp"

#if defined(CYNKP_HAS_VULKAN) && CYNKP_HAS_VULKAN
#include "cynkp/vk/trainer_vk.hpp"
#endif

#include <algorithm>
#include <iostream>
#include <string>

namespace cynkp {

QualityMetrics evaluateModelOnSequence(Mode mode,
                                       Backend backend,
                                       const NkpModel* model,
                                       std::span<const SyntheticFrame> sequence,
                                       uint32_t warmupFrames) {
    QualityMetrics avg{};
    if (sequence.empty()) return avg;

    CpuSessionConfig scfg{};
    scfg.mode = mode;
    scfg.backend = backend;
    scfg.outputWidth = sequence[0].outputWidth;
    scfg.outputHeight = sequence[0].outputHeight;
    scfg.hyperParams.useWideBlend = modeHasSeparateSpecular(mode);
    if (model != nullptr) {
        scfg.hyperParams = model->hyperParams;
    }

    auto sessRes = CpuNkpSession::create(scfg, model);
    if (!sessRes.ok()) return avg;
    auto& sess = sessRes.value();

    FrameOutputs out{};
    uint32_t counted = 0u;
    const uint32_t startEval = (sequence.size() > warmupFrames) ? warmupFrames : 0u;

    for (uint32_t f = 0u; f < static_cast<uint32_t>(sequence.size()); ++f) {
        const auto fi = sequence[f].asFrameInputs(f == 0u);
        (void)sess.processFrame(fi, out);
        if (f >= startEval && !sequence[f].gtColorHdr.empty()) {
            const auto qm = computeImageMetrics(
                out.colorHdr, sequence[f].gtColorHdr,
                out.outputWidth, out.outputHeight,
                sequence[f].disocclusionMask);
            avg.psnrDb += qm.psnrDb;
            avg.ssim += qm.ssim;
            avg.mae += qm.mae;
            avg.disocclusionMae += qm.disocclusionMae;
            ++counted;
        }
    }

    if (counted > 0u) {
        const double inv = 1.0 / static_cast<double>(counted);
        avg.psnrDb *= inv;
        avg.ssim *= inv;
        avg.mae *= inv;
        avg.disocclusionMae *= inv;
    }
    return avg;
}

Result<TrainReport> trainNkpModel(const TrainConfig& cfg,
                                  std::span<const SyntheticFrame> sequence,
                                  std::span<const SyntheticFrame> validation) {
    if (sequence.empty()) {
        return Status::error(StatusCode::InvalidArgument, "Training sequence cannot be empty");
    }
    if (!validation.empty() &&
        (validation[0].inputWidth != sequence[0].inputWidth || validation[0].inputHeight != sequence[0].inputHeight ||
         validation[0].outputWidth != sequence[0].outputWidth || validation[0].outputHeight != sequence[0].outputHeight)) {
        return Status::error(StatusCode::InvalidArgument, "Validation sequence resolutions differ from the training sequence");
    }

#if defined(CYNKP_HAS_VULKAN) && CYNKP_HAS_VULKAN
    if (cfg.backend == TrainBackend::Gpu || cfg.backend == TrainBackend::Auto) {
        auto gpuRes = vk::trainNkpModelGpu(cfg, sequence, validation);
        if (gpuRes.ok()) {
            return gpuRes;
        }
        if (cfg.backend == TrainBackend::Gpu) {
            return gpuRes.status();
        }
        if (cfg.verbose) {
            std::cerr << "[CyNKP] GPU training unavailable (" << gpuRes.status().message
                      << "), falling back to CPU trainer.\n";
        }
    }
#else
    if (cfg.backend == TrainBackend::Gpu) {
        return Status::error(StatusCode::Unsupported, "CyNKP was built with CYNKP_ENABLE_VULKAN=OFF");
    }
#endif

    // CPU End-to-End Training Path (CyNNL CpuNetwork split training: infer -> exact KPN loss gradient
    // -> trainStepFromOutputGrad, CyNNL >= 0.3)
    auto modelRes = NkpModel::createUntrained(cfg.mode, cfg.preset, cfg.learningRate, cfg.seed);
    if (!modelRes.ok()) {
        return modelRes.status();
    }
    NkpModel model = std::move(modelRes.value());
    model.hyperParams = cfg.hyperParams;
    model.hyperParams.useWideBlend = modeHasSeparateSpecular(cfg.mode);

    const uint32_t outW = sequence[0].outputWidth;
    const uint32_t outH = sequence[0].outputHeight;
    const uint32_t nOut = outW * outH;
    const bool isPtMode = modeHasSeparateSpecular(cfg.mode);

    CpuSessionConfig scfg{};
    scfg.mode = cfg.mode;
    scfg.backend = Backend::NeuralCpu;
    scfg.outputWidth = outW;
    scfg.outputHeight = outH;
    scfg.hyperParams = model.hyperParams;
    scfg.useEmaWeights = false;

    auto sessRes = CpuNkpSession::create(scfg, &model);
    if (!sessRes.ok()) return sessRes.status();
    auto& sess = sessRes.value();

    KpnTrainingBatch batchPrim{};
    KpnTrainingBatch batchSpec{};
    std::vector<float> logitsPrim(static_cast<size_t>(nOut) * kKpnOutputDim);
    std::vector<float> gradsPrim(static_cast<size_t>(nOut) * kKpnOutputDim);

    std::vector<float> logitsSpec(isPtMode ? static_cast<size_t>(nOut) * kKpnOutputDim : 0u);
    std::vector<float> gradsSpec(isPtMode ? static_cast<size_t>(nOut) * kKpnOutputDim : 0u);

    // Allocation-free inference scratch (one per network, CyNNL >= 0.3)
    auto wsPrimRes = cynnl::CpuInferWorkspace::create(model.primaryNet, nOut);
    if (!wsPrimRes.ok()) return wsPrimRes.status();
    cynnl::CpuInferWorkspace wsPrim = std::move(wsPrimRes.value());
    cynnl::CpuInferWorkspace wsSpec;
    if (isPtMode && model.specularNet.has_value()) {
        auto wsSpecRes = cynnl::CpuInferWorkspace::create(*model.specularNet, nOut);
        if (!wsSpecRes.ok()) return wsSpecRes.status();
        wsSpec = std::move(wsSpecRes.value());
    }
    const float gradScale = kpnTrainGradScale(model.hyperParams, nOut);
    uint32_t skippedSteps = 0u;

    // One KPN step: forward with the training weights, exact loss gradient, backward + Adam.
    // A step whose gradient is not finite is refused by CyNNL without touching the weights
    // (OutOfRange): count it and keep training; any other error aborts.
    auto kpnStep = [&](cynnl::CpuNetwork& net, cynnl::CpuInferWorkspace& ws, const KpnTrainingBatch& batch,
                       std::vector<float>& logits, std::vector<float>& grads, float& lossOut) -> Status {
        if (auto st = net.infer(batch.features, logits, nOut, ws, false, 0u, cynnl::CpuPrecisionMode::Fp32); !st.ok()) {
            return st;
        }
        lossOut = computeKpnLossAndGrads(outW, outH, logits, batch.contexts,
                                         batch.gtKarisRgb, batch.prevGtKarisRgb,
                                         model.hyperParams, grads);
        auto tr = net.trainStepFromOutputGrad(batch.features, grads, nOut, 0u, gradScale, lossOut);
        if (!tr.ok()) {
            if (tr.status().code != StatusCode::OutOfRange) return tr.status();
            ++skippedSteps;
        }
        return Status::success();
    };

    TrainReport report{};
    report.usedBackend = "cpu";

    float firstLoss = -1.0f;
    float lastLoss = 0.0f;
    uint32_t step = 0u;

    for (uint32_t epoch = 0u; epoch < cfg.epochs; ++epoch) {
        sess.resetHistory();
        double epochLoss = 0.0;

        for (uint32_t f = 0u; f < static_cast<uint32_t>(sequence.size()); ++f) {
            const auto& frame = sequence[f];
            const auto fi = frame.asFrameInputs(f == 0u);

            const std::span<const Vec4> gtPrim = isPtMode ? frame.gtDiffuseDemod : frame.gtColorHdr;
            const std::span<const Vec4> gtSpec = frame.gtSpecularDemod;

            if (auto st = sess.extractTrainingBatches(fi, gtPrim, gtSpec, batchPrim, isPtMode ? &batchSpec : nullptr);
                !st.ok()) {
                return st;
            }

            // 1. Primary (or Diffuse) KPN step
            float lossP = 0.0f;
            if (auto st = kpnStep(model.primaryNet, wsPrim, batchPrim, logitsPrim, gradsPrim, lossP); !st.ok()) {
                return st;
            }
            float lossTotal = lossP;

            // 2. Specular KPN step (Modes 2 & 3)
            if (isPtMode && model.specularNet.has_value()) {
                float lossS = 0.0f;
                if (auto st = kpnStep(*model.specularNet, wsSpec, batchSpec, logitsSpec, gradsSpec, lossS); !st.ok()) {
                    return st;
                }
                lossTotal = 0.5f * (lossP + lossS);
            }

            // Autoregressive history feedback: the prediction of this step (pre-update training
            // weights) advances the history with exactly the inference rule.
            if (auto st = sess.commitTrainingHistory(batchPrim, logitsPrim,
                                                     isPtMode ? &batchSpec : nullptr,
                                                     isPtMode ? std::span<const float>(logitsSpec) : std::span<const float>{});
                !st.ok()) {
                return st;
            }

            if (firstLoss < 0.0f) firstLoss = lossTotal;
            lastLoss = lossTotal;
            epochLoss += static_cast<double>(lossTotal);
            ++step;
        }

        if (cfg.verbose && (epoch == 0u || (epoch + 1u) % std::max(1u, cfg.epochs / 5u) == 0u || epoch + 1u == cfg.epochs)) {
            std::cout << "[cynkp-train/cpu] epoch " << (epoch + 1u) << "/" << cfg.epochs
                      << " mean_kpn_loss=" << (epochLoss / static_cast<double>(sequence.size()))
                      << (skippedSteps > 0u ? " skipped_non_finite_steps=" + std::to_string(skippedSteps) : std::string())
                      << "\n";
        }
    }

    model.primaryNet.syncDerivedWeights();
    if (model.specularNet.has_value()) {
        model.specularNet->syncDerivedWeights();
    }

    // Metrics on the held-out validation sequence (audit C10), or the training one if none.
    const std::span<const SyntheticFrame> evalSeq = validation.empty() ? sequence : validation;
    const uint32_t warmup = std::min<uint32_t>(3u, static_cast<uint32_t>(evalSeq.size()) / 3u);
    report.heldOutValidation = !validation.empty();
    report.analyticalMetrics = evaluateModelOnSequence(cfg.mode, Backend::Analytical, nullptr, evalSeq, warmup);
    report.neuralMetrics     = evaluateModelOnSequence(cfg.mode, Backend::NeuralCpu, &model, evalSeq, warmup);
    report.totalSteps = step;
    report.initialLoss = std::max(0.0f, firstLoss);
    report.finalLoss   = lastLoss;

    model.metadata.trainSteps = step;
    model.metadata.valPsnrDb  = static_cast<float>(report.neuralMetrics.psnrDb);
    model.metadata.valSsim    = static_cast<float>(report.neuralMetrics.ssim);
    report.model = std::move(model);
    return report;
}

} // namespace cynkp
