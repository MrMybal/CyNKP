// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynkp/core/serializer.hpp"
#include "cynkp/core/synthetic_scene.hpp"
#include "cynkp/core/types.hpp"

#include <cstdint>
#include <span>
#include <string>

namespace cynkp {

enum class TrainBackend : uint8_t {
    Auto = 0, // GPU Vulkan if compiled & available, else CPU
    Cpu  = 1,
    Gpu  = 2
};

struct TrainConfig {
    Mode         mode         = Mode::UpscaleRaster;
    Preset       preset       = Preset::Balanced;
    TrainBackend backend      = TrainBackend::Auto;
    uint32_t     epochs       = 12;
    float        learningRate = 5e-3f;
    uint64_t     seed         = 42ull;
    KpnHyperParams hyperParams{};
    uint32_t     deviceIndex  = 0u; // GPU selection index when backend is Gpu/Auto
    bool         verbose      = false;
};

struct TrainReport {
    std::string    usedBackend;
    uint32_t       totalSteps = 0;
    float          initialLoss = 0.0f;
    float          finalLoss   = 0.0f;
    QualityMetrics analyticalMetrics{};  // on the validation sequence
    QualityMetrics neuralMetrics{};      // on the validation sequence
    // true when the metrics come from a held-out validation sequence; false when none was given
    // and they were measured on the training sequence itself (optimistic, kept for quick runs).
    bool           heldOutValidation = false;
    NkpModel       model;
};

// Train an NkpModel end-to-end on a synthetic or external multi-frame sequence with the exact
// KPN loss gradient + CyNNL split training (CPU or GPU Vulkan). The report's metrics (and the
// model's valPsnrDb / valSsim) are measured on `validation` (same resolutions as `sequence`; see
// makeValidationSceneConfig), or on `sequence` itself when `validation` is empty.
[[nodiscard]] Result<TrainReport> trainNkpModel(
    const TrainConfig& cfg,
    std::span<const SyntheticFrame> sequence,
    std::span<const SyntheticFrame> validation = {});

// Evaluate Analytical vs Neural model on a sequence (computes mean metrics over last frames).
[[nodiscard]] QualityMetrics evaluateModelOnSequence(
    Mode mode,
    Backend backend,
    const NkpModel* model,
    std::span<const SyntheticFrame> sequence,
    uint32_t warmupFrames = 3u);

} // namespace cynkp
