// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynkp/core/synthetic_scene.hpp"
#include "cynkp/train/trainer.hpp"
#include "cynkp/vk/session_vk.hpp"

#include <span>

namespace cynkp::vk {

// GPU end-to-end KPN training on CyNNL split training (CyNNL >= 0.3):
// VkNetwork::recordTrainForward -> exact KPN loss gradient on the GPU -> VkNetwork::recordTrainBackward.
// `cmdPool` is only used for the CyNNL weight upload/download and the GPU evaluation; the training
// loop itself submits through an internal cynnl::vk::SubmitContext on `queue`.
[[nodiscard]] Result<TrainReport> trainNkpModelOnContext(
    const cynnl::vk::VkContext& ctx,
    VkQueue queue,
    VkCommandPool cmdPool,
    const TrainConfig& cfg,
    std::span<const SyntheticFrame> sequence,
    std::span<const SyntheticFrame> validation = {});

// Convenience entry point that creates a temporary StandaloneVkDevice for cfg.deviceIndex
[[nodiscard]] Result<TrainReport> trainNkpModelGpu(
    const TrainConfig& cfg,
    std::span<const SyntheticFrame> sequence,
    std::span<const SyntheticFrame> validation = {});

// GPU vs CPU parity of the KPN loss-gradient shaders (kpn_train_grads.slang vs
// computeKpnLossAndGrads), used in cynkp-tests-vulkan. Every frame of `frames` advances the
// training history on both sides (same synthetic logits); the gradients of the last frame are
// compared, temporal term included (previous GT reprojected along the motion).
struct GpuLossGradParityResult {
    float maxPredDiff = 0.0f;   // max |GPU - CPU| of the reconstructed Karis RGB
    float maxGradDiff = 0.0f;   // max |GPU - CPU| of dL_pixel/dz
    float maxAbsCpuGrad = 0.0f; // scale reference for maxGradDiff
    float cpuLoss = 0.0f;
    float gpuLoss = 0.0f;
};

[[nodiscard]] Result<GpuLossGradParityResult> verifyGpuLossGradsParity(
    const cynnl::vk::VkContext& ctx,
    VkQueue queue,
    std::span<const SyntheticFrame> frames,
    bool useWideBlend);

} // namespace cynkp::vk
