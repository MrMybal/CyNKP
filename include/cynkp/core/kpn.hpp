// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynkp/core/types.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace cynkp {

// ---------------------------------------------------------------------------
// Differentiable KPN parameters & per-pixel context (all in Karis-tonemapped RGB)
// ---------------------------------------------------------------------------
struct KpnHyperParams {
    float gammaMin       = 0.5f;   // Min adaptive YCoCg clamp radius multiplier
    float gammaMax       = 3.5f;   // Max adaptive YCoCg clamp radius multiplier
    float sharpenMax     = 0.5f;   // Max RCAS-style anti-ringing sharpen (Mode 1)
    bool  useWideBlend   = false;  // false = Mode 1 sharpen; true = Modes 2/3 wide-radius blend

    // Perceptual HDR loss weights
    float relEpsilon     = 0.05f;  // Denominator epsilon in Relative-Charbonnier
    float charbEpsilon   = 1e-3f;  // Charbonnier smoothness epsilon
    float gradLossWeight = 0.25f;  // 2D spatial gradient loss weight
    float tempLossWeight = 0.15f;  // Temporal stability loss weight
    // Multiplier of the exact gradient of the mean per-pixel loss handed to CyNNL's split training
    // (CpuNetwork::trainStepFromOutputGrad / VkNetwork::recordTrainBackward with
    // gradScale = lossGradScale / N, see kpnTrainGradScale()). 1 = plain gradient descent on the
    // mean KPN loss; it equals the former pseudo-target trick with its default scale (D_out / 2)
    // minus the +-10 gradient clipping.
    float lossGradScale  = 1.0f;
};

struct KpnPixelContext {
    std::array<Vec3, kKpnKernelTaps> neighbors{}; // 3x3 taps in Karis-tonemapped RGB
    Vec3 histRgb{};        // Reprojected history in Karis-tonemapped RGB
    Vec3 boxMeanYCoCg{};   // 3x3 mean in Karis-YCoCg
    Vec3 boxStdYCoCg{};    // 3x3 std-dev in Karis-YCoCg (floored at >= 1e-3)
    Vec3 wideOrDetail{};   // Mode 1: clamped high-pass detail D_hp; Modes 2/3: wide edge-aware color C_wide
    float histValid = 0.0f;// [0, 1] disocclusion / bounds validity multiplier
};

struct KpnDecodedParams {
    std::array<float, kKpnKernelTaps> weights{}; // Softmax normalized (sum == 1, w_j >= 0)
    float alpha       = 0.0f;  // Sigmoid(z[9]) in (0, 1)
    float alphaEff    = 0.0f;  // histValid * alpha
    float gamma       = 1.5f;  // Smooth clamp box multiplier in [gammaMin, gammaMax]
    float extraParam  = 0.0f;  // Mode 1: sharpen s in [0, sharpenMax]; Modes 2/3: wideBlend beta in (0, 1)
    Vec3  spatialRgb{};        // sum_j w_j * I_j
    Vec3  clampedHistRgb{};    // Smoothly YCoCg-clamped history
    Vec3  dClampedDGamma{};    // d clampedHistRgb / d gamma (used by the backward pass)
    Vec3  outputRgb{};         // Final KPN reconstructed Karis RGB
};

// Numerically stable 9-tap Softmax (guarantees w_j >= 0 and sum(w_j) == 1).
void softmax9(std::span<const float, kKpnKernelTaps> logits,
              std::span<float, kKpnKernelTaps> outWeights) noexcept;

// Forward differentiable KPN evaluation for one pixel.
[[nodiscard]] KpnDecodedParams evalKpnForward(
    std::span<const float, kKpnOutputDim> logits,
    const KpnPixelContext& ctx,
    const KpnHyperParams& hp) noexcept;

// Compute the exact per-image KPN loss and the exact analytical logit gradients g = dL_pixel/dz
// across a width x height image. g is the dL/dOutput of CyNNL's split training (CyNNL >= 0.3):
//   cpuNet.trainStepFromOutputGrad(features, g, N, id, kpnTrainGradScale(hp, N), loss);
// Returns the mean per-pixel KPN loss.
[[nodiscard]] float computeKpnLossAndGrads(
    uint32_t width,
    uint32_t height,
    std::span<const float> logits,             // [W*H * 12]
    std::span<const KpnPixelContext> contexts, // [W*H]
    std::span<const Vec3> gtKarisRgb,          // [W*H] Ground truth in Karis-tonemapped RGB
    std::span<const Vec3> prevGtKarisRgb,      // [W*H] Reprojected previous GT (or empty to disable temporal term)
    const KpnHyperParams& hp,
    std::span<float> outGrads,                 // Optional [W*H * 12] exact dL_pixel/dz (per pixel, not divided by N)
    std::span<Vec3> outPredKarisRgb = {});     // Optional [W*H] reconstructed Karis RGB

// gradScale for CyNNL split training: the gradient of the mean loss over `sampleCount` pixels.
[[nodiscard]] inline float kpnTrainGradScale(const KpnHyperParams& hp, uint32_t sampleCount) noexcept {
    return sampleCount > 0u ? hp.lossGradScale / static_cast<float>(sampleCount) : 0.0f;
}

// Finite-difference gradient check report (for cynkp-tests-cpu)
struct KpnGradCheckResult {
    double maxAbsError = 0.0;
    double maxRelError = 0.0;
    uint32_t worstPixel = 0;
    uint32_t worstLogit = 0;
    bool passed = false;
};

[[nodiscard]] KpnGradCheckResult checkKpnGradientsFiniteDiff(
    uint32_t width,
    uint32_t height,
    std::span<const float> logits,
    std::span<const KpnPixelContext> contexts,
    std::span<const Vec3> gtKarisRgb,
    std::span<const Vec3> prevGtKarisRgb,
    const KpnHyperParams& hp,
    float eps = 1e-3f,
    double maxAllowedRelError = 2e-3);

} // namespace cynkp
