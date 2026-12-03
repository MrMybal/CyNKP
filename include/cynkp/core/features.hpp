// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynkp/core/types.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace cynkp {

// ---------------------------------------------------------------------------
// 3-level Spatial Feature Pyramid (1x, 2x, 4x)
// Each texel stores Vec4(meanY, meanCo, meanCg, stdY) in Karis-YCoCg space
// plus level-0 stores a second Vec4(centerY, centerCo, centerCg, spatialGradLuma).
// ---------------------------------------------------------------------------
struct FeaturePyramid {
    uint32_t width0  = 0, height0 = 0;
    uint32_t width1  = 0, height1 = 0;
    uint32_t width2  = 0, height2 = 0;

    std::vector<Vec4> level0Center; // (Y0, Co0, Cg0, gradLuma)
    std::vector<Vec4> level0Stats;  // (meanY0, meanCo0, meanCg0, stdY0)
    std::vector<Vec4> level1Stats;  // (meanY1, meanCo1, meanCg1, stdY1) at ceil(w/2) x ceil(h/2)
    std::vector<Vec4> level2Stats;  // (meanY2, meanCo2, meanCg2, stdY2) at ceil(w/4) x ceil(h/4)
};

// Build 3-level pyramid from an HDR RGB image (stored as Vec4).
void buildFeaturePyramid(std::span<const Vec4> hdrImg,
                         uint32_t width, uint32_t height,
                         FeaturePyramid& outPyr);

// Inputs required to assemble the exact 32-dim KPN feature vector for one pixel.
// Exact bit-for-bit algorithmic parity with shaders/kernels/kpn_predict_filter.slang.
struct PixelFeatureInputs {
    Vec4 lvl0Center{};  // (Y0, Co0, Cg0, gradLuma)
    Vec4 lvl0Stats{};   // (meanY0, meanCo0, meanCg0, stdY0)
    Vec4 lvl1Stats{};   // (meanY1, meanCo1, meanCg1, stdY1)
    Vec4 lvl2Stats{};   // (meanY2, meanCo2, meanCg2, stdY2)
    Vec3 histYCoCg{};   // Reprojected history in Karis-YCoCg
    float histLenNorm = 0.0f;      // min(histLen / 16.0, 1.0)
    float depth = 1.0f;
    float depthGrad = 0.0f;        // |dx_z| + |dy_z|
    float depthDisocc = 0.0f;      // |z - z_prev| / (0.05 * z + 0.01)
    float normalSpatialGrad = 0.0f;// 1 - dot(n, n_avg)
    float normalDisocc = 0.0f;     // 1 - max(0, dot(n, n_prev))
    float roughness = 0.0f;
    float mvMagPixels = 0.0f;      // length(mv_px)
    float auxChannel = 0.0f;       // Reactive mask (Mode 1) or log1p(hitDist) * 0.2 (Modes 2/3)
    Vec2  subpixelPhase{0.5f, 0.5f};
    float temporalStd = 0.0f;      // sqrt(max(0, m2 - m1^2))
};

// Writes the 32 normalized features into outFeat[0..31].
void extractKpnFeatures32(const PixelFeatureInputs& in, std::span<float, kKpnInputDim> outFeat) noexcept;

} // namespace cynkp
