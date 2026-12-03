// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynkp/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>

namespace cynkp {

// Compute PSNR (dB), SSIM, MAE, and optional disocclusion-region MAE between
// two HDR RGB images (evaluated in sRGB-display/Reinhard-tonemapped [0, 1] space
// for perceptually meaningful HDR quality comparison).
[[nodiscard]] QualityMetrics computeImageMetrics(
    std::span<const Vec4> testHdr,
    std::span<const Vec4> refHdr,
    uint32_t width,
    uint32_t height,
    std::span<const float> disocclusionMask = {});

// Write an HDR image (Vec4 RGB) to binary PPM (P6) with ACES-like tonemap + sRGB gamma.
[[nodiscard]] Status writePpmHdr(
    const std::filesystem::path& path,
    std::span<const Vec4> imgHdr,
    uint32_t width,
    uint32_t height);

// Write a false-color visualization of debugAux (.x = alpha, .y = disocclusion, .z = sharpen/wide).
[[nodiscard]] Status writePpmAlphaDisocclusionViz(
    const std::filesystem::path& path,
    std::span<const Vec4> debugAux,
    uint32_t width,
    uint32_t height);

} // namespace cynkp
