// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynkp/core/types.hpp"

#include <cstdint>
#include <span>

namespace cynkp {

// ---------------------------------------------------------------------------
// Halton(2, 3) low-discrepancy subpixel jitter sequence
// ---------------------------------------------------------------------------
[[nodiscard]] float halton(uint32_t index, uint32_t base) noexcept;

// Returns subpixel jitter in [-0.5, +0.5) pixels for frameIndex (1-based sequence internally).
[[nodiscard]] Vec2 haltonJitter2D(uint32_t frameIndex, uint32_t period = 16u) noexcept;

// ---------------------------------------------------------------------------
// Color space & reversible HDR tonemapping (exact parity with cynkp.slang)
// ---------------------------------------------------------------------------
[[nodiscard]] inline float luminance(Vec3 rgb) noexcept {
    return 0.2126f * rgb.x + 0.7152f * rgb.y + 0.0722f * rgb.z;
}

// Reversible Karis / Reinhard HDR compression: c / (1 + luma(c))
[[nodiscard]] Vec3 karisTonemap(Vec3 hdr) noexcept;
[[nodiscard]] Vec3 karisInverse(Vec3 ldr) noexcept;

// Exact invertible YCoCg transform
[[nodiscard]] Vec3 rgbToYCoCg(Vec3 rgb) noexcept;
[[nodiscard]] Vec3 yCoCgToRgb(Vec3 ycocg) noexcept;

// Combined HDR -> Karis -> YCoCg and inverse
[[nodiscard]] inline Vec3 hdrToKarisYCoCg(Vec3 hdr) noexcept {
    return rgbToYCoCg(karisTonemap(hdr));
}
[[nodiscard]] inline Vec3 karisYCoCgToHdr(Vec3 ycocg) noexcept {
    return karisInverse(yCoCgToRgb(ycocg));
}

// ---------------------------------------------------------------------------
// Smooth C^infty sigmoid / tanh utilities
// ---------------------------------------------------------------------------
[[nodiscard]] float sigmoid(float x) noexcept;

// ---------------------------------------------------------------------------
// Camera / Projection helpers (for synthetic scene & virtual specular MV)
// ---------------------------------------------------------------------------
[[nodiscard]] Mat4 makeLookAtViewProj(Vec3 eye, Vec3 target, Vec3 up,
                                      float fovYRad, float aspect,
                                      float nearZ, float farZ) noexcept;
[[nodiscard]] Vec4 mulMat4Vec4(const Mat4& m, Vec4 v) noexcept;
[[nodiscard]] Vec2 projectWorldToUv(const Mat4& viewProj, Vec3 worldPos, bool& valid) noexcept;

// Compute virtual specular motion vector (in UV delta: prevUV - curUV) from
// world position, surface normal, roughness, and specular hit distance.
[[nodiscard]] Vec2 computeVirtualSpecularMv(
    Vec2 curUv,
    Vec2 surfaceMv,
    float depth,
    Vec3 normal,
    float roughness,
    float hitDistance,
    const CameraInfo& curCam,
    const CameraInfo& prevCam) noexcept;

// ---------------------------------------------------------------------------
// Resampling & Temporal Reprojection helpers
// ---------------------------------------------------------------------------
[[nodiscard]] Vec3 sampleBilinearRgb(std::span<const Vec4> img, uint32_t w, uint32_t h, Vec2 uv) noexcept;
[[nodiscard]] float sampleBilinearScalar(std::span<const float> img, uint32_t w, uint32_t h, Vec2 uv) noexcept;

// 5-tap Jimenez / Filmic Catmull-Rom bicubic reprojection (no ringing clamp in YCoCg)
[[nodiscard]] Vec3 sampleCatmullRom5Tap(std::span<const Vec4> img, uint32_t w, uint32_t h, Vec2 uv) noexcept;

// Closest-depth 3x3 motion vector dilation
void dilateMotionVectors(std::span<const float> depth,
                         std::span<const Vec2> motionVectors,
                         uint32_t width, uint32_t height,
                         std::span<Vec2> outDilatedMv,
                         std::span<float> outClosestDepth);

} // namespace cynkp
