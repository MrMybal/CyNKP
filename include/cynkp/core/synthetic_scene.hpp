// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynkp/core/types.hpp"

#include <cstdint>
#include <vector>

namespace cynkp {

// Owned synthetic frame buffers (compatible with FrameInputs views + GT references)
struct SyntheticFrame {
    uint32_t inputWidth  = 0;
    uint32_t inputHeight = 0;
    uint32_t outputWidth = 0;
    uint32_t outputHeight = 0;
    uint32_t frameIndex  = 0;
    Vec2 jitterPixels{};

    CameraInfo camera;
    CameraInfo prevCamera;

    // Input-resolution buffers
    std::vector<Vec4>  colorHdr;      // Mode 1: jittered clean HDR color; Modes 2/3: noisy composited 1 SPP
    std::vector<Vec4>  diffuseDemod;  // Modes 2/3: noisy demodulated diffuse radiance
    std::vector<Vec4>  specularDemod; // Modes 2/3: noisy demodulated specular radiance (.w = hitDist)
    std::vector<float> depth;
    std::vector<Vec4>  normalRough;   // .xyz = normal, .w = roughness
    std::vector<Vec2>  motionVectors; // UV delta: prevUV - curUV
    std::vector<float> reactiveMask;

    // Output-resolution buffers (for crisp remodulation & Ground Truth evaluation)
    std::vector<Vec4>  diffuseAlbedoOut;
    std::vector<Vec4>  specularAlbedoOut;
    std::vector<Vec4>  emissiveOut;

    std::vector<Vec4>  gtColorHdr;       // Clean high-res Ground Truth HDR RGB
    std::vector<Vec4>  gtDiffuseDemod;   // Clean output-res demodulated diffuse GT
    std::vector<Vec4>  gtSpecularDemod;  // Clean output-res demodulated specular GT
    std::vector<float> disocclusionMask; // 1.0 on pixels newly revealed by moving occluder / camera

    [[nodiscard]] FrameInputs asFrameInputs(bool resetHistory = false) const noexcept;
};

struct SyntheticSceneConfig {
    uint32_t inputWidth   = 128;
    uint32_t inputHeight  = 128;
    uint32_t outputWidth  = 256;
    uint32_t outputHeight = 256;
    uint32_t numFrames    = 16;
    uint32_t noisySpp     = 1;   // 1-2 SPP for Modes 2/3
    uint32_t gtSpp        = 64;  // High-SPP GT reference for Modes 2/3 (4x4 SSAA for Mode 1)
    uint32_t haltonPeriod = 16;
    uint64_t seed         = 1337ull;
    bool     generateGt   = true;
    uint32_t startFrame   = 0;   // First animation frame (camera / occluder trajectory, jitter index)
};

// Held-out validation scene for a training scene (audit C10): another noise seed and a later,
// non-overlapping part of the animation (different camera and occluder positions).
[[nodiscard]] inline SyntheticSceneConfig makeValidationSceneConfig(const SyntheticSceneConfig& train) noexcept {
    SyntheticSceneConfig v = train;
    v.seed = train.seed ^ 0x5DEECE66DA5A5A5Aull;
    v.startFrame = train.startFrame + train.numFrames + 11u;
    return v;
}

// Analytical 3D animated scene featuring:
// - Orbiting/panning camera with Halton(2,3) jitter
// - Translating foreground occluder sphere (generates crisp disocclusions & motion vectors)
// - Mirror/glossy sphere (roughness 0.06) with exact specular hit distance
// - High-frequency checkerboard wall & floor (tests albedo demodulation/remodulation)
// - Matte hero sphere + glowing overhead rectangular area light (soft shadows + MC noise)
[[nodiscard]] std::vector<SyntheticFrame> generateSyntheticSequence(
    Mode mode,
    const SyntheticSceneConfig& cfg);

} // namespace cynkp
