// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynkp_constants.h" // shared with the Slang shaders (shaders/public)
#include "cynnl/core/config.hpp"
#include "cynnl/core/types.hpp"
#include "cynnl/version.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

static_assert(CYNNL_VERSION_MAJOR == 0 && CYNNL_VERSION_MINOR == 4, "CyNKP requires CyNNL 0.4.x");

namespace cynkp {

using StatusCode = cynnl::StatusCode;
using Status     = cynnl::Status;
template <typename T>
using Result     = cynnl::Result<T>;

// ---------------------------------------------------------------------------
// Core KPN network dimensions (Tensor-Core / CoopVec aligned in CyNNL v0.2)
// ---------------------------------------------------------------------------
inline constexpr uint32_t kKpnInputDim   = CYNKP_KPN_INPUT_DIM;   // Exact multiple of 16 -> zero padding
inline constexpr uint32_t kKpnOutputDim  = CYNKP_KPN_OUTPUT_DIM;  // <= 16 -> VK_NV_cooperative_vector optimal
inline constexpr uint32_t kKpnKernelTaps = CYNKP_KPN_KERNEL_TAPS; // 3x3 normalized softmax spatial kernel
static_assert(kKpnInputDim % 16u == 0u && kKpnOutputDim <= 16u && kKpnKernelTaps == 9u);

inline constexpr float kHistoryMaxLen         = CYNKP_HISTORY_MAX_LEN;
inline constexpr float kHistoryLenNorm        = CYNKP_HISTORY_LEN_NORM;
inline constexpr float kHistoryMinTemporalLen = CYNKP_HISTORY_MIN_TEMPORAL_LEN;
inline constexpr float kSkyDepthFraction      = CYNKP_SKY_DEPTH_FRACTION;
inline constexpr float kKarisMaxLuma          = CYNKP_KARIS_MAX_LUMA;

// ---------------------------------------------------------------------------
// Execution modes, quality presets, and backends
// ---------------------------------------------------------------------------
enum class Mode : uint8_t {
    UpscaleRaster       = 0, // Mode 1: Arm NSS / TAAU++ style temporal upscaling
    DenoiseNative       = 1, // Mode 2: 1:1 Path Tracing denoiser (Diffuse + Specular)
    JointDenoiseUpscale = 2  // Mode 3: Single-loop Ray Reconstruction (1-2 SPP low-res -> high-res)
};

enum class Preset : uint8_t {
    Tiny     = 0, // MLP 2x16 (ultra-fast / ARM64 / iGPU)
    Balanced = 1, // MLP 2x32 (default 1080p/1440p target)
    Ultra    = 2  // MLP 3x64 (max quality; width 64 satisfies CyNNL v0.2 Tensor Core {16,32,64,128})
};

enum class Backend : uint8_t {
    Analytical       = 0, // Zero-ML analytical fallback (TAAU Catmull-Rom / SVGF + A-Trous)
    NeuralCpu        = 1, // CPU reference KPN evaluation via cynnl::CpuNetwork
    NeuralGpuAuto    = 2, // Vulkan KPN auto-selecting CoopVec -> CoopMat -> FP16
    NeuralGpuFp16    = 3, // Vulkan KPN inline FP16
    NeuralGpuDp4a    = 4, // Vulkan KPN inline INT8 DP4a
    NeuralGpuCoopMat = 5, // Vulkan KPN via CyNNL Cooperative Matrix
    NeuralGpuCoopVec = 6  // Vulkan KPN fused inline VK_NV_cooperative_vector
};

[[nodiscard]] inline const char* modeName(Mode m) noexcept {
    switch (m) {
    case Mode::UpscaleRaster:       return "upscale";
    case Mode::DenoiseNative:       return "denoise";
    case Mode::JointDenoiseUpscale: return "joint";
    }
    return "unknown";
}

[[nodiscard]] inline const char* presetName(Preset p) noexcept {
    switch (p) {
    case Preset::Tiny:     return "tiny";
    case Preset::Balanced: return "balanced";
    case Preset::Ultra:    return "ultra";
    }
    return "unknown";
}

[[nodiscard]] inline const char* backendName(Backend b) noexcept {
    switch (b) {
    case Backend::Analytical:       return "analytical";
    case Backend::NeuralCpu:        return "cpu";
    case Backend::NeuralGpuAuto:    return "gpu-auto";
    case Backend::NeuralGpuFp16:    return "gpu-fp16";
    case Backend::NeuralGpuDp4a:    return "gpu-dp4a";
    case Backend::NeuralGpuCoopMat: return "gpu-coopmat";
    case Backend::NeuralGpuCoopVec: return "gpu-coopvec";
    }
    return "unknown";
}

[[nodiscard]] inline bool modeHasSeparateSpecular(Mode m) noexcept {
    return m == Mode::DenoiseNative || m == Mode::JointDenoiseUpscale;
}

[[nodiscard]] inline cynnl::NetworkConfig makeKpnNetworkConfig(
    Preset preset,
    float learningRate = 3e-3f,
    uint64_t seed = 42ull)
{
    cynnl::NetworkConfig cfg{};
    cfg.encoding = cynnl::EncodingConfig::makeIdentity(kKpnInputDim);
    cfg.mlp.outputDim = kKpnOutputDim;
    cfg.mlp.hiddenActivation = cynnl::Activation::LeakyReLU;
    cfg.mlp.leakyReluAlpha = 0.01f;
    cfg.mlp.outputActivation = cynnl::Activation::None; // Raw logits for differentiable KPN
    cfg.mlp.useBias = true;

    switch (preset) {
    case Preset::Tiny:
        cfg.mlp.hiddenLayers = 2u;
        cfg.mlp.hiddenWidth  = 16u;
        break;
    case Preset::Balanced:
        cfg.mlp.hiddenLayers = 2u;
        cfg.mlp.hiddenWidth  = 32u;
        break;
    case Preset::Ultra:
        cfg.mlp.hiddenLayers = 3u;
        cfg.mlp.hiddenWidth  = 64u;
        break;
    }

    // The KPN loss is evaluated by CyNKP after the differentiable filter; CyNNL only receives
    // dL/dlogits through its split-training API (CyNNL >= 0.3), so no built-in loss is used.
    cfg.loss = cynnl::LossType::External;
    cfg.optimizer.type = cynnl::OptimizerType::Adam;
    cfg.optimizer.learningRate = learningRate;
    cfg.optimizer.encodingLearningRate = learningRate;
    cfg.optimizer.beta1 = 0.9f;
    cfg.optimizer.beta2 = 0.99f;
    cfg.optimizer.epsilon = 1e-8f;
    cfg.optimizer.weightDecay = 1e-5f;
    cfg.optimizer.lossScale = 1.0f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.99f;
    cfg.ema.biasCorrectedWarmup = true;
    cfg.networkCount = 1u;
    cfg.seed = seed;
    return cfg;
}

// ---------------------------------------------------------------------------
// Lightweight POD math vectors / matrices (engine-agnostic, zero deps)
// ---------------------------------------------------------------------------
struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;

    constexpr Vec2() noexcept = default;
    constexpr Vec2(float vx, float vy) noexcept : x(vx), y(vy) {}
};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3() noexcept = default;
    constexpr Vec3(float v) noexcept : x(v), y(v), z(v) {}
    constexpr Vec3(float vx, float vy, float vz) noexcept : x(vx), y(vy), z(vz) {}

    [[nodiscard]] float& operator[](uint32_t i) noexcept { return (&x)[i]; }
    [[nodiscard]] float operator[](uint32_t i) const noexcept { return (&x)[i]; }
};

struct Vec4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;

    constexpr Vec4() noexcept = default;
    constexpr Vec4(float vx, float vy, float vz, float vw) noexcept : x(vx), y(vy), z(vz), w(vw) {}
    constexpr Vec4(Vec3 v, float vw) noexcept : x(v.x), y(v.y), z(v.z), w(vw) {}
    [[nodiscard]] constexpr Vec3 xyz() const noexcept { return {x, y, z}; }
};

// Row-major 4x4 matrix
struct Mat4 {
    std::array<float, 16> m = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };

    [[nodiscard]] static Mat4 identity() noexcept { return Mat4{}; }
};

[[nodiscard]] inline Vec2 operator+(Vec2 a, Vec2 b) noexcept { return {a.x + b.x, a.y + b.y}; }
[[nodiscard]] inline Vec2 operator-(Vec2 a, Vec2 b) noexcept { return {a.x - b.x, a.y - b.y}; }
[[nodiscard]] inline Vec2 operator*(Vec2 a, float s) noexcept { return {a.x * s, a.y * s}; }

[[nodiscard]] inline Vec3 operator+(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
[[nodiscard]] inline Vec3 operator-(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
[[nodiscard]] inline Vec3 operator*(Vec3 a, Vec3 b) noexcept { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
[[nodiscard]] inline Vec3 operator*(Vec3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
[[nodiscard]] inline Vec3 operator*(float s, Vec3 a) noexcept { return {a.x * s, a.y * s, a.z * s}; }
[[nodiscard]] inline Vec3 operator/(Vec3 a, float s) noexcept { const float inv = 1.0f / s; return a * inv; }
inline Vec3& operator+=(Vec3& a, Vec3 b) noexcept { a.x += b.x; a.y += b.y; a.z += b.z; return a; }

[[nodiscard]] inline float dot(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] inline Vec3 cross(Vec3 a, Vec3 b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] inline float lengthSq(Vec3 a) noexcept { return dot(a, a); }
[[nodiscard]] inline float length(Vec3 a) noexcept { return std::sqrt(lengthSq(a)); }
[[nodiscard]] inline Vec3 normalize(Vec3 a) noexcept {
    const float len = length(a);
    return (len > 1e-8f) ? (a / len) : Vec3{0.0f, 0.0f, 1.0f};
}
[[nodiscard]] inline Vec3 minVec(Vec3 a, Vec3 b) noexcept {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
[[nodiscard]] inline Vec3 maxVec(Vec3 a, Vec3 b) noexcept {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}
[[nodiscard]] inline Vec3 clampVec(Vec3 v, Vec3 lo, Vec3 hi) noexcept {
    return minVec(maxVec(v, lo), hi);
}
[[nodiscard]] inline Vec3 lerp(Vec3 a, Vec3 b, float t) noexcept {
    return a * (1.0f - t) + b * t;
}

// ---------------------------------------------------------------------------
// Generic 2D row-major image buffer
// ---------------------------------------------------------------------------
template <typename T>
struct Image2D {
    uint32_t width  = 0;
    uint32_t height = 0;
    std::vector<T> data;

    Image2D() = default;
    Image2D(uint32_t w, uint32_t h, const T& init = T{})
        : width(w), height(h), data(static_cast<size_t>(w) * h, init) {}

    void resize(uint32_t w, uint32_t h, const T& init = T{}) {
        width = w;
        height = h;
        data.assign(static_cast<size_t>(w) * h, init);
    }

    [[nodiscard]] bool empty() const noexcept { return width == 0 || height == 0 || data.empty(); }
    [[nodiscard]] size_t pixelCount() const noexcept { return static_cast<size_t>(width) * height; }

    [[nodiscard]] T& at(uint32_t x, uint32_t y) noexcept {
        return data[static_cast<size_t>(y) * width + x];
    }
    [[nodiscard]] const T& at(uint32_t x, uint32_t y) const noexcept {
        return data[static_cast<size_t>(y) * width + x];
    }
    [[nodiscard]] const T& sampleClamp(int32_t x, int32_t y) const noexcept {
        const uint32_t cx = static_cast<uint32_t>(std::clamp(x, 0, static_cast<int32_t>(width) - 1));
        const uint32_t cy = static_cast<uint32_t>(std::clamp(y, 0, static_cast<int32_t>(height) - 1));
        return at(cx, cy);
    }
};

// ---------------------------------------------------------------------------
// Camera descriptor (used for virtual specular hit-distance reprojection)
// ---------------------------------------------------------------------------
struct CameraInfo {
    Vec3 position{0.0f, 0.0f, 3.0f};
    Vec3 forward{0.0f, 0.0f, -1.0f};
    Vec3 right{1.0f, 0.0f, 0.0f};
    Vec3 up{0.0f, 1.0f, 0.0f};
    float fovYRad = 0.78539816f; // 45 deg
    float aspect  = 1.0f;
    float nearZ   = 0.1f;
    float farZ    = 100.0f;
    Mat4 viewProj = Mat4::identity();
    Mat4 invViewProj = Mat4::identity();
};

// ---------------------------------------------------------------------------
// Unified Frame Inputs & Outputs (shared by Modes 1, 2, 3)
// ---------------------------------------------------------------------------
struct FrameInputs {
    uint32_t inputWidth  = 0;
    uint32_t inputHeight = 0;
    uint32_t frameIndex  = 0;
    Vec2 jitterPixels{0.0f, 0.0f}; // Halton jitter in [-0.5, +0.5) input pixels
    bool resetHistory    = false;

    // Mode 1 (UpscaleRaster): HDR jittered color at input resolution
    std::span<const Vec4> colorHdr;

    // Modes 2 & 3 (DenoiseNative / JointDenoiseUpscale): demodulated noisy radiance at input resolution
    std::span<const Vec4> diffuseDemod;   // .rgb = demodulated diffuse radiance
    std::span<const Vec4> specularDemod;  // .rgb = demodulated specular radiance, .w = specular hit distance

    // G-Buffer at input resolution
    std::span<const float> depth;         // Linear view-space depth (> 0, large = sky)
    std::span<const Vec4>  normalRough;   // .xyz = world-space unit normal, .w = roughness in [0,1]
    std::span<const Vec2>  motionVectors; // Screen-space MV in UV units (prevUV = curUV + mv)
    std::span<const float> reactiveMask;  // Optional [0,1] reactive mask (empty => 0)

    // Albedo + Emissive at OUTPUT resolution (for crisp high-res texture remodulation in Modes 2 & 3)
    std::span<const Vec4> diffuseAlbedoOut;
    std::span<const Vec4> specularAlbedoOut;
    std::span<const Vec4> emissiveOut;

    // Optional camera states for specular virtual motion vector parallax
    CameraInfo camera;
    CameraInfo prevCamera;
    bool hasCameraMatrices = false;
};

struct FrameOutputs {
    uint32_t outputWidth  = 0;
    uint32_t outputHeight = 0;
    std::vector<Vec4> colorHdr;     // Final reconstructed HDR RGB (.w = 1)
    std::vector<Vec4> debugAux;     // .x = alpha, .y = disocclusion, .z = sharpen/wideBlend, .w = histLen/16
    std::vector<Vec4> denoisedDiff; // Modes 2 & 3: denoised demodulated diffuse (optional inspection)
    std::vector<Vec4> denoisedSpec; // Modes 2 & 3: denoised demodulated specular (optional inspection)
};

// ---------------------------------------------------------------------------
// Training & Evaluation Summary
// ---------------------------------------------------------------------------
struct QualityMetrics {
    double psnrDb = 0.0;
    double ssim   = 0.0;
    double mae    = 0.0;
    double disocclusionMae = 0.0;
};

} // namespace cynkp
