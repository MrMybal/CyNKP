// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT
//
// Internal helpers shared by session_vk.cpp and trainer_vk.cpp (not installed):
//   - push-constant layouts mirrored from the Slang kernels (with size checks),
//   - CyNNL 0.3 ComputeKernel creation (push descriptors or DescriptorArena binding),
//   - a "sticky error" command recorder,
//   - the front-end passes shared by inference and training (dilate MV, feature pyramid).

#pragma once

#include "cynkp/core/math.hpp"
#include "cynkp/core/types.hpp"

#include "cynnl/version.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/context.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>

static_assert(CYNNL_VERSION >= 300, "CyNKP requires CyNNL >= 0.3.0");

namespace cynkp::vk::detail {

using cynnl::vk::BufferSlice;
using cynnl::vk::ComputeKernel;
using cynnl::vk::DescriptorArena;

// ---------------------------------------------------------------------------
// Push constants (must match the Slang structs byte for byte)
// ---------------------------------------------------------------------------
struct DilateMvPC {
    uint32_t width;
    uint32_t height;
};
static_assert(sizeof(DilateMvPC) == 8);

struct PyramidPC {
    uint32_t srcWidth;
    uint32_t srcHeight;
    uint32_t dstWidth;
    uint32_t dstHeight;
};
static_assert(sizeof(PyramidPC) == 16);

struct ReprojectPC {
    uint32_t inWidth;
    uint32_t inHeight;
    uint32_t outWidth;
    uint32_t outHeight;
    uint32_t pyr1Width;
    uint32_t pyr1Height;
    float    jitterX;
    float    jitterY;
    uint32_t hasHistory;
    uint32_t isPtMode;
    uint32_t isSpecular;
    uint32_t hasCamera;
    uint32_t hasReactive;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(ReprojectPC) == 64);

struct KpnFilterPC {
    uint32_t inWidth;
    uint32_t inHeight;
    uint32_t outWidth;
    uint32_t outHeight;
    uint32_t pyr1Width;
    uint32_t pyr1Height;
    uint32_t pyr2Width;
    uint32_t pyr2Height;
    uint32_t numLayers;
    uint32_t isPtMode;
    uint32_t isSpecular;
    uint32_t writeDebugAux;
    float    gammaMin;
    float    gammaMax;
    float    sharpenMax;
    float    leakyAlpha;
    float    softplusBeta;
    float    safeExpMaxLog;
    uint32_t rowBase;  // mainExtractFeatures / mainApplyKpnLogits: first output row of the chunk
    uint32_t rowCount; // mainExtractFeatures / mainApplyKpnLogits: rows in the chunk
};
static_assert(sizeof(KpnFilterPC) == 80);

struct KpnCoopVecPC {
    uint32_t inWidth;
    uint32_t inHeight;
    uint32_t outWidth;
    uint32_t outHeight;
    uint32_t pyr1Width;
    uint32_t pyr1Height;
    uint32_t pyr2Width;
    uint32_t pyr2Height;
    uint32_t hiddenWidth;
    uint32_t numLayers;
    uint32_t useOptimalLayout;
    uint32_t isPtMode;
    uint32_t isSpecular;
    uint32_t writeDebugAux;
    float    gammaMin;
    float    gammaMax;
    float    sharpenMax;
    float    leakyAlpha;
    float    softplusBeta;
    float    safeExpMaxLog;
};
static_assert(sizeof(KpnCoopVecPC) == 80);

struct ATrousPC {
    uint32_t width;
    uint32_t height;
    int32_t  stepSize;
    uint32_t isSpecular;
};
static_assert(sizeof(ATrousPC) == 16);

// remodulate_output.slang: per-buffer flags (kRemod*)
inline constexpr uint32_t kRemodDiffAlbedo = CYNKP_REMOD_DIFF_ALBEDO;
inline constexpr uint32_t kRemodSpecAlbedo = CYNKP_REMOD_SPEC_ALBEDO;
inline constexpr uint32_t kRemodEmissive   = CYNKP_REMOD_EMISSIVE;
inline constexpr uint32_t kRemodWriteDiff  = CYNKP_REMOD_WRITE_DIFF;
inline constexpr uint32_t kRemodWriteSpec  = CYNKP_REMOD_WRITE_SPEC;

struct RemodPC {
    uint32_t width;
    uint32_t height;
    uint32_t isPtMode;
    uint32_t flags;
};
static_assert(sizeof(RemodPC) == 16);

struct TrainKpnPC {
    uint32_t inWidth;
    uint32_t inHeight;
    uint32_t outWidth;
    uint32_t outHeight;
    uint32_t useWideBlend;
    uint32_t hasPrevGt;
    float    gammaMin;
    float    gammaMax;
    float    sharpenMax;
    float    relEpsilon;
    float    charbEpsilon;
    float    gradLossWeight;
    float    tempLossWeight;
    uint32_t lossSlot;
    uint32_t groupsX;    // workgroups per row of the loss dispatch
    uint32_t groupCount; // workgroups of the loss dispatch (loss partials per slot)
};
static_assert(sizeof(TrainKpnPC) == 64);

// ---------------------------------------------------------------------------
// Buffer layouts shared with the Slang kernels
// ---------------------------------------------------------------------------
struct GpuCameraParams {
    Vec4 posFov;
    Vec4 fwdAspect;
    Vec4 rightNear;
    Vec4 upFar;
    Vec4 prevVpRow0;
    Vec4 prevVpRow1;
    Vec4 prevVpRow2;
    Vec4 prevVpRow3;
};
static_assert(sizeof(GpuCameraParams) == 128, "GpuCameraParams must be 128 bytes");

// Mirror of GpuReprojPixel (cynkp_common_types.slang)
struct GpuReprojPixelLayout {
    Vec4 fields[7];
    uint32_t prevUvSrcBounds[4]; // bit-cast prevUv.xy, srcIdx, inBounds
};
static_assert(sizeof(GpuReprojPixelLayout) == 128, "GpuReprojPixel must be 128 bytes");

struct GpuTrainForwardOutLayout {
    Vec4 fields[4];
};
static_assert(sizeof(GpuTrainForwardOutLayout) == 64, "GpuTrainForwardOut must be 64 bytes");

[[nodiscard]] inline uint32_t divUp(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

[[nodiscard]] inline GpuCameraParams packCamera(const CameraInfo& cur, const CameraInfo& prev) noexcept {
    GpuCameraParams g{};
    g.posFov    = Vec4{cur.position, cur.fovYRad};
    g.fwdAspect = Vec4{cur.forward,  cur.aspect};
    g.rightNear = Vec4{cur.right,    cur.nearZ};
    g.upFar     = Vec4{cur.up,       cur.farZ};
    g.prevVpRow0 = {prev.viewProj.m[0],  prev.viewProj.m[1],  prev.viewProj.m[2],  prev.viewProj.m[3]};
    g.prevVpRow1 = {prev.viewProj.m[4],  prev.viewProj.m[5],  prev.viewProj.m[6],  prev.viewProj.m[7]};
    g.prevVpRow2 = {prev.viewProj.m[8],  prev.viewProj.m[9],  prev.viewProj.m[10], prev.viewProj.m[11]};
    g.prevVpRow3 = {prev.viewProj.m[12], prev.viewProj.m[13], prev.viewProj.m[14], prev.viewProj.m[15]};
    return g;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------
[[nodiscard]] inline Result<ComputeKernel> makeKernel(const cynnl::vk::VkContext& ctx,
                                                      std::span<const uint32_t> spirv,
                                                      const char* entryPoint,
                                                      uint32_t storageBuffers,
                                                      uint32_t pushConstantBytes,
                                                      std::span<const uint32_t> specialization = {}) {
    cynnl::vk::ComputeKernelDesc desc{};
    desc.spirv = spirv;
    desc.entryPoint = entryPoint;
    desc.storageBufferCount = storageBuffers;
    desc.pushConstantBytes = pushConstantBytes;
    desc.specializationConstants = specialization;
    auto res = ComputeKernel::create(ctx, desc);
    if (!res.ok()) {
        Status st = res.status();
        st.message = std::string("CyNKP kernel ") + entryPoint + ": " + st.message;
        return st;
    }
    return res;
}

// Records bind + dispatch pairs and keeps the first error. A command buffer whose recorder reports
// an error must not be submitted (the later commands were skipped).
struct Recorder {
    const cynnl::vk::VkContext* ctx = nullptr;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    DescriptorArena* arena = nullptr; // required only by kernels without push descriptors
    Status status{};

    template <size_t N, class PC>
    void dispatch(ComputeKernel& kernel, const std::array<BufferSlice, N>& buffers, const PC& pc,
                  uint32_t groupsX, uint32_t groupsY) {
        if (!status.ok()) return;
        if (auto st = kernel.bind(cmd, buffers, &pc, static_cast<uint32_t>(sizeof(PC)), arena); !st.ok()) {
            status = std::move(st);
            return;
        }
        kernel.dispatch(cmd, groupsX, groupsY, 1u);
    }

    void check(Status st) {
        if (status.ok() && !st.ok()) status = std::move(st);
    }

    void barrier() const noexcept { ctx->barrierComputeToCompute(cmd); }
};

// Front-end passes shared by VkNkpSession and the GPU trainer.
struct FrontKernels {
    ComputeKernel dilateMv;
    ComputeKernel pyrConvert;
    ComputeKernel pyrLevel0;
    ComputeKernel pyrDown2x;
    ComputeKernel reproject;
    ComputeKernel extractFeatures;

    [[nodiscard]] bool allUsePushDescriptors() const noexcept {
        return dilateMv.usesPushDescriptors() && pyrConvert.usesPushDescriptors() &&
               pyrLevel0.usesPushDescriptors() && pyrDown2x.usesPushDescriptors() &&
               reproject.usesPushDescriptors() && extractFeatures.usesPushDescriptors();
    }
};

[[nodiscard]] Status createFrontKernels(const cynnl::vk::VkContext& ctx, FrontKernels& out);

struct PyramidDims {
    uint32_t inW = 1u, inH = 1u;
    uint32_t pyr1W = 1u, pyr1H = 1u;
    uint32_t pyr2W = 1u, pyr2H = 1u;

    [[nodiscard]] static PyramidDims fromInput(uint32_t w, uint32_t h) noexcept {
        PyramidDims d{};
        d.inW = w;
        d.inH = h;
        d.pyr1W = (w + 1u) / 2u > 1u ? (w + 1u) / 2u : 1u;
        d.pyr1H = (h + 1u) / 2u > 1u ? (h + 1u) / 2u : 1u;
        d.pyr2W = (d.pyr1W + 1u) / 2u > 1u ? (d.pyr1W + 1u) / 2u : 1u;
        d.pyr2H = (d.pyr1H + 1u) / 2u > 1u ? (d.pyr1H + 1u) / 2u : 1u;
        return d;
    }
};

// HDR input -> Karis YCoCg (into `tmp`, >= inW*inH*16 bytes) -> level 0 center/stats -> levels 1, 2.
// Ends without a trailing barrier.
struct PyramidChannel {
    BufferSlice input;      // HDR input (inW x inH float4)
    BufferSlice tmp;        // scratch, >= inW x inH float4, distinct per channel
    BufferSlice lvl0Center;
    BufferSlice lvl0Stats;
    BufferSlice lvl1Stats;
    BufferSlice lvl2Stats;
};

// Records the feature pyramid of every channel. The channels are independent, so each stage is
// dispatched for all of them before a single barrier: 3 barriers whatever the channel count.
// Ends without a barrier (the caller adds the one its next pass needs).
void recordPyramids(Recorder& rec, FrontKernels& k, const PyramidDims& d,
                    std::span<const PyramidChannel> channels, BufferSlice dummy);

void recordPyramid(Recorder& rec, FrontKernels& k, const PyramidDims& d,
                   BufferSlice input, BufferSlice tmp,
                   BufferSlice lvl0Center, BufferSlice lvl0Stats,
                   BufferSlice lvl1Stats, BufferSlice lvl2Stats,
                   BufferSlice dummy);

} // namespace cynkp::vk::detail
