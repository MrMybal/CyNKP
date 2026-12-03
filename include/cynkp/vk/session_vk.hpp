// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynkp/core/kpn.hpp"
#include "cynkp/core/serializer.hpp"
#include "cynkp/core/types.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/network.hpp"
#include "cynnl/vk/profiler.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace cynkp::vk {

// ---------------------------------------------------------------------------
// Per-subpass GPU timestamp breakdown (ms/frame)
// ---------------------------------------------------------------------------
struct VkPassTimings {
    double dilateMvMs        = 0.0;
    double pyramidMs         = 0.0;
    double reprojectMs       = 0.0;
    double kpnPredictFilterMs= 0.0;
    double atrousMs          = 0.0;
    double remodulateMs      = 0.0;
    double totalMs           = 0.0;
};

// Number of timestamp query slots consumed by VkNkpSession::recordFrame when profiler != nullptr
inline constexpr uint32_t kVkSessionTimestampCount = 12u;

// ---------------------------------------------------------------------------
// Session configuration
// ---------------------------------------------------------------------------
struct VkSessionConfig {
    Mode     mode          = Mode::UpscaleRaster;
    Backend  backend       = Backend::NeuralGpuAuto; // Analytical, NeuralGpuAuto/Fp16/Dp4a/CoopMat/CoopVec
    uint32_t inputWidth    = 256;
    uint32_t inputHeight   = 256;
    uint32_t outputWidth   = 512;
    uint32_t outputHeight  = 512;
    KpnHyperParams hyperParams{};
    bool     enableATrous  = true;
    bool     useEmaWeights = true;
    // Frames the host keeps in flight. 0 = descriptor sets are recycled implicitly (thousands of
    // sets of margin). N > 0: call VkNkpSession::beginFrame(slot) once per frame, after the frame
    // recorded N frames earlier has completed. Only used when VK_KHR_push_descriptor is not enabled.
    uint32_t maxFramesInFlight = 0;
};

// Non-owning Vulkan buffer slices for zero-copy integration into any host engine's render graph.
struct VkFrameBindings {
    cynnl::vk::BufferSlice primaryHdrIn;      // Mode 1: colorHdr; Modes 2/3: diffuseDemod (Vec4[inW*inH])
    cynnl::vk::BufferSlice specularDemodIn;   // Modes 2/3: specularDemod (.w = hitDist)   (Vec4[inW*inH])
    cynnl::vk::BufferSlice depthIn;           // Linear view depth                         (float[inW*inH])
    cynnl::vk::BufferSlice normalRoughIn;     // .xyz = normal, .w = roughness             (Vec4[inW*inH])
    cynnl::vk::BufferSlice motionVectorsIn;   // Screen-space MV in UV delta               (Vec2[inW*inH])
    cynnl::vk::BufferSlice reactiveMaskIn;    // Optional reactive mask                    (float[inW*inH])

    // Output-resolution Albedo & Emissive (Modes 2 & 3), each optional: an unbound one falls back
    // to diffuse albedo 1, specular albedo 0, emissive 0 (same as the CPU reference)
    cynnl::vk::BufferSlice diffuseAlbedoOut;  // Vec4[outW*outH]
    cynnl::vk::BufferSlice specularAlbedoOut; // Vec4[outW*outH]
    cynnl::vk::BufferSlice emissiveOut;       // Vec4[outW*outH]

    // Outputs
    cynnl::vk::BufferSlice colorHdrOut;       // Final reconstructed HDR RGB               (Vec4[outW*outH])
    cynnl::vk::BufferSlice debugAuxOut;       // Optional (.x=alpha,.y=disocc,.z=extra)    (Vec4[outW*outH])
    cynnl::vk::BufferSlice denoisedDiffOut;   // Optional Modes 2/3 denoised diffuse       (Vec4[outW*outH])
    cynnl::vk::BufferSlice denoisedSpecOut;   // Optional Modes 2/3 denoised specular      (Vec4[outW*outH])

    // Optional camera params buffer (1x GpuCameraParams = 8x Vec4) for specular virtual MV
    cynnl::vk::BufferSlice cameraParamsBuf;
};

struct VkFrameUniforms {
    Vec2 jitterPixels{0.0f, 0.0f};
    bool resetHistory      = false;
    bool hasCameraMatrices = false;
    bool hasReactiveMask   = false;
    bool hasAlbedoOut      = false; // false: ignore the three albedo/emissive bindings
};

// ---------------------------------------------------------------------------
// VkNkpSession (NEVER owns VkInstance / VkDevice; records via vkCmdPipelineBarrier2)
//
// Thread safety: a session is NOT thread-safe. recordFrame / runFrameSync / beginFrame /
// resetHistory / uploadModel of one session must be externally synchronized (one thread at a time); distinct sessions may be used
// from distinct threads. The VkQueue handed to runFrameSync follows the Vulkan rule (queue
// access is externally synchronized), and command buffers recorded into belong to the caller.
// The model passed to create()/uploadModel() is copied into GPU buffers: it may be destroyed
// afterwards (uploadModel must have completed: it waits on the queue).
// ---------------------------------------------------------------------------
class VkNkpSession {
public:
    VkNkpSession();
    ~VkNkpSession();

    VkNkpSession(const VkNkpSession&) = delete;
    VkNkpSession& operator=(const VkNkpSession&) = delete;
    VkNkpSession(VkNkpSession&&) noexcept;
    VkNkpSession& operator=(VkNkpSession&&) noexcept;

    [[nodiscard]] static Result<VkNkpSession> create(
        const cynnl::vk::VkContext& ctx,
        const VkSessionConfig& cfg,
        const NkpModel* model = nullptr,
        VkQueue uploadQueue = VK_NULL_HANDLE,
        VkCommandPool uploadCmdPool = VK_NULL_HANDLE);

    // Upload updated CPU model weights to GPU CyNNL VkNetworks
    [[nodiscard]] Status uploadModel(VkQueue queue, VkCommandPool cmdPool, const NkpModel& model);

    void resetHistory() noexcept;

    // With VkSessionConfig::maxFramesInFlight > 0: call once per frame before recordFrame(), after
    // the command buffers recorded while `frameSlot` (taken modulo maxFramesInFlight) was current
    // have completed. No-op otherwise.
    void beginFrame(uint32_t frameSlot) noexcept;

    // Record all CyNKP compute passes into the user's VkCommandBuffer (zero device/queue ownership).
    // If profiler != nullptr, writes kVkSessionTimestampCount timestamps starting at queryBase.
    // Synchronisation: the host must make its writes to the input slices visible to compute shader
    // reads before this call, and add a barrier from compute shader writes before reading outputs.
    // On error nothing usable was recorded: do not submit the command buffer.
    [[nodiscard]] Status recordFrame(VkCommandBuffer cmd,
                                     const VkFrameBindings& bindings,
                                     const VkFrameUniforms& uniforms,
                                     const cynnl::vk::VkTimestampProfiler* profiler = nullptr,
                                     uint32_t queryBase = 0u);

    // Decode timestamps recorded by recordFrame() into VkPassTimings (ms)
    [[nodiscard]] VkPassTimings decodeTimings(
        const cynnl::vk::VkTimestampProfiler& profiler,
        std::span<const uint64_t> timestamps,
        uint32_t queryBase = 0u) const noexcept;

    // Convenience synchronous CPU->GPU->CPU frame runner (for parity tests, CLI, and PPM export).
    // Uploads through a CyNNL StagingRing into device-local buffers and submits on `queue` with a
    // CyNNL SubmitContext (own command pool on the context's compute queue family; `cmdPool` is
    // kept for API compatibility and only used to upload the model).
    [[nodiscard]] Status runFrameSync(VkQueue queue,
                                      VkCommandPool cmdPool,
                                      const FrameInputs& in,
                                      FrameOutputs& out,
                                      VkPassTimings* outTimings = nullptr);

    [[nodiscard]] const VkSessionConfig& config() const noexcept;
    [[nodiscard]] Backend activeBackend() const noexcept;
    [[nodiscard]] bool isCoopVecOptimalLayoutActive() const noexcept;
    [[nodiscard]] uint64_t allocatedDeviceMemoryBytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// Standalone Vulkan 1.3 device helper (used by cynkp-train --backend gpu,
// cynkp-tests-vulkan, and cynkp-bench; NOT owned by VkNkpSession!)
// Enables exactly what cynnl::vk::queryDeviceRequirements() reports and passes that feature chain
// and extension list to the CyNNL VkContext, so CyNNL's capabilities match the created device.
// ---------------------------------------------------------------------------
struct StandaloneVkDevice {
    VkInstance       instance       = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice         device         = VK_NULL_HANDLE;
    VkQueue          computeQueue   = VK_NULL_HANDLE;
    VkCommandPool    commandPool    = VK_NULL_HANDLE;
    uint32_t         queueFamily    = 0;
    cynnl::vk::VkContext context;

    StandaloneVkDevice() = default;
    ~StandaloneVkDevice();
    StandaloneVkDevice(const StandaloneVkDevice&) = delete;
    StandaloneVkDevice& operator=(const StandaloneVkDevice&) = delete;
    StandaloneVkDevice(StandaloneVkDevice&& other) noexcept;
    StandaloneVkDevice& operator=(StandaloneVkDevice&& other) noexcept;

    void destroy() noexcept;

    // Select device by index (or substring filter if deviceFilter is non-empty, e.g. "RTX" / "AMD")
    [[nodiscard]] static Result<StandaloneVkDevice> create(
        uint32_t deviceIndex = 0u,
        const std::string& deviceFilter = {});
};

} // namespace cynkp::vk
