// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/vk/session_vk.hpp"
#include "cynkp/core/math.hpp"

#include "vk_common.hpp"

#include "atrous_step_spv.hpp"
#include "kpn_analytical_spv.hpp"
#include "kpn_apply_logits_spv.hpp"
#include "kpn_fused_coopvec_spv.hpp"
#include "kpn_fused_dp4a_spv.hpp"
#include "kpn_fused_fp16_spv.hpp"
#include "remodulate_output_spv.hpp"

#include "cynnl/vk/allocator.hpp"
#include "cynnl/vk/staging.hpp"
#include "cynnl/vk/submit.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace cynkp::vk {

namespace {

using namespace detail;

// Largest CoopMat chunk (samples) fed to VkNetwork::recordInferMlpOnly. The feature and logit
// scratch buffers are sized for one chunk only: (32 + 12) floats x 512K = 88 MiB instead of
// 1.46 GB for a full 4K frame.
constexpr uint32_t kCoopMatMaxChunk = 524288u;

constexpr VkBufferUsageFlags kStorageUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

cynnl::ExecutionBackend toCynnlBackend(Backend b) noexcept {
    switch (b) {
    case Backend::NeuralGpuFp16:    return cynnl::ExecutionBackend::GpuFp16;
    case Backend::NeuralGpuDp4a:    return cynnl::ExecutionBackend::GpuDp4a;
    case Backend::NeuralGpuCoopMat: return cynnl::ExecutionBackend::GpuCoopMat;
    case Backend::NeuralGpuCoopVec: return cynnl::ExecutionBackend::GpuCoopVec;
    default:                        return cynnl::ExecutionBackend::Auto;
    }
}

Backend fromCynnlBackend(cynnl::ExecutionBackend b) noexcept {
    switch (b) {
    case cynnl::ExecutionBackend::GpuCoopVec: return Backend::NeuralGpuCoopVec;
    case cynnl::ExecutionBackend::GpuCoopMat: return Backend::NeuralGpuCoopMat;
    case cynnl::ExecutionBackend::GpuDp4a:    return Backend::NeuralGpuDp4a;
    default:                                  return Backend::NeuralGpuFp16;
    }
}

// CyNNL record* calls start with an entry barrier; our inputs to them always come from compute
// passes, so the entry barrier only needs to wait for compute shader writes (does not stall
// graphics work of the host).
cynnl::vk::SyncScope computeOnlySyncScope() noexcept {
    cynnl::vk::SyncScope s{};
    s.entrySrcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    s.entrySrcAccess = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    return s;
}

} // namespace

// ---------------------------------------------------------------------------
// VkNkpSession::Impl
// ---------------------------------------------------------------------------
struct VkNkpSession::Impl {
    cynnl::vk::VkContext ctx; // CyNNL 0.3 shared handle (no dangling pointer to the host's object)
    VkSessionConfig cfg{};
    Backend resolvedBackend = Backend::Analytical;
    bool hasHistory = false;
    uint32_t pingIdx = 0u;
    PyramidDims dims{};
    uint64_t allocatedBytes = 0ull;

    cynnl::vk::DeviceAllocator allocator;
    cynnl::vk::DescriptorArena arena; // only when a kernel cannot use push descriptors
    bool useArena = false;

    FrontKernels front;
    ComputeKernel kpnAnalytical;
    ComputeKernel kpnFusedFp16[2];  // [0] primary network, [1] specular network (hidden width specialized)
    ComputeKernel kpnFusedDp4a[2];
    ComputeKernel kpnFusedCoopVec;
    ComputeKernel kpnApplyLogits;
    ComputeKernel atrous;
    ComputeKernel remodulate;

    // CyNNL networks (zero-copy read-only BufferSlice providers & CoopMat evaluator)
    cynnl::vk::VkNetwork primaryNet;
    cynnl::vk::VkNetwork specularNet;
    bool hasPrimaryNet = false;
    bool hasSpecularNet = false;

    // Internal device-local buffers (sub-allocated from `allocator`)
    cynnl::vk::GpuBuffer dummyBuf;
    cynnl::vk::GpuBuffer dilatedMvBuf;
    cynnl::vk::GpuBuffer closestDepthBuf;

    cynnl::vk::GpuBuffer pyr0CenterPrim, pyr0StatsPrim, pyr1StatsPrim, pyr2StatsPrim;
    cynnl::vk::GpuBuffer pyr0CenterSpec, pyr0StatsSpec, pyr1StatsSpec, pyr2StatsSpec;

    cynnl::vk::GpuBuffer reprojPrimBuf, reprojSpecBuf;
    cynnl::vk::GpuBuffer variancePrimBuf, varianceSpecBuf;
    cynnl::vk::GpuBuffer atrousScalePrimBuf, atrousScaleSpecBuf;
    cynnl::vk::GpuBuffer atrousPingBuf, atrousPongBuf;
    cynnl::vk::GpuBuffer atrousOutPrimBuf, atrousOutSpecBuf;

    cynnl::vk::GpuBuffer histColorPrim[2];
    cynnl::vk::GpuBuffer histMomentsPrim[2];
    cynnl::vk::GpuBuffer histColorSpec[2];
    cynnl::vk::GpuBuffer histMomentsSpec[2];
    cynnl::vk::GpuBuffer depthOutBuf[2];
    cynnl::vk::GpuBuffer normalOutBuf[2];

    // CoopMat chunk scratch (only when resolvedBackend == NeuralGpuCoopMat)
    cynnl::vk::GpuBuffer coopMatFeatBuf;
    cynnl::vk::GpuBuffer coopMatLogitBuf;
    uint32_t coopMatChunkRows = 0u;

    // runFrameSync resources: device-local frame buffers + CyNNL SubmitContext / StagingRing
    struct SyncFrame {
        cynnl::vk::SubmitContext submit;
        cynnl::vk::StagingRing ring;
        VkQueue queue = VK_NULL_HANDLE;
        cynnl::vk::GpuBuffer primIn, specIn, depthIn, normIn, mvIn, reactIn;
        cynnl::vk::GpuBuffer diffAlbOut, specAlbOut, emisOut, camBuf;
        cynnl::vk::GpuBuffer colorOut, debugOut, diffOut, specOut;
        cynnl::vk::VkTimestampProfiler profiler;
        bool hasProfiler = false;
        bool ready = false;
    };
    std::optional<SyncFrame> sync;

    ~Impl() {
        // The networks and kernels release their own Vulkan objects; make sure no runFrameSync
        // submission is still in flight first.
        if (sync.has_value() && sync->submit.valid()) {
            (void)sync->submit.waitIdle();
        }
    }

    Status allocDevBuf(cynnl::vk::GpuBuffer& buf, VkDeviceSize bytes) {
        const VkDeviceSize sz = std::max<VkDeviceSize>(bytes, 256ull);
        auto r = cynnl::vk::GpuBuffer::createSuballocated(
            ctx, allocator, sz, kStorageUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!r.ok()) return r.status();
        buf = std::move(r.value());
        allocatedBytes += sz;
        return Status::success();
    }

    [[nodiscard]] ComputeKernel& fusedKernel(bool specular, bool dp4a) noexcept {
        ComputeKernel* set = dp4a ? kpnFusedDp4a : kpnFusedFp16;
        return (specular && set[1].valid()) ? set[1] : set[0];
    }

    void fillFilterPC(KpnFilterPC& pc, bool isSpecular, bool writeDebugAux,
                      const cynnl::vk::VkNetwork* net) const noexcept {
        pc = KpnFilterPC{};
        pc.inWidth = cfg.inputWidth;
        pc.inHeight = cfg.inputHeight;
        pc.outWidth = cfg.outputWidth;
        pc.outHeight = cfg.outputHeight;
        pc.pyr1Width = dims.pyr1W;
        pc.pyr1Height = dims.pyr1H;
        pc.pyr2Width = dims.pyr2W;
        pc.pyr2Height = dims.pyr2H;
        pc.isPtMode = modeHasSeparateSpecular(cfg.mode) ? 1u : 0u;
        pc.isSpecular = isSpecular ? 1u : 0u;
        pc.writeDebugAux = writeDebugAux ? 1u : 0u;
        pc.gammaMin = cfg.hyperParams.gammaMin;
        pc.gammaMax = cfg.hyperParams.gammaMax;
        pc.sharpenMax = cfg.hyperParams.sharpenMax;
        pc.rowBase = 0u;
        pc.rowCount = cfg.outputHeight;
        if (net != nullptr) {
            const auto& m = net->config().mlp;
            pc.numLayers = m.hiddenLayers + 1u;
            pc.leakyAlpha = m.leakyReluAlpha;
            pc.softplusBeta = m.softplusBeta;
            pc.safeExpMaxLog = m.safeExpMaxLog;
        }
    }

    void recordPredictAndFilterChannel(
        Recorder& rec,
        BufferSlice inputHdr,
        cynnl::vk::GpuBuffer& pyr0C,
        cynnl::vk::GpuBuffer& pyr0S,
        cynnl::vk::GpuBuffer& pyr1S,
        cynnl::vk::GpuBuffer& pyr2S,
        cynnl::vk::GpuBuffer& reprojBuf,
        cynnl::vk::GpuBuffer& outHistColor,
        cynnl::vk::GpuBuffer& outMoments,
        cynnl::vk::GpuBuffer& outVar,
        cynnl::vk::GpuBuffer& outATrousScale,
        BufferSlice outDebugAux,
        bool writeDebugAux,
        bool isSpecular,
        cynnl::vk::VkNetwork* net)
    {
        const uint32_t outW = cfg.outputWidth;
        const uint32_t outH = cfg.outputHeight;
        const uint32_t gx = divUp(outW, 8u);
        const uint32_t gy = divUp(outH, 8u);
        const bool useEma = cfg.useEmaWeights;
        const BufferSlice dummy = dummyBuf.slice();

        const BufferSlice common[11] = {
            inputHdr, pyr0C.slice(), pyr0S.slice(), pyr1S.slice(), pyr2S.slice(),
            reprojBuf.slice(), outHistColor.slice(), outMoments.slice(),
            outVar.slice(), outATrousScale.slice(), outDebugAux
        };
        auto with17 = [&](BufferSlice b11, BufferSlice b12, BufferSlice b13, BufferSlice b14,
                          BufferSlice b15, BufferSlice b16) {
            return std::array<BufferSlice, 17>{
                common[0], common[1], common[2], common[3], common[4], common[5],
                common[6], common[7], common[8], common[9], common[10],
                b11, b12, b13, b14, b15, b16
            };
        };

        KpnFilterPC pc{};
        fillFilterPC(pc, isSpecular, writeDebugAux, net);

        if (resolvedBackend == Backend::Analytical || net == nullptr) {
            rec.dispatch(kpnAnalytical, with17(dummy, dummy, dummy, dummy, dummy, dummy), pc, gx, gy);
            return;
        }

        const auto& mcfg = net->config().mlp;

        // 1. Zero-copy fused inline VK_NV_cooperative_vector (CyNNL cynnlMlpEvalCoopVecOut)
        if (resolvedBackend == Backend::NeuralGpuCoopVec && kpnFusedCoopVec.valid()) {
            const std::array<BufferSlice, 14> bufs = {
                common[0], common[1], common[2], common[3], common[4], common[5],
                common[6], common[7], common[8], common[9], common[10],
                net->mlpCoopVecLayerDescsBuffer(),
                net->mlpCoopVecWeightsBuffer(useEma),
                net->mlpCoopVecBiasesBuffer(useEma)
            };
            KpnCoopVecPC cpc{};
            cpc.inWidth = pc.inWidth; cpc.inHeight = pc.inHeight;
            cpc.outWidth = outW; cpc.outHeight = outH;
            cpc.pyr1Width = pc.pyr1Width; cpc.pyr1Height = pc.pyr1Height;
            cpc.pyr2Width = pc.pyr2Width; cpc.pyr2Height = pc.pyr2Height;
            cpc.hiddenWidth = mcfg.hiddenWidth;
            cpc.numLayers = pc.numLayers;
            cpc.useOptimalLayout = net->isCoopVecOptimalLayoutActive() ? 1u : 0u;
            cpc.isPtMode = pc.isPtMode;
            cpc.isSpecular = pc.isSpecular;
            cpc.writeDebugAux = pc.writeDebugAux;
            cpc.gammaMin = pc.gammaMin;
            cpc.gammaMax = pc.gammaMax;
            cpc.sharpenMax = pc.sharpenMax;
            cpc.leakyAlpha = pc.leakyAlpha;
            cpc.softplusBeta = pc.softplusBeta;
            cpc.safeExpMaxLog = pc.safeExpMaxLog;
            rec.dispatch(kpnFusedCoopVec, bufs, cpc, gx, gy);
            return;
        }

        // 2. Cooperative matrix path: extract -> VkNetwork::recordInferMlpOnly -> apply, by row chunks
        //    sized with VkNetwork::queryRequirements (scratch = one chunk, never the full frame).
        if (resolvedBackend == Backend::NeuralGpuCoopMat) {
            const uint32_t rowsPerChunk = std::max(1u, coopMatChunkRows);
            for (uint32_t row = 0u; row < outH && rec.status.ok(); row += rowsPerChunk) {
                const uint32_t rows = std::min(rowsPerChunk, outH - row);
                const uint32_t cnt = rows * outW;
                pc.rowBase = row;
                pc.rowCount = rows;
                const BufferSlice fSlice = coopMatFeatBuf.slice(0, static_cast<VkDeviceSize>(cnt) * kKpnInputDim * sizeof(float));
                const BufferSlice lSlice = coopMatLogitBuf.slice(0, static_cast<VkDeviceSize>(cnt) * kKpnOutputDim * sizeof(float));

                // 2a. Extract features of the chunk (the WAR hazard on the scratch buffer against the
                //     previous chunk's MLP/apply reads is covered by the barrier ending the loop body)
                rec.dispatch(front.extractFeatures, with17(dummy, dummy, dummy, dummy, dummy, fSlice),
                             pc, gx, divUp(rows, 8u));
                // 2b. CyNNL MLP inference (its entry barrier waits for the extract pass)
                rec.check(net->recordInferMlpOnly(rec.cmd, fSlice, lSlice, cnt, useEma, 0u));
                rec.barrier();
                // 2c. Apply the KPN filter from the predicted logits
                rec.dispatch(kpnApplyLogits, with17(dummy, dummy, dummy, dummy, dummy, lSlice),
                             pc, gx, divUp(rows, 8u));
                rec.barrier();
            }
            return;
        }

        // 3. Zero-copy fused inline INT8 DP4a or FP16 (CyNNL fixed hidden width evaluators)
        const bool dp4a = (resolvedBackend == Backend::NeuralGpuDp4a) && kpnFusedDp4a[0].valid();
        rec.dispatch(fusedKernel(isSpecular, dp4a),
                     with17(net->mlpLayerDescsBuffer(),
                            net->mlpFp16WeightsBuffer(useEma),
                            net->mlpInt8WeightsBuffer(useEma),
                            net->mlpInt8ScalesBuffer(useEma),
                            net->mlpFloatParamsBuffer(useEma),
                            dummy),
                     pc, gx, gy);
    }

    void recordATrous3Pass(Recorder& rec,
                           BufferSlice srcKaris,
                           BufferSlice curDepth,
                           BufferSlice curNormal,
                           BufferSlice variance,
                           BufferSlice strengthScale,
                           BufferSlice finalDst,
                           bool isSpecular) {
        const uint32_t outW = cfg.outputWidth;
        const uint32_t outH = cfg.outputHeight;

        // Pass 0 (step=1): srcKaris -> ping ; Pass 1 (step=2): ping -> pong ; Pass 2 (step=4): pong -> finalDst
        const std::array<BufferSlice, 3> inSlices  = {srcKaris, atrousPingBuf.slice(), atrousPongBuf.slice()};
        const std::array<BufferSlice, 3> outSlices = {atrousPingBuf.slice(), atrousPongBuf.slice(), finalDst};
        for (uint32_t pass = 0u; pass < 3u; ++pass) {
            rec.dispatch(atrous,
                         std::array<BufferSlice, 6>{inSlices[pass], curDepth, curNormal, variance, strengthScale, outSlices[pass]},
                         ATrousPC{outW, outH, 1 << pass, isSpecular ? 1u : 0u},
                         divUp(outW, 8u), divUp(outH, 8u));
            if (pass < 2u) rec.barrier();
        }
    }

    Status createNetworks(const NkpModel& model) {
        const uint32_t outW = cfg.outputWidth;
        const uint32_t nOut = cfg.outputWidth * cfg.outputHeight;

        cynnl::vk::VkNetworkCreateInfo nci{};
        nci.config = model.primaryNet.config();
        nci.inferBackend = toCynnlBackend(cfg.backend);
        nci.trainBackend = cynnl::ExecutionBackend::Auto;
        nci.enableTraining = false; // inference only: training goes through VkKpnTrainer
        nci.enableFusedInference = true;
        nci.maxFramesInFlight = cfg.maxFramesInFlight;
        nci.maxBatchSize = 64u; // fused paths only read the weight buffers
        nci.maxInferBatchSize = 64u;
        nci.maxTrainBatchSize = 64u;

        // Ask CyNNL which backend it would select before sizing the CoopMat chunk scratch.
        auto reqRes = cynnl::vk::VkNetwork::queryRequirements(ctx, nci);
        if (!reqRes.ok()) return reqRes.status();
        if (reqRes.value().inferBackend == cynnl::ExecutionBackend::GpuCoopMat) {
            uint32_t chunk = std::min(nOut, kCoopMatMaxChunk);
            // The feature slice of a chunk must fit maxStorageBufferRange (and the logit slice).
            chunk = std::min(chunk, std::max(1u, reqRes.value().maxSamplesPerRange));
            const uint32_t rows = std::max(1u, chunk / outW);
            coopMatChunkRows = rows;
            nci.maxBatchSize = rows * outW;
            nci.maxInferBatchSize = rows * outW;
        }

        auto pRes = cynnl::vk::VkNetwork::create(ctx, nci);
        if (!pRes.ok()) return pRes.status();
        primaryNet = std::move(pRes.value());
        primaryNet.setSyncScope(computeOnlySyncScope());
        hasPrimaryNet = true;
        resolvedBackend = fromCynnlBackend(primaryNet.activeInferBackend());
        allocatedBytes += primaryNet.allocatedDeviceMemoryBytes();

        if (modeHasSeparateSpecular(cfg.mode)) {
            cynnl::vk::VkNetworkCreateInfo sci = nci;
            if (model.specularNet.has_value()) sci.config = model.specularNet->config();
            auto sRes = cynnl::vk::VkNetwork::create(ctx, sci);
            if (!sRes.ok()) return sRes.status();
            specularNet = std::move(sRes.value());
            specularNet.setSyncScope(computeOnlySyncScope());
            hasSpecularNet = true;
            allocatedBytes += specularNet.allocatedDeviceMemoryBytes();
            if (specularNet.activeInferBackend() != primaryNet.activeInferBackend()) {
                return Status::error(StatusCode::Unsupported,
                                     "VkNkpSession: primary and specular networks resolved to different CyNNL backends");
            }
        }
        return Status::success();
    }

    Status createKernels() {
        const auto& caps = ctx.capabilities();
        if (auto s = createFrontKernels(ctx, front); !s.ok()) return s;

        auto make = [&](ComputeKernel& dst, std::span<const uint32_t> spv, const char* entry,
                        uint32_t buffers, uint32_t pcBytes, std::span<const uint32_t> spec = {}) {
            auto r = makeKernel(ctx, spv, entry, buffers, pcBytes, spec);
            if (!r.ok()) return r.status();
            dst = std::move(r.value());
            return Status::success();
        };
        if (auto s = make(kpnAnalytical, shaders::getKpnAnalyticalSpv(), "mainKpnAnalytical", 17u, sizeof(KpnFilterPC)); !s.ok()) return s;
        if (auto s = make(kpnApplyLogits, shaders::getKpnApplyLogitsSpv(), "mainApplyKpnLogits", 17u, sizeof(KpnFilterPC)); !s.ok()) return s;
        if (auto s = make(atrous, shaders::getAtrousStepSpv(), "mainATrousStep", 6u, sizeof(ATrousPC)); !s.ok()) return s;
        if (auto s = make(remodulate, shaders::getRemodulateOutputSpv(), "mainRemodulateAndOutput", 8u, sizeof(RemodPC)); !s.ok()) return s;

        // Fused FP16 / DP4a kernels: hidden width as specialization constant 0, like VkNetwork's own
        // inference kernels (one evaluator variant per pipeline, registers sized for it).
        const bool needFused = resolvedBackend == Backend::NeuralGpuFp16 || resolvedBackend == Backend::NeuralGpuDp4a;
        if (needFused) {
            const bool dp4a = resolvedBackend == Backend::NeuralGpuDp4a && caps.supportsDp4a;
            const cynnl::vk::VkNetwork* nets[2] = {&primaryNet, hasSpecularNet ? &specularNet : nullptr};
            for (uint32_t i = 0u; i < 2u; ++i) {
                if (nets[i] == nullptr) continue;
                const uint32_t width = nets[i]->config().mlp.hiddenWidth;
                if (i == 1u && width == primaryNet.config().mlp.hiddenWidth) continue; // share [0]
                const std::array<uint32_t, 1> spec = {width};
                if (auto s = make(kpnFusedFp16[i], shaders::getKpnFusedFp16Spv(), "mainKpnFusedFp16", 17u, sizeof(KpnFilterPC), spec); !s.ok()) return s;
                if (dp4a) {
                    if (auto s = make(kpnFusedDp4a[i], shaders::getKpnFusedDp4aSpv(), "mainKpnFusedDp4a", 17u, sizeof(KpnFilterPC), spec); !s.ok()) return s;
                }
            }
        }
        if (resolvedBackend == Backend::NeuralGpuCoopVec && caps.supportsCoopVec) {
            if (auto s = make(kpnFusedCoopVec, shaders::getKpnFusedCoopvecSpv(), "mainKpnFusedCoopVec", 14u, sizeof(KpnCoopVecPC)); !s.ok()) return s;
        }

        const ComputeKernel* all[] = {&kpnAnalytical, &kpnApplyLogits, &atrous, &remodulate,
                                      &kpnFusedFp16[0], &kpnFusedFp16[1], &kpnFusedDp4a[0], &kpnFusedDp4a[1],
                                      &kpnFusedCoopVec};
        useArena = !front.allUsePushDescriptors();
        for (const ComputeKernel* k : all) {
            if (k->valid() && !k->usesPushDescriptors()) useArena = true;
        }
        if (useArena) {
            cynnl::vk::DescriptorArenaDesc ad{};
            ad.frameSlots = std::max(1u, cfg.maxFramesInFlight > 0u ? cfg.maxFramesInFlight : 3u);
            ad.maxBuffersPerSet = 17u;
            auto aRes = cynnl::vk::DescriptorArena::create(ctx, ad);
            if (!aRes.ok()) return aRes.status();
            arena = std::move(aRes.value());
        }
        return Status::success();
    }

    Status createBuffers() {
        const size_t nIn = static_cast<size_t>(cfg.inputWidth) * cfg.inputHeight;
        const size_t nOut = static_cast<size_t>(cfg.outputWidth) * cfg.outputHeight;
        const size_t nPyr1 = static_cast<size_t>(dims.pyr1W) * dims.pyr1H;
        const size_t nPyr2 = static_cast<size_t>(dims.pyr2W) * dims.pyr2H;
        const bool isPtMode = modeHasSeparateSpecular(cfg.mode);

        struct Req { cynnl::vk::GpuBuffer* buf; size_t bytes; };
        std::vector<Req> reqs = {
            // Large enough for every optional output it stands in for (remodulate writes the
            // denoised diffuse/specular outputs even when the host does not bind them).
            {&dummyBuf, std::max<size_t>(256u, nOut * sizeof(Vec4))},
            {&dilatedMvBuf, nIn * sizeof(Vec2)},
            {&closestDepthBuf, nIn * sizeof(float)},
            {&pyr0CenterPrim, nIn * sizeof(Vec4)},
            {&pyr0StatsPrim, nIn * sizeof(Vec4)},
            {&pyr1StatsPrim, nPyr1 * sizeof(Vec4)},
            {&pyr2StatsPrim, nPyr2 * sizeof(Vec4)},
            {&reprojPrimBuf, nOut * sizeof(GpuReprojPixelLayout)},
            {&variancePrimBuf, nOut * sizeof(float)},
            {&atrousScalePrimBuf, nOut * sizeof(float)},
            {&atrousPingBuf, std::max(nIn, nOut) * sizeof(Vec4)},
            {&atrousPongBuf, nOut * sizeof(Vec4)},
            {&atrousOutPrimBuf, nOut * sizeof(Vec4)},
        };
        for (int i = 0; i < 2; ++i) {
            reqs.push_back({&histColorPrim[i], nOut * sizeof(Vec4)});
            reqs.push_back({&histMomentsPrim[i], nOut * sizeof(Vec2)});
            reqs.push_back({&depthOutBuf[i], nOut * sizeof(float)});
            reqs.push_back({&normalOutBuf[i], nOut * sizeof(Vec4)});
        }
        if (isPtMode) {
            reqs.push_back({&pyr0CenterSpec, nIn * sizeof(Vec4)});
            reqs.push_back({&pyr0StatsSpec, nIn * sizeof(Vec4)});
            reqs.push_back({&pyr1StatsSpec, nPyr1 * sizeof(Vec4)});
            reqs.push_back({&pyr2StatsSpec, nPyr2 * sizeof(Vec4)});
            reqs.push_back({&reprojSpecBuf, nOut * sizeof(GpuReprojPixelLayout)});
            reqs.push_back({&varianceSpecBuf, nOut * sizeof(float)});
            reqs.push_back({&atrousScaleSpecBuf, nOut * sizeof(float)});
            // Also the specular pyramid scratch (free until A-Trous): >= the input size.
            reqs.push_back({&atrousOutSpecBuf, std::max(nIn, nOut) * sizeof(Vec4)});
            for (int i = 0; i < 2; ++i) {
                reqs.push_back({&histColorSpec[i], nOut * sizeof(Vec4)});
                reqs.push_back({&histMomentsSpec[i], nOut * sizeof(Vec2)});
            }
        }
        if (resolvedBackend == Backend::NeuralGpuCoopMat) {
            const size_t chunk = static_cast<size_t>(coopMatChunkRows) * cfg.outputWidth;
            reqs.push_back({&coopMatFeatBuf, chunk * kKpnInputDim * sizeof(float)});
            reqs.push_back({&coopMatLogitBuf, chunk * kKpnOutputDim * sizeof(float)});
        }
        for (const Req& r : reqs) {
            if (auto s = allocDevBuf(*r.buf, r.bytes); !s.ok()) return s;
        }
        return Status::success();
    }
};

VkNkpSession::VkNkpSession() = default;
VkNkpSession::~VkNkpSession() = default;
VkNkpSession::VkNkpSession(VkNkpSession&&) noexcept = default;
VkNkpSession& VkNkpSession::operator=(VkNkpSession&&) noexcept = default;

Result<VkNkpSession> VkNkpSession::create(
    const cynnl::vk::VkContext& ctx,
    const VkSessionConfig& cfg,
    const NkpModel* model,
    VkQueue uploadQueue,
    VkCommandPool uploadCmdPool)
{
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkNkpSession: invalid VkContext");
    }
    if (cfg.inputWidth == 0u || cfg.inputHeight == 0u || cfg.outputWidth == 0u || cfg.outputHeight == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkSessionConfig resolutions must be > 0");
    }
    if (cfg.backend != Backend::Analytical && model == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Neural GPU backend requires a non-null NkpModel");
    }
    if (model != nullptr) {
        if (auto st = validateModelForMode(*model, cfg.mode); !st.ok()) return st;
    }

    auto impl = std::make_unique<Impl>();
    impl->ctx = ctx;
    impl->cfg = cfg;
    impl->cfg.hyperParams.useWideBlend = modeHasSeparateSpecular(cfg.mode);
    impl->dims = PyramidDims::fromInput(cfg.inputWidth, cfg.inputHeight);

    auto allocRes = cynnl::vk::DeviceAllocator::create(ctx);
    if (!allocRes.ok()) return allocRes.status();
    impl->allocator = std::move(allocRes.value());

    if (cfg.backend == Backend::Analytical) {
        impl->resolvedBackend = Backend::Analytical;
    } else if (auto s = impl->createNetworks(*model); !s.ok()) {
        return s;
    }
    if (auto s = impl->createKernels(); !s.ok()) return s;
    if (auto s = impl->createBuffers(); !s.ok()) return s;

    VkNkpSession sess;
    sess.impl_ = std::move(impl);

    if (model != nullptr && uploadQueue != VK_NULL_HANDLE && uploadCmdPool != VK_NULL_HANDLE) {
        if (auto s = sess.uploadModel(uploadQueue, uploadCmdPool, *model); !s.ok()) {
            return s;
        }
    }
    return sess;
}

Status VkNkpSession::uploadModel(VkQueue queue, VkCommandPool cmdPool, const NkpModel& model) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkNkpSession::uploadModel on an empty session");
    }
    if (auto st = validateModelForMode(model, impl_->cfg.mode); !st.ok()) return st;
    if (impl_->hasPrimaryNet) {
        if (auto s = impl_->primaryNet.uploadFromCpu(queue, cmdPool, model.primaryNet); !s.ok()) {
            return s;
        }
    }
    if (impl_->hasSpecularNet) {
        const auto& sp = model.specularNet.has_value() ? *model.specularNet : model.primaryNet;
        if (auto s = impl_->specularNet.uploadFromCpu(queue, cmdPool, sp); !s.ok()) {
            return s;
        }
    }
    return Status::success();
}

void VkNkpSession::resetHistory() noexcept {
    if (impl_) {
        impl_->hasHistory = false;
    }
}

void VkNkpSession::beginFrame(uint32_t frameSlot) noexcept {
    if (!impl_ || impl_->cfg.maxFramesInFlight == 0u) return;
    const uint32_t slot = frameSlot % impl_->cfg.maxFramesInFlight;
    if (impl_->useArena) impl_->arena.beginFrame(slot);
    if (impl_->hasPrimaryNet) impl_->primaryNet.beginFrame(slot);
    if (impl_->hasSpecularNet) impl_->specularNet.beginFrame(slot);
}

Status VkNkpSession::recordFrame(VkCommandBuffer cmd,
                                 const VkFrameBindings& bindings,
                                 const VkFrameUniforms& uniforms,
                                 const cynnl::vk::VkTimestampProfiler* profiler,
                                 uint32_t queryBase) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkNkpSession::recordFrame on an empty session");
    }
    auto& d = *impl_;
    const bool isPtMode = modeHasSeparateSpecular(d.cfg.mode);
    const uint32_t inW = d.cfg.inputWidth;
    const uint32_t inH = d.cfg.inputHeight;
    const uint32_t outW = d.cfg.outputWidth;
    const uint32_t outH = d.cfg.outputHeight;
    const VkDeviceSize nIn = static_cast<VkDeviceSize>(inW) * inH;
    const VkDeviceSize nOut = static_cast<VkDeviceSize>(outW) * outH;

    // Validate the host bindings before recording anything.
    auto need = [](BufferSlice s, VkDeviceSize bytes, const char* what) -> Status {
        if (!s.valid() || s.size < bytes) {
            return Status::error(StatusCode::InvalidArgument, std::string("VkFrameBindings::") + what +
                                 " is missing or too small");
        }
        return Status::success();
    };
    auto optional = [](BufferSlice s, VkDeviceSize bytes, const char* what) -> Status {
        if (s.valid() && s.size < bytes) {
            return Status::error(StatusCode::InvalidArgument, std::string("VkFrameBindings::") + what + " is too small");
        }
        return Status::success();
    };
    for (const Status& s : {
             need(bindings.primaryHdrIn, nIn * sizeof(Vec4), "primaryHdrIn"),
             isPtMode ? need(bindings.specularDemodIn, nIn * sizeof(Vec4), "specularDemodIn") : Status::success(),
             need(bindings.depthIn, nIn * sizeof(float), "depthIn"),
             need(bindings.normalRoughIn, nIn * sizeof(Vec4), "normalRoughIn"),
             need(bindings.motionVectorsIn, nIn * sizeof(Vec2), "motionVectorsIn"),
             need(bindings.colorHdrOut, nOut * sizeof(Vec4), "colorHdrOut"),
             // Optional bindings are only checked when the frame actually reads/writes them.
             uniforms.hasReactiveMask ? optional(bindings.reactiveMaskIn, nIn * sizeof(float), "reactiveMaskIn") : Status::success(),
             (isPtMode && uniforms.hasAlbedoOut) ? optional(bindings.diffuseAlbedoOut, nOut * sizeof(Vec4), "diffuseAlbedoOut") : Status::success(),
             (isPtMode && uniforms.hasAlbedoOut) ? optional(bindings.specularAlbedoOut, nOut * sizeof(Vec4), "specularAlbedoOut") : Status::success(),
             (isPtMode && uniforms.hasAlbedoOut) ? optional(bindings.emissiveOut, nOut * sizeof(Vec4), "emissiveOut") : Status::success(),
             optional(bindings.debugAuxOut, nOut * sizeof(Vec4), "debugAuxOut"),
             isPtMode ? optional(bindings.denoisedDiffOut, nOut * sizeof(Vec4), "denoisedDiffOut") : Status::success(),
             isPtMode ? optional(bindings.denoisedSpecOut, nOut * sizeof(Vec4), "denoisedSpecOut") : Status::success(),
             uniforms.hasCameraMatrices ? optional(bindings.cameraParamsBuf, sizeof(GpuCameraParams), "cameraParamsBuf") : Status::success()}) {
        if (!s.ok()) return s;
    }

    if (uniforms.resetHistory) {
        d.hasHistory = false;
    }

    const uint32_t prevIdx = d.pingIdx;
    const uint32_t curIdx  = 1u - d.pingIdx;

    Recorder rec{&d.ctx, cmd, d.useArena ? &d.arena : nullptr, {}};
    auto ts = [&](uint32_t offset) {
        if (profiler != nullptr) {
            profiler->writeTimestamp(cmd, queryBase + offset, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        }
    };
    auto sliceOrDummy = [&](BufferSlice s) {
        return s.valid() ? s : d.dummyBuf.slice();
    };

    // 1. DilateMotionVectors
    ts(0);
    rec.dispatch(d.front.dilateMv,
                 std::array<BufferSlice, 4>{bindings.depthIn, bindings.motionVectorsIn,
                                            d.dilatedMvBuf.slice(), d.closestDepthBuf.slice()},
                 DilateMvPC{inW, inH}, divUp(inW, 8u), divUp(inH, 8u));
    // No barrier here: the pyramid does not read the dilated motion vectors, only the
    // reprojection does, after the barrier that ends the pyramid. (With a profiler the dilate
    // timing then overlaps the first pyramid stage.)
    ts(1);

    // 2. BuildFeaturePyramid (Primary + Specular if PT mode), both channels per stage. The scratch
    //    buffers (atrousPingBuf, atrousOutSpecBuf) are free until A-Trous.
    ts(2);
    {
        const std::array<PyramidChannel, 2> channels{
            PyramidChannel{bindings.primaryHdrIn, d.atrousPingBuf.slice(),
                           d.pyr0CenterPrim.slice(), d.pyr0StatsPrim.slice(),
                           d.pyr1StatsPrim.slice(), d.pyr2StatsPrim.slice()},
            PyramidChannel{bindings.specularDemodIn, isPtMode ? d.atrousOutSpecBuf.slice() : BufferSlice{},
                           d.pyr0CenterSpec.slice(), d.pyr0StatsSpec.slice(),
                           d.pyr1StatsSpec.slice(), d.pyr2StatsSpec.slice()}};
        recordPyramids(rec, d.front, d.dims,
                       std::span<const PyramidChannel>(channels.data(), isPtMode ? 2u : 1u),
                       d.dummyBuf.slice());
    }
    rec.barrier();
    ts(3);

    // 3. TemporalReproject (Primary + Specular if PT mode)
    ts(4);
    {
        ReprojectPC pc{};
        pc.inWidth = inW; pc.inHeight = inH;
        pc.outWidth = outW; pc.outHeight = outH;
        pc.pyr1Width = d.dims.pyr1W; pc.pyr1Height = d.dims.pyr1H;
        pc.jitterX = uniforms.jitterPixels.x;
        pc.jitterY = uniforms.jitterPixels.y;
        pc.hasHistory = d.hasHistory ? 1u : 0u;
        pc.isPtMode = isPtMode ? 1u : 0u;
        pc.isSpecular = 0u;
        pc.hasCamera = (uniforms.hasCameraMatrices && bindings.cameraParamsBuf.valid()) ? 1u : 0u;
        pc.hasReactive = (uniforms.hasReactiveMask && bindings.reactiveMaskIn.valid()) ? 1u : 0u;
        rec.dispatch(d.front.reproject,
                     std::array<BufferSlice, 14>{
                         bindings.primaryHdrIn, bindings.depthIn, bindings.normalRoughIn,
                         d.dilatedMvBuf.slice(), sliceOrDummy(bindings.reactiveMaskIn),
                         d.pyr1StatsPrim.slice(), d.histColorPrim[prevIdx].slice(),
                         d.histMomentsPrim[prevIdx].slice(), d.depthOutBuf[prevIdx].slice(),
                         d.normalOutBuf[prevIdx].slice(), sliceOrDummy(bindings.cameraParamsBuf),
                         d.reprojPrimBuf.slice(), d.depthOutBuf[curIdx].slice(), d.normalOutBuf[curIdx].slice()},
                     pc, divUp(outW, 8u), divUp(outH, 8u));
        if (isPtMode) {
            pc.isSpecular = 1u;
            pc.hasReactive = 0u;
            rec.dispatch(d.front.reproject,
                         std::array<BufferSlice, 14>{
                             bindings.specularDemodIn, bindings.depthIn, bindings.normalRoughIn,
                             d.dilatedMvBuf.slice(), sliceOrDummy(bindings.reactiveMaskIn),
                             d.pyr1StatsSpec.slice(), d.histColorSpec[prevIdx].slice(),
                             d.histMomentsSpec[prevIdx].slice(), d.depthOutBuf[prevIdx].slice(),
                             d.normalOutBuf[prevIdx].slice(), sliceOrDummy(bindings.cameraParamsBuf),
                             d.reprojSpecBuf.slice(), d.depthOutBuf[curIdx].slice(), d.normalOutBuf[curIdx].slice()},
                         pc, divUp(outW, 8u), divUp(outH, 8u));
        }
    }
    rec.barrier();
    ts(5);

    // 4. PredictAndFilterKpn (Fused Inline CoopVec / DP4a / FP16, CoopMat, or Analytical)
    ts(6);
    const bool writeDebug = bindings.debugAuxOut.valid();
    d.recordPredictAndFilterChannel(
        rec, bindings.primaryHdrIn,
        d.pyr0CenterPrim, d.pyr0StatsPrim, d.pyr1StatsPrim, d.pyr2StatsPrim,
        d.reprojPrimBuf, d.histColorPrim[curIdx], d.histMomentsPrim[curIdx],
        d.variancePrimBuf, d.atrousScalePrimBuf, sliceOrDummy(bindings.debugAuxOut),
        writeDebug, false, d.hasPrimaryNet ? &d.primaryNet : nullptr);
    if (isPtMode) {
        d.recordPredictAndFilterChannel(
            rec, bindings.specularDemodIn,
            d.pyr0CenterSpec, d.pyr0StatsSpec, d.pyr1StatsSpec, d.pyr2StatsSpec,
            d.reprojSpecBuf, d.histColorSpec[curIdx], d.histMomentsSpec[curIdx],
            d.varianceSpecBuf, d.atrousScaleSpecBuf, d.dummyBuf.slice(),
            false, true, d.hasSpecularNet ? &d.specularNet : nullptr);
    }
    rec.barrier();
    ts(7);

    // 5. Optional 3-pass Edge-Stopping A-Trous Spatial Filtering (Modes 2 & 3)
    ts(8);
    BufferSlice finalPrimKaris = d.histColorPrim[curIdx].slice();
    BufferSlice finalSpecKaris = isPtMode ? d.histColorSpec[curIdx].slice() : d.dummyBuf.slice();
    if (isPtMode && d.cfg.enableATrous) {
        d.recordATrous3Pass(rec, d.histColorPrim[curIdx].slice(),
                            d.depthOutBuf[curIdx].slice(), d.normalOutBuf[curIdx].slice(),
                            d.variancePrimBuf.slice(), d.atrousScalePrimBuf.slice(),
                            d.atrousOutPrimBuf.slice(), false);
        rec.barrier();
        d.recordATrous3Pass(rec, d.histColorSpec[curIdx].slice(),
                            d.depthOutBuf[curIdx].slice(), d.normalOutBuf[curIdx].slice(),
                            d.varianceSpecBuf.slice(), d.atrousScaleSpecBuf.slice(),
                            d.atrousOutSpecBuf.slice(), true);
        rec.barrier();
        finalPrimKaris = d.atrousOutPrimBuf.slice();
        finalSpecKaris = d.atrousOutSpecBuf.slice();
    }
    ts(9);

    // 6. Remodulate & Inverse Karis Output. Every optional buffer has its own flag: the shader
    //    never reads a missing albedo nor writes an unbound denoised output (the dummy buffer
    //    bound in their place is never written).
    uint32_t remodFlags = 0u;
    if (isPtMode) {
        if (uniforms.hasAlbedoOut && bindings.diffuseAlbedoOut.valid())  remodFlags |= kRemodDiffAlbedo;
        if (uniforms.hasAlbedoOut && bindings.specularAlbedoOut.valid()) remodFlags |= kRemodSpecAlbedo;
        if (uniforms.hasAlbedoOut && bindings.emissiveOut.valid())       remodFlags |= kRemodEmissive;
        if (bindings.denoisedDiffOut.valid()) remodFlags |= kRemodWriteDiff;
        if (bindings.denoisedSpecOut.valid()) remodFlags |= kRemodWriteSpec;
    }
    ts(10);
    rec.dispatch(d.remodulate,
                 std::array<BufferSlice, 8>{
                     finalPrimKaris, finalSpecKaris,
                     sliceOrDummy(bindings.diffuseAlbedoOut),
                     sliceOrDummy(bindings.specularAlbedoOut),
                     sliceOrDummy(bindings.emissiveOut),
                     bindings.colorHdrOut,
                     sliceOrDummy(bindings.denoisedDiffOut),
                     sliceOrDummy(bindings.denoisedSpecOut)},
                 RemodPC{outW, outH, isPtMode ? 1u : 0u, remodFlags},
                 divUp(outW, 8u), divUp(outH, 8u));
    ts(11);

    if (!rec.status.ok()) {
        return rec.status;
    }
    d.pingIdx = curIdx;
    d.hasHistory = true;
    return Status::success();
}

VkPassTimings VkNkpSession::decodeTimings(
    const cynnl::vk::VkTimestampProfiler& profiler,
    std::span<const uint64_t> timestamps,
    uint32_t queryBase) const noexcept
{
    VkPassTimings res{};
    if (timestamps.size() < queryBase + kVkSessionTimestampCount) {
        return res;
    }
    res.dilateMvMs         = profiler.ticksToMs(timestamps[queryBase + 0u], timestamps[queryBase + 1u]);
    res.pyramidMs          = profiler.ticksToMs(timestamps[queryBase + 2u], timestamps[queryBase + 3u]);
    res.reprojectMs        = profiler.ticksToMs(timestamps[queryBase + 4u], timestamps[queryBase + 5u]);
    res.kpnPredictFilterMs = profiler.ticksToMs(timestamps[queryBase + 6u], timestamps[queryBase + 7u]);
    res.atrousMs           = profiler.ticksToMs(timestamps[queryBase + 8u], timestamps[queryBase + 9u]);
    res.remodulateMs       = profiler.ticksToMs(timestamps[queryBase + 10u], timestamps[queryBase + 11u]);
    res.totalMs            = profiler.ticksToMs(timestamps[queryBase + 0u], timestamps[queryBase + 11u]);
    return res;
}

Status VkNkpSession::runFrameSync(VkQueue queue,
                                  VkCommandPool cmdPool,
                                  const FrameInputs& in,
                                  FrameOutputs& out,
                                  VkPassTimings* outTimings) {
    (void)cmdPool;
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkNkpSession::runFrameSync on an empty session");
    }
    auto& d = *impl_;
    const uint32_t inW = d.cfg.inputWidth;
    const uint32_t inH = d.cfg.inputHeight;
    const uint32_t outW = d.cfg.outputWidth;
    const uint32_t outH = d.cfg.outputHeight;
    const size_t nIn = static_cast<size_t>(inW) * inH;
    const size_t nOut = static_cast<size_t>(outW) * outH;
    const bool isPtMode = modeHasSeparateSpecular(d.cfg.mode);

    if (in.inputWidth != inW || in.inputHeight != inH) {
        return Status::error(StatusCode::InvalidArgument, "FrameInputs resolution mismatches VkSessionConfig");
    }
    const auto primSrc = isPtMode ? in.diffuseDemod : in.colorHdr;
    if (primSrc.size() < nIn || in.depth.size() < nIn || in.normalRough.size() < nIn || in.motionVectors.size() < nIn) {
        return Status::error(StatusCode::InvalidArgument, "FrameInputs: a required input span is smaller than inputWidth*inputHeight");
    }
    if (isPtMode && in.specularDemod.size() < nIn) {
        return Status::error(StatusCode::InvalidArgument, "FrameInputs: specularDemod is required in Modes 2/3");
    }
    const bool hasReact = !in.reactiveMask.empty();
    const auto tooSmall = [nOut](std::span<const Vec4> sp) { return !sp.empty() && sp.size() < nOut; };
    if (isPtMode && (tooSmall(in.diffuseAlbedoOut) || tooSmall(in.specularAlbedoOut) || tooSmall(in.emissiveOut))) {
        return Status::error(StatusCode::InvalidArgument, "FrameInputs: albedo / emissive buffers must be empty or cover the output resolution");
    }
    if (!in.reactiveMask.empty() && in.reactiveMask.size() < nIn) {
        return Status::error(StatusCode::InvalidArgument, "FrameInputs: reactiveMask is smaller than the input resolution");
    }
    const bool hasDiffAlb = isPtMode && !in.diffuseAlbedoOut.empty();
    const bool hasSpecAlb = isPtMode && !in.specularAlbedoOut.empty();
    const bool hasEmis = isPtMode && !in.emissiveOut.empty();
    const bool hasAlb = hasDiffAlb || hasSpecAlb || hasEmis;

    if (!d.sync.has_value() || d.sync->queue != queue) {
        if (d.sync.has_value() && d.sync->submit.valid()) (void)d.sync->submit.waitIdle();
        d.sync.reset();
        d.sync.emplace();
        auto& s = *d.sync;
        s.queue = queue;
        cynnl::vk::SubmitContextDesc sd{};
        sd.ringSize = 2u;
        auto subRes = cynnl::vk::SubmitContext::create(d.ctx, queue, sd);
        if (!subRes.ok()) { d.sync.reset(); return subRes.status(); }
        s.submit = std::move(subRes.value());

        const VkDeviceSize upBytes = nIn * (2u * sizeof(Vec4) + sizeof(float) + sizeof(Vec4) + sizeof(Vec2) + sizeof(float)) +
                                     nOut * 3u * sizeof(Vec4) + sizeof(GpuCameraParams);
        const VkDeviceSize downBytes = nOut * 4u * sizeof(Vec4);
        cynnl::vk::StagingRingDesc rd{};
        rd.capacity = upBytes + downBytes + 64u * 1024u; // + alignment slack of the 16 allocations
        rd.preferredMemory = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        auto ringRes = cynnl::vk::StagingRing::create(d.ctx, s.submit, rd);
        if (!ringRes.ok()) { d.sync.reset(); return ringRes.status(); }
        s.ring = std::move(ringRes.value());

        struct Req { cynnl::vk::GpuBuffer* buf; size_t bytes; };
        const Req reqs[] = {
            {&s.primIn, nIn * sizeof(Vec4)}, {&s.specIn, nIn * sizeof(Vec4)},
            {&s.depthIn, nIn * sizeof(float)}, {&s.normIn, nIn * sizeof(Vec4)},
            {&s.mvIn, nIn * sizeof(Vec2)}, {&s.reactIn, nIn * sizeof(float)},
            {&s.diffAlbOut, nOut * sizeof(Vec4)}, {&s.specAlbOut, nOut * sizeof(Vec4)},
            {&s.emisOut, nOut * sizeof(Vec4)}, {&s.camBuf, sizeof(GpuCameraParams)},
            {&s.colorOut, nOut * sizeof(Vec4)}, {&s.debugOut, nOut * sizeof(Vec4)},
            {&s.diffOut, nOut * sizeof(Vec4)}, {&s.specOut, nOut * sizeof(Vec4)},
        };
        for (const Req& r : reqs) {
            auto b = cynnl::vk::GpuBuffer::createSuballocated(d.ctx, d.allocator, std::max<VkDeviceSize>(r.bytes, 256u),
                                                              kStorageUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (!b.ok()) { d.sync.reset(); return b.status(); }
            *r.buf = std::move(b.value());
        }
        auto profRes = cynnl::vk::VkTimestampProfiler::create(d.ctx, kVkSessionTimestampCount);
        if (profRes.ok()) { s.profiler = std::move(profRes.value()); s.hasProfiler = true; }
        s.ready = true;
    }
    auto& s = *d.sync;

    // Stage the inputs (the ring is recycled once the previous frame's ticket completed).
    struct Upload { cynnl::vk::StagingAllocation alloc; BufferSlice dst; };
    std::vector<Upload> uploads;
    uploads.reserve(10);
    auto stage = [&](const void* src, size_t bytes, const cynnl::vk::GpuBuffer& dst) -> Status {
        auto a = s.ring.allocate(bytes, 16u);
        if (!a.ok()) return a.status();
        std::memcpy(a.value().mapped, src, bytes);
        uploads.push_back({a.value(), dst.slice(0, bytes)});
        return Status::success();
    };
    if (auto st = stage(primSrc.data(), nIn * sizeof(Vec4), s.primIn); !st.ok()) return st;
    if (isPtMode) {
        if (auto st = stage(in.specularDemod.data(), nIn * sizeof(Vec4), s.specIn); !st.ok()) return st;
    }
    if (auto st = stage(in.depth.data(), nIn * sizeof(float), s.depthIn); !st.ok()) return st;
    if (auto st = stage(in.normalRough.data(), nIn * sizeof(Vec4), s.normIn); !st.ok()) return st;
    if (auto st = stage(in.motionVectors.data(), nIn * sizeof(Vec2), s.mvIn); !st.ok()) return st;
    if (hasReact) {
        if (auto st = stage(in.reactiveMask.data(), nIn * sizeof(float), s.reactIn); !st.ok()) return st;
    }
    if (hasDiffAlb) {
        if (auto st = stage(in.diffuseAlbedoOut.data(), nOut * sizeof(Vec4), s.diffAlbOut); !st.ok()) return st;
    }
    if (hasSpecAlb) {
        if (auto st = stage(in.specularAlbedoOut.data(), nOut * sizeof(Vec4), s.specAlbOut); !st.ok()) return st;
    }
    if (hasEmis) {
        if (auto st = stage(in.emissiveOut.data(), nOut * sizeof(Vec4), s.emisOut); !st.ok()) return st;
    }
    if (in.hasCameraMatrices) {
        const GpuCameraParams cp = packCamera(in.camera, in.prevCamera);
        if (auto st = stage(&cp, sizeof(cp), s.camBuf); !st.ok()) return st;
    }

    struct Download { cynnl::vk::StagingAllocation alloc; BufferSlice src; Vec4* dst; };
    out.outputWidth = outW;
    out.outputHeight = outH;
    out.colorHdr.resize(nOut);
    out.debugAux.resize(nOut);
    if (isPtMode) {
        out.denoisedDiff.resize(nOut);
        out.denoisedSpec.resize(nOut);
    }
    std::vector<Download> downloads;
    auto readback = [&](const cynnl::vk::GpuBuffer& src, Vec4* dst) -> Status {
        auto a = s.ring.allocate(nOut * sizeof(Vec4), 16u);
        if (!a.ok()) return a.status();
        downloads.push_back({a.value(), src.slice(0, nOut * sizeof(Vec4)), dst});
        return Status::success();
    };
    if (auto st = readback(s.colorOut, out.colorHdr.data()); !st.ok()) return st;
    if (auto st = readback(s.debugOut, out.debugAux.data()); !st.ok()) return st;
    if (isPtMode) {
        if (auto st = readback(s.diffOut, out.denoisedDiff.data()); !st.ok()) return st;
        if (auto st = readback(s.specOut, out.denoisedSpec.data()); !st.ok()) return st;
    }

    VkFrameBindings bindings{};
    bindings.primaryHdrIn      = s.primIn.slice();
    bindings.specularDemodIn   = s.specIn.slice();
    bindings.depthIn           = s.depthIn.slice();
    bindings.normalRoughIn     = s.normIn.slice();
    bindings.motionVectorsIn   = s.mvIn.slice();
    bindings.reactiveMaskIn    = hasReact ? s.reactIn.slice() : BufferSlice{};
    bindings.diffuseAlbedoOut  = hasDiffAlb ? s.diffAlbOut.slice() : BufferSlice{};
    bindings.specularAlbedoOut = hasSpecAlb ? s.specAlbOut.slice() : BufferSlice{};
    bindings.emissiveOut       = hasEmis ? s.emisOut.slice() : BufferSlice{};
    bindings.colorHdrOut       = s.colorOut.slice();
    bindings.debugAuxOut       = s.debugOut.slice();
    bindings.denoisedDiffOut   = s.diffOut.slice();
    bindings.denoisedSpecOut   = s.specOut.slice();
    bindings.cameraParamsBuf   = in.hasCameraMatrices ? s.camBuf.slice() : BufferSlice{};

    VkFrameUniforms uniforms{};
    uniforms.jitterPixels      = in.jitterPixels;
    uniforms.resetHistory      = in.resetHistory;
    uniforms.hasCameraMatrices = in.hasCameraMatrices;
    uniforms.hasReactiveMask   = hasReact;
    uniforms.hasAlbedoOut      = hasAlb;

    const bool doProfile = (outTimings != nullptr) && s.hasProfiler;
    Status recordStatus = Status::success();
    auto ticket = s.submit.submitAsync([&](VkCommandBuffer cmd) {
        if (doProfile) s.profiler.reset(cmd, kVkSessionTimestampCount);
        for (const Upload& u : uploads) {
            if (recordStatus.ok()) recordStatus = s.ring.recordUpload(cmd, u.alloc, u.dst);
        }
        d.ctx.barrierTransferToCompute(cmd);
        if (recordStatus.ok()) {
            recordStatus = recordFrame(cmd, bindings, uniforms, doProfile ? &s.profiler : nullptr, 0u);
        }
        d.ctx.barrierComputeToTransfer(cmd);
        for (const Download& dl : downloads) {
            if (recordStatus.ok()) recordStatus = s.ring.recordDownload(cmd, dl.src, dl.alloc);
        }
        d.ctx.barrierToHost(cmd);
    });
    if (!ticket.ok()) return ticket.status();
    s.ring.retire(ticket.value());
    if (auto st = s.submit.wait(ticket.value()); !st.ok()) return st;
    if (!recordStatus.ok()) return recordStatus;

    if (doProfile) {
        auto tsRes = s.profiler.readResults(kVkSessionTimestampCount);
        if (tsRes.ok()) {
            *outTimings = decodeTimings(s.profiler, tsRes.value(), 0u);
        }
    }
    for (const Download& dl : downloads) {
        if (auto st = s.ring.invalidate(dl.alloc); !st.ok()) return st;
        std::memcpy(dl.dst, dl.alloc.mapped, nOut * sizeof(Vec4));
    }
    return Status::success();
}

const VkSessionConfig& VkNkpSession::config() const noexcept { return impl_->cfg; }
Backend VkNkpSession::activeBackend() const noexcept { return impl_->resolvedBackend; }
bool VkNkpSession::isCoopVecOptimalLayoutActive() const noexcept {
    return impl_->hasPrimaryNet && impl_->primaryNet.isCoopVecOptimalLayoutActive();
}
uint64_t VkNkpSession::allocatedDeviceMemoryBytes() const noexcept { return impl_->allocatedBytes; }


// ---------------------------------------------------------------------------
// StandaloneVkDevice helper (outside VkNkpSession; for CLI / tests / bench)
// ---------------------------------------------------------------------------
StandaloneVkDevice::~StandaloneVkDevice() {
    destroy();
}

StandaloneVkDevice::StandaloneVkDevice(StandaloneVkDevice&& other) noexcept
    : instance(other.instance),
      physicalDevice(other.physicalDevice),
      device(other.device),
      computeQueue(other.computeQueue),
      commandPool(other.commandPool),
      queueFamily(other.queueFamily),
      context(std::move(other.context)) {
    other.instance = VK_NULL_HANDLE;
    other.physicalDevice = VK_NULL_HANDLE;
    other.device = VK_NULL_HANDLE;
    other.computeQueue = VK_NULL_HANDLE;
    other.commandPool = VK_NULL_HANDLE;
}

StandaloneVkDevice& StandaloneVkDevice::operator=(StandaloneVkDevice&& other) noexcept {
    if (this != &other) {
        destroy();
        instance = other.instance;
        physicalDevice = other.physicalDevice;
        device = other.device;
        computeQueue = other.computeQueue;
        commandPool = other.commandPool;
        queueFamily = other.queueFamily;
        context = std::move(other.context);
        other.instance = VK_NULL_HANDLE;
        other.physicalDevice = VK_NULL_HANDLE;
        other.device = VK_NULL_HANDLE;
        other.computeQueue = VK_NULL_HANDLE;
        other.commandPool = VK_NULL_HANDLE;
    }
    return *this;
}

void StandaloneVkDevice::destroy() noexcept {
    if (device != VK_NULL_HANDLE) {
        // The context may be invalid (create() failed between vkCreateDevice and VkContext::create):
        // fall back to the instance-level entry points volk loaded in that case.
        PFN_vkDeviceWaitIdle waitIdle = vkDeviceWaitIdle;
        PFN_vkDestroyCommandPool destroyPool = vkDestroyCommandPool;
        PFN_vkDestroyDevice destroyDevice = vkDestroyDevice;
        if (context.valid()) {
            const auto& t = context.table();
            if (t.vkDeviceWaitIdle) waitIdle = t.vkDeviceWaitIdle;
            if (t.vkDestroyCommandPool) destroyPool = t.vkDestroyCommandPool;
            if (t.vkDestroyDevice) destroyDevice = t.vkDestroyDevice;
        }
        if (waitIdle) waitIdle(device);
        // Release the context's own objects while the device is still alive.
        context = cynnl::vk::VkContext{};
        if (commandPool != VK_NULL_HANDLE && destroyPool) destroyPool(device, commandPool, nullptr);
        if (destroyDevice) destroyDevice(device, nullptr);
        commandPool = VK_NULL_HANDLE;
        device = VK_NULL_HANDLE;
    }
    if (instance != VK_NULL_HANDLE && vkDestroyInstance) {
        vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
    }
    physicalDevice = VK_NULL_HANDLE;
    computeQueue = VK_NULL_HANDLE;
}

Result<StandaloneVkDevice> StandaloneVkDevice::create(uint32_t deviceIndex, const std::string& deviceFilter) {
    if (volkInitialize() != VK_SUCCESS) {
        return Status::error(StatusCode::Unsupported, "volkInitialize failed (no Vulkan loader)");
    }

    StandaloneVkDevice dev{};

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "CyNKP";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &dev.instance) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "vkCreateInstance failed");
    }
    volkLoadInstance(dev.instance);

    uint32_t devCount = 0u;
    vkEnumeratePhysicalDevices(dev.instance, &devCount, nullptr);
    if (devCount == 0u) {
        return Status::error(StatusCode::Unsupported, "No Vulkan physical devices found");
    }
    std::vector<VkPhysicalDevice> devices(devCount);
    vkEnumeratePhysicalDevices(dev.instance, &devCount, devices.data());

    std::string filt = deviceFilter;
    if (filt.empty()) {
        if (const char* env = std::getenv("CYNKP_VK_DEVICE"); env != nullptr && env[0] != '\0') {
            filt = env;
        }
    }
    for (char& c : filt) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    std::vector<std::pair<VkPhysicalDevice, uint32_t>> eligible;
    for (VkPhysicalDevice pd : devices) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) continue;

        if (!filt.empty()) {
            std::string dname = props.deviceName;
            for (char& c : dname) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (dname.find(filt) == std::string::npos) continue;
        }

        uint32_t qCount = 0u;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qCount, nullptr);
        std::vector<VkQueueFamilyProperties> qProps(qCount);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qCount, qProps.data());

        for (uint32_t i = 0u; i < qCount; ++i) {
            if ((qProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
                eligible.emplace_back(pd, i);
                break;
            }
        }
    }

    if (eligible.empty()) {
        return Status::error(StatusCode::Unsupported, "No eligible Vulkan 1.3 compute device found");
    }

    const uint32_t chosenIdx = std::min<uint32_t>(deviceIndex, static_cast<uint32_t>(eligible.size() - 1u));
    dev.physicalDevice = eligible[chosenIdx].first;
    dev.queueFamily    = eligible[chosenIdx].second;

    // CyNNL 0.3: the extensions and features to enable come from queryDeviceRequirements(); the very
    // same chain and extension list are then handed to VkContext so that CyNNL knows what is REALLY
    // enabled (no more "every supported feature is assumed enabled").
    auto reqRes = cynnl::vk::queryDeviceRequirements(dev.instance, dev.physicalDevice);
    if (!reqRes.ok()) return reqRes.status();
    cynnl::vk::DeviceRequirements req = std::move(reqRes.value());
    if (!req.usable()) {
        std::string missing;
        for (const std::string& m : req.missingRequired) {
            missing += missing.empty() ? m : ", " + m;
        }
        return Status::error(StatusCode::Unsupported, "Vulkan device lacks features CyNNL requires: " + missing);
    }
    void* featureChain = req.featureChain();

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = dev.queueFamily;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = featureChain;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(req.extensions.size());
    dci.ppEnabledExtensionNames = req.extensions.empty() ? nullptr : req.extensions.data();

    if (vkCreateDevice(dev.physicalDevice, &dci, nullptr, &dev.device) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "vkCreateDevice failed");
    }

    cynnl::vk::ExternalVkContext ext{};
    ext.instance = dev.instance;
    ext.physicalDevice = dev.physicalDevice;
    ext.device = dev.device;
    ext.computeQueueFamilyIndex = dev.queueFamily;
    ext.enabledFeatureChain = featureChain;
    ext.enabledExtensionNames = req.extensions.empty() ? nullptr : req.extensions.data();
    ext.enabledExtensionCount = static_cast<uint32_t>(req.extensions.size());
    auto ctxRes = cynnl::vk::VkContext::create(ext);
    if (!ctxRes.ok()) return ctxRes.status();
    dev.context = std::move(ctxRes.value());

    dev.context.table().vkGetDeviceQueue(dev.device, dev.queueFamily, 0u, &dev.computeQueue);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = dev.queueFamily;
    if (dev.context.table().vkCreateCommandPool(dev.device, &cpci, nullptr, &dev.commandPool) != VK_SUCCESS) {
        return Status::error(StatusCode::IoError, "vkCreateCommandPool failed");
    }

    return dev;
}

} // namespace cynkp::vk
