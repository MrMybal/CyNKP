// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT
//
// GPU end-to-end KPN training on CyNNL >= 0.3 split training:
//   features --VkNetwork::recordTrainForward--> logits --KPN forward + exact loss gradient (Slang)-->
//   dL/dlogits --VkNetwork::recordTrainBackward(gradScale = lossGradScale / N)--> Adam + EMA.
// Every frame is one asynchronous submission (SubmitContext); the per-step losses are written as
// per-workgroup partials (deterministic, no float atomics) and read back once per epoch through a
// StagingRing (no per-frame stall).

#include "cynkp/vk/trainer_vk.hpp"
#include "cynkp/core/math.hpp"
#include "cynkp/core/metrics.hpp"
#include "cynkp/core/session_cpu.hpp"

#include "vk_common.hpp"

#include "kpn_train_fwd_spv.hpp"
#include "kpn_train_grads_spv.hpp"

#include "cynnl/vk/allocator.hpp"
#include "cynnl/vk/network.hpp"
#include "cynnl/vk/staging.hpp"
#include "cynnl/vk/submit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace cynkp::vk {

namespace {

using namespace detail;
using cynnl::vk::GpuBuffer;

constexpr VkBufferUsageFlags kStorageUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

// Device-local allocation + staged uploads/readbacks through CyNNL's SubmitContext / StagingRing.
struct GpuIo {
    cynnl::vk::VkContext ctx;
    cynnl::vk::DeviceAllocator allocator;
    cynnl::vk::SubmitContext submit;
    cynnl::vk::StagingRing ring;

    static Result<GpuIo> create(const cynnl::vk::VkContext& ctx, VkQueue queue, VkDeviceSize ringBytes) {
        GpuIo io;
        io.ctx = ctx;
        auto a = cynnl::vk::DeviceAllocator::create(ctx);
        if (!a.ok()) return a.status();
        io.allocator = std::move(a.value());
        cynnl::vk::SubmitContextDesc sd{};
        sd.ringSize = 3u;
        auto s = cynnl::vk::SubmitContext::create(ctx, queue, sd);
        if (!s.ok()) return s.status();
        io.submit = std::move(s.value());
        cynnl::vk::StagingRingDesc rd{};
        rd.capacity = ringBytes;
        rd.preferredMemory = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        auto r = cynnl::vk::StagingRing::create(ctx, io.submit, rd);
        if (!r.ok()) return r.status();
        io.ring = std::move(r.value());
        return io;
    }

    Status device(GpuBuffer& dst, VkDeviceSize bytes) {
        auto r = GpuBuffer::createSuballocated(ctx, allocator, std::max<VkDeviceSize>(bytes, 256ull),
                                               kStorageUsage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!r.ok()) return r.status();
        dst = std::move(r.value());
        return Status::success();
    }

    struct Upload {
        const void* src;
        VkDeviceSize bytes;
        GpuBuffer* dst;
    };

    // Allocates every destination buffer, stages the data and submits one asynchronous copy batch.
    Status uploadAll(std::span<const Upload> uploads) {
        struct Staged { cynnl::vk::StagingAllocation alloc; BufferSlice dst; };
        std::vector<Staged> staged;
        staged.reserve(uploads.size());
        for (const Upload& u : uploads) {
            if (auto st = device(*u.dst, u.bytes); !st.ok()) return st;
            auto a = ring.allocate(u.bytes, 16u);
            if (!a.ok()) return a.status();
            std::memcpy(a.value().mapped, u.src, static_cast<size_t>(u.bytes));
            staged.push_back({a.value(), u.dst->slice(0, u.bytes)});
        }
        Status recordStatus = Status::success();
        auto ticket = submit.submitAsync([&](VkCommandBuffer cmd) {
            for (const Staged& s : staged) {
                if (recordStatus.ok()) recordStatus = ring.recordUpload(cmd, s.alloc, s.dst);
            }
        });
        if (!ticket.ok()) return ticket.status();
        ring.retire(ticket.value());
        return recordStatus;
    }
};

struct GpuUploadedFrame {
    GpuBuffer primIn, specIn, depthIn, normIn, mvIn, reactIn, camBuf;
    GpuBuffer gtPrimKaris, gtSpecKaris;
};

[[nodiscard]] TrainKpnPC makeTrainPC(uint32_t inW, uint32_t inH, uint32_t outW, uint32_t outH,
                                     const KpnHyperParams& hp, bool hasPrevGt, uint32_t lossSlot) noexcept {
    TrainKpnPC pc{};
    pc.inWidth = inW;
    pc.inHeight = inH;
    pc.outWidth = outW;
    pc.outHeight = outH;
    pc.useWideBlend = hp.useWideBlend ? 1u : 0u;
    pc.hasPrevGt = hasPrevGt ? 1u : 0u;
    pc.gammaMin = hp.gammaMin;
    pc.gammaMax = hp.gammaMax;
    pc.sharpenMax = hp.sharpenMax;
    pc.relEpsilon = hp.relEpsilon;
    pc.charbEpsilon = hp.charbEpsilon;
    pc.gradLossWeight = hp.gradLossWeight;
    pc.tempLossWeight = hp.tempLossWeight;
    pc.lossSlot = lossSlot;
    pc.groupsX = divUp(outW, 8u);
    pc.groupCount = pc.groupsX * divUp(outH, 8u);
    return pc;
}

// Mean loss of one slot: its per-workgroup partials summed in group order (bit-reproducible).
[[nodiscard]] float sumLossPartials(const float* partials, uint32_t slot, uint32_t groupCount) noexcept {
    double sum = 0.0;
    const float* p = partials + static_cast<size_t>(slot) * groupCount;
    for (uint32_t g = 0u; g < groupCount; ++g) sum += static_cast<double>(p[g]);
    return static_cast<float>(sum);
}

// Kernels of the training graph (front end + the two KPN loss passes).
struct TrainKernels {
    FrontKernels front;
    ComputeKernel trainFwd;
    ComputeKernel trainGrads;
    cynnl::vk::DescriptorArena arena;
    bool useArena = false;

    Status create(const cynnl::vk::VkContext& ctx) {
        if (auto s = createFrontKernels(ctx, front); !s.ok()) return s;
        auto f = makeKernel(ctx, shaders::getKpnTrainFwdSpv(), "mainKpnTrainForward", 10u, sizeof(TrainKpnPC));
        if (!f.ok()) return f.status();
        trainFwd = std::move(f.value());
        auto g = makeKernel(ctx, shaders::getKpnTrainGradsSpv(), "mainKpnTrainOutputGrads", 10u, sizeof(TrainKpnPC));
        if (!g.ok()) return g.status();
        trainGrads = std::move(g.value());
        useArena = !front.allUsePushDescriptors() || !trainFwd.usesPushDescriptors() || !trainGrads.usesPushDescriptors();
        if (useArena) {
            // No explicit beginFrame(): the arena rotates implicitly. SubmitContext keeps at most
            // ringSize (3) submissions of ~30 sets in flight, far below its recycling threshold.
            cynnl::vk::DescriptorArenaDesc ad{};
            ad.maxBuffersPerSet = 17u;
            auto a = cynnl::vk::DescriptorArena::create(ctx, ad);
            if (!a.ok()) return a.status();
            arena = std::move(a.value());
        }
        return Status::success();
    }

    [[nodiscard]] DescriptorArena* arenaPtr() noexcept { return useArena ? &arena : nullptr; }
};

cynnl::vk::SyncScope computeOnlySyncScope() noexcept {
    cynnl::vk::SyncScope s{};
    s.entrySrcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    s.entrySrcAccess = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    return s;
}

Result<QualityMetrics> evaluateOnGpu(const cynnl::vk::VkContext& ctx,
                                     VkQueue queue,
                                     VkCommandPool cmdPool,
                                     Mode mode,
                                     Backend backend,
                                     const NkpModel* model,
                                     std::span<const SyntheticFrame> sequence,
                                     uint32_t warmupFrames) {
    QualityMetrics avg{};
    if (sequence.empty()) return avg;

    VkSessionConfig scfg{};
    scfg.mode = mode;
    scfg.backend = backend;
    scfg.inputWidth = sequence[0].inputWidth;
    scfg.inputHeight = sequence[0].inputHeight;
    scfg.outputWidth = sequence[0].outputWidth;
    scfg.outputHeight = sequence[0].outputHeight;
    scfg.hyperParams.useWideBlend = modeHasSeparateSpecular(mode);
    if (model != nullptr) scfg.hyperParams = model->hyperParams;

    auto sRes = VkNkpSession::create(ctx, scfg, model, queue, cmdPool);
    if (!sRes.ok()) return sRes.status();
    auto& sess = sRes.value();

    FrameOutputs out{};
    uint32_t counted = 0u;
    const uint32_t startEval = (sequence.size() > warmupFrames) ? warmupFrames : 0u;
    for (uint32_t f = 0u; f < static_cast<uint32_t>(sequence.size()); ++f) {
        const auto fi = sequence[f].asFrameInputs(f == 0u);
        if (auto st = sess.runFrameSync(queue, cmdPool, fi, out); !st.ok()) return st;
        if (f >= startEval && !sequence[f].gtColorHdr.empty()) {
            const auto qm = computeImageMetrics(
                out.colorHdr, sequence[f].gtColorHdr,
                out.outputWidth, out.outputHeight,
                sequence[f].disocclusionMask);
            avg.psnrDb += qm.psnrDb;
            avg.ssim += qm.ssim;
            avg.mae += qm.mae;
            avg.disocclusionMae += qm.disocclusionMae;
            ++counted;
        }
    }
    if (counted > 0u) {
        const double inv = 1.0 / static_cast<double>(counted);
        avg.psnrDb *= inv;
        avg.ssim *= inv;
        avg.mae *= inv;
        avg.disocclusionMae *= inv;
    }
    return avg;
}

} // namespace

Result<TrainReport> trainNkpModelOnContext(
    const cynnl::vk::VkContext& ctx,
    VkQueue queue,
    VkCommandPool cmdPool,
    const TrainConfig& cfg,
    std::span<const SyntheticFrame> sequence,
    std::span<const SyntheticFrame> validation)
{
    if (sequence.empty()) {
        return Status::error(StatusCode::InvalidArgument, "Empty training sequence");
    }
    if (!validation.empty() &&
        (validation[0].inputWidth != sequence[0].inputWidth || validation[0].inputHeight != sequence[0].inputHeight ||
         validation[0].outputWidth != sequence[0].outputWidth || validation[0].outputHeight != sequence[0].outputHeight)) {
        return Status::error(StatusCode::InvalidArgument, "Validation sequence resolutions differ from the training sequence");
    }

    auto modelRes = NkpModel::createUntrained(cfg.mode, cfg.preset, cfg.learningRate, cfg.seed);
    if (!modelRes.ok()) return modelRes.status();
    NkpModel model = std::move(modelRes.value());
    model.hyperParams = cfg.hyperParams;
    model.hyperParams.useWideBlend = modeHasSeparateSpecular(cfg.mode);

    const uint32_t inW = sequence[0].inputWidth;
    const uint32_t inH = sequence[0].inputHeight;
    const uint32_t outW = sequence[0].outputWidth;
    const uint32_t outH = sequence[0].outputHeight;
    const VkDeviceSize nIn = static_cast<VkDeviceSize>(inW) * inH;
    const uint32_t nOut = outW * outH;
    const PyramidDims dims = PyramidDims::fromInput(inW, inH);
    const bool isPtMode = modeHasSeparateSpecular(cfg.mode);
    const bool trainSpecular = isPtMode && model.specularNet.has_value();
    const uint32_t numFrames = static_cast<uint32_t>(sequence.size());

    // CyNNL VkNetworks with training enabled (split training: no CyNNL loss, LossType::External)
    cynnl::vk::VkNetworkCreateInfo nci{};
    nci.config = model.primaryNet.config();
    nci.inferBackend = cynnl::ExecutionBackend::Auto;
    nci.trainBackend = cynnl::ExecutionBackend::Auto;
    nci.enableTraining = true;
    nci.enableFusedInference = true;
    nci.maxBatchSize = nOut;
    nci.maxInferBatchSize = 64u; // inference is never recorded through these networks
    nci.maxTrainBatchSize = nOut;

    auto pNetRes = cynnl::vk::VkNetwork::create(ctx, nci);
    if (!pNetRes.ok()) return pNetRes.status();
    auto primaryVkNet = std::move(pNetRes.value());
    primaryVkNet.setSyncScope(computeOnlySyncScope());
    if (auto s = primaryVkNet.uploadFromCpu(queue, cmdPool, model.primaryNet); !s.ok()) return s;

    cynnl::vk::VkNetwork specVkNet;
    if (trainSpecular) {
        cynnl::vk::VkNetworkCreateInfo sci = nci;
        sci.config = model.specularNet->config();
        auto sNetRes = cynnl::vk::VkNetwork::create(ctx, sci);
        if (!sNetRes.ok()) return sNetRes.status();
        specVkNet = std::move(sNetRes.value());
        specVkNet.setSyncScope(computeOnlySyncScope());
        if (auto s = specVkNet.uploadFromCpu(queue, cmdPool, *model.specularNet); !s.ok()) return s;
    }

    TrainKernels k;
    if (auto s = k.create(ctx); !s.ok()) return s;

    // Staging ring sized for one frame of inputs (the ring recycles itself between frames).
    const VkDeviceSize frameUploadBytes =
        nIn * (2u * sizeof(Vec4) + sizeof(float) + sizeof(Vec4) + sizeof(Vec2) + sizeof(float)) +
        sizeof(GpuCameraParams) + static_cast<VkDeviceSize>(nOut) * 2u * sizeof(Vec4);
    const uint32_t lossGroups = divUp(outW, 8u) * divUp(outH, 8u);
    const VkDeviceSize lossBytes = static_cast<VkDeviceSize>(numFrames) * 2u * lossGroups * sizeof(float);
    auto ioRes = GpuIo::create(ctx, queue, frameUploadBytes + lossBytes + (1ull << 20));
    if (!ioRes.ok()) return ioRes.status();
    GpuIo io = std::move(ioRes.value());

    // Pre-upload the sequence frames to the GPU
    std::vector<GpuUploadedFrame> gpuSeq(sequence.size());
    std::vector<Vec4> gtPrim(nOut);
    std::vector<Vec4> gtSpec(isPtMode ? nOut : 0u);
    for (size_t f = 0; f < sequence.size(); ++f) {
        const auto& fr = sequence[f];
        auto& gf = gpuSeq[f];
        const auto& pSrc = isPtMode ? fr.diffuseDemod : fr.colorHdr;
        const auto& gtP = isPtMode ? fr.gtDiffuseDemod : fr.gtColorHdr;
        for (uint32_t i = 0u; i < nOut; ++i) gtPrim[i] = Vec4{karisTonemap(gtP[i].xyz()), 1.0f};
        if (isPtMode) {
            for (uint32_t i = 0u; i < nOut; ++i) gtSpec[i] = Vec4{karisTonemap(fr.gtSpecularDemod[i].xyz()), 1.0f};
        }
        const GpuCameraParams cp = packCamera(fr.camera, fr.prevCamera);
        std::vector<GpuIo::Upload> ups = {
            {pSrc.data(), nIn * sizeof(Vec4), &gf.primIn},
            {fr.depth.data(), nIn * sizeof(float), &gf.depthIn},
            {fr.normalRough.data(), nIn * sizeof(Vec4), &gf.normIn},
            {fr.motionVectors.data(), nIn * sizeof(Vec2), &gf.mvIn},
            {fr.reactiveMask.data(), nIn * sizeof(float), &gf.reactIn},
            {&cp, sizeof(cp), &gf.camBuf},
            {gtPrim.data(), static_cast<VkDeviceSize>(nOut) * sizeof(Vec4), &gf.gtPrimKaris},
        };
        if (isPtMode) {
            ups.push_back({fr.specularDemod.data(), nIn * sizeof(Vec4), &gf.specIn});
            ups.push_back({gtSpec.data(), static_cast<VkDeviceSize>(nOut) * sizeof(Vec4), &gf.gtSpecKaris});
        }
        if (auto s = io.uploadAll(ups); !s.ok()) return s;
    }

    // Scratch & ping-pong history buffers (device-local, sub-allocated)
    GpuBuffer dummyBuf, dilatedMvBuf, closestDepthBuf;
    GpuBuffer pyrTmp, pyr0C, pyr0S, pyr1S, pyr2S;
    GpuBuffer reprojBuf, featuresBuf, logitsBuf, fwdOutBuf, gradsBuf, lossBuf;
    GpuBuffer histPrim[2], momPrim[2], histSpec[2], momSpec[2], depthOut[2], normOut[2];

    // One loss slot per (frame, channel) of an epoch, each made of lossGroups workgroup partials,
    // read back once per epoch.
    const uint32_t lossSlots = numFrames * 2u;
    struct Req { GpuBuffer* buf; VkDeviceSize bytes; };
    std::vector<Req> reqs = {
        {&dummyBuf, 256u},
        {&dilatedMvBuf, nIn * sizeof(Vec2)},
        {&closestDepthBuf, nIn * sizeof(float)},
        {&pyrTmp, nIn * sizeof(Vec4)},
        {&pyr0C, nIn * sizeof(Vec4)},
        {&pyr0S, nIn * sizeof(Vec4)},
        {&pyr1S, static_cast<VkDeviceSize>(dims.pyr1W) * dims.pyr1H * sizeof(Vec4)},
        {&pyr2S, static_cast<VkDeviceSize>(dims.pyr2W) * dims.pyr2H * sizeof(Vec4)},
        {&reprojBuf, static_cast<VkDeviceSize>(nOut) * sizeof(GpuReprojPixelLayout)},
        {&featuresBuf, static_cast<VkDeviceSize>(nOut) * kKpnInputDim * sizeof(float)},
        {&logitsBuf, static_cast<VkDeviceSize>(nOut) * kKpnOutputDim * sizeof(float)},
        {&fwdOutBuf, static_cast<VkDeviceSize>(nOut) * sizeof(GpuTrainForwardOutLayout)},
        {&gradsBuf, static_cast<VkDeviceSize>(nOut) * kKpnOutputDim * sizeof(float)},
        {&lossBuf, lossBytes},
    };
    for (int i = 0; i < 2; ++i) {
        reqs.push_back({&histPrim[i], static_cast<VkDeviceSize>(nOut) * sizeof(Vec4)});
        reqs.push_back({&momPrim[i], static_cast<VkDeviceSize>(nOut) * sizeof(Vec2)});
        reqs.push_back({&depthOut[i], static_cast<VkDeviceSize>(nOut) * sizeof(float)});
        reqs.push_back({&normOut[i], static_cast<VkDeviceSize>(nOut) * sizeof(Vec4)});
        if (isPtMode) {
            reqs.push_back({&histSpec[i], static_cast<VkDeviceSize>(nOut) * sizeof(Vec4)});
            reqs.push_back({&momSpec[i], static_cast<VkDeviceSize>(nOut) * sizeof(Vec2)});
        }
    }
    for (const Req& r : reqs) {
        if (auto s = io.device(*r.buf, r.bytes); !s.ok()) return s;
    }

    const float gradScale = kpnTrainGradScale(model.hyperParams, nOut);

    auto recordChannelTrainStep = [&](Recorder& rec,
                                      uint32_t frameIdx,
                                      uint32_t prevIdx,
                                      uint32_t curIdx,
                                      bool hasHistory,
                                      bool isSpecular,
                                      cynnl::vk::VkNetwork& vkNet) {
        const auto& gf = gpuSeq[frameIdx];
        const auto& gfPrev = gpuSeq[frameIdx > 0u ? frameIdx - 1u : 0u];
        const BufferSlice inputSlice = isSpecular ? gf.specIn.slice() : gf.primIn.slice();
        const BufferSlice gtSlice = isSpecular ? gf.gtSpecKaris.slice() : gf.gtPrimKaris.slice();
        const BufferSlice prevGtSlice = isSpecular ? gfPrev.gtSpecKaris.slice() : gfPrev.gtPrimKaris.slice();
        auto& hPrev = isSpecular ? histSpec[prevIdx] : histPrim[prevIdx];
        auto& mPrev = isSpecular ? momSpec[prevIdx]  : momPrim[prevIdx];
        auto& hCur  = isSpecular ? histSpec[curIdx]  : histPrim[curIdx];
        auto& mCur  = isSpecular ? momSpec[curIdx]   : momPrim[curIdx];
        const BufferSlice dummy = dummyBuf.slice();

        // 1. Feature pyramid
        recordPyramid(rec, k.front, dims, inputSlice, pyrTmp.slice(), pyr0C.slice(), pyr0S.slice(),
                      pyr1S.slice(), pyr2S.slice(), dummy);
        rec.barrier();

        // 2. Temporal reprojection
        ReprojectPC rpc{};
        rpc.inWidth = inW; rpc.inHeight = inH; rpc.outWidth = outW; rpc.outHeight = outH;
        rpc.pyr1Width = dims.pyr1W; rpc.pyr1Height = dims.pyr1H;
        rpc.jitterX = sequence[frameIdx].jitterPixels.x;
        rpc.jitterY = sequence[frameIdx].jitterPixels.y;
        rpc.hasHistory = hasHistory ? 1u : 0u;
        rpc.isPtMode = isPtMode ? 1u : 0u;
        rpc.isSpecular = isSpecular ? 1u : 0u;
        rpc.hasCamera = 1u;
        rpc.hasReactive = 1u;
        rec.dispatch(k.front.reproject,
                     std::array<BufferSlice, 14>{
                         inputSlice, gf.depthIn.slice(), gf.normIn.slice(), dilatedMvBuf.slice(), gf.reactIn.slice(),
                         pyr1S.slice(), hPrev.slice(), mPrev.slice(), depthOut[prevIdx].slice(), normOut[prevIdx].slice(),
                         gf.camBuf.slice(), reprojBuf.slice(), depthOut[curIdx].slice(), normOut[curIdx].slice()},
                     rpc, divUp(outW, 8u), divUp(outH, 8u));
        rec.barrier();

        // 3. 32-dim KPN features of every output pixel
        KpnFilterPC fpc{};
        fpc.inWidth = inW; fpc.inHeight = inH; fpc.outWidth = outW; fpc.outHeight = outH;
        fpc.pyr1Width = dims.pyr1W; fpc.pyr1Height = dims.pyr1H;
        fpc.pyr2Width = dims.pyr2W; fpc.pyr2Height = dims.pyr2H;
        fpc.rowBase = 0u;
        fpc.rowCount = outH;
        rec.dispatch(k.front.extractFeatures,
                     std::array<BufferSlice, 17>{
                         inputSlice, pyr0C.slice(), pyr0S.slice(), pyr1S.slice(), pyr2S.slice(), reprojBuf.slice(),
                         dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
                         featuresBuf.slice()},
                     fpc, divUp(outW, 8u), divUp(outH, 8u));

        // 4. CyNNL split training, forward half: logits with the training weights (the entry
        //    barrier of recordTrainForward waits for the feature pass)
        rec.check(vkNet.recordTrainForward(rec.cmd, featuresBuf.slice(), logitsBuf.slice(), nOut, 0u));
        rec.barrier();

        // 5. KPN forward + exact loss gradient dL_pixel/dz (+ mean loss into its epoch slot)
        const TrainKpnPC tpc = makeTrainPC(inW, inH, outW, outH, model.hyperParams, hasHistory,
                                           frameIdx * 2u + (isSpecular ? 1u : 0u));
        const std::array<BufferSlice, 10> tb = {
            inputSlice, reprojBuf.slice(), logitsBuf.slice(), gtSlice, prevGtSlice,
            fwdOutBuf.slice(), gradsBuf.slice(), hCur.slice(), mCur.slice(), lossBuf.slice()
        };
        rec.dispatch(k.trainFwd, tb, tpc, divUp(outW, 8u), divUp(outH, 8u));
        rec.barrier();
        rec.dispatch(k.trainGrads, tb, tpc, divUp(outW, 8u), divUp(outH, 8u));

        // 6. CyNNL split training, backward half: gradient of the mean loss + Adam + EMA
        rec.check(vkNet.recordTrainBackward(rec.cmd, featuresBuf.slice(), gradsBuf.slice(), nOut, 0u, gradScale));
        rec.barrier();
    };

    std::vector<float> epochLosses(static_cast<size_t>(lossSlots) * lossGroups, 0.0f);
    float firstLoss = -1.0f;
    float lastLoss = 0.0f;
    uint32_t totalSteps = 0u;

    for (uint32_t epoch = 0u; epoch < cfg.epochs; ++epoch) {
        uint32_t ping = 0u;
        cynnl::vk::StagingAllocation lossReadback{};
        cynnl::vk::SubmitTicket lastTicket{};

        for (uint32_t f = 0u; f < numFrames; ++f) {
            const uint32_t prevIdx = ping;
            const uint32_t curIdx = 1u - ping;
            const bool hasHist = (f > 0u);
            const bool lastFrame = (f + 1u == numFrames);
            if (lastFrame) {
                auto a = io.ring.allocate(lossBytes, 16u);
                if (!a.ok()) return a.status();
                lossReadback = a.value();
            }

            Recorder rec{&ctx, VK_NULL_HANDLE, k.arenaPtr(), {}};
            auto ticket = io.submit.submitAsync([&](VkCommandBuffer cmd) {
                rec.cmd = cmd;
                // Previous submissions (uploads, previous frame) -> this frame
                ctx.barrierAllComputeTransfer(cmd);
                if (f == 0u) {
                    ctx.table().vkCmdFillBuffer(cmd, lossBuf.handle(), 0, lossBytes, 0u);
                    ctx.barrierTransferToCompute(cmd);
                }
                rec.dispatch(k.front.dilateMv,
                             std::array<BufferSlice, 4>{gpuSeq[f].depthIn.slice(), gpuSeq[f].mvIn.slice(),
                                                        dilatedMvBuf.slice(), closestDepthBuf.slice()},
                             DilateMvPC{inW, inH}, divUp(inW, 8u), divUp(inH, 8u));
                rec.barrier();
                recordChannelTrainStep(rec, f, prevIdx, curIdx, hasHist, false, primaryVkNet);
                if (trainSpecular) {
                    recordChannelTrainStep(rec, f, prevIdx, curIdx, hasHist, true, specVkNet);
                }
                if (lastFrame && rec.status.ok()) {
                    ctx.barrierComputeToTransfer(cmd);
                    rec.check(io.ring.recordDownload(cmd, lossBuf.slice(0, lossBytes), lossReadback));
                    ctx.barrierToHost(cmd);
                }
            });
            if (!ticket.ok()) return ticket.status();
            if (lastFrame) io.ring.retire(ticket.value());
            lastTicket = ticket.value();
            if (!rec.status.ok()) {
                (void)io.submit.waitIdle();
                return rec.status;
            }
            ++totalSteps;
            ping = curIdx;
        }

        // Epoch boundary: the only CPU/GPU synchronisation of the training loop.
        if (auto s = io.submit.wait(lastTicket); !s.ok()) return s;
        if (auto s = io.ring.invalidate(lossReadback); !s.ok()) return s;
        std::memcpy(epochLosses.data(), lossReadback.mapped, static_cast<size_t>(lossBytes));

        double epochLoss = 0.0;
        for (uint32_t f = 0u; f < numFrames; ++f) {
            const float lossP = sumLossPartials(epochLosses.data(), f * 2u, lossGroups);
            const float frameLoss = trainSpecular
                ? 0.5f * (lossP + sumLossPartials(epochLosses.data(), f * 2u + 1u, lossGroups)) : lossP;
            if (firstLoss < 0.0f) firstLoss = frameLoss;
            lastLoss = frameLoss;
            epochLoss += static_cast<double>(frameLoss);
        }

        if (cfg.verbose && (epoch == 0u || (epoch + 1u) % std::max(1u, cfg.epochs / 5u) == 0u || epoch + 1u == cfg.epochs)) {
            std::cout << "[cynkp-train/gpu:" << ctx.capabilities().deviceName << "] epoch "
                      << (epoch + 1u) << "/" << cfg.epochs
                      << " mean_kpn_loss=" << (epochLoss / static_cast<double>(numFrames)) << "\n";
        }
    }
    if (auto s = io.submit.waitIdle(); !s.ok()) return s;

    // Steps CyNNL really applied (a non-finite step is skipped without touching the weights).
    uint64_t appliedSteps = totalSteps;
    if (auto sc = primaryVkNet.readStepCount(queue, cmdPool, 0u); sc.ok()) {
        appliedSteps = sc.value();
        if (cfg.verbose && appliedSteps < totalSteps) {
            std::cout << "[cynkp-train/gpu] " << (totalSteps - appliedSteps)
                      << " step(s) skipped by CyNNL (non-finite gradients)\n";
        }
    }

    // Download trained weights from GPU back into CpuNetwork inside NkpModel
    if (auto s = primaryVkNet.downloadToCpu(queue, cmdPool, model.primaryNet); !s.ok()) return s;
    if (trainSpecular) {
        if (auto s = specVkNet.downloadToCpu(queue, cmdPool, *model.specularNet); !s.ok()) return s;
    }

    // Metrics on the held-out validation sequence (audit C10), or the training one if none.
    const std::span<const SyntheticFrame> evalSeq = validation.empty() ? sequence : validation;
    const uint32_t warmup = std::min<uint32_t>(3u, static_cast<uint32_t>(evalSeq.size()) / 3u);
    TrainReport report{};
    report.heldOutValidation = !validation.empty();
    report.usedBackend = std::string("gpu (") + ctx.capabilities().deviceName + ")";
    report.totalSteps = totalSteps;
    report.initialLoss = std::max(0.0f, firstLoss);
    report.finalLoss = lastLoss;
    auto anaRes = evaluateOnGpu(ctx, queue, cmdPool, cfg.mode, Backend::Analytical, nullptr, evalSeq, warmup);
    if (!anaRes.ok()) return anaRes.status();
    auto neuRes = evaluateOnGpu(ctx, queue, cmdPool, cfg.mode, Backend::NeuralGpuAuto, &model, evalSeq, warmup);
    if (!neuRes.ok()) return neuRes.status();
    report.analyticalMetrics = anaRes.value();
    report.neuralMetrics = neuRes.value();

    model.metadata.trainSteps = static_cast<uint32_t>(appliedSteps);
    model.metadata.valPsnrDb  = static_cast<float>(report.neuralMetrics.psnrDb);
    model.metadata.valSsim    = static_cast<float>(report.neuralMetrics.ssim);
    report.model = std::move(model);
    return report;
}

Result<TrainReport> trainNkpModelGpu(const TrainConfig& cfg, std::span<const SyntheticFrame> sequence,
                                     std::span<const SyntheticFrame> validation) {
    auto devRes = StandaloneVkDevice::create(cfg.deviceIndex);
    if (!devRes.ok()) return devRes.status();
    auto& dev = devRes.value();
    return trainNkpModelOnContext(dev.context, dev.computeQueue, dev.commandPool, cfg, sequence, validation);
}

Result<GpuLossGradParityResult> verifyGpuLossGradsParity(
    const cynnl::vk::VkContext& ctx,
    VkQueue queue,
    std::span<const SyntheticFrame> frames,
    bool useWideBlend)
{
    if (frames.empty()) {
        return Status::error(StatusCode::InvalidArgument, "verifyGpuLossGradsParity: empty sequence");
    }
    const SyntheticFrame& first = frames[0];
    const uint32_t inW = first.inputWidth;
    const uint32_t inH = first.inputHeight;
    const uint32_t outW = first.outputWidth;
    const uint32_t outH = first.outputHeight;
    const VkDeviceSize nIn = static_cast<VkDeviceSize>(inW) * inH;
    const uint32_t nOut = outW * outH;
    const uint32_t numFrames = static_cast<uint32_t>(frames.size());
    const PyramidDims dims = PyramidDims::fromInput(inW, inH);
    const Mode mode = useWideBlend ? Mode::DenoiseNative : Mode::UpscaleRaster;
    const size_t nLogits = static_cast<size_t>(nOut) * kKpnOutputDim;

    // Deterministic synthetic logits, one set per frame (the same on both sides).
    std::vector<std::vector<float>> logits(numFrames, std::vector<float>(nLogits));
    cynnl::Rng rng(314159ull);
    for (auto& lf : logits) {
        for (float& v : lf) v = rng.nextUniform(-1.2f, 1.2f);
    }

    // 1. CPU reference: the training helpers (reprojection, reprojected previous GT, inference
    //    history rule) and the exact KPN loss gradient of the last frame.
    CpuSessionConfig scfg{};
    scfg.mode = mode;
    scfg.backend = Backend::Analytical;
    scfg.outputWidth = outW;
    scfg.outputHeight = outH;
    scfg.hyperParams.useWideBlend = useWideBlend;

    auto sessRes = CpuNkpSession::create(scfg, nullptr);
    if (!sessRes.ok()) return sessRes.status();
    auto& cpuSess = sessRes.value();

    KpnTrainingBatch cpuBatch{};
    std::vector<float> cpuGrads(nLogits, 0.0f);
    std::vector<Vec3> cpuPred(nOut);
    float cpuLoss = 0.0f;
    for (uint32_t f = 0u; f < numFrames; ++f) {
        const SyntheticFrame& fr = frames[f];
        const auto gtSrc = useWideBlend ? std::span<const Vec4>(fr.gtDiffuseDemod) : std::span<const Vec4>(fr.gtColorHdr);
        if (auto st = cpuSess.extractTrainingBatches(fr.asFrameInputs(f == 0u), gtSrc, {}, cpuBatch, nullptr); !st.ok()) {
            return st;
        }
        if (f + 1u == numFrames) {
            cpuLoss = computeKpnLossAndGrads(outW, outH, logits[f], cpuBatch.contexts, cpuBatch.gtKarisRgb,
                                             f > 0u ? std::span<const Vec3>(cpuBatch.prevGtKarisRgb) : std::span<const Vec3>{},
                                             scfg.hyperParams, cpuGrads, cpuPred);
        }
        if (auto st = cpuSess.commitTrainingHistory(cpuBatch, logits[f]); !st.ok()) return st;
    }

    // 2. GPU: per frame DilateMV -> Pyramid -> Reproject -> KpnTrainForward (history) and, on the
    //    last frame, KpnTrainOutputGrads.
    TrainKernels k;
    if (auto s = k.create(ctx); !s.ok()) return s;

    const VkDeviceSize logitBytes = nLogits * sizeof(float);
    const VkDeviceSize fwdBytes = static_cast<VkDeviceSize>(nOut) * sizeof(GpuTrainForwardOutLayout);
    const uint32_t lossGroups = divUp(outW, 8u) * divUp(outH, 8u);
    const VkDeviceSize lossBytes = static_cast<VkDeviceSize>(lossGroups) * sizeof(float);
    const VkDeviceSize frameBytes = nIn * (2u * sizeof(Vec4) + 2u * sizeof(float) + sizeof(Vec2)) + sizeof(GpuCameraParams) +
                                    static_cast<VkDeviceSize>(nOut) * sizeof(Vec4) + logitBytes;
    const VkDeviceSize ringBytes = frameBytes * numFrames + logitBytes + fwdBytes + lossBytes + (1ull << 20);
    auto ioRes = GpuIo::create(ctx, queue, ringBytes);
    if (!ioRes.ok()) return ioRes.status();
    GpuIo io = std::move(ioRes.value());

    struct FrameBufs { GpuBuffer in, depth, norm, mv, react, cam, logits, gt; };
    std::vector<FrameBufs> fb(numFrames);
    std::vector<std::vector<Vec4>> gtKaris(numFrames, std::vector<Vec4>(nOut));
    std::vector<GpuCameraParams> cams(numFrames);
    std::vector<GpuIo::Upload> ups;
    for (uint32_t f = 0u; f < numFrames; ++f) {
        const SyntheticFrame& fr = frames[f];
        const auto& inHdr = useWideBlend ? fr.diffuseDemod : fr.colorHdr;
        const auto& gtSrc = useWideBlend ? fr.gtDiffuseDemod : fr.gtColorHdr;
        for (uint32_t i = 0u; i < nOut; ++i) gtKaris[f][i] = Vec4{karisTonemap(gtSrc[i].xyz()), 1.0f};
        cams[f] = packCamera(fr.camera, fr.prevCamera);
        ups.push_back({inHdr.data(), nIn * sizeof(Vec4), &fb[f].in});
        ups.push_back({fr.depth.data(), nIn * sizeof(float), &fb[f].depth});
        ups.push_back({fr.normalRough.data(), nIn * sizeof(Vec4), &fb[f].norm});
        ups.push_back({fr.motionVectors.data(), nIn * sizeof(Vec2), &fb[f].mv});
        ups.push_back({fr.reactiveMask.data(), nIn * sizeof(float), &fb[f].react});
        ups.push_back({&cams[f], sizeof(GpuCameraParams), &fb[f].cam});
        ups.push_back({logits[f].data(), logitBytes, &fb[f].logits});
        ups.push_back({gtKaris[f].data(), static_cast<VkDeviceSize>(nOut) * sizeof(Vec4), &fb[f].gt});
    }
    if (auto s = io.uploadAll(ups); !s.ok()) return s;

    GpuBuffer bDummy, bDilMv, bClZ, bPyrTmp, bPyr0C, bPyr0S, bPyr1S, bPyr2S, bRep, bFwd, bGrads, bLoss;
    GpuBuffer bDOut[2], bNOut[2], bHist[2], bMom[2];
    std::vector<std::pair<GpuBuffer*, VkDeviceSize>> devs = {
        {&bDummy, 256u}, {&bDilMv, nIn * sizeof(Vec2)}, {&bClZ, nIn * sizeof(float)},
        {&bPyrTmp, nIn * sizeof(Vec4)}, {&bPyr0C, nIn * sizeof(Vec4)}, {&bPyr0S, nIn * sizeof(Vec4)},
        {&bPyr1S, static_cast<VkDeviceSize>(dims.pyr1W) * dims.pyr1H * sizeof(Vec4)},
        {&bPyr2S, static_cast<VkDeviceSize>(dims.pyr2W) * dims.pyr2H * sizeof(Vec4)},
        {&bRep, static_cast<VkDeviceSize>(nOut) * sizeof(GpuReprojPixelLayout)},
        {&bFwd, fwdBytes}, {&bGrads, logitBytes}, {&bLoss, lossBytes},
    };
    for (int i = 0; i < 2; ++i) {
        devs.push_back({&bDOut[i], static_cast<VkDeviceSize>(nOut) * sizeof(float)});
        devs.push_back({&bNOut[i], static_cast<VkDeviceSize>(nOut) * sizeof(Vec4)});
        devs.push_back({&bHist[i], static_cast<VkDeviceSize>(nOut) * sizeof(Vec4)});
        devs.push_back({&bMom[i], static_cast<VkDeviceSize>(nOut) * sizeof(Vec2)});
    }
    for (const auto& [buf, bytes] : devs) {
        if (auto s = io.device(*buf, bytes); !s.ok()) return s;
    }

    auto fwdRead = io.ring.allocate(fwdBytes, 16u);
    if (!fwdRead.ok()) return fwdRead.status();
    auto gradRead = io.ring.allocate(logitBytes, 16u);
    if (!gradRead.ok()) return gradRead.status();
    auto lossRead = io.ring.allocate(lossBytes, 16u);
    if (!lossRead.ok()) return lossRead.status();

    Recorder rec{&ctx, VK_NULL_HANDLE, k.arenaPtr(), {}};
    auto ticket = io.submit.submitAsync([&](VkCommandBuffer cmd) {
        rec.cmd = cmd;
        ctx.barrierAllComputeTransfer(cmd); // uploads of the previous submission
        for (uint32_t f = 0u; f < numFrames; ++f) {
            const uint32_t prevIdx = f & 1u;
            const uint32_t curIdx = 1u - prevIdx;
            const bool last = (f + 1u == numFrames);
            const FrameBufs& b = fb[f];
            rec.dispatch(k.front.dilateMv,
                         std::array<BufferSlice, 4>{b.depth.slice(), b.mv.slice(), bDilMv.slice(), bClZ.slice()},
                         DilateMvPC{inW, inH}, divUp(inW, 8u), divUp(inH, 8u));
            rec.barrier();
            recordPyramid(rec, k.front, dims, b.in.slice(), bPyrTmp.slice(), bPyr0C.slice(), bPyr0S.slice(),
                          bPyr1S.slice(), bPyr2S.slice(), bDummy.slice());
            rec.barrier();
            ReprojectPC rpc{};
            rpc.inWidth = inW; rpc.inHeight = inH; rpc.outWidth = outW; rpc.outHeight = outH;
            rpc.pyr1Width = dims.pyr1W; rpc.pyr1Height = dims.pyr1H;
            rpc.jitterX = frames[f].jitterPixels.x; rpc.jitterY = frames[f].jitterPixels.y;
            rpc.hasHistory = f > 0u ? 1u : 0u; rpc.isPtMode = useWideBlend ? 1u : 0u; rpc.isSpecular = 0u;
            rpc.hasCamera = 1u; rpc.hasReactive = 1u;
            rec.dispatch(k.front.reproject,
                         std::array<BufferSlice, 14>{
                             b.in.slice(), b.depth.slice(), b.norm.slice(), bDilMv.slice(), b.react.slice(),
                             bPyr1S.slice(), bHist[prevIdx].slice(), bMom[prevIdx].slice(),
                             bDOut[prevIdx].slice(), bNOut[prevIdx].slice(),
                             b.cam.slice(), bRep.slice(), bDOut[curIdx].slice(), bNOut[curIdx].slice()},
                         rpc, divUp(outW, 8u), divUp(outH, 8u));
            rec.barrier();

            const TrainKpnPC tpc = makeTrainPC(inW, inH, outW, outH, scfg.hyperParams, f > 0u, 0u);
            const BufferSlice prevGt = f > 0u ? fb[f - 1u].gt.slice() : b.gt.slice();
            const std::array<BufferSlice, 10> tb = {
                b.in.slice(), bRep.slice(), b.logits.slice(), b.gt.slice(), prevGt,
                bFwd.slice(), bGrads.slice(), bHist[curIdx].slice(), bMom[curIdx].slice(), bLoss.slice()
            };
            rec.dispatch(k.trainFwd, tb, tpc, divUp(outW, 8u), divUp(outH, 8u));
            rec.barrier();
            if (last) {
                rec.dispatch(k.trainGrads, tb, tpc, divUp(outW, 8u), divUp(outH, 8u));
            }
        }
        ctx.barrierComputeToTransfer(cmd);
        if (rec.status.ok()) {
            rec.check(io.ring.recordDownload(cmd, bFwd.slice(0, fwdBytes), fwdRead.value()));
            rec.check(io.ring.recordDownload(cmd, bGrads.slice(0, logitBytes), gradRead.value()));
            rec.check(io.ring.recordDownload(cmd, bLoss.slice(0, lossBytes), lossRead.value()));
        }
        ctx.barrierToHost(cmd);
    });
    if (!ticket.ok()) return ticket.status();
    io.ring.retire(ticket.value());
    if (auto s = io.submit.wait(ticket.value()); !s.ok()) return s;
    if (!rec.status.ok()) return rec.status;
    for (const auto* a : {&fwdRead.value(), &gradRead.value(), &lossRead.value()}) {
        if (auto s = io.ring.invalidate(*a); !s.ok()) return s;
    }

    std::vector<GpuTrainForwardOutLayout> gpuFwd(nOut);
    std::vector<float> gpuGrads(nLogits);
    std::vector<float> gpuLossPartials(lossGroups);
    std::memcpy(gpuFwd.data(), fwdRead.value().mapped, static_cast<size_t>(fwdBytes));
    std::memcpy(gpuGrads.data(), gradRead.value().mapped, static_cast<size_t>(logitBytes));
    std::memcpy(gpuLossPartials.data(), lossRead.value().mapped, static_cast<size_t>(lossBytes));

    GpuLossGradParityResult res{};
    res.cpuLoss = cpuLoss;
    res.gpuLoss = sumLossPartials(gpuLossPartials.data(), 0u, lossGroups);
    for (uint32_t i = 0u; i < nOut; ++i) {
        const Vec3 gp = gpuFwd[i].fields[0].xyz();
        res.maxPredDiff = std::max(res.maxPredDiff, std::fabs(gp.x - cpuPred[i].x));
        res.maxPredDiff = std::max(res.maxPredDiff, std::fabs(gp.y - cpuPred[i].y));
        res.maxPredDiff = std::max(res.maxPredDiff, std::fabs(gp.z - cpuPred[i].z));
    }
    for (size_t i = 0; i < nLogits; ++i) {
        res.maxGradDiff = std::max(res.maxGradDiff, std::fabs(gpuGrads[i] - cpuGrads[i]));
        res.maxAbsCpuGrad = std::max(res.maxAbsCpuGrad, std::fabs(cpuGrads[i]));
    }
    return res;
}

} // namespace cynkp::vk
