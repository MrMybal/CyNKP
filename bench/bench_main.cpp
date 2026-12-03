// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/core/math.hpp"
#include "cynkp/core/metrics.hpp"
#include "cynkp/core/serializer.hpp"
#include "cynkp/core/synthetic_scene.hpp"
#include "cynkp/vk/session_vk.hpp"
#include "cynkp/vk/trainer_vk.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <type_traits>
#include <vector>
#include <array>
#include <tuple>
#include <optional>

namespace {

struct BenchCase {
    cynkp::Mode mode;
    uint32_t inW, inH;
    uint32_t outW, outH;
    const char* resLabel;
};

cynkp::vk::VkPassTimings benchmarkConfig(
    cynkp::vk::StandaloneVkDevice& dev,
    cynkp::Mode mode,
    cynkp::Preset preset,
    cynkp::Backend backend,
    uint32_t inW, uint32_t inH,
    uint32_t outW, uint32_t outH,
    uint32_t warmupFrames,
    uint32_t measureFrames,
    cynkp::Backend& outActualBackend,
    const std::vector<cynkp::SyntheticFrame>* scene = nullptr)
{
    // scene == nullptr: constant inputs (vkCmdFillBuffer), the historical table.
    // scene != nullptr: frame i uploads scene[i] (moving camera / occluder, 1 SPP noise in PT modes)
    // before recording, so the timings see real divergence, disocclusions and cache pressure.
    // The upload is outside the timed passes.
    cynkp::vk::VkPassTimings avg{};
    auto mRes = cynkp::NkpModel::createUntrained(mode, preset, 3e-3f, 123ull);
    if (!mRes.ok()) return avg;

    cynkp::vk::VkSessionConfig scfg{};
    scfg.mode = mode;
    scfg.backend = backend;
    scfg.inputWidth = inW;
    scfg.inputHeight = inH;
    scfg.outputWidth = outW;
    scfg.outputHeight = outH;
    scfg.enableATrous = cynkp::modeHasSeparateSpecular(mode);

    const cynkp::NkpModel* modelPtr = (backend == cynkp::Backend::Analytical) ? nullptr : &mRes.value();
    auto sRes = cynkp::vk::VkNkpSession::create(
        dev.context, scfg, modelPtr, dev.computeQueue, dev.commandPool);
    if (!sRes.ok()) return avg;
    auto& sess = sRes.value();
    outActualBackend = sess.activeBackend();

    const size_t nIn = static_cast<size_t>(inW) * inH;
    const size_t nOut = static_cast<size_t>(outW) * outH;
    const bool isPt = cynkp::modeHasSeparateSpecular(mode);

    auto mkBuf = [&](VkDeviceSize bytes) {
        return cynnl::vk::GpuBuffer::create(
            dev.context, std::max<VkDeviceSize>(bytes, 256ull),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    };

    auto bPrim = mkBuf(nIn * sizeof(cynkp::Vec4));
    auto bSpec = mkBuf(isPt ? nIn * sizeof(cynkp::Vec4) : 256ull);
    auto bDepth = mkBuf(nIn * sizeof(float));
    auto bNorm = mkBuf(nIn * sizeof(cynkp::Vec4));
    auto bMv = mkBuf(nIn * sizeof(cynkp::Vec2));
    auto bReact = mkBuf(nIn * sizeof(float));
    auto bDiffAlb = mkBuf(isPt ? nOut * sizeof(cynkp::Vec4) : 256ull);
    auto bSpecAlb = mkBuf(isPt ? nOut * sizeof(cynkp::Vec4) : 256ull);
    auto bEmis = mkBuf(isPt ? nOut * sizeof(cynkp::Vec4) : 256ull);
    auto bOut = mkBuf(nOut * sizeof(cynkp::Vec4));
    auto bDiffOut = mkBuf(isPt ? nOut * sizeof(cynkp::Vec4) : 256ull);
    auto bSpecOut = mkBuf(isPt ? nOut * sizeof(cynkp::Vec4) : 256ull);
    if (!bPrim.ok() || !bDepth.ok() || !bOut.ok()) return avg;

    // Zero-init buffers once so floats are clean finite values
    (void)cynnl::vk::submitOneShot(dev.context, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
        const auto& t = dev.context.table();
        t.vkCmdFillBuffer(cmd, bPrim.value().handle(), 0, VK_WHOLE_SIZE, 0x3F000000u); // 0.5f
        t.vkCmdFillBuffer(cmd, bDepth.value().handle(), 0, VK_WHOLE_SIZE, 0x40000000u); // 2.0f
        t.vkCmdFillBuffer(cmd, bNorm.value().handle(), 0, VK_WHOLE_SIZE, 0x3F000000u);
        t.vkCmdFillBuffer(cmd, bMv.value().handle(), 0, VK_WHOLE_SIZE, 0u);
        t.vkCmdFillBuffer(cmd, bReact.value().handle(), 0, VK_WHOLE_SIZE, 0u);
        if (isPt) {
            t.vkCmdFillBuffer(cmd, bSpec.value().handle(), 0, VK_WHOLE_SIZE, 0x3F000000u);
            t.vkCmdFillBuffer(cmd, bDiffAlb.value().handle(), 0, VK_WHOLE_SIZE, 0x3F400000u);
            t.vkCmdFillBuffer(cmd, bSpecAlb.value().handle(), 0, VK_WHOLE_SIZE, 0x3E000000u);
            t.vkCmdFillBuffer(cmd, bEmis.value().handle(), 0, VK_WHOLE_SIZE, 0u);
        }
    });

    cynkp::vk::VkFrameBindings bind{};
    bind.primaryHdrIn = bPrim.value().slice();
    bind.specularDemodIn = bSpec.value().slice();
    bind.depthIn = bDepth.value().slice();
    bind.normalRoughIn = bNorm.value().slice();
    bind.motionVectorsIn = bMv.value().slice();
    bind.reactiveMaskIn = bReact.value().slice();
    bind.diffuseAlbedoOut = bDiffAlb.value().slice();
    bind.specularAlbedoOut = bSpecAlb.value().slice();
    bind.emissiveOut = bEmis.value().slice();
    bind.colorHdrOut = bOut.value().slice();
    bind.denoisedDiffOut = bDiffOut.value().slice();
    bind.denoisedSpecOut = bSpecOut.value().slice();

    auto profRes = cynnl::vk::VkTimestampProfiler::create(dev.context, cynkp::vk::kVkSessionTimestampCount);
    if (!profRes.ok()) return avg;
    auto& prof = profRes.value();

    // Real-scene upload: one host-visible staging buffer sized for the largest frame.
    std::optional<cynnl::vk::GpuBuffer> staging;
    if (scene != nullptr) {
        if (scene->size() < static_cast<size_t>(warmupFrames) + measureFrames) return avg;
        const VkDeviceSize stagingBytes =
            nIn * (2u * sizeof(cynkp::Vec4) + sizeof(float) + sizeof(cynkp::Vec4) + sizeof(cynkp::Vec2) + sizeof(float)) +
            (isPt ? 3u * nOut * sizeof(cynkp::Vec4) : 0u);
        auto sRes2 = cynnl::vk::GpuBuffer::create(
            dev.context, stagingBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!sRes2.ok()) return avg;
        staging = std::move(sRes2.value());
    }
    // Copies frame f into the staging buffer (host) and records the staging -> input copies.
    auto recordSceneUpload = [&](VkCommandBuffer cmd, uint32_t f) -> bool {
        const cynkp::SyntheticFrame& fr = (*scene)[f];
        const auto& t = dev.context.table();
        VkDeviceSize off = 0u;
        bool ok = true;
        // Copies count elements of src (which must hold them) into dst.
        auto put = [&](const auto& src, size_t count, const cynnl::vk::GpuBuffer& dst) {
            using T = typename std::decay_t<decltype(src)>::value_type;
            if (!ok) return;
            if (src.size() < count) { ok = false; return; }
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(count) * sizeof(T);
            if (!staging->uploadHost(src.data(), bytes, off).ok()) { ok = false; return; }
            const VkBufferCopy region{off, 0u, bytes};
            t.vkCmdCopyBuffer(cmd, staging->handle(), dst.handle(), 1u, &region);
            off += bytes;
        };
        put(isPt ? fr.diffuseDemod : fr.colorHdr, nIn, bPrim.value());
        if (isPt) put(fr.specularDemod, nIn, bSpec.value());
        put(fr.depth, nIn, bDepth.value());
        put(fr.normalRough, nIn, bNorm.value());
        put(fr.motionVectors, nIn, bMv.value());
        put(fr.reactiveMask, nIn, bReact.value());
        if (isPt) {
            put(fr.diffuseAlbedoOut, nOut, bDiffAlb.value());
            put(fr.specularAlbedoOut, nOut, bSpecAlb.value());
            put(fr.emissiveOut, nOut, bEmis.value());
        }
        dev.context.barrierTransferToCompute(cmd);
        return ok;
    };

    // Warmup
    for (uint32_t i = 0u; i < warmupFrames; ++i) {
        cynkp::vk::VkFrameUniforms u{};
        u.jitterPixels = cynkp::haltonJitter2D(i);
        u.resetHistory = (i == 0u);
        u.hasReactiveMask = true;
        u.hasAlbedoOut = isPt;
        cynkp::Status rec = cynkp::Status::success();
        if (scene != nullptr) u.jitterPixels = (*scene)[i].jitterPixels;
        (void)cynnl::vk::submitOneShot(dev.context, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            if (scene != nullptr && !recordSceneUpload(cmd, i)) {
                rec = cynkp::Status::error(cynkp::StatusCode::IoError, "scene upload failed");
                return;
            }
            rec = sess.recordFrame(cmd, bind, u, nullptr, 0u);
        });
        if (!rec.ok()) {
            std::cerr << "[cynkp-bench] recordFrame failed: " << rec.message << '\n';
            return avg;
        }
    }

    // Measure
    std::vector<cynkp::vk::VkPassTimings> samples;
    samples.reserve(measureFrames);
    for (uint32_t i = 0u; i < measureFrames; ++i) {
        cynkp::vk::VkFrameUniforms u{};
        u.jitterPixels = cynkp::haltonJitter2D(warmupFrames + i);
        u.resetHistory = false;
        u.hasReactiveMask = true;
        u.hasAlbedoOut = isPt;
        cynkp::Status rec = cynkp::Status::success();
        if (scene != nullptr) u.jitterPixels = (*scene)[warmupFrames + i].jitterPixels;
        auto st = cynnl::vk::submitOneShot(dev.context, dev.computeQueue, dev.commandPool, [&](VkCommandBuffer cmd) {
            if (scene != nullptr && !recordSceneUpload(cmd, warmupFrames + i)) {
                rec = cynkp::Status::error(cynkp::StatusCode::IoError, "scene upload failed");
                return;
            }
            prof.reset(cmd, cynkp::vk::kVkSessionTimestampCount);
            rec = sess.recordFrame(cmd, bind, u, &prof, 0u);
        });
        if (!st.ok() || !rec.ok()) break;
        auto tsRes = prof.readResults(cynkp::vk::kVkSessionTimestampCount);
        if (tsRes.ok()) {
            samples.push_back(sess.decodeTimings(prof, tsRes.value(), 0u));
        }
    }

    if (samples.empty()) return avg;
    // Median by totalMs to eliminate OS scheduling jitter
    std::sort(samples.begin(), samples.end(), [](const auto& a, const auto& b) {
        return a.totalMs < b.totalMs;
    });
    return samples[samples.size() / 2u];
}

void dumpComparisonImages(cynkp::vk::StandaloneVkDevice& dev, const std::filesystem::path& outDir) {
    std::filesystem::create_directories(outDir);
    std::cout << "\n[cynkp-bench] Training & generating comparative PPM images into " << outDir.string() << " ...\n";

    constexpr uint32_t kInW = 256u, kInH = 256u, kOutW = 512u, kOutH = 512u;
    constexpr uint32_t kFrames = 12u;

    // 1. Mode 1 UpscaleRaster (256->512)
    {
        cynkp::SyntheticSceneConfig scfg{};
        scfg.inputWidth = kInW; scfg.inputHeight = kInH;
        scfg.outputWidth = kOutW; scfg.outputHeight = kOutH;
        scfg.numFrames = kFrames;
        scfg.seed = 7001ull;
        const auto seq = cynkp::generateSyntheticSequence(cynkp::Mode::UpscaleRaster, scfg);
        const auto valSeq = cynkp::generateSyntheticSequence(cynkp::Mode::UpscaleRaster, cynkp::makeValidationSceneConfig(scfg));

        cynkp::TrainConfig tcfg{};
        tcfg.mode = cynkp::Mode::UpscaleRaster;
        tcfg.preset = cynkp::Preset::Balanced;
        tcfg.backend = cynkp::TrainBackend::Gpu;
        tcfg.epochs = 16u;
        tcfg.learningRate = 5e-3f;
        auto repRes = cynkp::vk::trainNkpModelOnContext(dev.context, dev.computeQueue, dev.commandPool, tcfg, seq, valSeq);
        if (repRes.ok()) {
            const auto& model = repRes.value().model;
            (void)cynkp::saveModelToFile(model, outDir / "cynkp_upscale_balanced.cynkp");

            auto runAndDump = [&](cynkp::Backend be, const cynkp::NkpModel* m, const char* ppmName, bool dumpViz) {
                cynkp::vk::VkSessionConfig vcfg{};
                vcfg.mode = cynkp::Mode::UpscaleRaster;
                vcfg.backend = be;
                vcfg.inputWidth = kInW; vcfg.inputHeight = kInH;
                vcfg.outputWidth = kOutW; vcfg.outputHeight = kOutH;
                auto s = cynkp::vk::VkNkpSession::create(dev.context, vcfg, m, dev.computeQueue, dev.commandPool);
                if (!s.ok()) return;
                cynkp::FrameOutputs out{};
                for (uint32_t f = 0u; f < valSeq.size(); ++f) {
                    (void)s.value().runFrameSync(dev.computeQueue, dev.commandPool, valSeq[f].asFrameInputs(f == 0u), out);
                }
                (void)cynkp::writePpmHdr(outDir / ppmName, out.colorHdr, kOutW, kOutH);
                if (dumpViz) {
                    (void)cynkp::writePpmAlphaDisocclusionViz(outDir / "alpha_disocclusion_viz.ppm", out.debugAux, kOutW, kOutH);
                }
            };
            runAndDump(cynkp::Backend::Analytical, nullptr, "analytical_taau.ppm", false);
            runAndDump(cynkp::Backend::NeuralGpuAuto, &model, "cynkp_upscale.ppm", true);
            std::cout << "  Mode 1 (256->512): Analytical TAAU=" << repRes.value().analyticalMetrics.psnrDb
                      << " dB (SSIM=" << repRes.value().analyticalMetrics.ssim
                      << ") | CyNKP=" << repRes.value().neuralMetrics.psnrDb
                      << " dB (SSIM=" << repRes.value().neuralMetrics.ssim << ")\n";
        }
    }

    // 2. Mode 2 DenoiseNative (256x256 1 SPP PT)
    {
        cynkp::SyntheticSceneConfig scfg{};
        scfg.inputWidth = kInW; scfg.inputHeight = kInH;
        scfg.outputWidth = kInW; scfg.outputHeight = kInH;
        scfg.numFrames = kFrames;
        scfg.noisySpp = 1u;
        scfg.gtSpp = 96u;
        scfg.seed = 7002ull;
        const auto seq = cynkp::generateSyntheticSequence(cynkp::Mode::DenoiseNative, scfg);
        const auto valSeq = cynkp::generateSyntheticSequence(cynkp::Mode::DenoiseNative, cynkp::makeValidationSceneConfig(scfg));

        (void)cynkp::writePpmHdr(outDir / "gt.ppm", valSeq.back().gtColorHdr, kInW, kInH);
        (void)cynkp::writePpmHdr(outDir / "noisy_1spp.ppm", valSeq.back().colorHdr, kInW, kInH);

        cynkp::TrainConfig tcfg{};
        tcfg.mode = cynkp::Mode::DenoiseNative;
        tcfg.preset = cynkp::Preset::Balanced;
        tcfg.backend = cynkp::TrainBackend::Gpu;
        tcfg.epochs = 16u;
        tcfg.learningRate = 5e-3f;
        auto repRes = cynkp::vk::trainNkpModelOnContext(dev.context, dev.computeQueue, dev.commandPool, tcfg, seq, valSeq);
        if (repRes.ok()) {
            const auto& model = repRes.value().model;
            (void)cynkp::saveModelToFile(model, outDir / "cynkp_denoise_balanced.cynkp");

            auto runAndDump = [&](cynkp::Backend be, const cynkp::NkpModel* m, const char* ppmName) {
                cynkp::vk::VkSessionConfig vcfg{};
                vcfg.mode = cynkp::Mode::DenoiseNative;
                vcfg.backend = be;
                vcfg.inputWidth = kInW; vcfg.inputHeight = kInH;
                vcfg.outputWidth = kInW; vcfg.outputHeight = kInH;
                auto s = cynkp::vk::VkNkpSession::create(dev.context, vcfg, m, dev.computeQueue, dev.commandPool);
                if (!s.ok()) return;
                cynkp::FrameOutputs out{};
                for (uint32_t f = 0u; f < valSeq.size(); ++f) {
                    (void)s.value().runFrameSync(dev.computeQueue, dev.commandPool, valSeq[f].asFrameInputs(f == 0u), out);
                }
                (void)cynkp::writePpmHdr(outDir / ppmName, out.colorHdr, kInW, kInH);
            };
            runAndDump(cynkp::Backend::Analytical, nullptr, "analytical_svgf.ppm");
            runAndDump(cynkp::Backend::NeuralGpuAuto, &model, "cynkp_denoise.ppm");
            std::cout << "  Mode 2 (256x256 1 SPP): Analytical SVGF=" << repRes.value().analyticalMetrics.psnrDb
                      << " dB (SSIM=" << repRes.value().analyticalMetrics.ssim
                      << ") | CyNKP=" << repRes.value().neuralMetrics.psnrDb
                      << " dB (SSIM=" << repRes.value().neuralMetrics.ssim << ")\n";
        }
    }

    // 3. Mode 3 JointDenoiseUpscale (256x256 1 SPP -> 512x512)
    {
        cynkp::SyntheticSceneConfig scfg{};
        scfg.inputWidth = kInW; scfg.inputHeight = kInH;
        scfg.outputWidth = kOutW; scfg.outputHeight = kOutH;
        scfg.numFrames = kFrames;
        scfg.noisySpp = 1u;
        scfg.gtSpp = 64u;
        scfg.seed = 7003ull;
        const auto seq = cynkp::generateSyntheticSequence(cynkp::Mode::JointDenoiseUpscale, scfg);
        const auto valSeq = cynkp::generateSyntheticSequence(cynkp::Mode::JointDenoiseUpscale, cynkp::makeValidationSceneConfig(scfg));

        cynkp::TrainConfig tcfg{};
        tcfg.mode = cynkp::Mode::JointDenoiseUpscale;
        tcfg.preset = cynkp::Preset::Balanced;
        tcfg.backend = cynkp::TrainBackend::Gpu;
        tcfg.epochs = 16u;
        tcfg.learningRate = 5e-3f;
        auto repRes = cynkp::vk::trainNkpModelOnContext(dev.context, dev.computeQueue, dev.commandPool, tcfg, seq, valSeq);
        if (repRes.ok()) {
            const auto& model = repRes.value().model;
            (void)cynkp::saveModelToFile(model, outDir / "cynkp_joint_balanced.cynkp");

            cynkp::vk::VkSessionConfig vcfg{};
            vcfg.mode = cynkp::Mode::JointDenoiseUpscale;
            vcfg.backend = cynkp::Backend::NeuralGpuAuto;
            vcfg.inputWidth = kInW; vcfg.inputHeight = kInH;
            vcfg.outputWidth = kOutW; vcfg.outputHeight = kOutH;
            auto s = cynkp::vk::VkNkpSession::create(dev.context, vcfg, &model, dev.computeQueue, dev.commandPool);
            if (s.ok()) {
                cynkp::FrameOutputs out{};
                for (uint32_t f = 0u; f < valSeq.size(); ++f) {
                    (void)s.value().runFrameSync(dev.computeQueue, dev.commandPool, valSeq[f].asFrameInputs(f == 0u), out);
                }
                (void)cynkp::writePpmHdr(outDir / "cynkp_joint.ppm", out.colorHdr, kOutW, kOutH);
            }
            std::cout << "  Mode 3 (256->512 1 SPP): Analytical=" << repRes.value().analyticalMetrics.psnrDb
                      << " dB (SSIM=" << repRes.value().analyticalMetrics.ssim
                      << ") | CyNKP=" << repRes.value().neuralMetrics.psnrDb
                      << " dB (SSIM=" << repRes.value().neuralMetrics.ssim << ")\n";
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    uint32_t deviceIdx = 0u;
    std::string deviceFilter;
    std::string dumpDir;
    bool skipBench = false;
    bool quick = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--device" && i + 1 < argc) {
            const char* v = argv[++i];
            const char* end = v + std::strlen(v);
            const auto [ptr, ec] = std::from_chars(v, end, deviceIdx);
            if (ec != std::errc{} || ptr != end || deviceIdx > 64u) {
                std::cerr << "Invalid --device (expected an integer in [0, 64])\n";
                return 1;
            }
        } else if (arg == "--filter" && i + 1 < argc) {
            deviceFilter = argv[++i];
        } else if (arg == "--dump-images" && i + 1 < argc) {
            dumpDir = argv[++i];
        } else if (arg == "--dump-only") {
            skipBench = true;
        } else if (arg == "--quick") {
            quick = true;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: cynkp-bench [--device N] [--filter NAME] [--dump-images DIR] [--dump-only] [--quick]\n";
            return 0;
        }
    }

    auto devRes = cynkp::vk::StandaloneVkDevice::create(deviceIdx, deviceFilter);
    if (!devRes.ok()) {
        std::cerr << "Failed initializing Vulkan device: " << devRes.status().message << "\n";
        return 1;
    }
    auto& dev = devRes.value();
    const auto& caps = dev.context.capabilities();

    std::cout << "=====================================================================================\n"
              << " CyNKP Vulkan 1.3 Benchmark | GPU: " << caps.deviceName << "\n"
              << " Capabilities: FP16=" << caps.supportsFp16
              << " DP4a=" << caps.supportsDp4a
              << " CoopMat=" << caps.canUseCoopMat16x16x16
              << " CoopVec=" << caps.supportsCoopVec
              << " CoopVecOpt=" << caps.coopVecSupportsOptimalLayout
              << " AtomicF32=" << caps.supportsFloat32AtomicAdd << "\n"
              << "=====================================================================================\n";

    if (!skipBench) {
        // Brief GPU clock boost warmup so P8 idle clocks do not skew the first table rows
        {
            cynkp::Backend dummyBe = cynkp::Backend::Analytical;
            (void)benchmarkConfig(dev, cynkp::Mode::UpscaleRaster, cynkp::Preset::Balanced,
                                  caps.supportsCoopVec ? cynkp::Backend::NeuralGpuCoopVec : cynkp::Backend::NeuralGpuFp16,
                                  960, 540, 1920, 1080, 12u, 4u, dummyBe);
        }

        std::vector<cynkp::Backend> neuralBackends;
        if (caps.supportsCoopVec)          neuralBackends.push_back(cynkp::Backend::NeuralGpuCoopVec);
        if (caps.canUseCoopMat16x16x16)    neuralBackends.push_back(cynkp::Backend::NeuralGpuCoopMat);
        if (caps.supportsDp4a)             neuralBackends.push_back(cynkp::Backend::NeuralGpuDp4a);
        neuralBackends.push_back(cynkp::Backend::NeuralGpuFp16);

        const uint32_t warmup = quick ? 2u : 4u;
        const uint32_t iters  = quick ? 5u : 11u;

        std::vector<BenchCase> cases = {
            {cynkp::Mode::UpscaleRaster,       960,  540,  1920, 1080, "540p->1080p"},
            {cynkp::Mode::UpscaleRaster,       1280, 720,  2560, 1440, "720p->1440p"},
            {cynkp::Mode::UpscaleRaster,       1920, 1080, 3840, 2160, "1080p->4K"},
            {cynkp::Mode::DenoiseNative,       1920, 1080, 1920, 1080, "1080p"},
            {cynkp::Mode::DenoiseNative,       2560, 1440, 2560, 1440, "1440p"},
            {cynkp::Mode::JointDenoiseUpscale, 960,  540,  1920, 1080, "540p->1080p"},
            {cynkp::Mode::JointDenoiseUpscale, 1280, 720,  2560, 1440, "720p->1440p"},
            {cynkp::Mode::JointDenoiseUpscale, 1920, 1080, 3840, 2160, "1080p->4K"},
        };

        std::cout << std::left
                  << std::setw(10) << "Mode"
                  << std::setw(13) << "Resolution"
                  << std::setw(10) << "Preset"
                  << std::setw(12) << "Backend"
                  << std::right
                  << std::setw(8) << "DilMV"
                  << std::setw(8) << "Pyr"
                  << std::setw(8) << "Repr"
                  << std::setw(9) << "KPN"
                  << std::setw(8) << "ATr"
                  << std::setw(8) << "Remod"
                  << std::setw(9) << "Total(ms)"
                  << "\n"
                  << std::string(111, '-') << "\n";

        auto printRow = [&](const BenchCase& bc, const char* presetStr, cynkp::Backend reqBe,
                            cynkp::Preset preset) {
            cynkp::Backend actual = reqBe;
            const auto tm = benchmarkConfig(dev, bc.mode, preset, reqBe,
                                            bc.inW, bc.inH, bc.outW, bc.outH,
                                            warmup, iters, actual);
            std::cout << std::left
                      << std::setw(10) << cynkp::modeName(bc.mode)
                      << std::setw(13) << bc.resLabel
                      << std::setw(10) << presetStr
                      << std::setw(12) << cynkp::backendName(actual)
                      << std::right << std::fixed << std::setprecision(3)
                      << std::setw(8) << tm.dilateMvMs
                      << std::setw(8) << tm.pyramidMs
                      << std::setw(8) << tm.reprojectMs
                      << std::setw(9) << tm.kpnPredictFilterMs
                      << std::setw(8) << tm.atrousMs
                      << std::setw(8) << tm.remodulateMs
                      << std::setw(9) << tm.totalMs
                      << "\n";
        };

        for (const auto& bc : cases) {
            // Analytical baseline
            printRow(bc, "-", cynkp::Backend::Analytical, cynkp::Preset::Balanced);

            if (bc.mode == cynkp::Mode::UpscaleRaster) {
                for (cynkp::Preset p : {cynkp::Preset::Tiny, cynkp::Preset::Balanced, cynkp::Preset::Ultra}) {
                    for (cynkp::Backend be : neuralBackends) {
                        // On Quick mode for 4K, test best + FP16 to keep run snappy; full mode tests all
                        if (quick && bc.outW >= 3840u && be != neuralBackends.front() && be != cynkp::Backend::NeuralGpuFp16) {
                            continue;
                        }
                        printRow(bc, cynkp::presetName(p), be, p);
                    }
                }
            } else {
                // Modes 2 & 3: test Balanced across all backends + Tiny/Ultra on best backend
                for (cynkp::Backend be : neuralBackends) {
                    if (quick && bc.outW >= 3840u && be != neuralBackends.front() && be != cynkp::Backend::NeuralGpuFp16) {
                        continue;
                    }
                    printRow(bc, "balanced", be, cynkp::Preset::Balanced);
                }
                printRow(bc, "tiny", neuralBackends.front(), cynkp::Preset::Tiny);
                printRow(bc, "ultra", neuralBackends.front(), cynkp::Preset::Ultra);
            }
        }

        // Same passes on the moving synthetic scene (real divergence and disocclusions instead
        // of constant buffers), at 1080p output, analytical vs. the best neural backend.
        std::cout << "\nReal synthetic scene (moving camera/occluder, 1 SPP noise in PT modes), 1080p output:\n"
                  << std::string(111, '-') << "\n";
        const std::array<BenchCase, 3> sceneCases = {{
            {cynkp::Mode::UpscaleRaster,       960,  540,  1920, 1080, "540p->1080p"},
            {cynkp::Mode::DenoiseNative,       1920, 1080, 1920, 1080, "1080p"},
            {cynkp::Mode::JointDenoiseUpscale, 960,  540,  1920, 1080, "540p->1080p"},
        }};
        for (const auto& bc : sceneCases) {
            cynkp::SyntheticSceneConfig scfg{};
            scfg.inputWidth = bc.inW; scfg.inputHeight = bc.inH;
            scfg.outputWidth = bc.outW; scfg.outputHeight = bc.outH;
            scfg.numFrames = warmup + iters;
            scfg.generateGt = false;
            const auto t0 = std::chrono::steady_clock::now();
            const auto scene = cynkp::generateSyntheticSequence(bc.mode, scfg);
            const double genS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "  (" << cynkp::modeName(bc.mode) << " " << bc.resLabel << ": " << scene.size()
                      << " frames generated in " << std::setprecision(1) << genS << " s)\n";
            for (const auto& [presetStr, be, preset] :
                 {std::tuple{"-", cynkp::Backend::Analytical, cynkp::Preset::Balanced},
                  std::tuple{"balanced", neuralBackends.front(), cynkp::Preset::Balanced}}) {
                cynkp::Backend actual = be;
                const auto tm = benchmarkConfig(dev, bc.mode, preset, be, bc.inW, bc.inH, bc.outW, bc.outH,
                                                warmup, iters, actual, &scene);
                std::cout << std::left
                          << std::setw(10) << cynkp::modeName(bc.mode)
                          << std::setw(13) << bc.resLabel
                          << std::setw(10) << presetStr
                          << std::setw(12) << cynkp::backendName(actual)
                          << std::right << std::fixed << std::setprecision(3)
                          << std::setw(8) << tm.dilateMvMs
                          << std::setw(8) << tm.pyramidMs
                          << std::setw(8) << tm.reprojectMs
                          << std::setw(9) << tm.kpnPredictFilterMs
                          << std::setw(8) << tm.atrousMs
                          << std::setw(8) << tm.remodulateMs
                          << std::setw(9) << tm.totalMs
                          << "\n";
            }
        }
    }

    if (!dumpDir.empty()) {
        dumpComparisonImages(dev, dumpDir);
    }

    return 0;
}
