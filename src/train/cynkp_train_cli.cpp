// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/core/serializer.hpp"
#include "cynkp/core/synthetic_scene.hpp"
#include "cynkp/train/trainer.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void printUsage() {
    std::cout
        << "CyNKP Trainer (100% C++20 + CyNNL + Vulkan Compute / CPU)\n"
        << "Usage: cynkp-train [options]\n"
        << "  --backend auto|gpu|cpu          Training backend (default: auto)\n"
        << "  --mode upscale|denoise|joint    Execution mode (default: upscale)\n"
        << "  --preset tiny|balanced|ultra    MLP profile (default: balanced)\n"
        << "  --in-res WxH                    Input resolution (default: 128x128)\n"
        << "  --out-res WxH                   Output resolution (default: 256x256 for upscale/joint, 128x128 for denoise)\n"
        << "  --frames N                      Synthetic animation frame count (default: 12)\n"
        << "  --epochs N                      Training epochs (default: 16)\n"
        << "  --gt-spp N                      Ground-truth SPP for PT modes (default: 64)\n"
        << "  --lr FLOAT                      Adam learning rate (default: 0.005)\n"
        << "  --device N                      Vulkan physical device index (default: 0)\n"
        << "  --out PATH                      Output .cynkp file path (default: model.cynkp)\n"
        << "  --help                          Show this message\n";
}

// Strict unsigned parse: digits only (no sign, no trailing garbage), value in [minV, maxV].
bool parseU32(std::string_view s, uint32_t minV, uint32_t maxV, uint32_t& out) {
    if (s.empty() || s.front() == '-' || s.front() == '+') return false;
    uint64_t v = 0u;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || ptr != s.data() + s.size() || v < minV || v > maxV) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parseFloatPositive(const std::string& s, float& out) {
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (s.empty() || end != s.c_str() + s.size() || !std::isfinite(v) || !(v > 0.0f)) return false;
    out = v;
    return true;
}

constexpr uint32_t kMaxResolution = 8192u;

bool parseWxH(const std::string& s, uint32_t& w, uint32_t& h) {
    const auto pos = s.find('x');
    if (pos == std::string::npos) return false;
    const std::string_view sv(s);
    return parseU32(sv.substr(0, pos), 1u, kMaxResolution, w) &&
           parseU32(sv.substr(pos + 1), 1u, kMaxResolution, h);
}

} // namespace

int main(int argc, char** argv) {
    cynkp::TrainConfig tcfg{};
    tcfg.epochs = 16u;
    tcfg.verbose = true;

    cynkp::SyntheticSceneConfig scfg{};
    scfg.inputWidth = 128u;
    scfg.inputHeight = 128u;
    scfg.outputWidth = 0u;
    scfg.outputHeight = 0u;
    scfg.numFrames = 12u;
    scfg.noisySpp = 1u;
    scfg.gtSpp = 64u;

    std::string outPath = "model.cynkp";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        } else if (arg == "--backend") {
            const auto v = needVal("--backend");
            if (v == "auto") tcfg.backend = cynkp::TrainBackend::Auto;
            else if (v == "cpu") tcfg.backend = cynkp::TrainBackend::Cpu;
            else if (v == "gpu") tcfg.backend = cynkp::TrainBackend::Gpu;
            else { std::cerr << "Unknown backend: " << v << "\n"; return 1; }
        } else if (arg == "--mode") {
            const auto v = needVal("--mode");
            if (v == "upscale") tcfg.mode = cynkp::Mode::UpscaleRaster;
            else if (v == "denoise") tcfg.mode = cynkp::Mode::DenoiseNative;
            else if (v == "joint") tcfg.mode = cynkp::Mode::JointDenoiseUpscale;
            else { std::cerr << "Unknown mode: " << v << "\n"; return 1; }
        } else if (arg == "--preset") {
            const auto v = needVal("--preset");
            if (v == "tiny") tcfg.preset = cynkp::Preset::Tiny;
            else if (v == "balanced") tcfg.preset = cynkp::Preset::Balanced;
            else if (v == "ultra") tcfg.preset = cynkp::Preset::Ultra;
            else { std::cerr << "Unknown preset: " << v << "\n"; return 1; }
        } else if (arg == "--in-res") {
            if (!parseWxH(needVal("--in-res"), scfg.inputWidth, scfg.inputHeight)) {
                std::cerr << "Invalid --in-res format (expected WxH)\n";
                return 1;
            }
        } else if (arg == "--out-res") {
            if (!parseWxH(needVal("--out-res"), scfg.outputWidth, scfg.outputHeight)) {
                std::cerr << "Invalid --out-res format (expected WxH)\n";
                return 1;
            }
        } else if (arg == "--frames") {
            if (!parseU32(needVal("--frames"), 2u, 4096u, scfg.numFrames)) {
                std::cerr << "Invalid --frames (expected an integer in [2, 4096])\n";
                return 1;
            }
        } else if (arg == "--epochs") {
            if (!parseU32(needVal("--epochs"), 1u, 1000000u, tcfg.epochs)) {
                std::cerr << "Invalid --epochs (expected an integer in [1, 1000000])\n";
                return 1;
            }
        } else if (arg == "--gt-spp") {
            if (!parseU32(needVal("--gt-spp"), 1u, 65536u, scfg.gtSpp)) {
                std::cerr << "Invalid --gt-spp (expected an integer in [1, 65536])\n";
                return 1;
            }
        } else if (arg == "--lr") {
            if (!parseFloatPositive(needVal("--lr"), tcfg.learningRate)) {
                std::cerr << "Invalid --lr (expected a finite float > 0)\n";
                return 1;
            }
        } else if (arg == "--device") {
            if (!parseU32(needVal("--device"), 0u, 64u, tcfg.deviceIndex)) {
                std::cerr << "Invalid --device (expected an integer in [0, 64])\n";
                return 1;
            }
        } else if (arg == "--out") {
            outPath = needVal("--out");
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage();
            return 1;
        }
    }

    if (scfg.outputWidth == 0u || scfg.outputHeight == 0u) {
        if (tcfg.mode == cynkp::Mode::DenoiseNative) {
            scfg.outputWidth = scfg.inputWidth;
            scfg.outputHeight = scfg.inputHeight;
        } else {
            scfg.outputWidth = std::min(scfg.inputWidth * 2u, kMaxResolution);
            scfg.outputHeight = std::min(scfg.inputHeight * 2u, kMaxResolution);
        }
    }
    if (tcfg.mode == cynkp::Mode::DenoiseNative &&
        (scfg.outputWidth != scfg.inputWidth || scfg.outputHeight != scfg.inputHeight)) {
        std::cerr << "Mode denoise requires --out-res equal to --in-res\n";
        return 1;
    }

    std::cout << "[cynkp-train] Generating synthetic 3D sequence: mode=" << cynkp::modeName(tcfg.mode)
              << " preset=" << cynkp::presetName(tcfg.preset)
              << " in=" << scfg.inputWidth << "x" << scfg.inputHeight
              << " out=" << scfg.outputWidth << "x" << scfg.outputHeight
              << " frames=" << scfg.numFrames << " ...\n";

    auto seq = cynkp::generateSyntheticSequence(tcfg.mode, scfg);
    // Held-out validation: other noise seed, later part of the animation.
    const auto valSeq = cynkp::generateSyntheticSequence(tcfg.mode, cynkp::makeValidationSceneConfig(scfg));

    auto res = cynkp::trainNkpModel(tcfg, seq, valSeq);
    if (!res.ok()) {
        std::cerr << "[cynkp-train] Training failed: " << res.status().message << "\n";
        return 1;
    }

    const auto& rep = res.value();
    if (auto st = cynkp::saveModelToFile(rep.model, outPath); !st.ok()) {
        std::cerr << "[cynkp-train] Failed saving model: " << st.message << "\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(3)
              << "\n=== CyNKP Training Report ===\n"
              << "  Backend          : " << rep.usedBackend << "\n"
              << "  Mode / Preset    : " << cynkp::modeName(tcfg.mode) << " / " << cynkp::presetName(tcfg.preset) << "\n"
              << "  Total Steps      : " << rep.totalSteps << "\n"
              << "  KPN Loss         : " << rep.initialLoss << " -> " << rep.finalLoss << "\n"
              << "  Metrics on       : held-out validation sequence (" << valSeq.size() << " frames)\n"
              << "  Analytical PSNR  : " << rep.analyticalMetrics.psnrDb << " dB | SSIM: " << rep.analyticalMetrics.ssim
              << " | Disocc MAE: " << rep.analyticalMetrics.disocclusionMae << "\n"
              << "  CyNKP Neural PSNR: " << rep.neuralMetrics.psnrDb << " dB | SSIM: " << rep.neuralMetrics.ssim
              << " | Disocc MAE: " << rep.neuralMetrics.disocclusionMae << "\n"
              << "  Saved .cynkp     : " << outPath << "\n";
    return 0;
}
