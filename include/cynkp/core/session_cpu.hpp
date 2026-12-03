// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynkp/core/features.hpp"
#include "cynkp/core/kpn.hpp"
#include "cynkp/core/serializer.hpp"
#include "cynkp/core/types.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cynkp {

struct CpuSessionConfig {
    Mode mode = Mode::UpscaleRaster;
    Backend backend = Backend::NeuralCpu; // Analytical or NeuralCpu
    uint32_t outputWidth  = 256;
    uint32_t outputHeight = 256;
    KpnHyperParams hyperParams{};
    bool enableATrous = true;             // Modes 2 & 3: 3-pass edge-stopping A-Trous (step = 1,2,4)
    bool useEmaWeights = true;
    cynnl::CpuPrecisionMode cpuPrecision = cynnl::CpuPrecisionMode::Fp32;
};

// Per-channel data of one frame, produced by the reprojection pass shared by inference
// (processFrame) and training (extractTrainingBatches). Every vector has W*H entries
// (features: W*H*32) at output resolution.
struct KpnTrainingBatch {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<float> features;             // [W*H * 32] (empty when not requested)
    std::vector<KpnPixelContext> contexts;   // [W*H]
    std::vector<Vec3> gtKarisRgb;            // [W*H] (training only)
    std::vector<Vec3> prevGtKarisRgb;        // [W*H] previous GT reprojected along the channel's MV (training only)
    std::vector<float> histLen;              // [W*H] reprojected history length, x (1 - disocclusion)
    std::vector<Vec2>  reprojMoments;        // [W*H] reprojected luminance moments (E[Y], E[Y^2])
    std::vector<float> mvMagPixels;          // [W*H] channel motion magnitude in output pixels
};

// A CPU reference session. Not thread-safe: one session per thread (processFrame already
// parallelises internally). The NkpModel passed to create()/setModel() is borrowed and must
// outlive the session (or the next setModel call).
class CpuNkpSession {
public:
    CpuNkpSession() = default;

    [[nodiscard]] static Result<CpuNkpSession> create(
        const CpuSessionConfig& cfg,
        const NkpModel* model = nullptr);

    // Both refuse a configuration processFrame could not run (NeuralCpu without a model, model
    // of another channel layout) and leave the session unchanged in that case.
    [[nodiscard]] Status setModel(const NkpModel* model);
    [[nodiscard]] Status setBackend(Backend backend);
    void resetHistory() noexcept;

    [[nodiscard]] Status processFrame(const FrameInputs& in, FrameOutputs& out);

    // Training helpers (same reprojection, features and history rule as processFrame):
    //  1. extractTrainingBatches fills the per-channel batches of one frame (features, contexts,
    //     GT and reprojected previous GT);
    //  2. the caller predicts the KPN logits of each channel (training weights);
    //  3. commitTrainingHistory decodes them and advances the session's history exactly as
    //     processFrame would have (reprojected length, alphaEff-driven moments).
    // gtSpecularHdr and outSpecular are used in Modes 2 & 3 only.
    [[nodiscard]] Status extractTrainingBatches(const FrameInputs& in,
                                                std::span<const Vec4> gtPrimaryHdr,
                                                std::span<const Vec4> gtSpecularHdr,
                                                KpnTrainingBatch& outPrimary,
                                                KpnTrainingBatch* outSpecular = nullptr);

    [[nodiscard]] Status commitTrainingHistory(const KpnTrainingBatch& primary,
                                               std::span<const float> logitsPrimary,
                                               const KpnTrainingBatch* specular = nullptr,
                                               std::span<const float> logitsSpecular = {});

    [[nodiscard]] const CpuSessionConfig& config() const noexcept { return cfg_; }

private:
    struct ChannelHistory {
        std::vector<Vec4> colorKaris;  // .rgb = Karis-tonemapped RGB, .w = history length
        std::vector<Vec2> moments;     // .x = E[Y], .y = E[Y^2]
    };

    // Per output pixel geometry shared by both channels (computed once per frame).
    struct PixelGeom {
        Vec2 uv{};
        Vec2 surfMv{};
        Vec2 subpixelPhase{};
        Vec3 normal{};
        uint32_t ix = 0, iy = 0, iIdx = 0;
        float depth = 0.0f;
        float roughness = 0.0f;
        float depthGrad = 0.0f;
        float normalSpatialGrad = 0.0f;
        float surfMvPx = 0.0f;
        float reactive = 0.0f;
    };

    struct ChannelOutput {
        std::vector<Vec4>  nextKaris;
        std::vector<Vec2>  nextMoments;
        std::vector<float> variance;
        std::vector<float> atrousScale;
        std::vector<Vec4>  filtered;       // A-Trous result (Modes 2 & 3)
    };

    [[nodiscard]] Status validateInputs(const FrameInputs& in) const;
    void computeGeometry(const FrameInputs& in);
    void reprojectChannel(const FrameInputs& in, bool isSpecular, bool wantFeatures,
                          std::span<const Vec4> gtHdr, KpnTrainingBatch& out);
    void commitGeometry() noexcept;

    void runATrous3Pass(std::span<const Vec4> src,
                        std::vector<Vec4>& dst,
                        std::span<const float> varianceOut,
                        std::span<const float> strengthScale,
                        bool isSpecular);

    CpuSessionConfig cfg_{};
    const NkpModel* model_ = nullptr;

    bool hasHistory_ = false;
    bool pendingTrainingCommit_ = false;   // extractTrainingBatches done, commit expected
    bool pendingHasSpecular_ = false;
    ChannelHistory histPrimary_{};
    ChannelHistory histSpecular_{};
    std::vector<float> prevDepthOut_;
    std::vector<Vec4>  prevNormalOut_;
    std::vector<Vec4>  prevGtPrimaryKaris_;
    std::vector<Vec4>  prevGtSpecularKaris_;

    // Reusable per-frame buffers (no per-frame allocation once warmed up)
    std::vector<Vec2>  dilatedMv_;
    std::vector<float> closestDepth_;
    FeaturePyramid     pyrPrimary_{};
    FeaturePyramid     pyrSpecular_{};
    std::vector<Vec3>  karisPrimary_;       // Karis-tonemapped input (computed once per frame)
    std::vector<Vec3>  karisSpecular_;
    std::vector<PixelGeom> geom_;
    std::vector<float> curDepthOut_;
    std::vector<Vec4>  curNormalRoughOut_;
    std::vector<float> disoccPrimary_;
    std::vector<float> disoccSpecular_;
    KpnTrainingBatch   framePrimary_{};
    KpnTrainingBatch   frameSpecular_{};
    std::vector<float> logitsPrimary_;
    std::vector<float> logitsSpecular_;
    ChannelOutput      outPrimary_{};
    ChannelOutput      outSpecular_{};
    std::vector<Vec4>  atrousScratch_;

    // CyNNL >= 0.3 allocation-free inference scratch (created on first neural frame,
    // reset by setModel)
    cynnl::CpuInferWorkspace inferWsPrimary_{};
    cynnl::CpuInferWorkspace inferWsSpecular_{};
};

} // namespace cynkp
