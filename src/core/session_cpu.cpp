// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/core/session_cpu.hpp"
#include "cynkp/core/math.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cynkp {

namespace {

inline float computeDisocclusion(float curDepth, Vec3 curNormal,
                                 float prevDepth, Vec3 prevNormal,
                                 bool inBounds, float& outDepthDisocc, float& outNormDisocc) noexcept {
    if (!inBounds) {
        outDepthDisocc = 4.0f;
        outNormDisocc = 1.0f;
        return 1.0f;
    }
    const float relDepth = std::fabs(curDepth - prevDepth) / (0.05f * std::max(curDepth, 0.1f) + 0.02f);
    const float ndot = std::clamp(dot(normalize(curNormal), normalize(prevNormal)), 0.0f, 1.0f);
    outDepthDisocc = std::clamp(relDepth, 0.0f, 4.0f);
    outNormDisocc = 1.0f - ndot;

    const float dFail = std::clamp((relDepth - 0.8f) * 0.8f, 0.0f, 1.0f);
    const float nFail = std::clamp((outNormDisocc - 0.12f) * 3.5f, 0.0f, 1.0f);
    return std::clamp(std::max(dFail, nFail), 0.0f, 1.0f);
}

// Depth- and normal-aware wide (step=2, 5x5 sparse) Karis RGB average for Modes 2/3
Vec3 computeWideEdgeAwareKaris(std::span<const Vec3> karisImg,
                               std::span<const float> depthImg,
                               std::span<const Vec4> normalRoughImg,
                               uint32_t w, uint32_t h,
                               int32_t cx, int32_t cy,
                               float centerDepth, Vec3 centerNormal, float centerRough,
                               Vec3 fallbackRgb) noexcept {
    const int32_t iw = static_cast<int32_t>(w);
    const int32_t ih = static_cast<int32_t>(h);
    const float sigmaZ = 0.08f * std::max(centerDepth, 0.1f) + 0.02f;
    const float normalExp = (centerRough < 0.25f) ? 64.0f : 24.0f;

    Vec3 sum{0.0f};
    float wSum = 0.0f;
    static constexpr float kGauss3[3] = {0.25f, 0.5f, 0.25f};

    for (int32_t dy = -1; dy <= 1; ++dy) {
        const int32_t ny = std::clamp(cy + dy * 2, 0, ih - 1);
        for (int32_t dx = -1; dx <= 1; ++dx) {
            const int32_t nx = std::clamp(cx + dx * 2, 0, iw - 1);
            const size_t nIdx = static_cast<size_t>(ny) * w + static_cast<size_t>(nx);
            const float nz = depthImg[nIdx];
            const Vec4 nr = normalRoughImg[nIdx];
            const float wz = std::exp(-std::fabs(centerDepth - nz) / sigmaZ);
            const float wn = std::pow(std::max(0.0f, dot(centerNormal, normalize(nr.xyz()))), normalExp);
            const float wr = std::exp(-std::fabs(centerRough - nr.w) * 4.0f);
            const float wt = kGauss3[dy + 1] * kGauss3[dx + 1] * wz * wn * wr;
            sum += karisImg[nIdx] * wt;
            wSum += wt;
        }
    }
    return (wSum > 1e-5f) ? (sum / wSum) : fallbackRgb;
}

// 3x3 Karis neighborhood, YCoCg mean/std, and clamped high-pass detail or wide blend target
void gatherNeighborhoodAndContext(
    std::span<const Vec3> karisImg,
    std::span<const float> depthImg,
    std::span<const Vec4> normalRoughImg,
    const FeaturePyramid& pyr,
    uint32_t inW, uint32_t inH,
    int32_t ix, int32_t iy,
    float curDepth, Vec3 curNormal, float curRough,
    Vec3 histKarisRgb, float histValid,
    bool useWideBlend,
    KpnPixelContext& outCtx) noexcept
{
    const int32_t iw = static_cast<int32_t>(inW);
    const int32_t ih = static_cast<int32_t>(inH);

    Vec3 sumYcc{0.0f};
    Vec3 sumYcc2{0.0f};
    Vec3 sumRgb{0.0f};
    Vec3 minRgb{1e9f};
    Vec3 maxRgb{-1e9f};

    uint32_t tap = 0u;
    for (int32_t dy = -1; dy <= 1; ++dy) {
        const int32_t ny = std::clamp(iy + dy, 0, ih - 1);
        for (int32_t dx = -1; dx <= 1; ++dx) {
            const int32_t nx = std::clamp(ix + dx, 0, iw - 1);
            const Vec3 kRgb = karisImg[static_cast<size_t>(ny) * inW + static_cast<size_t>(nx)];
            outCtx.neighbors[tap++] = kRgb;

            sumRgb += kRgb;
            minRgb = minVec(minRgb, kRgb);
            maxRgb = maxVec(maxRgb, kRgb);

            const Vec3 ycc = rgbToYCoCg(kRgb);
            sumYcc += ycc;
            sumYcc2 += ycc * ycc;
        }
    }

    const float inv9 = 1.0f / 9.0f;
    const Vec3 meanYcc = sumYcc * inv9;
    const Vec3 varYcc{
        std::max(0.0f, sumYcc2.x * inv9 - meanYcc.x * meanYcc.x),
        std::max(0.0f, sumYcc2.y * inv9 - meanYcc.y * meanYcc.y),
        std::max(0.0f, sumYcc2.z * inv9 - meanYcc.z * meanYcc.z)
    };

    outCtx.histRgb = histKarisRgb;
    outCtx.boxMeanYCoCg = meanYcc;
    outCtx.boxStdYCoCg = {
        std::max(std::sqrt(varYcc.x), 1e-3f),
        std::max(std::sqrt(varYcc.y), 1e-3f),
        std::max(std::sqrt(varYcc.z), 1e-3f)
    };
    outCtx.histValid = histValid;

    if (useWideBlend) {
        const uint32_t x1 = std::min(pyr.width1 - 1u, static_cast<uint32_t>(ix) / 2u);
        const uint32_t y1 = std::min(pyr.height1 - 1u, static_cast<uint32_t>(iy) / 2u);
        const Vec3 fallbackRgb = yCoCgToRgb(pyr.level1Stats[static_cast<size_t>(y1) * pyr.width1 + x1].xyz());
        outCtx.wideOrDetail = computeWideEdgeAwareKaris(
            karisImg, depthImg, normalRoughImg, inW, inH, ix, iy,
            curDepth, curNormal, curRough, fallbackRgb);
    } else {
        const Vec3 meanRgb = sumRgb * inv9;
        const Vec3 detail = outCtx.neighbors[4] - meanRgb;
        const Vec3 range = (maxRgb - minRgb) * 0.25f;
        outCtx.wideOrDetail = clampVec(detail, range * -1.0f, range);
    }
}

// The single history update rule of CyNKP (CPU inference, CPU training; mirrored by the GPU in
// cynkp_kpn.slang): the pre-A-Trous output becomes the new history colour, the reprojected
// length grows by one, the luminance moments of the noisy input centre are blended with the
// reprojected ones by the effective history weight, and the A-Trous variance guide is the
// spatial variance while the history is young.
struct HistoryUpdate {
    Vec4 karis;
    Vec2 moments;
    float variance;
};

inline HistoryUpdate computeHistoryUpdate(Vec3 outKaris, float alphaEff, float reprojHistLen,
                                          Vec2 reprojMoments, const KpnPixelContext& ctx) noexcept {
    HistoryUpdate u{};
    const float newLen = std::min(reprojHistLen + 1.0f, kHistoryMaxLen);
    u.karis = Vec4{outKaris, newLen};
    const float curLum = luminance(ctx.neighbors[4]);
    u.moments = Vec2{
        reprojMoments.x * alphaEff + curLum * (1.0f - alphaEff),
        reprojMoments.y * alphaEff + (curLum * curLum) * (1.0f - alphaEff)
    };
    const float spatialVar = ctx.boxStdYCoCg.x * ctx.boxStdYCoCg.x;
    const float tempVar = std::max(0.0f, u.moments.y - u.moments.x * u.moments.x);
    u.variance = (newLen < kHistoryMinTemporalLen) ? spatialVar : tempVar;
    return u;
}

inline float neuralATrousScale(float extraParam, bool isSpecular) noexcept {
    return isSpecular ? (0.25f + 0.85f * extraParam) : (0.35f + 0.90f * extraParam);
}

// Analytical Mode 1 (TAAU Catmull-Rom + YCoCg Variance Clipping)
Vec3 evalAnalyticalTaau(const KpnPixelContext& ctx, float mvMagPx, float reactive,
                        float& outAlpha) noexcept {
    // 3x3 tent-like spatial kernel biased toward center
    static constexpr std::array<float, 9> kTent = {
        0.0625f, 0.125f, 0.0625f,
        0.125f,  0.25f,  0.125f,
        0.0625f, 0.125f, 0.0625f
    };
    Vec3 spatial{0.0f};
    for (uint32_t j = 0u; j < 9u; ++j) {
        spatial += ctx.neighbors[j] * kTent[j];
    }

    // Hard YCoCg variance clipping (gamma = 1.25)
    const Vec3 hYcc = rgbToYCoCg(ctx.histRgb);
    const Vec3 halfExt = ctx.boxStdYCoCg * 1.25f;
    const Vec3 clampedYcc = clampVec(hYcc, ctx.boxMeanYCoCg - halfExt, ctx.boxMeanYCoCg + halfExt);
    const Vec3 clampedRgb = yCoCgToRgb(clampedYcc);

    const float motionAtten = std::exp(-mvMagPx * 0.12f);
    const float alpha = ctx.histValid * std::clamp(0.86f * (1.0f - reactive) * motionAtten, 0.0f, 0.88f);
    outAlpha = alpha;
    const Vec3 blended = spatial * (1.0f - alpha) + clampedRgb * alpha;
    return blended + ctx.wideOrDetail * 0.15f;
}

// Analytical Modes 2 & 3 (SVGF Temporal Accumulation)
Vec3 evalAnalyticalSvgf(const KpnPixelContext& ctx, float histLen, float mvMagPx,
                        bool isSpecular, float& outAlpha) noexcept {
    // Edge-aware initial spatial blend when history is short
    const Vec3 curSpatial = ctx.neighbors[4] * 0.5f + ctx.wideOrDetail * 0.5f;

    // Gentle YCoCg clamp to curb extreme ghosting while keeping temporal convergence
    const float gamma = isSpecular ? 2.0f : 2.5f;
    const Vec3 hYcc = rgbToYCoCg(ctx.histRgb);
    const Vec3 halfExt = ctx.boxStdYCoCg * gamma + Vec3{0.04f};
    const Vec3 clampedRgb = yCoCgToRgb(clampVec(hYcc, ctx.boxMeanYCoCg - halfExt, ctx.boxMeanYCoCg + halfExt));

    const float maxAlpha = isSpecular ? 0.85f : 0.90f;
    const float targetAlpha = std::min(maxAlpha, histLen / (histLen + 1.0f));
    const float motionAtten = std::exp(-mvMagPx * (isSpecular ? 0.10f : 0.05f));
    const float alpha = ctx.histValid * targetAlpha * motionAtten;
    outAlpha = alpha;
    return curSpatial * (1.0f - alpha) + clampedRgb * alpha;
}

} // namespace

Result<CpuNkpSession> CpuNkpSession::create(const CpuSessionConfig& cfg, const NkpModel* model) {
    if (cfg.outputWidth == 0u || cfg.outputHeight == 0u) {
        return Status::error(StatusCode::InvalidArgument, "Output resolution must be > 0");
    }
    if (cfg.backend != Backend::Analytical && cfg.backend != Backend::NeuralCpu) {
        return Status::error(StatusCode::InvalidArgument, "CpuNkpSession supports the Analytical and NeuralCpu backends only");
    }
    if (cfg.backend == Backend::NeuralCpu && model == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "NeuralCpu backend requires a non-null NkpModel");
    }
    if (model != nullptr) {
        if (auto st = validateModelForMode(*model, cfg.mode); !st.ok()) return st;
    }

    CpuNkpSession sess{};
    sess.cfg_ = cfg;
    sess.cfg_.hyperParams.useWideBlend = modeHasSeparateSpecular(cfg.mode);
    sess.model_ = model;

    const size_t nOut = static_cast<size_t>(cfg.outputWidth) * cfg.outputHeight;
    sess.histPrimary_.colorKaris.assign(nOut, Vec4{0.0f, 0.0f, 0.0f, 0.0f});
    sess.histPrimary_.moments.assign(nOut, Vec2{0.0f, 0.0f});
    sess.histSpecular_.colorKaris.assign(nOut, Vec4{0.0f, 0.0f, 0.0f, 0.0f});
    sess.histSpecular_.moments.assign(nOut, Vec2{0.0f, 0.0f});
    sess.prevDepthOut_.assign(nOut, 100.0f);
    sess.prevNormalOut_.assign(nOut, Vec4{0.0f, 0.0f, 1.0f, 0.5f});
    sess.prevGtPrimaryKaris_.assign(nOut, Vec4{0.0f, 0.0f, 0.0f, 1.0f});
    sess.prevGtSpecularKaris_.assign(nOut, Vec4{0.0f, 0.0f, 0.0f, 1.0f});
    sess.hasHistory_ = false;
    return sess;
}

Status CpuNkpSession::setModel(const NkpModel* model) {
    if (model == nullptr && cfg_.backend == Backend::NeuralCpu) {
        return Status::error(StatusCode::InvalidArgument, "setModel(nullptr) on a NeuralCpu session");
    }
    if (model != nullptr) {
        if (auto st = validateModelForMode(*model, cfg_.mode); !st.ok()) return st;
    }
    model_ = model;
    // The inference workspaces are sized for the previous model's networks.
    inferWsPrimary_ = cynnl::CpuInferWorkspace{};
    inferWsSpecular_ = cynnl::CpuInferWorkspace{};
    return Status::success();
}

Status CpuNkpSession::setBackend(Backend backend) {
    if (backend != Backend::Analytical && backend != Backend::NeuralCpu) {
        return Status::error(StatusCode::InvalidArgument, "CpuNkpSession supports the Analytical and NeuralCpu backends only");
    }
    if (backend == Backend::NeuralCpu && model_ == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "NeuralCpu backend requires a model (call setModel first)");
    }
    cfg_.backend = backend;
    return Status::success();
}

void CpuNkpSession::resetHistory() noexcept {
    hasHistory_ = false;
    pendingTrainingCommit_ = false;
    std::fill(histPrimary_.colorKaris.begin(), histPrimary_.colorKaris.end(), Vec4{0.0f, 0.0f, 0.0f, 0.0f});
    std::fill(histPrimary_.moments.begin(), histPrimary_.moments.end(), Vec2{0.0f, 0.0f});
    std::fill(histSpecular_.colorKaris.begin(), histSpecular_.colorKaris.end(), Vec4{0.0f, 0.0f, 0.0f, 0.0f});
    std::fill(histSpecular_.moments.begin(), histSpecular_.moments.end(), Vec2{0.0f, 0.0f});
}

Status CpuNkpSession::validateInputs(const FrameInputs& in) const {
    if (in.inputWidth == 0u || in.inputHeight == 0u) {
        return Status::error(StatusCode::InvalidArgument, "Input resolution must be > 0");
    }
    const size_t nIn = static_cast<size_t>(in.inputWidth) * in.inputHeight;
    const size_t nOut = static_cast<size_t>(cfg_.outputWidth) * cfg_.outputHeight;
    const bool isPtMode = modeHasSeparateSpecular(cfg_.mode);
    const std::span<const Vec4> primaryIn = isPtMode ? in.diffuseDemod : in.colorHdr;
    if (primaryIn.size() < nIn || in.depth.size() < nIn ||
        in.normalRough.size() < nIn || in.motionVectors.size() < nIn) {
        return Status::error(StatusCode::InvalidArgument, "Input buffer size mismatch");
    }
    if (!in.reactiveMask.empty() && in.reactiveMask.size() < nIn) {
        return Status::error(StatusCode::InvalidArgument, "Reactive mask is smaller than the input resolution");
    }
    if (isPtMode && in.specularDemod.size() < nIn) {
        return Status::error(StatusCode::InvalidArgument, "Specular demodulated buffer missing for PT mode");
    }
    const auto tooSmall = [nOut](std::span<const Vec4> s) { return !s.empty() && s.size() < nOut; };
    if (isPtMode && (tooSmall(in.diffuseAlbedoOut) || tooSmall(in.specularAlbedoOut) || tooSmall(in.emissiveOut))) {
        return Status::error(StatusCode::InvalidArgument, "Albedo / emissive buffers must be empty or cover the output resolution");
    }
    return Status::success();
}

void CpuNkpSession::computeGeometry(const FrameInputs& in) {
    const uint32_t inW = in.inputWidth;
    const uint32_t inH = in.inputHeight;
    const uint32_t outW = cfg_.outputWidth;
    const uint32_t outH = cfg_.outputHeight;
    const size_t nIn = static_cast<size_t>(inW) * inH;
    const size_t nOut = static_cast<size_t>(outW) * outH;

    // Closest-depth 3x3 motion vector dilation
    dilatedMv_.resize(nIn);
    closestDepth_.resize(nIn);
    dilateMotionVectors(in.depth, in.motionVectors, inW, inH, dilatedMv_, closestDepth_);

    geom_.resize(nOut);
    curDepthOut_.resize(nOut);
    curNormalRoughOut_.resize(nOut);

    const int32_t iw = static_cast<int32_t>(inW);
    const int32_t ih = static_cast<int32_t>(inH);
    cynnl::parallelFor(outH, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t oy = yBegin; oy < yEnd; ++oy) {
            for (uint32_t ox = 0u; ox < outW; ++ox) {
                const size_t oIdx = static_cast<size_t>(oy) * outW + ox;
                PixelGeom g{};
                g.uv = Vec2{
                    (static_cast<float>(ox) + 0.5f) / static_cast<float>(outW),
                    (static_cast<float>(oy) + 0.5f) / static_cast<float>(outH)
                };

                // Jitter-compensated input pixel
                const float srcXf = g.uv.x * static_cast<float>(inW) - 0.5f - in.jitterPixels.x;
                const float srcYf = g.uv.y * static_cast<float>(inH) - 0.5f - in.jitterPixels.y;
                const int32_t ix = std::clamp(static_cast<int32_t>(std::floor(srcXf + 0.5f)), 0, iw - 1);
                const int32_t iy = std::clamp(static_cast<int32_t>(std::floor(srcYf + 0.5f)), 0, ih - 1);
                g.ix = static_cast<uint32_t>(ix);
                g.iy = static_cast<uint32_t>(iy);
                g.iIdx = static_cast<uint32_t>(static_cast<size_t>(iy) * inW + static_cast<size_t>(ix));
                const size_t iIdx = g.iIdx;
                g.subpixelPhase = Vec2{
                    std::clamp(srcXf - static_cast<float>(ix) + 0.5f, 0.0f, 1.0f),
                    std::clamp(srcYf - static_cast<float>(iy) + 0.5f, 0.0f, 1.0f)
                };

                g.depth = in.depth[iIdx];
                const Vec4 curNR = in.normalRough[iIdx];
                g.normal = normalize(curNR.xyz());
                g.roughness = curNR.w;

                // Spatial depth & normal gradients at input resolution
                const int32_t ixm = std::max(0, ix - 1), ixp = std::min(iw - 1, ix + 1);
                const int32_t iym = std::max(0, iy - 1), iyp = std::min(ih - 1, iy + 1);
                g.depthGrad = std::fabs(in.depth[static_cast<size_t>(iy) * inW + ixp] - in.depth[static_cast<size_t>(iy) * inW + ixm]) +
                              std::fabs(in.depth[static_cast<size_t>(iyp) * inW + ix] - in.depth[static_cast<size_t>(iym) * inW + ix]);
                const Vec3 nAvg = normalize(
                    in.normalRough[static_cast<size_t>(iy) * inW + ixm].xyz() +
                    in.normalRough[static_cast<size_t>(iy) * inW + ixp].xyz() +
                    in.normalRough[static_cast<size_t>(iym) * inW + ix].xyz() +
                    in.normalRough[static_cast<size_t>(iyp) * inW + ix].xyz());
                g.normalSpatialGrad = 1.0f - std::clamp(dot(g.normal, nAvg), 0.0f, 1.0f);

                g.surfMv = dilatedMv_[iIdx];
                g.surfMvPx = std::sqrt(
                    (g.surfMv.x * static_cast<float>(outW)) * (g.surfMv.x * static_cast<float>(outW)) +
                    (g.surfMv.y * static_cast<float>(outH)) * (g.surfMv.y * static_cast<float>(outH)));
                g.reactive = in.reactiveMask.empty() ? 0.0f : in.reactiveMask[iIdx];

                curDepthOut_[oIdx] = g.depth;
                curNormalRoughOut_[oIdx] = Vec4{g.normal, g.roughness};
                geom_[oIdx] = g;
            }
        }
    }, 16u);
}

// Temporal reprojection + 3x3 context (+ 32 features, + GT pair when training) of one channel.
// The single implementation behind processFrame and extractTrainingBatches.
void CpuNkpSession::reprojectChannel(const FrameInputs& in, bool isSpecular, bool wantFeatures,
                                     std::span<const Vec4> gtHdr, KpnTrainingBatch& out) {
    const uint32_t inW = in.inputWidth;
    const uint32_t inH = in.inputHeight;
    const uint32_t outW = cfg_.outputWidth;
    const uint32_t outH = cfg_.outputHeight;
    const size_t nIn = static_cast<size_t>(inW) * inH;
    const size_t nOut = static_cast<size_t>(outW) * outH;
    const bool isPtMode = modeHasSeparateSpecular(cfg_.mode);
    const bool withGt = !gtHdr.empty();

    const std::span<const Vec4> chanIn = isSpecular ? in.specularDemod : (isPtMode ? in.diffuseDemod : in.colorHdr);
    FeaturePyramid& pyr = isSpecular ? pyrSpecular_ : pyrPrimary_;
    std::vector<Vec3>& karis = isSpecular ? karisSpecular_ : karisPrimary_;
    const ChannelHistory& hist = isSpecular ? histSpecular_ : histPrimary_;
    std::vector<Vec4>& prevGt = isSpecular ? prevGtSpecularKaris_ : prevGtPrimaryKaris_;
    std::vector<float>& disoccOut = isSpecular ? disoccSpecular_ : disoccPrimary_;

    // 3-level spatial feature pyramid + Karis image of the channel
    buildFeaturePyramid(chanIn, inW, inH, pyr);
    karis.resize(nIn);
    cynnl::parallelFor(static_cast<uint32_t>(nIn), [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) karis[i] = karisTonemap(chanIn[i].xyz());
    }, 4096u);

    out.width = outW;
    out.height = outH;
    out.features.resize(wantFeatures ? nOut * kKpnInputDim : 0u);
    out.contexts.resize(nOut);
    out.gtKarisRgb.resize(withGt ? nOut : 0u);
    out.prevGtKarisRgb.resize(withGt ? nOut : 0u);
    out.histLen.resize(nOut);
    out.reprojMoments.resize(nOut);
    out.mvMagPixels.resize(nOut);
    disoccOut.resize(nOut);

    cynnl::parallelFor(outH, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t oy = yBegin; oy < yEnd; ++oy) {
            for (uint32_t ox = 0u; ox < outW; ++ox) {
                const size_t oIdx = static_cast<size_t>(oy) * outW + ox;
                const PixelGeom& g = geom_[oIdx];
                const size_t iIdx = g.iIdx;

                // Surface MV (Mode 1 & diffuse) or virtual specular hit-distance MV
                const float hitDist = isSpecular ? in.specularDemod[iIdx].w : 0.0f;
                Vec2 mv = g.surfMv;
                float mvPx = g.surfMvPx;
                if (isSpecular) {
                    if (in.hasCameraMatrices) {
                        mv = computeVirtualSpecularMv(g.uv, g.surfMv, g.depth, g.normal, g.roughness, hitDist,
                                                      in.camera, in.prevCamera);
                    }
                    mvPx = std::sqrt(
                        (mv.x * static_cast<float>(outW)) * (mv.x * static_cast<float>(outW)) +
                        (mv.y * static_cast<float>(outH)) * (mv.y * static_cast<float>(outH)));
                }
                const Vec2 prevUv = g.uv + mv;
                const bool inBounds = hasHistory_ &&
                    prevUv.x >= 0.0f && prevUv.x <= 1.0f &&
                    prevUv.y >= 0.0f && prevUv.y <= 1.0f;

                float depthDisocc = 4.0f, normDisocc = 1.0f;
                Vec3 histRgb = karis[iIdx];
                float hLen = 0.0f;
                float disocc = 1.0f;
                const float lum0 = luminance(histRgb);
                Vec2 prevMom{lum0, lum0 * lum0};
                Vec3 curGt{};
                Vec3 prevGtRgb{};
                if (withGt) {
                    curGt = karisTonemap(gtHdr[oIdx].xyz());
                    prevGtRgb = curGt;
                }

                if (inBounds) {
                    const float pz = sampleBilinearScalar(prevDepthOut_, outW, outH, prevUv);
                    const Vec3 pn = sampleBilinearRgb(prevNormalOut_, outW, outH, prevUv);
                    disocc = computeDisocclusion(g.depth, g.normal, pz, pn, true, depthDisocc, normDisocc);

                    histRgb = maxVec(sampleCatmullRom5Tap(hist.colorKaris, outW, outH, prevUv), Vec3{0.0f});
                    if (withGt) {
                        prevGtRgb = maxVec(sampleBilinearRgb(prevGt, outW, outH, prevUv), Vec3{0.0f});
                    }
                    const uint32_t px = std::min(outW - 1u, static_cast<uint32_t>(std::clamp(prevUv.x * outW, 0.0f, static_cast<float>(outW - 1u))));
                    const uint32_t py = std::min(outH - 1u, static_cast<uint32_t>(std::clamp(prevUv.y * outH, 0.0f, static_cast<float>(outH - 1u))));
                    const size_t pIdx = static_cast<size_t>(py) * outW + px;
                    hLen = hist.colorKaris[pIdx].w * (1.0f - disocc);
                    prevMom = hist.moments[pIdx];
                }
                const float histValid = inBounds ? std::clamp(1.0f - disocc, 0.0f, 1.0f) : 0.0f;

                disoccOut[oIdx] = disocc;
                out.histLen[oIdx] = hLen;
                out.reprojMoments[oIdx] = prevMom;
                out.mvMagPixels[oIdx] = mvPx;
                if (withGt) {
                    out.gtKarisRgb[oIdx] = curGt;
                    out.prevGtKarisRgb[oIdx] = prevGtRgb;
                }

                gatherNeighborhoodAndContext(
                    karis, in.depth, in.normalRough, pyr,
                    inW, inH, static_cast<int32_t>(g.ix), static_cast<int32_t>(g.iy),
                    g.depth, g.normal, g.roughness,
                    histRgb, histValid, cfg_.hyperParams.useWideBlend,
                    out.contexts[oIdx]);

                if (wantFeatures) {
                    const uint32_t x1 = std::min(pyr.width1 - 1u, g.ix / 2u);
                    const uint32_t y1 = std::min(pyr.height1 - 1u, g.iy / 2u);
                    const uint32_t x2 = std::min(pyr.width2 - 1u, g.ix / 4u);
                    const uint32_t y2 = std::min(pyr.height2 - 1u, g.iy / 4u);

                    PixelFeatureInputs pfi{};
                    pfi.lvl0Center = pyr.level0Center[iIdx];
                    pfi.lvl0Stats  = pyr.level0Stats[iIdx];
                    pfi.lvl1Stats  = pyr.level1Stats[static_cast<size_t>(y1) * pyr.width1 + x1];
                    pfi.lvl2Stats  = pyr.level2Stats[static_cast<size_t>(y2) * pyr.width2 + x2];
                    pfi.histYCoCg  = rgbToYCoCg(histRgb);
                    pfi.histLenNorm = std::min(hLen / kHistoryLenNorm, 1.0f);
                    pfi.depth = g.depth;
                    pfi.depthGrad = g.depthGrad;
                    pfi.depthDisocc = depthDisocc;
                    pfi.normalSpatialGrad = g.normalSpatialGrad;
                    pfi.normalDisocc = normDisocc;
                    pfi.roughness = isPtMode ? g.roughness : 0.0f;
                    pfi.mvMagPixels = mvPx;
                    pfi.auxChannel = isSpecular ? std::log1p(std::max(0.0f, hitDist)) * 0.2f
                                                : (isPtMode ? 0.0f : g.reactive);
                    pfi.subpixelPhase = g.subpixelPhase;
                    pfi.temporalStd = std::sqrt(std::max(0.0f, prevMom.y - prevMom.x * prevMom.x));

                    extractKpnFeatures32(pfi, std::span<float, kKpnInputDim>(
                        out.features.data() + oIdx * kKpnInputDim, kKpnInputDim));
                }
            }
        }
    }, 16u);

    // Training: this frame's GT becomes the next frame's temporal reference.
    if (withGt) {
        cynnl::parallelFor(static_cast<uint32_t>(nOut), [&](uint32_t b, uint32_t e, uint32_t) {
            for (uint32_t i = b; i < e; ++i) prevGt[i] = Vec4{out.gtKarisRgb[i], 1.0f};
        }, 4096u);
    }
}

void CpuNkpSession::commitGeometry() noexcept {
    std::swap(prevDepthOut_, curDepthOut_);
    std::swap(prevNormalOut_, curNormalRoughOut_);
    hasHistory_ = true;
}

void CpuNkpSession::runATrous3Pass(std::span<const Vec4> src,
                                   std::vector<Vec4>& dst,
                                   std::span<const float> varianceOut,
                                   std::span<const float> strengthScale,
                                   bool isSpecular) {
    const uint32_t w = cfg_.outputWidth;
    const uint32_t h = cfg_.outputHeight;
    const int32_t iw = static_cast<int32_t>(w);
    const int32_t ih = static_cast<int32_t>(h);
    const std::span<const float> depthOut = curDepthOut_;
    const std::span<const Vec4> normalRoughOut = curNormalRoughOut_;

    dst.resize(src.size());
    atrousScratch_.resize(src.size());
    static constexpr float kKernel[3] = {1.0f / 4.0f, 1.0f / 2.0f, 1.0f / 4.0f};
    const float sigmaLumaBase = isSpecular ? 0.35f : 0.45f;

    auto runPass = [&](std::span<const Vec4> ping, std::span<Vec4> pong, int32_t step) {
        cynnl::parallelFor(h, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
            for (uint32_t y = yBegin; y < yEnd; ++y) {
                for (uint32_t x = 0u; x < w; ++x) {
                    const size_t cIdx = static_cast<size_t>(y) * w + x;
                    const Vec4 center = ping[cIdx];
                    const float cz = depthOut[cIdx];
                    const Vec4 cnr = normalRoughOut[cIdx];
                    const Vec3 cn = normalize(cnr.xyz());
                    const float cr = cnr.w;
                    const float cLum = luminance(center.xyz());
                    const float cVar = std::sqrt(std::max(0.0f, varianceOut[cIdx]));
                    const float scale = strengthScale.empty() ? 1.0f : std::clamp(strengthScale[cIdx], 0.1f, 1.5f);

                    const float phiZ = (0.04f * std::max(cz, 0.1f) + 0.015f);
                    const float phiL = (sigmaLumaBase * cVar + 0.03f) * scale;
                    const float normPow = isSpecular ? (16.0f + 96.0f * (1.0f - cr)) : 24.0f;

                    Vec3 sum = center.xyz();
                    float wSum = 1.0f;

                    for (int32_t dy = -1; dy <= 1; ++dy) {
                        const int32_t ny = std::clamp(static_cast<int32_t>(y) + dy * step, 0, ih - 1);
                        for (int32_t dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            const int32_t nx = std::clamp(static_cast<int32_t>(x) + dx * step, 0, iw - 1);
                            const size_t nIdx = static_cast<size_t>(ny) * w + static_cast<size_t>(nx);

                            const Vec4 nbr = ping[nIdx];
                            const float nz = depthOut[nIdx];
                            const Vec4 nnr = normalRoughOut[nIdx];

                            const float wz = std::exp(-std::fabs(cz - nz) / phiZ);
                            const float wn = std::pow(std::max(0.0f, dot(cn, normalize(nnr.xyz()))), normPow);
                            const float wr = std::exp(-std::fabs(cr - nnr.w) * 6.0f);
                            const float wl = std::exp(-std::fabs(cLum - luminance(nbr.xyz())) / std::max(phiL, 1e-4f));
                            const float wt = kKernel[dy + 1] * kKernel[dx + 1] * wz * wn * wr * wl * scale;

                            sum += nbr.xyz() * wt;
                            wSum += wt;
                        }
                    }

                    pong[cIdx] = Vec4{sum / std::max(wSum, 1e-6f), center.w};
                }
            }
        }, 32u);
    };

    // step 1: src -> dst, step 2: dst -> scratch, step 4: scratch -> dst
    runPass(src, dst, 1);
    runPass(dst, atrousScratch_, 2);
    runPass(atrousScratch_, dst, 4);
}

Status CpuNkpSession::processFrame(const FrameInputs& in, FrameOutputs& out) {
    if (auto st = validateInputs(in); !st.ok()) return st;
    if (cfg_.backend == Backend::NeuralCpu && model_ == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "NeuralCpu backend without a model");
    }
    if (in.resetHistory) {
        resetHistory();
    }
    pendingTrainingCommit_ = false;

    const uint32_t outW = cfg_.outputWidth;
    const uint32_t outH = cfg_.outputHeight;
    const size_t nOut = static_cast<size_t>(outW) * outH;
    const bool isPtMode = modeHasSeparateSpecular(cfg_.mode);
    const bool neural = (cfg_.backend == Backend::NeuralCpu);

    // 1-3. Geometry, pyramids, temporal reprojection and features
    computeGeometry(in);
    reprojectChannel(in, false, neural, {}, framePrimary_);
    if (isPtMode) {
        reprojectChannel(in, true, neural, {}, frameSpecular_);
    }

    // 4. Predict KPN logits (Neural)
    if (neural) {
        // Workspaces cap their scratch at kInferChunk samples (larger frames run in chunks).
        constexpr uint32_t kInferChunk = 65536u;
        const uint32_t wsBatch = std::min<uint32_t>(static_cast<uint32_t>(nOut), kInferChunk);
        auto ensureWs = [&](cynnl::CpuInferWorkspace& ws, const cynnl::CpuNetwork& net) -> Status {
            if (ws.valid()) return Status::success();
            auto r = cynnl::CpuInferWorkspace::create(net, wsBatch);
            if (!r.ok()) return r.status();
            ws = std::move(r.value());
            return Status::success();
        };
        logitsPrimary_.resize(nOut * kKpnOutputDim);
        if (auto st = ensureWs(inferWsPrimary_, model_->primaryNet); !st.ok()) return st;
        if (auto st = model_->primaryNet.infer(framePrimary_.features, logitsPrimary_, static_cast<uint32_t>(nOut),
                                               inferWsPrimary_, cfg_.useEmaWeights, 0u, cfg_.cpuPrecision);
            !st.ok()) {
            return st;
        }
        if (isPtMode) {
            logitsSpecular_.resize(nOut * kKpnOutputDim);
            const auto& spNet = model_->specularNet.has_value() ? *model_->specularNet : model_->primaryNet;
            if (auto st = ensureWs(inferWsSpecular_, spNet); !st.ok()) return st;
            if (auto st = spNet.infer(frameSpecular_.features, logitsSpecular_, static_cast<uint32_t>(nOut),
                                      inferWsSpecular_, cfg_.useEmaWeights, 0u, cfg_.cpuPrecision);
                !st.ok()) {
                return st;
            }
        }
    }

    auto prepareOut = [&](ChannelOutput& co) {
        co.nextKaris.resize(nOut);
        co.nextMoments.resize(nOut);
        co.variance.resize(nOut);
        co.atrousScale.resize(isPtMode ? nOut : 0u);
    };
    prepareOut(outPrimary_);
    if (isPtMode) prepareOut(outSpecular_);

    out.outputWidth = outW;
    out.outputHeight = outH;
    out.colorHdr.resize(nOut);
    out.debugAux.resize(nOut);
    if (isPtMode) {
        out.denoisedDiff.resize(nOut);
        out.denoisedSpec.resize(nOut);
    }

    cynnl::parallelFor(static_cast<uint32_t>(nOut), [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t p = begin; p < end; ++p) {
            const KpnPixelContext& ctxP = framePrimary_.contexts[p];
            float alphaP = 0.0f;
            float extraP = 0.0f;
            Vec3 outPrimKaris{};

            if (neural) {
                const auto z = std::span<const float, kKpnOutputDim>(
                    logitsPrimary_.data() + static_cast<size_t>(p) * kKpnOutputDim, kKpnOutputDim);
                const KpnDecodedParams dec = evalKpnForward(z, ctxP, cfg_.hyperParams);
                outPrimKaris = maxVec(dec.outputRgb, Vec3{0.0f});
                alphaP = dec.alphaEff;
                extraP = dec.extraParam;
                if (isPtMode) outPrimary_.atrousScale[p] = neuralATrousScale(dec.extraParam, false);
            } else if (isPtMode) {
                outPrimKaris = maxVec(evalAnalyticalSvgf(ctxP, framePrimary_.histLen[p], framePrimary_.mvMagPixels[p], false, alphaP), Vec3{0.0f});
                extraP = 0.5f;
                outPrimary_.atrousScale[p] = 1.0f;
            } else {
                outPrimKaris = maxVec(evalAnalyticalTaau(ctxP, framePrimary_.mvMagPixels[p], geom_[p].reactive, alphaP), Vec3{0.0f});
                extraP = 0.15f;
            }

            const HistoryUpdate uP = computeHistoryUpdate(outPrimKaris, alphaP, framePrimary_.histLen[p],
                                                          framePrimary_.reprojMoments[p], ctxP);
            outPrimary_.nextKaris[p] = uP.karis;
            outPrimary_.nextMoments[p] = uP.moments;
            outPrimary_.variance[p] = uP.variance;
            out.debugAux[p] = Vec4{alphaP, disoccPrimary_[p], extraP, std::min(uP.karis.w / kHistoryLenNorm, 1.0f)};

            if (isPtMode) {
                const KpnPixelContext& ctxS = frameSpecular_.contexts[p];
                float alphaS = 0.0f;
                Vec3 outSpecKaris{};
                if (neural) {
                    const auto z = std::span<const float, kKpnOutputDim>(
                        logitsSpecular_.data() + static_cast<size_t>(p) * kKpnOutputDim, kKpnOutputDim);
                    const KpnDecodedParams dec = evalKpnForward(z, ctxS, cfg_.hyperParams);
                    outSpecKaris = maxVec(dec.outputRgb, Vec3{0.0f});
                    alphaS = dec.alphaEff;
                    outSpecular_.atrousScale[p] = neuralATrousScale(dec.extraParam, true);
                } else {
                    outSpecKaris = maxVec(evalAnalyticalSvgf(ctxS, frameSpecular_.histLen[p], frameSpecular_.mvMagPixels[p], true, alphaS), Vec3{0.0f});
                    outSpecular_.atrousScale[p] = 1.0f;
                }
                const HistoryUpdate uS = computeHistoryUpdate(outSpecKaris, alphaS, frameSpecular_.histLen[p],
                                                              frameSpecular_.reprojMoments[p], ctxS);
                outSpecular_.nextKaris[p] = uS.karis;
                outSpecular_.nextMoments[p] = uS.moments;
                outSpecular_.variance[p] = uS.variance;
            }
        }
    }, 512u);

    // 5. Optional 3-pass edge-stopping A-Trous spatial filtering (Modes 2 & 3). The history keeps
    //    the unfiltered temporal accumulation (standard SVGF practice).
    const bool runATrous = isPtMode && cfg_.enableATrous;
    if (runATrous) {
        runATrous3Pass(outPrimary_.nextKaris, outPrimary_.filtered, outPrimary_.variance, outPrimary_.atrousScale, false);
        runATrous3Pass(outSpecular_.nextKaris, outSpecular_.filtered, outSpecular_.variance, outSpecular_.atrousScale, true);
    }
    const std::span<const Vec4> finalPrim = runATrous ? std::span<const Vec4>(outPrimary_.filtered)
                                                      : std::span<const Vec4>(outPrimary_.nextKaris);
    const std::span<const Vec4> finalSpec = runATrous ? std::span<const Vec4>(outSpecular_.filtered)
                                                      : std::span<const Vec4>(outSpecular_.nextKaris);

    // 6. Inverse Karis + final albedo remodulation (Modes 2 & 3)
    const bool hasDiffAlb = !in.diffuseAlbedoOut.empty();
    const bool hasSpecAlb = !in.specularAlbedoOut.empty();
    const bool hasEmis = !in.emissiveOut.empty();
    cynnl::parallelFor(static_cast<uint32_t>(nOut), [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t p = begin; p < end; ++p) {
            if (!isPtMode) {
                out.colorHdr[p] = Vec4{karisInverse(finalPrim[p].xyz()), 1.0f};
            } else {
                const Vec3 diffHdr = karisInverse(finalPrim[p].xyz());
                const Vec3 specHdr = karisInverse(finalSpec[p].xyz());
                out.denoisedDiff[p] = Vec4{diffHdr, 1.0f};
                out.denoisedSpec[p] = Vec4{specHdr, 1.0f};

                const Vec3 dAlb = hasDiffAlb ? in.diffuseAlbedoOut[p].xyz() : Vec3{1.0f};
                const Vec3 sAlb = hasSpecAlb ? in.specularAlbedoOut[p].xyz() : Vec3{0.0f};
                const Vec3 emis = hasEmis ? in.emissiveOut[p].xyz() : Vec3{0.0f};
                out.colorHdr[p] = Vec4{dAlb * diffHdr + sAlb * specHdr + emis, 1.0f};
            }
        }
    }, 512u);

    // 7. Commit the ping-pong history (swaps, no copies)
    std::swap(histPrimary_.colorKaris, outPrimary_.nextKaris);
    std::swap(histPrimary_.moments, outPrimary_.nextMoments);
    if (isPtMode) {
        std::swap(histSpecular_.colorKaris, outSpecular_.nextKaris);
        std::swap(histSpecular_.moments, outSpecular_.nextMoments);
    }
    commitGeometry();
    return Status::success();
}

Status CpuNkpSession::extractTrainingBatches(const FrameInputs& in,
                                             std::span<const Vec4> gtPrimaryHdr,
                                             std::span<const Vec4> gtSpecularHdr,
                                             KpnTrainingBatch& outPrimary,
                                             KpnTrainingBatch* outSpecular) {
    if (auto st = validateInputs(in); !st.ok()) return st;
    const size_t nOut = static_cast<size_t>(cfg_.outputWidth) * cfg_.outputHeight;
    const bool isPtMode = modeHasSeparateSpecular(cfg_.mode);
    const bool withSpecular = isPtMode && outSpecular != nullptr;
    if (gtPrimaryHdr.size() < nOut) {
        return Status::error(StatusCode::InvalidArgument, "Primary ground truth is smaller than the output resolution");
    }
    if (withSpecular && gtSpecularHdr.size() < nOut) {
        return Status::error(StatusCode::InvalidArgument, "Specular ground truth is smaller than the output resolution");
    }
    if (in.resetHistory) {
        resetHistory();
    }

    computeGeometry(in);
    reprojectChannel(in, false, true, gtPrimaryHdr, outPrimary);
    if (withSpecular) {
        reprojectChannel(in, true, true, gtSpecularHdr, *outSpecular);
    }
    pendingTrainingCommit_ = true;
    pendingHasSpecular_ = withSpecular;
    return Status::success();
}

Status CpuNkpSession::commitTrainingHistory(const KpnTrainingBatch& primary,
                                            std::span<const float> logitsPrimary,
                                            const KpnTrainingBatch* specular,
                                            std::span<const float> logitsSpecular) {
    if (!pendingTrainingCommit_) {
        return Status::error(StatusCode::InvalidArgument, "commitTrainingHistory without a preceding extractTrainingBatches");
    }
    const size_t nOut = static_cast<size_t>(cfg_.outputWidth) * cfg_.outputHeight;
    auto batchOk = [nOut](const KpnTrainingBatch& b, std::span<const float> logits) {
        return b.contexts.size() == nOut && b.histLen.size() == nOut && b.reprojMoments.size() == nOut &&
               logits.size() >= nOut * kKpnOutputDim;
    };
    if (!batchOk(primary, logitsPrimary)) {
        return Status::error(StatusCode::InvalidArgument, "Primary batch / logits do not match the session resolution");
    }
    if (pendingHasSpecular_ && (specular == nullptr || !batchOk(*specular, logitsSpecular))) {
        return Status::error(StatusCode::InvalidArgument, "Specular batch / logits missing or of the wrong size");
    }

    auto commitChannel = [&](const KpnTrainingBatch& b, std::span<const float> logits, ChannelHistory& hist) {
        hist.colorKaris.resize(nOut);
        hist.moments.resize(nOut);
        cynnl::parallelFor(static_cast<uint32_t>(nOut), [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t p = begin; p < end; ++p) {
                const auto z = std::span<const float, kKpnOutputDim>(
                    logits.data() + static_cast<size_t>(p) * kKpnOutputDim, kKpnOutputDim);
                const KpnDecodedParams dec = evalKpnForward(z, b.contexts[p], cfg_.hyperParams);
                const HistoryUpdate u = computeHistoryUpdate(maxVec(dec.outputRgb, Vec3{0.0f}), dec.alphaEff,
                                                             b.histLen[p], b.reprojMoments[p], b.contexts[p]);
                hist.colorKaris[p] = u.karis;
                hist.moments[p] = u.moments;
            }
        }, 512u);
    };
    commitChannel(primary, logitsPrimary, histPrimary_);
    if (pendingHasSpecular_) {
        commitChannel(*specular, logitsSpecular, histSpecular_);
    }
    commitGeometry();
    pendingTrainingCommit_ = false;
    return Status::success();
}

} // namespace cynkp
