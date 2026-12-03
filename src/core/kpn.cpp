// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/core/kpn.hpp"
#include "cynkp/core/math.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace cynkp {

namespace {

inline float charbonnierVal(float x, float eps) noexcept {
    return std::sqrt(x * x + eps * eps) - eps;
}

inline float charbonnierDeriv(float x, float eps) noexcept {
    return x / std::sqrt(x * x + eps * eps);
}

// Smooth YCoCg soft clamp: mu + r * tanh((h - mu) / r), r = gamma * sigma
// Returns clamped RGB and d(clampedRgb)/d(gamma).
inline void softClampYCoCgAndDeriv(Vec3 histRgb, Vec3 meanYcc, Vec3 stdYcc, float gamma,
                                   Vec3& outClampedRgb, Vec3& outDClampedDGamma) noexcept {
    const Vec3 hYcc = rgbToYCoCg(histRgb);
    Vec3 clampedYcc{};
    Vec3 dYccDGamma{};

    for (uint32_t c = 0u; c < 3u; ++c) {
        const float sig = std::max(stdYcc[c], 1e-3f);
        const float r = std::max(gamma * sig, 1e-4f);
        const float d = hYcc[c] - meanYcc[c];
        const float u = std::clamp(d / r, -15.0f, 15.0f);
        const float th = std::tanh(u);
        const float sech2 = 1.0f - th * th;
        clampedYcc[c] = meanYcc[c] + r * th;
        // d/d(gamma) [ gamma * sig * tanh(d / (gamma * sig)) ] = sig * (tanh(u) - u * sech^2(u))
        dYccDGamma[c] = sig * (th - u * sech2);
    }

    outClampedRgb = yCoCgToRgb(clampedYcc);
    outDClampedDGamma = yCoCgToRgb(dYccDGamma);
}

} // namespace

void softmax9(std::span<const float, kKpnKernelTaps> logits,
              std::span<float, kKpnKernelTaps> outWeights) noexcept {
    float maxL = logits[0];
    for (uint32_t i = 1u; i < kKpnKernelTaps; ++i) {
        maxL = std::max(maxL, logits[i]);
    }
    float sumExp = 0.0f;
    for (uint32_t i = 0u; i < kKpnKernelTaps; ++i) {
        const float e = std::exp(std::clamp(logits[i] - maxL, -40.0f, 0.0f));
        outWeights[i] = e;
        sumExp += e;
    }
    const float invSum = (sumExp > 1e-20f) ? (1.0f / sumExp) : (1.0f / 9.0f);
    for (uint32_t i = 0u; i < kKpnKernelTaps; ++i) {
        outWeights[i] *= invSum;
    }
}

KpnDecodedParams evalKpnForward(
    std::span<const float, kKpnOutputDim> logits,
    const KpnPixelContext& ctx,
    const KpnHyperParams& hp) noexcept
{
    KpnDecodedParams out{};

    softmax9(logits.first<kKpnKernelTaps>(), out.weights);

    Vec3 spatial{0.0f, 0.0f, 0.0f};
    for (uint32_t j = 0u; j < kKpnKernelTaps; ++j) {
        spatial += ctx.neighbors[j] * out.weights[j];
    }
    out.spatialRgb = spatial;

    out.alpha = sigmoid(logits[9]);
    out.alphaEff = std::clamp(ctx.histValid, 0.0f, 1.0f) * out.alpha;

    const float sigGamma = sigmoid(logits[10]);
    out.gamma = hp.gammaMin + (hp.gammaMax - hp.gammaMin) * sigGamma;

    softClampYCoCgAndDeriv(ctx.histRgb, ctx.boxMeanYCoCg, ctx.boxStdYCoCg,
                           out.gamma, out.clampedHistRgb, out.dClampedDGamma);

    const float sigExtra = sigmoid(logits[11]);
    if (hp.useWideBlend) {
        out.extraParam = sigExtra; // beta in (0, 1)
        const Vec3 spatialMs = spatial * (1.0f - sigExtra) + ctx.wideOrDetail * sigExtra;
        out.outputRgb = spatialMs * (1.0f - out.alphaEff) + out.clampedHistRgb * out.alphaEff;
    } else {
        out.extraParam = hp.sharpenMax * sigExtra; // s in [0, sharpenMax]
        const Vec3 baseRgb = spatial * (1.0f - out.alphaEff) + out.clampedHistRgb * out.alphaEff;
        out.outputRgb = baseRgb + ctx.wideOrDetail * out.extraParam;
    }

    return out;
}

namespace {

double computeKpnLossAndGradsDouble(
    uint32_t width,
    uint32_t height,
    std::span<const float> logits,
    std::span<const KpnPixelContext> contexts,
    std::span<const Vec3> gtKarisRgb,
    std::span<const Vec3> prevGtKarisRgb,
    const KpnHyperParams& hp,
    std::span<float> outGrads,
    std::span<Vec3> outPredKarisRgb)
{
    const size_t numPixels = static_cast<size_t>(width) * height;
    if (numPixels == 0u) {
        return 0.0f;
    }

    // Scratch reused across calls (one set per calling thread: the training loop calls this
    // once per frame and step, the buffers keep their capacity).
    struct Scratch {
        std::vector<KpnDecodedParams> decoded;
        std::vector<Vec3> dGradX;
        std::vector<Vec3> dGradY;
        std::vector<double> rowLoss;
        std::vector<double> rowGradLoss;
    };
    thread_local Scratch scratch;
    auto& decoded = scratch.decoded;
    decoded.resize(numPixels);

    // Pass 1: Forward KPN evaluation for every pixel (also yields d clampedHist / d gamma)
    cynnl::parallelFor(static_cast<uint32_t>(numPixels), [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t p = begin; p < end; ++p) {
            const auto z = std::span<const float, kKpnOutputDim>(
                logits.data() + static_cast<size_t>(p) * kKpnOutputDim, kKpnOutputDim);
            decoded[p] = evalKpnForward(z, contexts[p], hp);

            if (!outPredKarisRgb.empty()) {
                outPredKarisRgb[p] = decoded[p].outputRgb;
            }
        }
    }, 512u);

    const bool hasTemp = !prevGtKarisRgb.empty() && hp.tempLossWeight > 0.0f;
    const bool hasGrad = hp.gradLossWeight > 0.0f && (width > 1u || height > 1u);

    // Precompute exact horizontal & vertical spatial gradient loss terms (if enabled).
    // Rows are independent (each writes its own dGrad entries); the loss is summed per row and the
    // rows are then added in order, so the result does not depend on the thread count.
    auto& dGradX = scratch.dGradX;
    auto& dGradY = scratch.dGradY;
    auto& rowGradLoss = scratch.rowGradLoss;
    double totalGradLoss = 0.0;

    if (hasGrad) {
        dGradX.assign(numPixels, Vec3{0.0f});
        dGradY.assign(numPixels, Vec3{0.0f});
        rowGradLoss.assign(height, 0.0);

        cynnl::parallelFor(height, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            double gradLoss = 0.0;
            for (uint32_t x = 0u; x < width; ++x) {
                const size_t idx = static_cast<size_t>(y) * width + x;
                if (x + 1u < width) {
                    const size_t idxR = idx + 1u;
                    for (uint32_t c = 0u; c < 3u; ++c) {
                        const float diffPred = decoded[idxR].outputRgb[c] - decoded[idx].outputRgb[c];
                        const float diffGt   = gtKarisRgb[idxR][c] - gtKarisRgb[idx][c];
                        const float err = diffPred - diffGt;
                        gradLoss += (hp.gradLossWeight / 3.0) * static_cast<double>(charbonnierVal(err, hp.charbEpsilon));
                        dGradX[idx][c] = (hp.gradLossWeight / 3.0f) * charbonnierDeriv(err, hp.charbEpsilon);
                    }
                }
                if (y + 1u < height) {
                    const size_t idxD = idx + width;
                    for (uint32_t c = 0u; c < 3u; ++c) {
                        const float diffPred = decoded[idxD].outputRgb[c] - decoded[idx].outputRgb[c];
                        const float diffGt   = gtKarisRgb[idxD][c] - gtKarisRgb[idx][c];
                        const float err = diffPred - diffGt;
                        gradLoss += (hp.gradLossWeight / 3.0) * static_cast<double>(charbonnierVal(err, hp.charbEpsilon));
                        dGradY[idx][c] = (hp.gradLossWeight / 3.0f) * charbonnierDeriv(err, hp.charbEpsilon);
                    }
                }
            }
            rowGradLoss[y] = gradLoss;
        }
        }, 32u);
        for (double gl : rowGradLoss) totalGradLoss += gl;
    }

    // Pass 2: Accumulate exact dL/d(I_hat), chain rule to dL/dz[0..11]
    auto& partialLoss = scratch.rowLoss;
    partialLoss.assign(height, 0.0);

    cynnl::parallelFor(height, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            double rowLoss = 0.0;
            for (uint32_t x = 0u; x < width; ++x) {
                const size_t p = static_cast<size_t>(y) * width + x;
                const auto& dec = decoded[p];
                const auto& ctx = contexts[p];
                const Vec3& pred = dec.outputRgb;
                const Vec3& gt = gtKarisRgb[p];

                Vec3 dOut{0.0f, 0.0f, 0.0f};

                // 1. Perceptual HDR Relative-Charbonnier loss
                for (uint32_t c = 0u; c < 3u; ++c) {
                    const float invDenom = 1.0f / (std::fabs(gt[c]) + hp.relEpsilon);
                    const float e = (pred[c] - gt[c]) * invDenom;
                    rowLoss += (1.0 / 3.0) * static_cast<double>(charbonnierVal(e, hp.charbEpsilon));
                    dOut[c] += (1.0f / 3.0f) * charbonnierDeriv(e, hp.charbEpsilon) * invDenom;
                }

                // 2. Exact 2D spatial gradient loss contributions
                if (hasGrad) {
                    if (x + 1u < width) {
                        dOut.x -= dGradX[p].x;
                        dOut.y -= dGradX[p].y;
                        dOut.z -= dGradX[p].z;
                    }
                    if (x > 0u) {
                        dOut.x += dGradX[p - 1u].x;
                        dOut.y += dGradX[p - 1u].y;
                        dOut.z += dGradX[p - 1u].z;
                    }
                    if (y + 1u < height) {
                        dOut.x -= dGradY[p].x;
                        dOut.y -= dGradY[p].y;
                        dOut.z -= dGradY[p].z;
                    }
                    if (y > 0u) {
                        dOut.x += dGradY[p - width].x;
                        dOut.y += dGradY[p - width].y;
                        dOut.z += dGradY[p - width].z;
                    }
                }

                // 3. Temporal stability loss (weighted by history validity)
                if (hasTemp && ctx.histValid > 0.0f) {
                    const float hv = std::clamp(ctx.histValid, 0.0f, 1.0f);
                    const Vec3& prevRef = prevGtKarisRgb[p];
                    const float wTemp = (hp.tempLossWeight * hv) / 3.0f;
                    for (uint32_t c = 0u; c < 3u; ++c) {
                        const float invDenom = 1.0f / (std::fabs(gt[c]) + hp.relEpsilon);
                        const float e = (pred[c] - prevRef[c]) * invDenom;
                        rowLoss += static_cast<double>(wTemp) * static_cast<double>(charbonnierVal(e, hp.charbEpsilon));
                        dOut[c] += wTemp * charbonnierDeriv(e, hp.charbEpsilon) * invDenom;
                    }
                }

                // Backprop through KPN reconstruction into logits z[0..11]
                const size_t zOff = p * kKpnOutputDim;
                std::array<float, kKpnOutputDim> g{};

                const float hv = std::clamp(ctx.histValid, 0.0f, 1.0f);
                const float sigGamma = sigmoid(logits[zOff + 10u]);
                const float sigExtra = sigmoid(logits[zOff + 11u]);

                Vec3 dSpatial{0.0f, 0.0f, 0.0f};
                Vec3 spatialEff = dec.spatialRgb;

                if (hp.useWideBlend) {
                    const float beta = sigExtra;
                    spatialEff = dec.spatialRgb * (1.0f - beta) + ctx.wideOrDetail * beta;
                    const float dLossDBeta = (1.0f - dec.alphaEff) * dot(dOut, ctx.wideOrDetail - dec.spatialRgb);
                    g[11] = dLossDBeta * beta * (1.0f - beta);
                    dSpatial = dOut * ((1.0f - dec.alphaEff) * (1.0f - beta));
                } else {
                    const float dLossDS = dot(dOut, ctx.wideOrDetail);
                    g[11] = dLossDS * hp.sharpenMax * sigExtra * (1.0f - sigExtra);
                    dSpatial = dOut * (1.0f - dec.alphaEff);
                }

                // Temporal blend logit z[9]
                const float dLossDAlpha = hv * dot(dOut, dec.clampedHistRgb - spatialEff);
                g[9] = dLossDAlpha * dec.alpha * (1.0f - dec.alpha);

                // Adaptive smooth YCoCg clamp width logit z[10]
                const float dLossDGamma = dec.alphaEff * dot(dOut, dec.dClampedDGamma);
                g[10] = dLossDGamma * (hp.gammaMax - hp.gammaMin) * sigGamma * (1.0f - sigGamma);

                // Softmax 3x3 spatial kernel logits z[0..8]
                std::array<float, kKpnKernelTaps> q{};
                float qBar = 0.0f;
                for (uint32_t j = 0u; j < kKpnKernelTaps; ++j) {
                    q[j] = dot(dSpatial, ctx.neighbors[j]);
                    qBar += dec.weights[j] * q[j];
                }
                for (uint32_t j = 0u; j < kKpnKernelTaps; ++j) {
                    g[j] = dec.weights[j] * (q[j] - qBar);
                }

                if (!outGrads.empty()) {
                    for (uint32_t k = 0u; k < kKpnOutputDim; ++k) {
                        outGrads[zOff + k] = g[k];
                    }
                }
            }
            partialLoss[y] = rowLoss;
        }
    }, 32u);

    double totalLoss = totalGradLoss;
    for (double rl : partialLoss) {
        totalLoss += rl;
    }
    return totalLoss;
}

} // namespace

float computeKpnLossAndGrads(
    uint32_t width,
    uint32_t height,
    std::span<const float> logits,
    std::span<const KpnPixelContext> contexts,
    std::span<const Vec3> gtKarisRgb,
    std::span<const Vec3> prevGtKarisRgb,
    const KpnHyperParams& hp,
    std::span<float> outGrads,
    std::span<Vec3> outPredKarisRgb)
{
    const size_t numPixels = static_cast<size_t>(width) * height;
    if (numPixels == 0u) return 0.0f;
    const double totalLoss = computeKpnLossAndGradsDouble(
        width, height, logits, contexts, gtKarisRgb, prevGtKarisRgb,
        hp, outGrads, outPredKarisRgb);
    return static_cast<float>(totalLoss / static_cast<double>(numPixels));
}

KpnGradCheckResult checkKpnGradientsFiniteDiff(
    uint32_t width,
    uint32_t height,
    std::span<const float> logits,
    std::span<const KpnPixelContext> contexts,
    std::span<const Vec3> gtKarisRgb,
    std::span<const Vec3> prevGtKarisRgb,
    const KpnHyperParams& hp,
    float eps,
    double maxAllowedRelError)
{
    const size_t numPixels = static_cast<size_t>(width) * height;
    std::vector<float> analyticalGrads(numPixels * kKpnOutputDim, 0.0f);

    (void)computeKpnLossAndGradsDouble(
        width, height, logits, contexts, gtKarisRgb, prevGtKarisRgb,
        hp, analyticalGrads, {});

    std::vector<float> perturbed(logits.begin(), logits.end());
    KpnGradCheckResult res{};

    for (uint32_t p = 0u; p < static_cast<uint32_t>(numPixels); ++p) {
        for (uint32_t k = 0u; k < kKpnOutputDim; ++k) {
            const size_t idx = static_cast<size_t>(p) * kKpnOutputDim + k;
            const float orig = perturbed[idx];

            perturbed[idx] = orig + eps;
            const double lossPlus = computeKpnLossAndGradsDouble(
                width, height, perturbed, contexts, gtKarisRgb, prevGtKarisRgb, hp, {}, {});

            perturbed[idx] = orig - eps;
            const double lossMinus = computeKpnLossAndGradsDouble(
                width, height, perturbed, contexts, gtKarisRgb, prevGtKarisRgb, hp, {}, {});

            perturbed[idx] = orig;

            const double numGrad = (lossPlus - lossMinus) / (2.0 * static_cast<double>(eps));
            const double anaGrad = static_cast<double>(analyticalGrads[idx]);
            const double absErr = std::fabs(numGrad - anaGrad);
            const double denom = std::max({1.0, std::fabs(numGrad), std::fabs(anaGrad)});
            const double relErr = absErr / denom;

            if (absErr > res.maxAbsError) {
                res.maxAbsError = absErr;
            }
            if (relErr > res.maxRelError) {
                res.maxRelError = relErr;
                res.worstPixel = p;
                res.worstLogit = k;
            }
        }
    }

    res.passed = (res.maxRelError <= maxAllowedRelError);
    return res;
}

} // namespace cynkp
