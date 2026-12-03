// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT
//
// The single GPU implementation of the KPN building blocks shared by inference
// (kpn_predict_filter, kpn_predict_filter_coopvec) and training (kpn_train_grads):
//   - the 32 normalized features (C++ twin: extractKpnFeatures32 in features.cpp),
//   - the 3x3 Karis neighbourhood gather,
//   - the differentiable KPN forward (C++ twin: evalKpnForward in kpn.cpp),
//   - the history update rule (C++ twin: computeHistoryUpdate in session_cpu.cpp).
// Training and inference therefore build the same features and advance the same history.

module cynkp_kpn;

import cynkp;
import cynkp_common_types;

#include "cynkp_constants.h"

// 32 features from the pyramid texels of the source pixel and its reprojection record.
public void cynkpKpnFeatures32(float4 l0c, float4 l0s, float4 l1s, float4 l2s, GpuReprojPixel rp,
                               out float feat[32]) {
    float3 histYcc = cynkpRgbToYCoCg(rp.histRgbValid.xyz);

    feat[0]  = l0c.x;
    feat[1]  = l0c.y;
    feat[2]  = l0c.z;
    feat[3]  = l0s.x;
    feat[4]  = l0s.y;
    feat[5]  = l0s.z;
    feat[6]  = clamp(l0s.w * 4.0, 0.0, 2.0);
    feat[7]  = clamp((l0c.x - l0s.x) * 4.0, -2.0, 2.0);
    feat[8]  = l1s.x;
    feat[9]  = clamp(l1s.w * 4.0, 0.0, 2.0);
    feat[10] = clamp((l0c.x - l1s.x) * 4.0, -2.0, 2.0);
    feat[11] = l2s.x;
    feat[12] = clamp(l2s.w * 4.0, 0.0, 2.0);
    feat[13] = clamp((l0c.x - l2s.x) * 4.0, -2.0, 2.0);
    feat[14] = histYcc.x;
    feat[15] = histYcc.y;
    feat[16] = histYcc.z;
    feat[17] = clamp((l0c.x - histYcc.x) * 4.0, -2.0, 2.0);
    feat[18] = clamp((l0c.y - histYcc.y) * 4.0, -2.0, 2.0);
    feat[19] = clamp((l0c.z - histYcc.z) * 4.0, -2.0, 2.0);
    feat[20] = clamp(min(rp.boxMeanLen.w / CYNKP_HISTORY_LEN_NORM, 1.0), 0.0, 1.0);
    feat[21] = clamp(log(1.0 + max(0.0, rp.momentsMvDepth.w)) * 0.25, 0.0, 2.0);
    feat[22] = clamp(rp.geomGrads.x * 0.25, 0.0, 2.0);
    feat[23] = clamp(rp.geomGrads.y * 0.25, 0.0, 2.0);
    feat[24] = clamp(rp.geomGrads.z * 2.0, 0.0, 2.0);
    feat[25] = clamp(rp.geomGrads.w * 2.0, 0.0, 2.0);
    feat[26] = clamp(rp.phaseRough.z, 0.0, 1.0);
    feat[27] = clamp(rp.momentsMvDepth.z * 0.1, 0.0, 2.0);
    feat[28] = clamp(rp.wideOrDetailAux.w, 0.0, 2.0);
    feat[29] = clamp(rp.phaseRough.x, 0.0, 1.0);
    feat[30] = clamp(rp.phaseRough.y, 0.0, 1.0);
    float tempStd = sqrt(max(0.0, rp.momentsMvDepth.y - rp.momentsMvDepth.x * rp.momentsMvDepth.x));
    feat[31] = clamp(tempStd * 4.0 + l0c.w * 2.0, 0.0, 2.0);
}

// Same, reading the 4 pyramid texels of the source pixel (level 1 = 2x, level 2 = 4x).
public void cynkpKpnFeatures32FromPyramid(StructuredBuffer<float4> pyr0Center,
                                          StructuredBuffer<float4> pyr0Stats,
                                          StructuredBuffer<float4> pyr1Stats,
                                          StructuredBuffer<float4> pyr2Stats,
                                          uint inWidth, uint pyr1Width, uint pyr1Height,
                                          uint pyr2Width, uint pyr2Height,
                                          GpuReprojPixel rp, out float feat[32]) {
    uint iIdx = rp.srcIdx;
    uint ix = iIdx % inWidth;
    uint iy = iIdx / inWidth;
    uint x1 = min(pyr1Width - 1u, ix >> 1u);
    uint y1 = min(pyr1Height - 1u, iy >> 1u);
    uint x2 = min(pyr2Width - 1u, ix >> 2u);
    uint y2 = min(pyr2Height - 1u, iy >> 2u);
    cynkpKpnFeatures32(pyr0Center[iIdx], pyr0Stats[iIdx],
                       pyr1Stats[y1 * pyr1Width + x1], pyr2Stats[y2 * pyr2Width + x2], rp, feat);
}

// 3x3 Karis-tonemapped neighbourhood of the source pixel (clamped at the borders, row-major).
public void cynkpGatherKaris9(StructuredBuffer<float4> img, uint inWidth, uint inHeight, uint iIdx,
                              out float3 nb[9]) {
    int iw = int(inWidth);
    int ih = int(inHeight);
    int ix = int(iIdx % inWidth);
    int iy = int(iIdx / inWidth);
    int tap = 0;
    [ForceUnroll]
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = clamp(iy + dy, 0, ih - 1);
        [ForceUnroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = clamp(ix + dx, 0, iw - 1);
            nb[tap++] = cynkpKarisTonemap(img[uint(ny) * inWidth + uint(nx)].xyz);
        }
    }
}

public struct KpnForward {
    public float  w[9];          // softmax kernel weights
    public float3 spatial;       // sum_j w_j * nb_j
    public float3 clampedHist;   // soft YCoCg-clamped history
    public float3 dClampDGamma;  // d clampedHist / d gamma
    public float3 predRgb;       // KPN output before the >= 0 clamp (the loss is evaluated on it)
    public float  alpha;         // sigmoid(z9)
    public float  alphaEff;      // histValid * alpha
    public float  gamma;         // clamp radius in [gammaMin, gammaMax]
    public float  sigExtra;      // sigmoid(z11)
    public float  extraVal;      // Mode 1: sharpen in [0, sharpenMax]; Modes 2/3: wide blend beta
};

// Differentiable KPN forward of one pixel from its 12 logits.
public KpnForward cynkpKpnForward(float z[12], float3 nb[9], GpuReprojPixel rp, bool wideBlend,
                                  float gammaMin, float gammaMax, float sharpenMax) {
    KpnForward f;
    float kLogits[9];
    [ForceUnroll]
    for (int k = 0; k < 9; ++k) kLogits[k] = z[k];
    cynkpSoftmax9(kLogits, f.w);

    f.spatial = float3(0.0);
    [ForceUnroll]
    for (int j = 0; j < 9; ++j) f.spatial += nb[j] * f.w[j];

    f.alpha = cynkpSigmoid(z[9]);
    f.alphaEff = clamp(rp.histRgbValid.w, 0.0, 1.0) * f.alpha;
    f.gamma = gammaMin + (gammaMax - gammaMin) * cynkpSigmoid(z[10]);
    cynkpSoftClampYCoCg(rp.histRgbValid.xyz, rp.boxMeanLen.xyz, rp.boxStdDisocc.xyz,
                        f.gamma, f.clampedHist, f.dClampDGamma);

    f.sigExtra = cynkpSigmoid(z[11]);
    if (wideBlend) {
        f.extraVal = f.sigExtra;
        float3 spatialMs = lerp(f.spatial, rp.wideOrDetailAux.xyz, f.sigExtra);
        f.predRgb = lerp(spatialMs, f.clampedHist, f.alphaEff);
    } else {
        f.extraVal = sharpenMax * f.sigExtra;
        f.predRgb = lerp(f.spatial, f.clampedHist, f.alphaEff) + rp.wideOrDetailAux.xyz * f.extraVal;
    }
    return f;
}

public struct KpnHistoryUpdate {
    public float4 hist;      // .rgb = new history colour (Karis), .w = new length
    public float2 moments;   // luminance moments (E[Y], E[Y^2])
    public float  variance;  // A-Trous variance guide
};

// The history rule of CyNKP: the (clamped, pre-A-Trous) output becomes the history colour, the
// reprojected length grows by one, the luminance moments of the noisy input centre are blended
// with the reprojected ones by the effective history weight.
public KpnHistoryUpdate cynkpKpnHistoryUpdate(GpuReprojPixel rp, float3 outRgb, float alphaEff,
                                              float3 centerKaris) {
    KpnHistoryUpdate u;
    float newLen = min(rp.boxMeanLen.w + 1.0, CYNKP_HISTORY_MAX_LEN);
    u.hist = float4(outRgb, newLen);
    float curLum = cynkpLuminance(centerKaris);
    u.moments = float2(
        rp.momentsMvDepth.x * alphaEff + curLum * (1.0 - alphaEff),
        rp.momentsMvDepth.y * alphaEff + (curLum * curLum) * (1.0 - alphaEff));
    float spatialVar = rp.boxStdDisocc.x * rp.boxStdDisocc.x;
    float tempVar = max(0.0, u.moments.y - u.moments.x * u.moments.x);
    u.variance = (newLen < CYNKP_HISTORY_MIN_TEMPORAL_LEN) ? spatialVar : tempVar;
    return u;
}

// A-Trous strength driven by the KPN's extra output (Modes 2 & 3).
public float cynkpNeuralATrousScale(float sigExtra, bool isSpecular) {
    return isSpecular ? (0.25 + 0.85 * sigExtra) : (0.35 + 0.90 * sigExtra);
}
