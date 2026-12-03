// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

module temporal_reproject;

import cynkp;
import cynkp_common_types;

struct ReprojectPC {
    uint inWidth;
    uint inHeight;
    uint outWidth;
    uint outHeight;
    uint pyr1Width;
    uint pyr1Height;
    float jitterX;
    float jitterY;
    uint hasHistory;
    uint isPtMode;
    uint isSpecular;
    uint hasCamera;
    uint hasReactive;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<ReprojectPC> pc;

[[vk::binding(0, 0)]]  StructuredBuffer<float4>            gInputHdr;     // primaryIn or specularDemod (.w = hitDist)
[[vk::binding(1, 0)]]  StructuredBuffer<float>             gDepth;
[[vk::binding(2, 0)]]  StructuredBuffer<float4>            gNormalRough;
[[vk::binding(3, 0)]]  StructuredBuffer<float2>            gDilatedMv;
[[vk::binding(4, 0)]]  StructuredBuffer<float>             gReactive;
[[vk::binding(5, 0)]]  StructuredBuffer<float4>            gPyrLevel1;
[[vk::binding(6, 0)]]  StructuredBuffer<float4>            gPrevHistColor;// .rgb = Karis RGB, .w = histLen
[[vk::binding(7, 0)]]  StructuredBuffer<float2>            gPrevMoments;
[[vk::binding(8, 0)]]  StructuredBuffer<float>             gPrevDepthOut;
[[vk::binding(9, 0)]]  StructuredBuffer<float4>            gPrevNormalOut;
[[vk::binding(10, 0)]] StructuredBuffer<CynkpCameraParams> gCameraBuf;
[[vk::binding(11, 0)]] RWStructuredBuffer<GpuReprojPixel>  gOutReproj;
[[vk::binding(12, 0)]] RWStructuredBuffer<float>           gOutCurDepth;
[[vk::binding(13, 0)]] RWStructuredBuffer<float4>          gOutCurNormalRough;

float computeDisocc(float curZ, float3 curN, float prevZ, float3 prevN,
                    out float outDepthDisocc, out float outNormDisocc) {
    float relDepth = abs(curZ - prevZ) / (0.05 * max(curZ, 0.1) + 0.02);
    float ndot = clamp(dot(cynkpNormalizeSafe(curN), cynkpNormalizeSafe(prevN)), 0.0, 1.0);
    outDepthDisocc = clamp(relDepth, 0.0, 4.0);
    outNormDisocc = 1.0 - ndot;

    float dFail = clamp((relDepth - 0.8) * 0.8, 0.0, 1.0);
    float nFail = clamp((outNormDisocc - 0.12) * 3.5, 0.0, 1.0);
    return clamp(max(dFail, nFail), 0.0, 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainTemporalReproject(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.outWidth || tid.y >= pc.outHeight) return;

    uint ox = tid.x;
    uint oy = tid.y;
    uint oIdx = oy * pc.outWidth + ox;
    float2 uv = float2((float(ox) + 0.5) / float(pc.outWidth),
                       (float(oy) + 0.5) / float(pc.outHeight));

    float srcXf = uv.x * float(pc.inWidth) - 0.5 - pc.jitterX;
    float srcYf = uv.y * float(pc.inHeight) - 0.5 - pc.jitterY;
    int iw = int(pc.inWidth);
    int ih = int(pc.inHeight);
    int ix = clamp(int(floor(srcXf + 0.5)), 0, iw - 1);
    int iy = clamp(int(floor(srcYf + 0.5)), 0, ih - 1);
    uint iIdx = uint(iy) * pc.inWidth + uint(ix);

    float2 subpixelPhase = float2(
        clamp(srcXf - float(ix) + 0.5, 0.0, 1.0),
        clamp(srcYf - float(iy) + 0.5, 0.0, 1.0));

    float curZ = gDepth[iIdx];
    float4 curNR = gNormalRough[iIdx];
    float3 curN = cynkpNormalizeSafe(curNR.xyz);
    float curR = curNR.w;

    if (pc.isSpecular == 0u) {
        gOutCurDepth[oIdx] = curZ;
        gOutCurNormalRough[oIdx] = float4(curN, curR);
    }

    int ixm = max(0, ix - 1), ixp = min(iw - 1, ix + 1);
    int iym = max(0, iy - 1), iyp = min(ih - 1, iy + 1);
    float dz = abs(gDepth[uint(iy) * pc.inWidth + uint(ixp)] - gDepth[uint(iy) * pc.inWidth + uint(ixm)]) +
               abs(gDepth[uint(iyp) * pc.inWidth + uint(ix)] - gDepth[uint(iym) * pc.inWidth + uint(ix)]);
    float3 nAvg = cynkpNormalizeSafe(
        gNormalRough[uint(iy) * pc.inWidth + uint(ixm)].xyz +
        gNormalRough[uint(iy) * pc.inWidth + uint(ixp)].xyz +
        gNormalRough[uint(iym) * pc.inWidth + uint(ix)].xyz +
        gNormalRough[uint(iyp) * pc.inWidth + uint(ix)].xyz);
    float nSpatialGrad = 1.0 - clamp(dot(curN, nAvg), 0.0, 1.0);

    float2 surfMv = gDilatedMv[iIdx];
    float hitDist = (pc.isSpecular != 0u) ? gInputHdr[iIdx].w : 0.0;
    float2 mv = surfMv;
    if (pc.isSpecular != 0u && pc.hasCamera != 0u) {
        mv = cynkpComputeVirtualSpecularMv(uv, surfMv, curZ, curN, curR, hitDist, gCameraBuf[0]);
    }
    float mvPx = length(float2(mv.x * float(pc.outWidth), mv.y * float(pc.outHeight)));

    float auxVal = 0.0;
    if (pc.isSpecular != 0u) {
        auxVal = log(1.0 + max(0.0, hitDist)) * 0.2;
    } else if (pc.isPtMode == 0u && pc.hasReactive != 0u) {
        auxVal = gReactive[iIdx];
    }

    // Reproject history
    float2 prevUv = uv + mv;
    bool inBounds = (pc.hasHistory != 0u) &&
                    prevUv.x >= 0.0 && prevUv.x <= 1.0 &&
                    prevUv.y >= 0.0 && prevUv.y <= 1.0;

    float3 centerKaris = cynkpKarisTonemap(gInputHdr[iIdx].xyz);
    float3 histRgb = centerKaris;
    float hLen = 0.0;
    float disocc = 1.0;
    float depthDisocc = 4.0;
    float normDisocc = 1.0;
    float cLum = cynkpLuminance(centerKaris);
    float2 prevMom = float2(cLum, cLum * cLum);

    if (inBounds) {
        float pz = cynkpSampleBilinearScalar(gPrevDepthOut, pc.outWidth, pc.outHeight, prevUv);
        float3 pn = cynkpSampleBilinearRgb(gPrevNormalOut, pc.outWidth, pc.outHeight, prevUv);
        disocc = computeDisocc(curZ, curN, pz, pn, depthDisocc, normDisocc);

        histRgb = max(cynkpSampleCatmullRom5Tap(gPrevHistColor, pc.outWidth, pc.outHeight, prevUv), float3(0.0));
        uint px = min(pc.outWidth - 1u, uint(clamp(prevUv.x * float(pc.outWidth), 0.0, float(pc.outWidth - 1u))));
        uint py = min(pc.outHeight - 1u, uint(clamp(prevUv.y * float(pc.outHeight), 0.0, float(pc.outHeight - 1u))));
        uint pIdx = py * pc.outWidth + px;
        hLen = gPrevHistColor[pIdx].w * (1.0 - disocc);
        prevMom = gPrevMoments[pIdx];
    }
    float histValid = inBounds ? clamp(1.0 - disocc, 0.0, 1.0) : 0.0;

    // 3x3 neighborhood YCoCg stats & wide blend / clamped high-pass detail
    float3 sumYcc = float3(0.0);
    float3 sumYcc2 = float3(0.0);
    float3 sumRgb = float3(0.0);
    float3 minRgb = float3(1e9);
    float3 maxRgb = float3(-1e9);

    [ForceUnroll]
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = clamp(iy + dy, 0, ih - 1);
        [ForceUnroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = clamp(ix + dx, 0, iw - 1);
            float3 kRgb = cynkpKarisTonemap(gInputHdr[uint(ny) * pc.inWidth + uint(nx)].xyz);
            sumRgb += kRgb;
            minRgb = min(minRgb, kRgb);
            maxRgb = max(maxRgb, kRgb);
            float3 ycc = cynkpRgbToYCoCg(kRgb);
            sumYcc += ycc;
            sumYcc2 += ycc * ycc;
        }
    }
    float inv9 = 1.0 / 9.0;
    float3 meanYcc = sumYcc * inv9;
    float3 stdYcc = max(sqrt(max(float3(0.0), sumYcc2 * inv9 - meanYcc * meanYcc)), float3(1e-3));

    float3 wideOrDetail;
    if (pc.isPtMode != 0u) {
        // Edge-aware wide (step=2, 3x3 sparse) estimate
        float sigmaZ = 0.08 * max(curZ, 0.1) + 0.02;
        float normalExp = (curR < 0.25) ? 64.0 : 24.0;
        float3 wSumRgb = float3(0.0);
        float wSum = 0.0;
        static const float kG[3] = {0.25, 0.5, 0.25};
        [ForceUnroll]
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = clamp(iy + dy * 2, 0, ih - 1);
            [ForceUnroll]
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = clamp(ix + dx * 2, 0, iw - 1);
                uint nIdx = uint(ny) * pc.inWidth + uint(nx);
                float nz = gDepth[nIdx];
                float4 nnr = gNormalRough[nIdx];
                float wz = exp(-abs(curZ - nz) / sigmaZ);
                float wn = pow(max(0.0, dot(curN, cynkpNormalizeSafe(nnr.xyz))), normalExp);
                float wr = exp(-abs(curR - nnr.w) * 4.0);
                float wt = kG[dy + 1] * kG[dx + 1] * wz * wn * wr;
                wSumRgb += cynkpKarisTonemap(gInputHdr[nIdx].xyz) * wt;
                wSum += wt;
            }
        }
        uint x1 = min(pc.pyr1Width - 1u, uint(ix) / 2u);
        uint y1 = min(pc.pyr1Height - 1u, uint(iy) / 2u);
        float3 fallbackRgb = cynkpYCoCgToRgb(gPyrLevel1[y1 * pc.pyr1Width + x1].xyz);
        wideOrDetail = (wSum > 1e-5) ? (wSumRgb / wSum) : fallbackRgb;
    } else {
        float3 meanRgb = sumRgb * inv9;
        float3 detail = centerKaris - meanRgb;
        float3 range = (maxRgb - minRgb) * 0.25;
        wideOrDetail = clamp(detail, -range, range);
    }

    GpuReprojPixel rp;
    rp.histRgbValid    = float4(histRgb, histValid);
    rp.boxMeanLen      = float4(meanYcc, hLen);
    rp.boxStdDisocc    = float4(stdYcc, disocc);
    rp.wideOrDetailAux = float4(wideOrDetail, auxVal);
    rp.momentsMvDepth  = float4(prevMom.x, prevMom.y, mvPx, curZ);
    rp.geomGrads       = float4(dz, depthDisocc, nSpatialGrad, normDisocc);
    rp.phaseRough      = float4(subpixelPhase.x, subpixelPhase.y, (pc.isPtMode != 0u) ? curR : 0.0, 0.0);
    rp.prevUvSrcBounds = uint4(asuint(prevUv), iIdx, inBounds ? 1u : 0u);
    gOutReproj[oIdx] = rp;
}
