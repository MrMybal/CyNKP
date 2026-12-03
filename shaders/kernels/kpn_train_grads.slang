// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT
//
// GPU differentiable KPN loss gradient (2-pass exact parity with CPU kpn.cpp):
//   Pass 1 (mainKpnTrainForward): evaluates the KPN forward + soft YCoCg clamp derivative from the
//          logits written by CyNNL VkNetwork::recordTrainForward, and advances the training history
//          with the inference rule (shared cynkp_kpn module).
//   Pass 2 (mainKpnTrainOutputGrads): HDR Relative-Charbonnier + exact 2D spatial gradient loss +
//          temporal stability loss against the previous GT reprojected along the motion
//          -> exact analytical logit gradient g = dL_pixel/dz, written as
//          dL/dOutput for CyNNL VkNetwork::recordTrainBackward (gradScale = 1/N gives the gradient
//          of the mean per-pixel loss). No pseudo-target and no gradient clipping (CyNNL >= 0.3).

module kpn_train_grads;

import cynkp;
import cynkp_common_types;
import cynkp_kpn;

struct TrainKpnPC {
    uint inWidth;
    uint inHeight;
    uint outWidth;
    uint outHeight;
    uint useWideBlend;
    uint hasPrevGt;
    float gammaMin;
    float gammaMax;
    float sharpenMax;
    float relEpsilon;
    float charbEpsilon;
    float gradLossWeight;
    float tempLossWeight;
    uint lossSlot;       // loss slot of this dispatch (frame * 2 + channel)
    uint groupsX;        // workgroups per row of the loss dispatch
    uint groupCount;     // workgroups of the loss dispatch (partials per slot)
};

[[vk::push_constant]]
ConstantBuffer<TrainKpnPC> pc;

[[vk::binding(0, 0)]]  StructuredBuffer<float4>               gInputHdr;
[[vk::binding(1, 0)]]  StructuredBuffer<GpuReprojPixel>       gReproj;
[[vk::binding(2, 0)]]  StructuredBuffer<float>                gLogits;
[[vk::binding(3, 0)]]  StructuredBuffer<float4>               gGtKaris;
[[vk::binding(4, 0)]]  StructuredBuffer<float4>               gPrevGtKaris;
[[vk::binding(5, 0)]]  RWStructuredBuffer<GpuTrainForwardOut> gFwdOut;
[[vk::binding(6, 0)]]  RWStructuredBuffer<float>              gOutGrads;       // dL/dz [N][12]
[[vk::binding(7, 0)]]  RWStructuredBuffer<float4>             gOutHistNext;
[[vk::binding(8, 0)]]  RWStructuredBuffer<float2>             gOutMomentsNext;
[[vk::binding(9, 0)]]  RWStructuredBuffer<float>              gLossPartials;   // [slot][group] mean-loss partial sums

float charbVal(float x, float eps) {
    return sqrt(x * x + eps * eps) - eps;
}

float charbDeriv(float x, float eps) {
    return x / sqrt(x * x + eps * eps);
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainKpnTrainForward(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.outWidth || tid.y >= pc.outHeight) return;

    uint oIdx = tid.y * pc.outWidth + tid.x;
    GpuReprojPixel rp = gReproj[oIdx];
    uint zBase = oIdx * 12u;

    float z[12];
    [ForceUnroll]
    for (int k = 0; k < 12; ++k) z[k] = gLogits[zBase + uint(k)];

    float3 nb[9];
    cynkpGatherKaris9(gInputHdr, pc.inWidth, pc.inHeight, rp.srcIdx, nb);
    KpnForward f = cynkpKpnForward(z, nb, rp, pc.useWideBlend != 0u, pc.gammaMin, pc.gammaMax, pc.sharpenMax);

    GpuTrainForwardOut fo;
    fo.predRgbAlpha      = float4(f.predRgb, f.alpha);
    fo.clampedHistAlphaE = float4(f.clampedHist, f.alphaEff);
    fo.dClampedDGamma    = float4(f.dClampDGamma, f.gamma);
    fo.spatialRgbExtra   = float4(f.spatial, f.extraVal);
    gFwdOut[oIdx] = fo;

    // Autoregressive training history: exactly the inference rule (shared cynkp_kpn module).
    KpnHistoryUpdate u = cynkpKpnHistoryUpdate(rp, max(f.predRgb, float3(0.0)), f.alphaEff, nb[4]);
    gOutHistNext[oIdx] = u.hist;
    gOutMomentsNext[oIdx] = u.moments;
}

groupshared float sLossSum[64];

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainKpnTrainOutputGrads(uint3 tid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID,
                                    uint3 gid : SV_GroupID) {
    uint lane = ltid.y * 8u + ltid.x;
    bool inBounds = (tid.x < pc.outWidth && tid.y < pc.outHeight);
    float pixLoss = 0.0;

    if (inBounds) {
        uint ox = tid.x;
        uint oy = tid.y;
        uint oIdx = oy * pc.outWidth + ox;
        uint zBase = oIdx * 12u;

        GpuReprojPixel rp = gReproj[oIdx];
        GpuTrainForwardOut fo = gFwdOut[oIdx];
        float3 pred = fo.predRgbAlpha.xyz;
        float3 gt   = gGtKaris[oIdx].xyz;

        float3 dOut = float3(0.0);

        // 1. Perceptual HDR Relative-Charbonnier loss
        float3 invDen = 1.0 / (abs(gt) + float3(pc.relEpsilon));
        float3 relE = (pred - gt) * invDen;
        pixLoss += (1.0 / 3.0) * (charbVal(relE.x, pc.charbEpsilon) +
                                  charbVal(relE.y, pc.charbEpsilon) +
                                  charbVal(relE.z, pc.charbEpsilon));
        dOut += (1.0 / 3.0) * float3(
            charbDeriv(relE.x, pc.charbEpsilon),
            charbDeriv(relE.y, pc.charbEpsilon),
            charbDeriv(relE.z, pc.charbEpsilon)) * invDen;

        // 2. Exact 2D spatial gradient Charbonnier loss (4 incident edges)
        if (pc.gradLossWeight > 0.0) {
            float wGrad = pc.gradLossWeight / 3.0;
            if (ox + 1u < pc.outWidth) {
                uint rIdx = oIdx + 1u;
                float3 err = (gFwdOut[rIdx].predRgbAlpha.xyz - pred) - (gGtKaris[rIdx].xyz - gt);
                pixLoss += wGrad * (charbVal(err.x, pc.charbEpsilon) +
                                    charbVal(err.y, pc.charbEpsilon) +
                                    charbVal(err.z, pc.charbEpsilon));
                dOut -= wGrad * float3(
                    charbDeriv(err.x, pc.charbEpsilon),
                    charbDeriv(err.y, pc.charbEpsilon),
                    charbDeriv(err.z, pc.charbEpsilon));
            }
            if (ox > 0u) {
                uint lIdx = oIdx - 1u;
                float3 err = (pred - gFwdOut[lIdx].predRgbAlpha.xyz) - (gt - gGtKaris[lIdx].xyz);
                dOut += wGrad * float3(
                    charbDeriv(err.x, pc.charbEpsilon),
                    charbDeriv(err.y, pc.charbEpsilon),
                    charbDeriv(err.z, pc.charbEpsilon));
            }
            if (oy + 1u < pc.outHeight) {
                uint dIdx = oIdx + pc.outWidth;
                float3 err = (gFwdOut[dIdx].predRgbAlpha.xyz - pred) - (gGtKaris[dIdx].xyz - gt);
                pixLoss += wGrad * (charbVal(err.x, pc.charbEpsilon) +
                                    charbVal(err.y, pc.charbEpsilon) +
                                    charbVal(err.z, pc.charbEpsilon));
                dOut -= wGrad * float3(
                    charbDeriv(err.x, pc.charbEpsilon),
                    charbDeriv(err.y, pc.charbEpsilon),
                    charbDeriv(err.z, pc.charbEpsilon));
            }
            if (oy > 0u) {
                uint uIdx = oIdx - pc.outWidth;
                float3 err = (pred - gFwdOut[uIdx].predRgbAlpha.xyz) - (gt - gGtKaris[uIdx].xyz);
                dOut += wGrad * float3(
                    charbDeriv(err.x, pc.charbEpsilon),
                    charbDeriv(err.y, pc.charbEpsilon),
                    charbDeriv(err.z, pc.charbEpsilon));
            }
        }

        // 3. Temporal stability loss (weighted by history validity)
        float hv = clamp(rp.histRgbValid.w, 0.0, 1.0);
        if (pc.hasPrevGt != 0u && pc.tempLossWeight > 0.0 && hv > 0.0) {
            // Previous GT reprojected along this channel's motion (bilinear, >= 0), as on the CPU.
            float3 prevRef = (rp.inBounds != 0u)
                ? max(cynkpSampleBilinearRgb(gPrevGtKaris, pc.outWidth, pc.outHeight, rp.prevUv), float3(0.0))
                : gt;
            float wTemp = (pc.tempLossWeight * hv) / 3.0;
            float3 te = (pred - prevRef) * invDen;
            pixLoss += wTemp * (charbVal(te.x, pc.charbEpsilon) +
                                charbVal(te.y, pc.charbEpsilon) +
                                charbVal(te.z, pc.charbEpsilon));
            dOut += wTemp * float3(
                charbDeriv(te.x, pc.charbEpsilon),
                charbDeriv(te.y, pc.charbEpsilon),
                charbDeriv(te.z, pc.charbEpsilon)) * invDen;
        }

        // Exact chain rule to z[0..11]
        float g[12];
        float alpha = fo.predRgbAlpha.w;
        float alphaEff = fo.clampedHistAlphaE.w;
        float sigGamma = cynkpSigmoid(gLogits[zBase + 10u]);
        float sigExtra = cynkpSigmoid(gLogits[zBase + 11u]);

        float3 spatial = fo.spatialRgbExtra.xyz;
        float3 dSpatial;
        float3 spatialEff = spatial;

        if (pc.useWideBlend != 0u) {
            float beta = sigExtra;
            spatialEff = lerp(spatial, rp.wideOrDetailAux.xyz, beta);
            float dLossDBeta = (1.0 - alphaEff) * dot(dOut, rp.wideOrDetailAux.xyz - spatial);
            g[11] = dLossDBeta * beta * (1.0 - beta);
            dSpatial = dOut * ((1.0 - alphaEff) * (1.0 - beta));
        } else {
            float dLossDS = dot(dOut, rp.wideOrDetailAux.xyz);
            g[11] = dLossDS * pc.sharpenMax * sigExtra * (1.0 - sigExtra);
            dSpatial = dOut * (1.0 - alphaEff);
        }

        float dLossDAlpha = hv * dot(dOut, fo.clampedHistAlphaE.xyz - spatialEff);
        g[9] = dLossDAlpha * alpha * (1.0 - alpha);

        float dLossDGamma = alphaEff * dot(dOut, fo.dClampedDGamma.xyz);
        g[10] = dLossDGamma * (pc.gammaMax - pc.gammaMin) * sigGamma * (1.0 - sigGamma);

        // Softmax 3x3 Jacobian
        float kLogits[9];
        [ForceUnroll]
        for (int k = 0; k < 9; ++k) kLogits[k] = gLogits[zBase + uint(k)];
        float w[9];
        cynkpSoftmax9(kLogits, w);

        float3 nb[9];
        cynkpGatherKaris9(gInputHdr, pc.inWidth, pc.inHeight, rp.srcIdx, nb);
        float q[9];
        float qBar = 0.0;
        [ForceUnroll]
        for (int t = 0; t < 9; ++t) {
            q[t] = dot(dSpatial, nb[t]);
            qBar += w[t] * q[t];
        }

        [ForceUnroll]
        for (int j = 0; j < 9; ++j) {
            g[j] = w[j] * (q[j] - qBar);
        }

        [ForceUnroll]
        for (int k = 0; k < 12; ++k) {
            gOutGrads[zBase + uint(k)] = g[k];
        }
    }

    // Deterministic loss reduction: fixed-order tree in the workgroup, one partial per workgroup
    // (summed on the host in group order) - no float atomics, bit-reproducible across runs.
    sLossSum[lane] = pixLoss;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) sLossSum[lane] += sLossSum[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u) {
        uint group = gid.y * pc.groupsX + gid.x;
        gLossPartials[pc.lossSlot * pc.groupCount + group] = sLossSum[0] / float(pc.outWidth * pc.outHeight);
    }
}
