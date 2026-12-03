// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT
//
// Zero-spill FUSED inline VK_NV_cooperative_vector KPN kernel.
// Reads spatial pyramid + reprojected history -> packs CoopVec<half, 32> directly in registers
// -> evaluates the network with CyNNL's public cynnlMlpEvalCoopVecOut<HidN, 16> (CyNNL >= 0.3, zero-copy
// Optimal-Layout CoopVec weights) -> applies 3x3 Softmax KPN + temporal blend.

module kpn_predict_filter_coopvec;

import cynkp;
import cynkp_common_types;
import cynkp_kpn;
import cynnl;
import cynnl_coopvec;

#include "cynkp_constants.h"

struct KpnCoopVecPC {
    uint inWidth;
    uint inHeight;
    uint outWidth;
    uint outHeight;
    uint pyr1Width;
    uint pyr1Height;
    uint pyr2Width;
    uint pyr2Height;
    uint hiddenWidth;
    uint numLayers;
    uint useOptimalLayout;
    uint isPtMode;
    uint isSpecular;
    uint writeDebugAux;
    float gammaMin;
    float gammaMax;
    float sharpenMax;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
};

[[vk::push_constant]]
ConstantBuffer<KpnCoopVecPC> pc;

[[vk::binding(0, 0)]]  StructuredBuffer<float4>             gInputHdr;
[[vk::binding(1, 0)]]  StructuredBuffer<float4>             gPyr0Center;
[[vk::binding(2, 0)]]  StructuredBuffer<float4>             gPyr0Stats;
[[vk::binding(3, 0)]]  StructuredBuffer<float4>             gPyr1Stats;
[[vk::binding(4, 0)]]  StructuredBuffer<float4>             gPyr2Stats;
[[vk::binding(5, 0)]]  StructuredBuffer<GpuReprojPixel>     gReproj;
// Outputs
[[vk::binding(6, 0)]]  RWStructuredBuffer<float4>           gOutHistColor;
[[vk::binding(7, 0)]]  RWStructuredBuffer<float2>           gOutMoments;
[[vk::binding(8, 0)]]  RWStructuredBuffer<float>            gOutVariance;
[[vk::binding(9, 0)]]  RWStructuredBuffer<float>            gOutATrousScale;
[[vk::binding(10, 0)]] RWStructuredBuffer<float4>           gOutDebugAux;
// CyNNL zero-copy CoopVec read-only buffers
[[vk::binding(11, 0)]] StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers;
[[vk::binding(12, 0)]] ByteAddressBuffer                    gWeightBytes;
[[vk::binding(13, 0)]] ByteAddressBuffer                    gBiasBytes;

// Same 32 features as kpn_predict_filter.slang (shared cynkp_kpn module); CyNNL converts them to
// half when packing the CoopVec.
void buildCoopVecFeatures32(GpuReprojPixel rp, inout float x[CYNNL_MAX_HIDDEN]) {
    float feat[32];
    cynkpKpnFeatures32FromPyramid(gPyr0Center, gPyr0Stats, gPyr1Stats, gPyr2Stats,
                                  pc.inWidth, pc.pyr1Width, pc.pyr1Height, pc.pyr2Width, pc.pyr2Height,
                                  rp, feat);
    [ForceUnroll]
    for (int i = 0; i < 32; ++i) x[i] = feat[i];
}

CoopVec<half, 16> evalKpnCoopVec<int HidN>(float x[CYNNL_MAX_HIDDEN], CynnlActivationParams ap) {
    // Single network per VkNetwork: all per-network offsets are 0. paddedIn = 32 (kKpnInputDim).
    return cynnlMlpEvalCoopVecOut<HidN, 16>(x, 32u, pc.numLayers, 0u, 0u, 0u, pc.useOptimalLayout != 0u,
                                            gCoopLayers, gWeightBytes, gBiasBytes, ap);
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainKpnFusedCoopVec(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.outWidth || tid.y >= pc.outHeight) return;
    uint oIdx = tid.y * pc.outWidth + tid.x;
    GpuReprojPixel rp = gReproj[oIdx];

    float x[CYNNL_MAX_HIDDEN];
    buildCoopVecFeatures32(rp, x);

    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = pc.softplusBeta;
    ap.safeExpMaxLog = pc.safeExpMaxLog;

    CoopVec<half, 16> outV;
    // CyNNL selects the CoopVec backend only for hidden widths 16, 32, 64 and 128.
    if (pc.hiddenWidth == 16u)      outV = evalKpnCoopVec<16>(x, ap);
    else if (pc.hiddenWidth == 32u) outV = evalKpnCoopVec<32>(x, ap);
    else if (pc.hiddenWidth == 64u) outV = evalKpnCoopVec<64>(x, ap);
    else                            outV = evalKpnCoopVec<128>(x, ap);

    float z[12];
    [ForceUnroll]
    for (int k = 0; k < 12; ++k) z[k] = float(outV[k]);

    float3 nb[9];
    cynkpGatherKaris9(gInputHdr, pc.inWidth, pc.inHeight, rp.srcIdx, nb);
    KpnForward f = cynkpKpnForward(z, nb, rp, pc.isPtMode != 0u, pc.gammaMin, pc.gammaMax, pc.sharpenMax);
    float3 outRgb = max(f.predRgb, float3(0.0));
    float atrousScale = (pc.isPtMode != 0u) ? cynkpNeuralATrousScale(f.sigExtra, pc.isSpecular != 0u) : 0.0;

    KpnHistoryUpdate u = cynkpKpnHistoryUpdate(rp, outRgb, f.alphaEff, nb[4]);
    gOutHistColor[oIdx] = u.hist;
    gOutMoments[oIdx] = u.moments;
    gOutVariance[oIdx] = u.variance;
    gOutATrousScale[oIdx] = atrousScale;

    if (pc.writeDebugAux != 0u) {
        gOutDebugAux[oIdx] = float4(f.alphaEff, rp.boxStdDisocc.w, f.extraVal, min(u.hist.w / CYNKP_HISTORY_LEN_NORM, 1.0));
    }
}
