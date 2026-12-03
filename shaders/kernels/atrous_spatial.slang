// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

module atrous_spatial;

import cynkp;

struct ATrousPC {
    uint width;
    uint height;
    int  stepSize; // 1, 2, or 4
    uint isSpecular;
};

[[vk::push_constant]]
ConstantBuffer<ATrousPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float4>   gInKaris;
[[vk::binding(1, 0)]] StructuredBuffer<float>    gDepthOut;
[[vk::binding(2, 0)]] StructuredBuffer<float4>   gNormalRoughOut;
[[vk::binding(3, 0)]] StructuredBuffer<float>    gVarianceOut;
[[vk::binding(4, 0)]] StructuredBuffer<float>    gStrengthScale;
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> gOutKaris;

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainATrousStep(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;

    int iw = int(pc.width);
    int ih = int(pc.height);
    int cx = int(tid.x);
    int cy = int(tid.y);
    uint cIdx = tid.y * pc.width + tid.x;

    float4 center = gInKaris[cIdx];
    float cz = gDepthOut[cIdx];
    float4 cnr = gNormalRoughOut[cIdx];
    float3 cn = cynkpNormalizeSafe(cnr.xyz);
    float cr = cnr.w;
    float cLum = cynkpLuminance(center.xyz);
    float cVar = sqrt(max(0.0, gVarianceOut[cIdx]));
    float scale = clamp(gStrengthScale[cIdx], 0.1, 1.5);

    float sigmaLumaBase = (pc.isSpecular != 0u) ? 0.35 : 0.45;
    float phiZ = 0.04 * max(cz, 0.1) + 0.015;
    float phiL = (sigmaLumaBase * cVar + 0.03) * scale;
    float normPow = (pc.isSpecular != 0u) ? (16.0 + 96.0 * (1.0 - cr)) : 24.0;

    static const float kKernel[3] = {0.25, 0.5, 0.25};

    float3 sum = center.xyz;
    float wSum = 1.0;

    [ForceUnroll]
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = clamp(cy + dy * pc.stepSize, 0, ih - 1);
        [ForceUnroll]
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int nx = clamp(cx + dx * pc.stepSize, 0, iw - 1);
            uint nIdx = uint(ny) * pc.width + uint(nx);

            float4 nbr = gInKaris[nIdx];
            float nz = gDepthOut[nIdx];
            float4 nnr = gNormalRoughOut[nIdx];

            float wz = exp(-abs(cz - nz) / phiZ);
            float wn = pow(max(0.0, dot(cn, cynkpNormalizeSafe(nnr.xyz))), normPow);
            float wr = exp(-abs(cr - nnr.w) * 6.0);
            float wl = exp(-abs(cLum - cynkpLuminance(nbr.xyz)) / max(phiL, 1e-4));
            float wt = kKernel[dy + 1] * kKernel[dx + 1] * wz * wn * wr * wl * scale;

            sum += nbr.xyz * wt;
            wSum += wt;
        }
    }

    gOutKaris[cIdx] = float4(sum / max(wSum, 1e-6), center.w);
}
