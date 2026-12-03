// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

module feature_pyramid;

import cynkp;

struct PyramidPC {
    uint srcWidth;
    uint srcHeight;
    uint dstWidth;
    uint dstHeight;
};

[[vk::push_constant]]
ConstantBuffer<PyramidPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float4>   gInput;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> gOut0;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> gOut1;

// Pass 1A: HDR RGB -> Karis YCoCg into gOut0
[shader("compute")]
[numthreads(8, 8, 1)]
public void mainPyramidConvert(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.srcWidth || tid.y >= pc.srcHeight) return;
    uint idx = tid.y * pc.srcWidth + tid.x;
    float3 ycc = cynkpHdrToKarisYCoCg(gInput[idx].xyz);
    gOut0[idx] = float4(ycc, 0.0);
}

// Pass 1B: Level-0 3x3 mean/std (gOut1) + luma gradient magnitude into gOut0.w
// Here gInput = converted YCoCg buffer, gOut0 = level0Center, gOut1 = level0Stats
[shader("compute")]
[numthreads(8, 8, 1)]
public void mainPyramidLevel0Stats(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.srcWidth || tid.y >= pc.srcHeight) return;

    int iw = int(pc.srcWidth);
    int ih = int(pc.srcHeight);
    int cx = int(tid.x);
    int cy = int(tid.y);

    float3 sum = float3(0.0, 0.0, 0.0);
    float sumY2 = 0.0;
    [ForceUnroll]
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = clamp(cy + dy, 0, ih - 1);
        [ForceUnroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = clamp(cx + dx, 0, iw - 1);
            float3 c = gInput[uint(ny) * pc.srcWidth + uint(nx)].xyz;
            sum += c;
            sumY2 += c.x * c.x;
        }
    }

    float inv9 = 1.0 / 9.0;
    float3 mean = sum * inv9;
    float varY = max(0.0, sumY2 * inv9 - mean.x * mean.x);
    float stdY = sqrt(varY);

    int xm = max(0, cx - 1);
    int xp = min(iw - 1, cx + 1);
    int ym = max(0, cy - 1);
    int yp = min(ih - 1, cy + 1);

    float gx = gInput[uint(cy) * pc.srcWidth + uint(xp)].x - gInput[uint(cy) * pc.srcWidth + uint(xm)].x;
    float gy = gInput[uint(yp) * pc.srcWidth + uint(cx)].x - gInput[uint(ym) * pc.srcWidth + uint(cx)].x;

    uint idx = tid.y * pc.srcWidth + tid.x;
    float3 center = gInput[idx].xyz;
    gOut0[idx] = float4(center, sqrt(gx * gx + gy * gy));
    gOut1[idx] = float4(mean, stdY);
}

// Pass 1C: 2x2 downsample with Law of Total Variance (Level 0 -> 1 and Level 1 -> 2)
[shader("compute")]
[numthreads(8, 8, 1)]
public void mainPyramidDownsample2x(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.dstWidth || tid.y >= pc.dstHeight) return;

    uint sx0 = min(tid.x * 2u,      pc.srcWidth - 1u);
    uint sx1 = min(tid.x * 2u + 1u, pc.srcWidth - 1u);
    uint sy0 = min(tid.y * 2u,      pc.srcHeight - 1u);
    uint sy1 = min(tid.y * 2u + 1u, pc.srcHeight - 1u);

    float4 a = gInput[sy0 * pc.srcWidth + sx0];
    float4 b = gInput[sy0 * pc.srcWidth + sx1];
    float4 c = gInput[sy1 * pc.srcWidth + sx0];
    float4 d = gInput[sy1 * pc.srcWidth + sx1];

    float meanY  = 0.25 * (a.x + b.x + c.x + d.x);
    float meanCo = 0.25 * (a.y + b.y + c.y + d.y);
    float meanCg = 0.25 * (a.z + b.z + c.z + d.z);

    float meanInnerVar = 0.25 * (a.w * a.w + b.w * b.w + c.w * c.w + d.w * d.w);
    float da = a.x - meanY;
    float db = b.x - meanY;
    float dc = c.x - meanY;
    float dd = d.x - meanY;
    float betweenVar = 0.25 * (da * da + db * db + dc * dc + dd * dd);
    float totalStd = sqrt(max(0.0, meanInnerVar + betweenVar));

    gOut0[tid.y * pc.dstWidth + tid.x] = float4(meanY, meanCo, meanCg, totalStd);
}
