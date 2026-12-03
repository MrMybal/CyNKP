// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

module dilate_mv;

struct DilateMvPC {
    uint width;
    uint height;
};

[[vk::push_constant]]
ConstantBuffer<DilateMvPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float>    gDepth;
[[vk::binding(1, 0)]] StructuredBuffer<float2>   gMotionVectors;
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> gDilatedMv;
[[vk::binding(3, 0)]] RWStructuredBuffer<float>  gClosestDepth;

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainDilateMv(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;

    int iw = int(pc.width);
    int ih = int(pc.height);
    int cx = int(tid.x);
    int cy = int(tid.y);

    float minD = 1e30;
    float2 bestMv = float2(0.0, 0.0);

    [ForceUnroll]
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = clamp(cy + dy, 0, ih - 1);
        [ForceUnroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = clamp(cx + dx, 0, iw - 1);
            uint nIdx = uint(ny) * pc.width + uint(nx);
            float d = gDepth[nIdx];
            if (d < minD) {
                minD = d;
                bestMv = gMotionVectors[nIdx];
            }
        }
    }

    uint idx = tid.y * pc.width + tid.x;
    gDilatedMv[idx] = bestMv;
    gClosestDepth[idx] = minD;
}
