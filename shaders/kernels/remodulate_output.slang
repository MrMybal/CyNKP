// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

// Final output pass: inverse Karis tonemap and, in Modes 2 & 3, albedo remodulation
//   colorHdr = diffuseAlbedo * diffuse + specularAlbedo * specular + emissive.
// Each optional buffer has its own flag: a missing albedo/emissive falls back to (1, 0, 0) like
// the CPU reference, and an unbound denoised output is never written.

module remodulate_output;

import cynkp;

#include "cynkp_constants.h"

static const uint kRemodDiffAlbedo = CYNKP_REMOD_DIFF_ALBEDO;
static const uint kRemodSpecAlbedo = CYNKP_REMOD_SPEC_ALBEDO;
static const uint kRemodEmissive   = CYNKP_REMOD_EMISSIVE;
static const uint kRemodWriteDiff  = CYNKP_REMOD_WRITE_DIFF;
static const uint kRemodWriteSpec  = CYNKP_REMOD_WRITE_SPEC;

struct RemodPC {
    uint width;
    uint height;
    uint isPtMode;
    uint flags;     // kRemod* bits
};

[[vk::push_constant]]
ConstantBuffer<RemodPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float4>   gPrimaryKaris;
[[vk::binding(1, 0)]] StructuredBuffer<float4>   gSpecularKaris;
[[vk::binding(2, 0)]] StructuredBuffer<float4>   gDiffAlbedo;
[[vk::binding(3, 0)]] StructuredBuffer<float4>   gSpecAlbedo;
[[vk::binding(4, 0)]] StructuredBuffer<float4>   gEmissive;
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> gOutHdr;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> gOutDiffHdr;
[[vk::binding(7, 0)]] RWStructuredBuffer<float4> gOutSpecHdr;

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainRemodulateAndOutput(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    uint idx = tid.y * pc.width + tid.x;

    if (pc.isPtMode == 0u) {
        float3 hdr = cynkpKarisInverse(gPrimaryKaris[idx].xyz);
        gOutHdr[idx] = float4(hdr, 1.0);
    } else {
        float3 diffHdr = cynkpKarisInverse(gPrimaryKaris[idx].xyz);
        float3 specHdr = cynkpKarisInverse(gSpecularKaris[idx].xyz);
        if ((pc.flags & kRemodWriteDiff) != 0u) gOutDiffHdr[idx] = float4(diffHdr, 1.0);
        if ((pc.flags & kRemodWriteSpec) != 0u) gOutSpecHdr[idx] = float4(specHdr, 1.0);

        float3 dAlb = ((pc.flags & kRemodDiffAlbedo) != 0u) ? gDiffAlbedo[idx].xyz : float3(1.0);
        float3 sAlb = ((pc.flags & kRemodSpecAlbedo) != 0u) ? gSpecAlbedo[idx].xyz : float3(0.0);
        float3 emis = ((pc.flags & kRemodEmissive) != 0u)   ? gEmissive[idx].xyz   : float3(0.0);
        gOutHdr[idx] = float4(dAlb * diffHdr + sAlb * specHdr + emis, 1.0);
    }
}
