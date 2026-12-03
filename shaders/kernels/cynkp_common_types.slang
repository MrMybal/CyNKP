// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

module cynkp_common_types;

// Compact per-output-pixel state produced by TemporalReproject and consumed by PredictAndFilterKpn
public struct GpuReprojPixel {
    public float4 histRgbValid;     // .xyz = reprojected history Karis RGB, .w = histValid [0, 1]
    public float4 boxMeanLen;       // .xyz = 3x3 Karis YCoCg mean,          .w = histLen
    public float4 boxStdDisocc;     // .xyz = 3x3 Karis YCoCg std,           .w = disocc [0, 1]
    public float4 wideOrDetailAux;  // .xyz = wide blend or detail D_hp,     .w = auxChannel (reactive or log1p(hitDist)*0.2)
    public float4 momentsMvDepth;   // .xy  = prev moments (m1, m2),         .z = mvMagPx, .w = curDepth
    public float4 geomGrads;        // .x = depthGrad, .y = depthDisocc, .z = normalSpatialGrad, .w = normalDisocc
    public float4 phaseRough;       // .xy = subpixelPhase, .z = roughness, .w = reserved (0)
    // .xy = asuint(prevUv): previous-frame UV of this pixel along the channel's motion,
    // .z  = srcIdx: jitter-compensated input pixel index,
    // .w  = inBounds: 1 when history exists and prevUv lies inside the previous frame.
    // One uint4 so that the reprojection writes it with a single 16-byte store (the UV is bit-cast
    // from normal floats; the index stays an integer, never a denormal float).
    public uint4  prevUvSrcBounds;

    public property float2 prevUv   { get { return asfloat(prevUvSrcBounds.xy); } }
    public property uint   srcIdx   { get { return prevUvSrcBounds.z; } }
    public property uint   inBounds { get { return prevUvSrcBounds.w; } }
};

// Per-pixel compact KPN training context (neighbors stored separately as float4[9] or gathered on the fly)
public struct GpuTrainForwardOut {
    public float4 predRgbAlpha;     // .xyz = predicted Karis RGB, .w = alpha
    public float4 clampedHistAlphaE;// .xyz = clampedHistRgb,      .w = alphaEff
    public float4 dClampedDGamma;   // .xyz = dClamped/dGamma,     .w = gamma
    public float4 spatialRgbExtra;  // .xyz = spatialRgb,          .w = extraParam
};
