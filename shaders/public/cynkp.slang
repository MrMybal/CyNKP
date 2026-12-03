// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT
//
// Public inline Slang module for CyNKP (Cy Neural Kernel Prediction):
//   import cynkp;

module cynkp;

#include "cynkp_constants.h"

public static const uint CYNKP_INPUT_DIM   = CYNKP_KPN_INPUT_DIM;
public static const uint CYNKP_OUTPUT_DIM  = CYNKP_KPN_OUTPUT_DIM;
public static const uint CYNKP_KERNEL_TAPS = CYNKP_KPN_KERNEL_TAPS;

// ---------------------------------------------------------------------------
// Color space & reversible Karis HDR tonemapping (exact parity with CPU)
// ---------------------------------------------------------------------------
public float cynkpLuminance(float3 rgb) {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

public float3 cynkpKarisTonemap(float3 hdr) {
    float3 c = max(hdr, float3(0.0, 0.0, 0.0));
    float l = max(0.0, cynkpLuminance(c));
    return c / (1.0 + l);
}

public float3 cynkpKarisInverse(float3 ldr) {
    float3 c = max(ldr, float3(0.0, 0.0, 0.0));
    // Clamped below 1 so the inverse stays finite: HDR luminance <= CYNKP_KARIS_MAX_LUMA / (1 - it).
    float l = clamp(cynkpLuminance(c), 0.0, CYNKP_KARIS_MAX_LUMA);
    return c / max(1.0 - l, 5e-4);
}

public float3 cynkpRgbToYCoCg(float3 rgb) {
    float y  =  0.25 * rgb.x + 0.50 * rgb.y + 0.25 * rgb.z;
    float co =  0.50 * rgb.x                - 0.50 * rgb.z;
    float cg = -0.25 * rgb.x + 0.50 * rgb.y - 0.25 * rgb.z;
    return float3(y, co, cg);
}

public float3 cynkpYCoCgToRgb(float3 ycc) {
    float tmp = ycc.x - ycc.z;
    return float3(tmp + ycc.y, ycc.x + ycc.z, tmp - ycc.y);
}

public float3 cynkpHdrToKarisYCoCg(float3 hdr) {
    return cynkpRgbToYCoCg(cynkpKarisTonemap(hdr));
}

public float cynkpSigmoid(float x) {
    if (x >= 0.0) {
        float z = exp(-x);
        return 1.0 / (1.0 + z);
    }
    float z = exp(x);
    return z / (1.0 + z);
}

public float3 cynkpNormalizeSafe(float3 v) {
    float len = sqrt(dot(v, v));
    return (len > 1e-8) ? (v / len) : float3(0.0, 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// Bilinear & 5-tap Catmull-Rom sampling from StructuredBuffer<float4> / float
// ---------------------------------------------------------------------------
public float3 cynkpSampleBilinearRgb(StructuredBuffer<float4> img, uint w, uint h, float2 uv) {
    float fx = clamp(uv.x * float(w) - 0.5, 0.0, float(w - 1u));
    float fy = clamp(uv.y * float(h) - 0.5, 0.0, float(h - 1u));
    uint x0 = uint(floor(fx));
    uint y0 = uint(floor(fy));
    uint x1 = min(x0 + 1u, w - 1u);
    uint y1 = min(y0 + 1u, h - 1u);
    float tx = fx - float(x0);
    float ty = fy - float(y0);

    float3 c00 = img[y0 * w + x0].xyz;
    float3 c10 = img[y0 * w + x1].xyz;
    float3 c01 = img[y1 * w + x0].xyz;
    float3 c11 = img[y1 * w + x1].xyz;

    float3 top = lerp(c00, c10, tx);
    float3 bot = lerp(c01, c11, tx);
    return lerp(top, bot, ty);
}

public float cynkpSampleBilinearScalar(StructuredBuffer<float> img, uint w, uint h, float2 uv) {
    float fx = clamp(uv.x * float(w) - 0.5, 0.0, float(w - 1u));
    float fy = clamp(uv.y * float(h) - 0.5, 0.0, float(h - 1u));
    uint x0 = uint(floor(fx));
    uint y0 = uint(floor(fy));
    uint x1 = min(x0 + 1u, w - 1u);
    uint y1 = min(y0 + 1u, h - 1u);
    float tx = fx - float(x0);
    float ty = fy - float(y0);

    float c00 = img[y0 * w + x0];
    float c10 = img[y0 * w + x1];
    float c01 = img[y1 * w + x0];
    float c11 = img[y1 * w + x1];

    float top = lerp(c00, c10, tx);
    float bot = lerp(c01, c11, tx);
    return lerp(top, bot, ty);
}

public float3 cynkpSampleCatmullRom5Tap(StructuredBuffer<float4> img, uint w, uint h, float2 uv) {
    float fw = float(w);
    float fh = float(h);
    float invW = 1.0 / fw;
    float invH = 1.0 / fh;

    float sx = uv.x * fw;
    float sy = uv.y * fh;
    float tcX = floor(sx - 0.5) + 0.5;
    float tcY = floor(sy - 0.5) + 0.5;

    float fX = sx - tcX;
    float fY = sy - tcY;
    float fX2 = fX * fX;
    float fY2 = fY * fY;
    float fX3 = fX2 * fX;
    float fY3 = fY2 * fY;

    float w0X = fX2 - 0.5 * (fX3 + fX);
    float w1X = 1.5 * fX3 - 2.5 * fX2 + 1.0;
    float w3X = 0.5 * (fX3 - fX2);
    float w2X = 1.0 - w0X - w1X - w3X;

    float w0Y = fY2 - 0.5 * (fY3 + fY);
    float w1Y = 1.5 * fY3 - 2.5 * fY2 + 1.0;
    float w3Y = 0.5 * (fY3 - fY2);
    float w2Y = 1.0 - w0Y - w1Y - w3Y;

    float w12X = w1X + w2X;
    float w12Y = w1Y + w2Y;
    float off12X = (abs(w12X) > 1e-6) ? (w2X / w12X) : 0.0;
    float off12Y = (abs(w12Y) > 1e-6) ? (w2Y / w12Y) : 0.0;

    float u0  = (tcX - 1.0) * invW;
    float u12 = (tcX + off12X) * invW;
    float u3  = (tcX + 2.0) * invW;

    float v0  = (tcY - 1.0) * invH;
    float v12 = (tcY + off12Y) * invH;
    float v3  = (tcY + 2.0) * invH;

    float3 sum = float3(0.0, 0.0, 0.0);
    float wSum = 0.0;

    float wt;
    wt = w12X * w0Y;  sum += cynkpSampleBilinearRgb(img, w, h, float2(u12, v0))  * wt; wSum += wt;
    wt = w0X  * w12Y; sum += cynkpSampleBilinearRgb(img, w, h, float2(u0,  v12)) * wt; wSum += wt;
    wt = w12X * w12Y; sum += cynkpSampleBilinearRgb(img, w, h, float2(u12, v12)) * wt; wSum += wt;
    wt = w3X  * w12Y; sum += cynkpSampleBilinearRgb(img, w, h, float2(u3,  v12)) * wt; wSum += wt;
    wt = w12X * w3Y;  sum += cynkpSampleBilinearRgb(img, w, h, float2(u12, v3))  * wt; wSum += wt;

    return (abs(wSum) > 1e-6) ? (sum / wSum) : sum;
}

// ---------------------------------------------------------------------------
// Softmax 3x3 & Smooth YCoCg Soft Clamp (exact parity with CPU kpn.cpp)
// ---------------------------------------------------------------------------
public void cynkpSoftmax9(float logits[9], out float weights[9]) {
    float maxL = logits[0];
    [ForceUnroll]
    for (int i = 1; i < 9; ++i) {
        maxL = max(maxL, logits[i]);
    }
    float sumExp = 0.0;
    [ForceUnroll]
    for (int i = 0; i < 9; ++i) {
        float e = exp(clamp(logits[i] - maxL, -40.0, 0.0));
        weights[i] = e;
        sumExp += e;
    }
    float invSum = (sumExp > 1e-20) ? (1.0 / sumExp) : (1.0 / 9.0);
    [ForceUnroll]
    for (int i = 0; i < 9; ++i) {
        weights[i] *= invSum;
    }
}

public void cynkpSoftClampYCoCg(
    float3 histRgb,
    float3 meanYcc,
    float3 stdYcc,
    float gamma,
    out float3 clampedRgb,
    out float3 dClampedDGamma)
{
    float3 hYcc = cynkpRgbToYCoCg(histRgb);
    float3 cYcc;
    float3 dYcc;

    float sig0 = max(stdYcc.x, 1e-3);
    float r0 = max(gamma * sig0, 1e-4);
    float u0 = clamp((hYcc.x - meanYcc.x) / r0, -15.0, 15.0);
    float th0 = tanh(u0);
    cYcc.x = meanYcc.x + r0 * th0;
    dYcc.x = sig0 * (th0 - u0 * (1.0 - th0 * th0));

    float sig1 = max(stdYcc.y, 1e-3);
    float r1 = max(gamma * sig1, 1e-4);
    float u1 = clamp((hYcc.y - meanYcc.y) / r1, -15.0, 15.0);
    float th1 = tanh(u1);
    cYcc.y = meanYcc.y + r1 * th1;
    dYcc.y = sig1 * (th1 - u1 * (1.0 - th1 * th1));

    float sig2 = max(stdYcc.z, 1e-3);
    float r2 = max(gamma * sig2, 1e-4);
    float u2 = clamp((hYcc.z - meanYcc.z) / r2, -15.0, 15.0);
    float th2 = tanh(u2);
    cYcc.z = meanYcc.z + r2 * th2;
    dYcc.z = sig2 * (th2 - u2 * (1.0 - th2 * th2));

    clampedRgb = cynkpYCoCgToRgb(cYcc);
    dClampedDGamma = cynkpYCoCgToRgb(dYcc);
}

public struct CynkpCameraParams {
    public float4 posFov;       // .xyz = position, .w = fovYRad
    public float4 fwdAspect;    // .xyz = forward,  .w = aspect
    public float4 rightNear;    // .xyz = right,    .w = nearZ
    public float4 upFar;        // .xyz = up,       .w = farZ
    public float4 prevVpRow0;
    public float4 prevVpRow1;
    public float4 prevVpRow2;
    public float4 prevVpRow3;
};

public float2 cynkpComputeVirtualSpecularMv(
    float2 curUv,
    float2 surfaceMv,
    float depth,
    float3 normal,
    float roughness,
    float hitDistance,
    CynkpCameraParams cam)
{
    // Sky (depth near the far plane): no reflected parallax, keep the surface motion.
    if (hitDistance <= 1e-3 || depth <= 1e-3 || depth >= CYNKP_SKY_DEPTH_FRACTION * cam.upFar.w) {
        return surfaceMv;
    }

    float tanHalf = tan(0.5 * cam.posFov.w);
    float ndcX = curUv.x * 2.0 - 1.0;
    float ndcY = 1.0 - curUv.y * 2.0;
    float3 rayDir = cynkpNormalizeSafe(
        cam.fwdAspect.xyz +
        cam.rightNear.xyz * (ndcX * tanHalf * cam.fwdAspect.w) +
        cam.upFar.xyz * (ndcY * tanHalf));

    float viewCos = max(0.1, dot(rayDir, cam.fwdAspect.xyz));
    float rayDist = depth / viewCos;
    float3 n = cynkpNormalizeSafe(normal);
    float ndotv = max(0.0, dot(n, -rayDir));
    float3 virtualWorld = cam.posFov.xyz + rayDir * (rayDist + hitDistance);

    float4 vw = float4(virtualWorld, 1.0);
    float clipX = dot(cam.prevVpRow0, vw);
    float clipY = dot(cam.prevVpRow1, vw);
    float clipW = dot(cam.prevVpRow3, vw);
    if (clipW <= 1e-5) {
        return surfaceMv;
    }
    float invW = 1.0 / clipW;
    float2 prevVirtualUv = float2(clipX * invW * 0.5 + 0.5, clipY * invW * 0.5 + 0.5);
    float2 virtualMv = prevVirtualUv - curUv;

    float rough2 = clamp(roughness * roughness, 0.0, 1.0);
    float parallaxWeight = (1.0 - rough2) * clamp(ndotv * 1.5 + 0.25, 0.0, 1.0);
    return lerp(surfaceMv, virtualMv, parallaxWeight);
}
