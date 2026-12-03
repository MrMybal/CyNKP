// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/core/math.hpp"

#include <algorithm>
#include <cmath>

namespace cynkp {

float halton(uint32_t index, uint32_t base) noexcept {
    float f = 1.0f;
    float r = 0.0f;
    uint32_t i = index;
    while (i > 0u) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(i % base);
        i /= base;
    }
    return r;
}

Vec2 haltonJitter2D(uint32_t frameIndex, uint32_t period) noexcept {
    const uint32_t p = std::max(1u, period);
    const uint32_t idx = (frameIndex % p) + 1u;
    return {
        halton(idx, 2u) - 0.5f,
        halton(idx, 3u) - 0.5f
    };
}

Vec3 karisTonemap(Vec3 hdr) noexcept {
    const Vec3 c{
        std::max(0.0f, hdr.x),
        std::max(0.0f, hdr.y),
        std::max(0.0f, hdr.z)
    };
    const float l = std::max(0.0f, luminance(c));
    const float inv = 1.0f / (1.0f + l);
    return c * inv;
}

Vec3 karisInverse(Vec3 ldr) noexcept {
    const Vec3 c{
        std::max(0.0f, ldr.x),
        std::max(0.0f, ldr.y),
        std::max(0.0f, ldr.z)
    };
    // Clamped below 1 so the inverse stays finite: HDR luminance <= kKarisMaxLuma / (1 - kKarisMaxLuma).
    const float l = std::clamp(luminance(c), 0.0f, kKarisMaxLuma);
    const float inv = 1.0f / std::max(1.0f - l, 5e-4f);
    return c * inv;
}

Vec3 rgbToYCoCg(Vec3 rgb) noexcept {
    const float y  =  0.25f * rgb.x + 0.50f * rgb.y + 0.25f * rgb.z;
    const float co =  0.50f * rgb.x                 - 0.50f * rgb.z;
    const float cg = -0.25f * rgb.x + 0.50f * rgb.y - 0.25f * rgb.z;
    return {y, co, cg};
}

Vec3 yCoCgToRgb(Vec3 ycocg) noexcept {
    const float tmp = ycocg.x - ycocg.z;
    const float r = tmp + ycocg.y;
    const float g = ycocg.x + ycocg.z;
    const float b = tmp - ycocg.y;
    return {r, g, b};
}

float sigmoid(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

Mat4 makeLookAtViewProj(Vec3 eye, Vec3 target, Vec3 upHint,
                        float fovYRad, float aspect,
                        float nearZ, float farZ) noexcept {
    const Vec3 fwd = normalize(target - eye);
    const Vec3 right = normalize(cross(fwd, upHint));
    const Vec3 up = cross(right, fwd);

    const float f = 1.0f / std::tan(0.5f * fovYRad);
    const float fx = f / std::max(aspect, 1e-4f);
    const float fy = f;
    const float nf = 1.0f / std::max(farZ - nearZ, 1e-4f);

    // View matrix: x' = dot(right, p - eye), y' = dot(up, p - eye), z' = dot(fwd, p - eye) (>0 forward)
    // Perspective: ndc.x = fx * x' / z', ndc.y = -fy * y' / z' (top-down UV), ndc.z = far * (z' - near) / ((far - near) * z')
    Mat4 vp{};
    const float rx = right.x, ry = right.y, rz = right.z;
    const float ux = up.x,    uy = up.y,    uz = up.z;
    const float zx = fwd.x,   zy = fwd.y,   zz = fwd.z;

    const float tx = -dot(right, eye);
    const float ty = -dot(up, eye);
    const float tz = -dot(fwd, eye);

    // Row 0: fx * view_row0
    vp.m[0]  = fx * rx;
    vp.m[1]  = fx * ry;
    vp.m[2]  = fx * rz;
    vp.m[3]  = fx * tx;

    // Row 1: -fy * view_row1 (image Y down)
    vp.m[4]  = -fy * ux;
    vp.m[5]  = -fy * uy;
    vp.m[6]  = -fy * uz;
    vp.m[7]  = -fy * ty;

    // Row 2: z_ndc = (far * z' - far * near) / (far - near)
    const float a = farZ * nf;
    const float b = -farZ * nearZ * nf;
    vp.m[8]  = a * zx;
    vp.m[9]  = a * zy;
    vp.m[10] = a * zz;
    vp.m[11] = a * tz + b;

    // Row 3: w = z'
    vp.m[12] = zx;
    vp.m[13] = zy;
    vp.m[14] = zz;
    vp.m[15] = tz;

    return vp;
}

Vec4 mulMat4Vec4(const Mat4& m, Vec4 v) noexcept {
    return {
        m.m[0] * v.x + m.m[1] * v.y + m.m[2] * v.z + m.m[3] * v.w,
        m.m[4] * v.x + m.m[5] * v.y + m.m[6] * v.z + m.m[7] * v.w,
        m.m[8] * v.x + m.m[9] * v.y + m.m[10] * v.z + m.m[11] * v.w,
        m.m[12] * v.x + m.m[13] * v.y + m.m[14] * v.z + m.m[15] * v.w
    };
}

Vec2 projectWorldToUv(const Mat4& viewProj, Vec3 worldPos, bool& valid) noexcept {
    const Vec4 clip = mulMat4Vec4(viewProj, Vec4{worldPos, 1.0f});
    if (clip.w <= 1e-5f) {
        valid = false;
        return {0.5f, 0.5f};
    }
    const float invW = 1.0f / clip.w;
    const float ndcX = clip.x * invW;
    const float ndcY = clip.y * invW;
    valid = true;
    return {ndcX * 0.5f + 0.5f, ndcY * 0.5f + 0.5f};
}

Vec2 computeVirtualSpecularMv(
    Vec2 curUv,
    Vec2 surfaceMv,
    float depth,
    Vec3 normal,
    float roughness,
    float hitDistance,
    const CameraInfo& curCam,
    const CameraInfo& prevCam) noexcept
{
    // Sky (depth near the far plane): no reflected parallax, keep the surface motion.
    if (hitDistance <= 1e-3f || depth <= 1e-3f || depth >= kSkyDepthFraction * curCam.farZ) {
        return surfaceMv;
    }

    // Reconstruct world-space view ray from curUv and camera basis
    const float tanHalf = std::tan(0.5f * curCam.fovYRad);
    const float ndcX = curUv.x * 2.0f - 1.0f;
    const float ndcY = 1.0f - curUv.y * 2.0f; // +Y up
    const Vec3 rayDir = normalize(
        curCam.forward +
        curCam.right * (ndcX * tanHalf * curCam.aspect) +
        curCam.up * (ndcY * tanHalf));

    const float viewCos = std::max(0.1f, dot(rayDir, curCam.forward));
    const float rayDist = depth / viewCos;

    // Virtual reflection image along view ray at distance (rayDist + hitDist) (NRD / Kajiya parallax trick)
    // For curved/planar mirrors, the virtual point lies along the view ray at distance (rayDist + hitDist)
    // or reflected position projected into previous camera.
    const Vec3 n = normalize(normal);
    const float ndotv = std::max(0.0f, dot(n, rayDir * -1.0f));
    const Vec3 virtualWorld = curCam.position + rayDir * (rayDist + hitDistance);

    bool valid = false;
    const Vec2 prevVirtualUv = projectWorldToUv(prevCam.viewProj, virtualWorld, valid);
    if (!valid) {
        return surfaceMv;
    }

    const Vec2 virtualMv = prevVirtualUv - curUv;

    // Smoothly blend between virtual specular MV (low roughness) and surface MV (high roughness)
    const float rough2 = std::clamp(roughness * roughness, 0.0f, 1.0f);
    const float parallaxWeight = (1.0f - rough2) * std::clamp(ndotv * 1.5f + 0.25f, 0.0f, 1.0f);
    return {
        surfaceMv.x * (1.0f - parallaxWeight) + virtualMv.x * parallaxWeight,
        surfaceMv.y * (1.0f - parallaxWeight) + virtualMv.y * parallaxWeight
    };
}

Vec3 sampleBilinearRgb(std::span<const Vec4> img, uint32_t w, uint32_t h, Vec2 uv) noexcept {
    if (w == 0u || h == 0u || img.empty()) return {};
    const float fx = std::clamp(uv.x * static_cast<float>(w) - 0.5f, 0.0f, static_cast<float>(w - 1u));
    const float fy = std::clamp(uv.y * static_cast<float>(h) - 0.5f, 0.0f, static_cast<float>(h - 1u));
    const uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
    const uint32_t y0 = static_cast<uint32_t>(std::floor(fy));
    const uint32_t x1 = std::min(x0 + 1u, w - 1u);
    const uint32_t y1 = std::min(y0 + 1u, h - 1u);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    const Vec3 c00 = img[static_cast<size_t>(y0) * w + x0].xyz();
    const Vec3 c10 = img[static_cast<size_t>(y0) * w + x1].xyz();
    const Vec3 c01 = img[static_cast<size_t>(y1) * w + x0].xyz();
    const Vec3 c11 = img[static_cast<size_t>(y1) * w + x1].xyz();

    const Vec3 top = lerp(c00, c10, tx);
    const Vec3 bot = lerp(c01, c11, tx);
    return lerp(top, bot, ty);
}

float sampleBilinearScalar(std::span<const float> img, uint32_t w, uint32_t h, Vec2 uv) noexcept {
    if (w == 0u || h == 0u || img.empty()) return 0.0f;
    const float fx = std::clamp(uv.x * static_cast<float>(w) - 0.5f, 0.0f, static_cast<float>(w - 1u));
    const float fy = std::clamp(uv.y * static_cast<float>(h) - 0.5f, 0.0f, static_cast<float>(h - 1u));
    const uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
    const uint32_t y0 = static_cast<uint32_t>(std::floor(fy));
    const uint32_t x1 = std::min(x0 + 1u, w - 1u);
    const uint32_t y1 = std::min(y0 + 1u, h - 1u);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    const float c00 = img[static_cast<size_t>(y0) * w + x0];
    const float c10 = img[static_cast<size_t>(y0) * w + x1];
    const float c01 = img[static_cast<size_t>(y1) * w + x0];
    const float c11 = img[static_cast<size_t>(y1) * w + x1];

    const float top = c00 * (1.0f - tx) + c10 * tx;
    const float bot = c01 * (1.0f - tx) + c11 * tx;
    return top * (1.0f - ty) + bot * ty;
}

Vec3 sampleCatmullRom5Tap(std::span<const Vec4> img, uint32_t w, uint32_t h, Vec2 uv) noexcept {
    if (w == 0u || h == 0u || img.empty()) return {};

    const float fw = static_cast<float>(w);
    const float fh = static_cast<float>(h);
    const float invW = 1.0f / fw;
    const float invH = 1.0f / fh;

    const float sx = uv.x * fw;
    const float sy = uv.y * fh;
    const float tcX = std::floor(sx - 0.5f) + 0.5f;
    const float tcY = std::floor(sy - 0.5f) + 0.5f;

    const float fX = sx - tcX;
    const float fY = sy - tcY;
    const float fX2 = fX * fX;
    const float fY2 = fY * fY;
    const float fX3 = fX2 * fX;
    const float fY3 = fY2 * fY;

    const float w0X = fX2 - 0.5f * (fX3 + fX);
    const float w1X = 1.5f * fX3 - 2.5f * fX2 + 1.0f;
    const float w3X = 0.5f * (fX3 - fX2);
    const float w2X = 1.0f - w0X - w1X - w3X;

    const float w0Y = fY2 - 0.5f * (fY3 + fY);
    const float w1Y = 1.5f * fY3 - 2.5f * fY2 + 1.0f;
    const float w3Y = 0.5f * (fY3 - fY2);
    const float w2Y = 1.0f - w0Y - w1Y - w3Y;

    const float w12X = w1X + w2X;
    const float w12Y = w1Y + w2Y;
    const float off12X = (std::fabs(w12X) > 1e-6f) ? (w2X / w12X) : 0.0f;
    const float off12Y = (std::fabs(w12Y) > 1e-6f) ? (w2Y / w12Y) : 0.0f;

    const float u0  = (tcX - 1.0f) * invW;
    const float u12 = (tcX + off12X) * invW;
    const float u3  = (tcX + 2.0f) * invW;

    const float v0  = (tcY - 1.0f) * invH;
    const float v12 = (tcY + off12Y) * invH;
    const float v3  = (tcY + 2.0f) * invH;

    // 5-tap cross-plus-center Catmull-Rom approximation (Jimenez / Karis)
    Vec3 sum{0.0f, 0.0f, 0.0f};
    float wSum = 0.0f;

    auto accum = [&](float u, float v, float weight) {
        sum += sampleBilinearRgb(img, w, h, {u, v}) * weight;
        wSum += weight;
    };

    accum(u12, v0,  w12X * w0Y);
    accum(u0,  v12, w0X  * w12Y);
    accum(u12, v12, w12X * w12Y);
    accum(u3,  v12, w3X  * w12Y);
    accum(u12, v3,  w12X * w3Y);

    return (std::fabs(wSum) > 1e-6f) ? (sum / wSum) : sum;
}

void dilateMotionVectors(std::span<const float> depth,
                         std::span<const Vec2> motionVectors,
                         uint32_t width, uint32_t height,
                         std::span<Vec2> outDilatedMv,
                         std::span<float> outClosestDepth) {
    const int32_t iw = static_cast<int32_t>(width);
    const int32_t ih = static_cast<int32_t>(height);

    cynnl::parallelFor(height, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0u; x < width; ++x) {
                float minD = 1e30f;
                Vec2 bestMv{0.0f, 0.0f};
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    const int32_t ny = std::clamp(static_cast<int32_t>(y) + dy, 0, ih - 1);
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        const int32_t nx = std::clamp(static_cast<int32_t>(x) + dx, 0, iw - 1);
                        const size_t nIdx = static_cast<size_t>(ny) * width + static_cast<size_t>(nx);
                        const float d = depth[nIdx];
                        if (d < minD) {
                            minD = d;
                            bestMv = motionVectors[nIdx];
                        }
                    }
                }
                const size_t idx = static_cast<size_t>(y) * width + x;
                outDilatedMv[idx] = bestMv;
                if (!outClosestDepth.empty()) {
                    outClosestDepth[idx] = minD;
                }
            }
        }
    }, 32u);
}

} // namespace cynkp
