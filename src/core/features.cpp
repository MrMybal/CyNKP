// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/core/features.hpp"
#include "cynkp/core/math.hpp"

#include <algorithm>
#include <cmath>

namespace cynkp {

namespace {

void downsampleStats2x(std::span<const Vec4> src, uint32_t sw, uint32_t sh,
                       std::vector<Vec4>& dst, uint32_t& dw, uint32_t& dh) {
    dw = std::max(1u, (sw + 1u) / 2u);
    dh = std::max(1u, (sh + 1u) / 2u);
    dst.resize(static_cast<size_t>(dw) * dh);

    cynnl::parallelFor(dh, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            const uint32_t sy0 = std::min(y * 2u, sh - 1u);
            const uint32_t sy1 = std::min(y * 2u + 1u, sh - 1u);
            for (uint32_t x = 0u; x < dw; ++x) {
                const uint32_t sx0 = std::min(x * 2u, sw - 1u);
                const uint32_t sx1 = std::min(x * 2u + 1u, sw - 1u);

                const Vec4 a = src[static_cast<size_t>(sy0) * sw + sx0];
                const Vec4 b = src[static_cast<size_t>(sy0) * sw + sx1];
                const Vec4 c = src[static_cast<size_t>(sy1) * sw + sx0];
                const Vec4 d = src[static_cast<size_t>(sy1) * sw + sx1];

                const float meanY  = 0.25f * (a.x + b.x + c.x + d.x);
                const float meanCo = 0.25f * (a.y + b.y + c.y + d.y);
                const float meanCg = 0.25f * (a.z + b.z + c.z + d.z);

                // Law of total variance across the 2x2 block: E[var] + Var(mean)
                const float meanInnerVar = 0.25f * (a.w * a.w + b.w * b.w + c.w * c.w + d.w * d.w);
                const float da = a.x - meanY;
                const float db = b.x - meanY;
                const float dc = c.x - meanY;
                const float dd = d.x - meanY;
                const float betweenVar = 0.25f * (da * da + db * db + dc * dc + dd * dd);
                const float totalStd = std::sqrt(std::max(0.0f, meanInnerVar + betweenVar));

                dst[static_cast<size_t>(y) * dw + x] = {meanY, meanCo, meanCg, totalStd};
            }
        }
    }, 32u);
}

} // namespace

void buildFeaturePyramid(std::span<const Vec4> hdrImg,
                         uint32_t width, uint32_t height,
                         FeaturePyramid& outPyr) {
    outPyr.width0 = width;
    outPyr.height0 = height;
    const size_t n = static_cast<size_t>(width) * height;
    outPyr.level0Center.resize(n);
    outPyr.level0Stats.resize(n);

    // Pre-convert to Karis YCoCg in level0Center.xyz first
    cynnl::parallelFor(height, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0u; x < width; ++x) {
                const size_t idx = static_cast<size_t>(y) * width + x;
                const Vec3 ycc = hdrToKarisYCoCg(hdrImg[idx].xyz());
                outPyr.level0Center[idx] = {ycc.x, ycc.y, ycc.z, 0.0f};
            }
        }
    }, 32u);

    const int32_t iw = static_cast<int32_t>(width);
    const int32_t ih = static_cast<int32_t>(height);

    // Compute 3x3 mean/std and finite-difference luma gradient for Level 0
    cynnl::parallelFor(height, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0u; x < width; ++x) {
                Vec3 sum{0.0f, 0.0f, 0.0f};
                float sumY2 = 0.0f;
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    const int32_t ny = std::clamp(static_cast<int32_t>(y) + dy, 0, ih - 1);
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        const int32_t nx = std::clamp(static_cast<int32_t>(x) + dx, 0, iw - 1);
                        const Vec4 c = outPyr.level0Center[static_cast<size_t>(ny) * width + static_cast<size_t>(nx)];
                        sum.x += c.x;
                        sum.y += c.y;
                        sum.z += c.z;
                        sumY2 += c.x * c.x;
                    }
                }
                const float inv9 = 1.0f / 9.0f;
                const Vec3 mean = sum * inv9;
                const float varY = std::max(0.0f, sumY2 * inv9 - mean.x * mean.x);
                const float stdY = std::sqrt(varY);

                const int32_t xm = std::max(0, static_cast<int32_t>(x) - 1);
                const int32_t xp = std::min(iw - 1, static_cast<int32_t>(x) + 1);
                const int32_t ym = std::max(0, static_cast<int32_t>(y) - 1);
                const int32_t yp = std::min(ih - 1, static_cast<int32_t>(y) + 1);

                const float gx = outPyr.level0Center[static_cast<size_t>(y) * width + static_cast<size_t>(xp)].x -
                                 outPyr.level0Center[static_cast<size_t>(y) * width + static_cast<size_t>(xm)].x;
                const float gy = outPyr.level0Center[static_cast<size_t>(yp) * width + x].x -
                                 outPyr.level0Center[static_cast<size_t>(ym) * width + x].x;

                const size_t idx = static_cast<size_t>(y) * width + x;
                outPyr.level0Center[idx].w = std::sqrt(gx * gx + gy * gy);
                outPyr.level0Stats[idx] = {mean.x, mean.y, mean.z, stdY};
            }
        }
    }, 32u);

    downsampleStats2x(outPyr.level0Stats, width, height, outPyr.level1Stats, outPyr.width1, outPyr.height1);
    downsampleStats2x(outPyr.level1Stats, outPyr.width1, outPyr.height1, outPyr.level2Stats, outPyr.width2, outPyr.height2);
}

void extractKpnFeatures32(const PixelFeatureInputs& in, std::span<float, kKpnInputDim> f) noexcept {
    // [0..2]: Level-0 center Karis YCoCg
    f[0]  = in.lvl0Center.x;
    f[1]  = in.lvl0Center.y;
    f[2]  = in.lvl0Center.z;

    // [3..5]: Level-0 3x3 mean Karis YCoCg
    f[3]  = in.lvl0Stats.x;
    f[4]  = in.lvl0Stats.y;
    f[5]  = in.lvl0Stats.z;

    // [6..7]: Level-0 spatial std & center-vs-mean residual
    f[6]  = std::clamp(in.lvl0Stats.w * 4.0f, 0.0f, 2.0f);
    f[7]  = std::clamp((in.lvl0Center.x - in.lvl0Stats.x) * 4.0f, -2.0f, 2.0f);

    // [8..10]: Level-1 (2x) pyramid context
    f[8]  = in.lvl1Stats.x;
    f[9]  = std::clamp(in.lvl1Stats.w * 4.0f, 0.0f, 2.0f);
    f[10] = std::clamp((in.lvl0Center.x - in.lvl1Stats.x) * 4.0f, -2.0f, 2.0f);

    // [11..13]: Level-2 (4x) pyramid context
    f[11] = in.lvl2Stats.x;
    f[12] = std::clamp(in.lvl2Stats.w * 4.0f, 0.0f, 2.0f);
    f[13] = std::clamp((in.lvl0Center.x - in.lvl2Stats.x) * 4.0f, -2.0f, 2.0f);

    // [14..16]: Reprojected history Karis YCoCg
    f[14] = in.histYCoCg.x;
    f[15] = in.histYCoCg.y;
    f[16] = in.histYCoCg.z;

    // [17..19]: Temporal delta (current - history)
    f[17] = std::clamp((in.lvl0Center.x - in.histYCoCg.x) * 4.0f, -2.0f, 2.0f);
    f[18] = std::clamp((in.lvl0Center.y - in.histYCoCg.y) * 4.0f, -2.0f, 2.0f);
    f[19] = std::clamp((in.lvl0Center.z - in.histYCoCg.z) * 4.0f, -2.0f, 2.0f);

    // [20]: Normalized accumulated history length
    f[20] = std::clamp(in.histLenNorm, 0.0f, 1.0f);

    // [21..23]: Depth + depth spatial gradient + depth disocclusion
    f[21] = std::clamp(std::log1p(std::max(0.0f, in.depth)) * 0.25f, 0.0f, 2.0f);
    f[22] = std::clamp(in.depthGrad * 0.25f, 0.0f, 2.0f);
    f[23] = std::clamp(in.depthDisocc * 0.25f, 0.0f, 2.0f);

    // [24..26]: Normal spatial gradient, normal temporal disocclusion, roughness
    f[24] = std::clamp(in.normalSpatialGrad * 2.0f, 0.0f, 2.0f);
    f[25] = std::clamp(in.normalDisocc * 2.0f, 0.0f, 2.0f);
    f[26] = std::clamp(in.roughness, 0.0f, 1.0f);

    // [27..28]: Motion vector magnitude & auxiliary (reactive mask or specular hitDist)
    f[27] = std::clamp(in.mvMagPixels * 0.1f, 0.0f, 2.0f);
    f[28] = std::clamp(in.auxChannel, 0.0f, 2.0f);

    // [29..30]: Jitter / subpixel phase in [0, 1]
    f[29] = std::clamp(in.subpixelPhase.x, 0.0f, 1.0f);
    f[30] = std::clamp(in.subpixelPhase.y, 0.0f, 1.0f);

    // [31]: Temporal luma std (or spatial luma gradient in Mode 1)
    f[31] = std::clamp(in.temporalStd * 4.0f + in.lvl0Center.w * 2.0f, 0.0f, 2.0f);
}

} // namespace cynkp
