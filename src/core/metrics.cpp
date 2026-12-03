// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/core/metrics.hpp"
#include "cynkp/core/math.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <vector>

namespace cynkp {

namespace {

inline float linearToSrgb(float x) noexcept {
    x = std::clamp(x, 0.0f, 1.0f);
    if (x <= 0.0031308f) return 12.92f * x;
    return 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

inline Vec3 acesFilm(Vec3 x) noexcept {
    x = maxVec(x, Vec3{0.0f});
    auto ch = [](float v) {
        const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
        return std::clamp((v * (a * v + b)) / (v * (c * v + d) + e), 0.0f, 1.0f);
    };
    return {ch(x.x), ch(x.y), ch(x.z)};
}

inline Vec3 tonemapForMetrics(Vec3 hdr) noexcept {
    // Reinhard / Karis display space in [0, 1] for stable HDR PSNR & SSIM
    const Vec3 t = karisTonemap(hdr);
    return {linearToSrgb(t.x), linearToSrgb(t.y), linearToSrgb(t.z)};
}

} // namespace

QualityMetrics computeImageMetrics(
    std::span<const Vec4> testHdr,
    std::span<const Vec4> refHdr,
    uint32_t width,
    uint32_t height,
    std::span<const float> disocclusionMask)
{
    QualityMetrics qm{};
    const size_t n = static_cast<size_t>(width) * height;
    if (n == 0u || testHdr.size() < n || refHdr.size() < n) {
        return qm;
    }

    std::vector<Vec3> imgA(n);
    std::vector<Vec3> imgB(n);

    double mseSum = 0.0;
    double maeSum = 0.0;
    double disoccMaeSum = 0.0;
    double disoccCount = 0.0;

    for (size_t i = 0; i < n; ++i) {
        imgA[i] = tonemapForMetrics(testHdr[i].xyz());
        imgB[i] = tonemapForMetrics(refHdr[i].xyz());

        const double dr = static_cast<double>(imgA[i].x) - static_cast<double>(imgB[i].x);
        const double dg = static_cast<double>(imgA[i].y) - static_cast<double>(imgB[i].y);
        const double db = static_cast<double>(imgA[i].z) - static_cast<double>(imgB[i].z);

        mseSum += (dr * dr + dg * dg + db * db) / 3.0;
        const double pixMae = (std::fabs(dr) + std::fabs(dg) + std::fabs(db)) / 3.0;
        maeSum += pixMae;

        if (i < disocclusionMask.size() && disocclusionMask[i] > 0.5f) {
            disoccMaeSum += pixMae;
            disoccCount += 1.0;
        }
    }

    const double mse = mseSum / static_cast<double>(n);
    qm.mae = maeSum / static_cast<double>(n);
    qm.psnrDb = (mse > 1e-12) ? (10.0 * std::log10(1.0 / mse)) : 100.0;
    qm.disocclusionMae = (disoccCount > 0.0) ? (disoccMaeSum / disoccCount) : 0.0;

    // Windowed SSIM on luma (7x7 box window, C1 = 0.01^2, C2 = 0.03^2)
    constexpr double kC1 = 0.01 * 0.01;
    constexpr double kC2 = 0.03 * 0.03;
    const int32_t rad = 3;
    const int32_t iw = static_cast<int32_t>(width);
    const int32_t ih = static_cast<int32_t>(height);

    std::vector<float> lumA(n);
    std::vector<float> lumB(n);
    for (size_t i = 0; i < n; ++i) {
        lumA[i] = luminance(imgA[i]);
        lumB[i] = luminance(imgB[i]);
    }

    double ssimSum = 0.0;
    uint32_t ssimCount = 0u;
    const uint32_t step = (width >= 256u && height >= 256u) ? 2u : 1u;

    for (uint32_t y = 0u; y < height; y += step) {
        for (uint32_t x = 0u; x < width; x += step) {
            double muA = 0.0, muB = 0.0;
            double varA = 0.0, varB = 0.0, covAB = 0.0;
            int32_t cnt = 0;
            for (int32_t dy = -rad; dy <= rad; ++dy) {
                const int32_t ny = std::clamp(static_cast<int32_t>(y) + dy, 0, ih - 1);
                for (int32_t dx = -rad; dx <= rad; ++dx) {
                    const int32_t nx = std::clamp(static_cast<int32_t>(x) + dx, 0, iw - 1);
                    const size_t idx = static_cast<size_t>(ny) * width + static_cast<size_t>(nx);
                    const double a = lumA[idx];
                    const double b = lumB[idx];
                    muA += a;
                    muB += b;
                    varA += a * a;
                    varB += b * b;
                    covAB += a * b;
                    ++cnt;
                }
            }
            const double invC = 1.0 / static_cast<double>(cnt);
            muA *= invC;
            muB *= invC;
            varA = std::max(0.0, varA * invC - muA * muA);
            varB = std::max(0.0, varB * invC - muB * muB);
            covAB = covAB * invC - muA * muB;

            const double num = (2.0 * muA * muB + kC1) * (2.0 * covAB + kC2);
            const double den = (muA * muA + muB * muB + kC1) * (varA + varB + kC2);
            ssimSum += num / std::max(den, 1e-12);
            ++ssimCount;
        }
    }
    qm.ssim = (ssimCount > 0u) ? (ssimSum / static_cast<double>(ssimCount)) : 1.0;
    return qm;
}

Status writePpmHdr(const std::filesystem::path& path,
                   std::span<const Vec4> imgHdr,
                   uint32_t width,
                   uint32_t height) {
    const size_t n = static_cast<size_t>(width) * height;
    if (n == 0u || imgHdr.size() < n) {
        return Status::error(StatusCode::InvalidArgument, "Invalid image dimensions for PPM export");
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::error(StatusCode::IoError, "Cannot open PPM file: " + path.string());
    }

    ofs << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> rgbBytes(n * 3u);
    for (size_t i = 0; i < n; ++i) {
        const Vec3 mapped = acesFilm(imgHdr[i].xyz());
        rgbBytes[i * 3u + 0u] = static_cast<uint8_t>(std::round(linearToSrgb(mapped.x) * 255.0f));
        rgbBytes[i * 3u + 1u] = static_cast<uint8_t>(std::round(linearToSrgb(mapped.y) * 255.0f));
        rgbBytes[i * 3u + 2u] = static_cast<uint8_t>(std::round(linearToSrgb(mapped.z) * 255.0f));
    }
    ofs.write(reinterpret_cast<const char*>(rgbBytes.data()), static_cast<std::streamsize>(rgbBytes.size()));
    return ofs.good() ? Status::success() : Status::error(StatusCode::IoError, "Failed writing PPM");
}

Status writePpmAlphaDisocclusionViz(const std::filesystem::path& path,
                                    std::span<const Vec4> debugAux,
                                    uint32_t width,
                                    uint32_t height) {
    const size_t n = static_cast<size_t>(width) * height;
    if (n == 0u || debugAux.size() < n) {
        return Status::error(StatusCode::InvalidArgument, "Invalid debugAux dimensions for PPM export");
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::error(StatusCode::IoError, "Cannot open viz PPM file: " + path.string());
    }

    ofs << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> rgbBytes(n * 3u);
    for (size_t i = 0; i < n; ++i) {
        // R = disocclusion, G = temporal alpha, B = sharpen / wideBlend
        const float r = std::clamp(debugAux[i].y, 0.0f, 1.0f);
        const float g = std::clamp(debugAux[i].x, 0.0f, 1.0f);
        const float b = std::clamp(debugAux[i].z, 0.0f, 1.0f);
        rgbBytes[i * 3u + 0u] = static_cast<uint8_t>(std::round(r * 255.0f));
        rgbBytes[i * 3u + 1u] = static_cast<uint8_t>(std::round(g * 255.0f));
        rgbBytes[i * 3u + 2u] = static_cast<uint8_t>(std::round(b * 255.0f));
    }
    ofs.write(reinterpret_cast<const char*>(rgbBytes.data()), static_cast<std::streamsize>(rgbBytes.size()));
    return ofs.good() ? Status::success() : Status::error(StatusCode::IoError, "Failed writing viz PPM");
}

} // namespace cynkp
