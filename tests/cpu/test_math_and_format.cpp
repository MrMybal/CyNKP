// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/core/kpn.hpp"
#include "cynkp/core/math.hpp"
#include "cynkp/core/serializer.hpp"

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <vector>

TEST_CASE("Halton(2,3) jitter bounds and discrepancy") {
    float meanX = 0.0f, meanY = 0.0f;
    constexpr uint32_t kN = 16u;
    for (uint32_t f = 0u; f < kN; ++f) {
        const auto j = cynkp::haltonJitter2D(f, kN);
        CHECK(j.x >= -0.5f);
        CHECK(j.x < 0.5f);
        CHECK(j.y >= -0.5f);
        CHECK(j.y < 0.5f);
        meanX += j.x;
        meanY += j.y;
    }
    CHECK(std::fabs(meanX / static_cast<float>(kN)) < 0.1f);
    CHECK(std::fabs(meanY / static_cast<float>(kN)) < 0.1f);
    // Periodicity check
    const auto j0 = cynkp::haltonJitter2D(0u, kN);
    const auto j16 = cynkp::haltonJitter2D(kN, kN);
    CHECK(j0.x == doctest::Approx(j16.x));
    CHECK(j0.y == doctest::Approx(j16.y));
}

TEST_CASE("Reversible Karis tonemapping and YCoCg transforms") {
    cynnl::Rng rng(1234ull);
    for (int i = 0; i < 256; ++i) {
        const cynkp::Vec3 hdr{
            rng.nextUniform(0.0f, 15.0f),
            rng.nextUniform(0.0f, 15.0f),
            rng.nextUniform(0.0f, 15.0f)
        };
        const auto ldr = cynkp::karisTonemap(hdr);
        CHECK(cynkp::luminance(ldr) < 1.0f);
        const auto inv = cynkp::karisInverse(ldr);
        CHECK(inv.x == doctest::Approx(hdr.x).epsilon(1e-4));
        CHECK(inv.y == doctest::Approx(hdr.y).epsilon(1e-4));
        CHECK(inv.z == doctest::Approx(hdr.z).epsilon(1e-4));

        const auto ycc = cynkp::rgbToYCoCg(ldr);
        const auto back = cynkp::yCoCgToRgb(ycc);
        CHECK(back.x == doctest::Approx(ldr.x).epsilon(1e-5));
        CHECK(back.y == doctest::Approx(ldr.y).epsilon(1e-5));
        CHECK(back.z == doctest::Approx(ldr.z).epsilon(1e-5));
    }
}

TEST_CASE("Softmax 3x3 kernel energy conservation and convex hull guarantee") {
    cynnl::Rng rng(777ull);
    for (int trial = 0; trial < 128; ++trial) {
        std::array<float, 9> logits{};
        for (auto& v : logits) {
            v = (trial < 16) ? rng.nextUniform(-80.0f, 80.0f) : rng.nextUniform(-4.0f, 4.0f);
        }
        std::array<float, 9> w{};
        cynkp::softmax9(logits, w);

        float sum = 0.0f;
        for (float wi : w) {
            CHECK(std::isfinite(wi));
            CHECK(wi >= 0.0f);
            CHECK(wi <= 1.0f);
            sum += wi;
        }
        CHECK(sum == doctest::Approx(1.0f).epsilon(1e-6));
    }

    // Strict convex hull check on KPN spatial output
    cynkp::KpnPixelContext ctx{};
    cynkp::Vec3 lo{1e9f}, hi{-1e9f};
    for (uint32_t j = 0u; j < 9u; ++j) {
        ctx.neighbors[j] = {
            rng.nextUniform(0.1f, 0.9f),
            rng.nextUniform(0.1f, 0.9f),
            rng.nextUniform(0.1f, 0.9f)
        };
        lo = cynkp::minVec(lo, ctx.neighbors[j]);
        hi = cynkp::maxVec(hi, ctx.neighbors[j]);
    }
    ctx.histRgb = ctx.neighbors[4];
    ctx.boxMeanYCoCg = cynkp::rgbToYCoCg(ctx.neighbors[4]);
    ctx.boxStdYCoCg = {0.1f, 0.1f, 0.1f};
    ctx.histValid = 0.0f; // Pure spatial evaluation
    ctx.wideOrDetail = {0.0f};

    std::array<float, cynkp::kKpnOutputDim> z = {1.2f, -0.5f, 2.3f, 0.0f, 3.1f, -1.7f, 0.4f, 0.8f, -0.2f, 0.0f, 0.0f, -10.0f};
    cynkp::KpnHyperParams hp{};
    hp.useWideBlend = false;
    const auto dec = cynkp::evalKpnForward(z, ctx, hp);
    for (uint32_t c = 0u; c < 3u; ++c) {
        CHECK(dec.spatialRgb[c] >= lo[c] - 1e-5f);
        CHECK(dec.spatialRgb[c] <= hi[c] + 1e-5f);
    }
}

TEST_CASE("Catmull-Rom 5-tap reprojection preserves constants and linear ramps") {
    constexpr uint32_t kW = 16u, kH = 16u;
    std::vector<cynkp::Vec4> imgConst(kW * kH, cynkp::Vec4{0.35f, 0.62f, 0.18f, 1.0f});
    const auto cVal = cynkp::sampleCatmullRom5Tap(imgConst, kW, kH, {0.43f, 0.71f});
    CHECK(cVal.x == doctest::Approx(0.35f).epsilon(1e-5));
    CHECK(cVal.y == doctest::Approx(0.62f).epsilon(1e-5));
    CHECK(cVal.z == doctest::Approx(0.18f).epsilon(1e-5));

    // Linear ramp interior check
    std::vector<cynkp::Vec4> imgRamp(kW * kH);
    for (uint32_t y = 0u; y < kH; ++y) {
        for (uint32_t x = 0u; x < kW; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kW);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kH);
            imgRamp[y * kW + x] = {u, v, 0.5f * (u + v), 1.0f};
        }
    }
    const cynkp::Vec2 probe{0.47f, 0.53f};
    const auto rVal = cynkp::sampleCatmullRom5Tap(imgRamp, kW, kH, probe);
    CHECK(rVal.x == doctest::Approx(probe.x).epsilon(1e-3));
    CHECK(rVal.y == doctest::Approx(probe.y).epsilon(1e-3));
    CHECK(rVal.z == doctest::Approx(0.5f * (probe.x + probe.y)).epsilon(1e-3));
}

TEST_CASE(".cynkp binary serialization round-trip and CRC32 tamper detection") {
    // Mode 2 (DenoiseNative) has both primary (Diffuse) + Specular networks
    auto mRes = cynkp::NkpModel::createUntrained(cynkp::Mode::DenoiseNative, cynkp::Preset::Balanced, 3e-3f, 99ull);
    REQUIRE(mRes.ok());
    auto model = std::move(mRes.value());
    model.metadata.trainSteps = 42u;
    model.metadata.valPsnrDb = 31.25f;
    model.metadata.valSsim = 0.945f;

    auto bytesRes = cynkp::serializeModel(model);
    REQUIRE(bytesRes.ok());
    auto bytes = std::move(bytesRes.value());
    CHECK(bytes.size() > sizeof(cynkp::CynkpFileHeader));

    auto loadedRes = cynkp::deserializeModel(bytes);
    REQUIRE(loadedRes.ok());
    const auto& loaded = loadedRes.value();
    CHECK(loaded.mode == cynkp::Mode::DenoiseNative);
    CHECK(loaded.preset == cynkp::Preset::Balanced);
    CHECK(loaded.metadata.trainSteps == 42u);
    CHECK(loaded.metadata.valPsnrDb == doctest::Approx(31.25f));
    CHECK(loaded.specularNet.has_value());
    REQUIRE(loaded.primaryNet.mlpMasterParams().size() == model.primaryNet.mlpMasterParams().size());
    for (size_t i = 0; i < loaded.primaryNet.mlpMasterParams().size(); ++i) {
        CHECK(loaded.primaryNet.mlpMasterParams()[i] == doctest::Approx(model.primaryNet.mlpMasterParams()[i]));
    }

    // Corrupt a payload byte -> must fail with ChecksumMismatch
    auto badPayload = bytes;
    badPayload.back() ^= 0x5Au;
    auto errPayload = cynkp::deserializeModel(badPayload);
    CHECK(!errPayload.ok());
    CHECK(errPayload.status().code == cynkp::StatusCode::ChecksumMismatch);

    // Corrupt a header byte -> must fail with ChecksumMismatch
    auto badHeader = bytes;
    badHeader[12] ^= 0x01u;
    auto errHeader = cynkp::deserializeModel(badHeader);
    CHECK(!errHeader.ok());
    CHECK(errHeader.status().code == cynkp::StatusCode::ChecksumMismatch);
}
