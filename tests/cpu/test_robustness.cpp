// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT
//
// Robustness tests (audit C2, C3, C6, C7, C8, Q3): forged .cynkp files, model / mode validation,
// session misuse, input validation, missing albedos, Mode 3 on the CPU, and bit-exact history
// parity between the training helpers and inference.

#include "cynkp/core/serializer.hpp"
#include "cynkp/core/session_cpu.hpp"
#include "cynkp/core/synthetic_scene.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {

using Bytes = std::vector<uint8_t>;

cynkp::CynkpFileHeader readHeader(const Bytes& b) {
    cynkp::CynkpFileHeader h{};
    std::memcpy(&h, b.data(), sizeof(h));
    return h;
}

// Re-seal a forged file: payload CRC (table + payloads) then header CRC, so that only the
// structural checks of deserializeModel can reject it.
void reseal(Bytes& b) {
    cynkp::CynkpFileHeader h = readHeader(b);
    h.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(b.data() + sizeof(h), b.size() - sizeof(h)));
    h.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&h), 44u));
    std::memcpy(b.data(), &h, sizeof(h));
}

void writeHeader(Bytes& b, const cynkp::CynkpFileHeader& h) {
    std::memcpy(b.data(), &h, sizeof(h));
    reseal(b);
}

cynkp::CynkpSectionEntry readEntry(const Bytes& b, uint32_t i) {
    cynkp::CynkpSectionEntry e{};
    std::memcpy(&e, b.data() + sizeof(cynkp::CynkpFileHeader) + i * sizeof(e), sizeof(e));
    return e;
}

void writeEntry(Bytes& b, uint32_t i, const cynkp::CynkpSectionEntry& e) {
    std::memcpy(b.data() + sizeof(cynkp::CynkpFileHeader) + i * sizeof(e), &e, sizeof(e));
    reseal(b);
}

int findSection(const Bytes& b, const char* tag) {
    const auto h = readHeader(b);
    for (uint32_t i = 0u; i < h.sectionCount; ++i) {
        if (std::memcmp(readEntry(b, i).tag, tag, 4) == 0) return static_cast<int>(i);
    }
    return -1;
}

Bytes validDenoiseFile() {
    auto m = cynkp::NkpModel::createUntrained(cynkp::Mode::DenoiseNative, cynkp::Preset::Tiny, 3e-3f, 5ull);
    REQUIRE(m.ok());
    auto b = cynkp::serializeModel(m.value());
    REQUIRE(b.ok());
    return std::move(b.value());
}

void expectInvalid(const Bytes& b) {
    auto r = cynkp::deserializeModel(b);
    CHECK_FALSE(r.ok());
    if (!r.ok()) {
        CHECK((r.status().code == cynkp::StatusCode::InvalidFormat ||
               r.status().code == cynkp::StatusCode::Unsupported));
    }
}

} // namespace

TEST_CASE(".cynkp loader rejects forged section tables (C2)") {
    const Bytes good = validDenoiseFile();
    REQUIRE(cynkp::deserializeModel(good).ok());

    SUBCASE("offset + byteSize wraps around 2^64") {
        Bytes b = good;
        auto e = readEntry(b, 1u);
        e.offset = std::numeric_limits<uint64_t>::max() - 63u;
        e.byteSize = 128u;
        writeEntry(b, 1u, e);
        expectInvalid(b);
    }
    SUBCASE("section pointing into the header / section table") {
        Bytes b = good;
        auto e = readEntry(b, 0u);
        e.offset = 0u;
        e.byteSize = sizeof(cynkp::CynkpMetadata);
        e.crc32 = cynnl::crc32(std::span<const uint8_t>(b.data(), e.byteSize));
        writeEntry(b, 0u, e);
        expectInvalid(b);
    }
    SUBCASE("duplicate NNDF section") {
        Bytes b = good;
        const int nndf = findSection(b, "NNDF");
        const int nnsp = findSection(b, "NNSP");
        REQUIRE(nndf >= 0);
        REQUIRE(nnsp >= 0);
        writeEntry(b, static_cast<uint32_t>(nnsp), readEntry(b, static_cast<uint32_t>(nndf)));
        expectInvalid(b);
    }
    SUBCASE("absurd section count") {
        Bytes b = good;
        auto h = readHeader(b);
        h.sectionCount = 100000u;
        writeHeader(b, h);
        expectInvalid(b);
    }
    SUBCASE("missing META") {
        Bytes b = good;
        const int meta = findSection(b, "META");
        REQUIRE(meta >= 0);
        auto e = readEntry(b, static_cast<uint32_t>(meta));
        std::memcpy(e.tag, "XXXX", 4);
        writeEntry(b, static_cast<uint32_t>(meta), e);
        expectInvalid(b);
    }
}

TEST_CASE(".cynkp loader rejects inconsistent headers and metadata (C3)") {
    const Bytes good = validDenoiseFile();

    SUBCASE("header dimensions other than 32 -> 12") {
        Bytes b = good;
        auto h = readHeader(b);
        h.inputDim = 31u;
        writeHeader(b, h);
        expectInvalid(b);
    }
    SUBCASE("Mode 1 header on a two-network file") {
        Bytes b = good;
        auto h = readHeader(b);
        h.mode = static_cast<uint8_t>(cynkp::Mode::UpscaleRaster);
        writeHeader(b, h);
        expectInvalid(b);
    }
    SUBCASE("unknown header flags") {
        Bytes b = good;
        auto h = readHeader(b);
        h.flags |= 0x80u;
        writeHeader(b, h);
        expectInvalid(b);
    }

    auto forgeMeta = [&](auto&& mutate) {
        Bytes b = good;
        const int meta = findSection(b, "META");
        REQUIRE(meta >= 0);
        auto e = readEntry(b, static_cast<uint32_t>(meta));
        cynkp::CynkpMetadata m{};
        std::memcpy(&m, b.data() + e.offset, sizeof(m));
        mutate(m);
        std::memcpy(b.data() + e.offset, &m, sizeof(m));
        e.crc32 = cynnl::crc32(std::span<const uint8_t>(b.data() + e.offset, sizeof(m)));
        writeEntry(b, static_cast<uint32_t>(meta), e);
        return b;
    };
    SUBCASE("gammaMin >= gammaMax") {
        expectInvalid(forgeMeta([](cynkp::CynkpMetadata& m) { m.gammaMin = 4.0f; m.gammaMax = 1.0f; }));
    }
    SUBCASE("non-finite gamma") {
        expectInvalid(forgeMeta([](cynkp::CynkpMetadata& m) { m.gammaMax = std::numeric_limits<float>::quiet_NaN(); }));
    }
    SUBCASE("unknown feature schema") {
        expectInvalid(forgeMeta([](cynkp::CynkpMetadata& m) { m.featureSchemaVersion = 7u; }));
    }
}

TEST_CASE("Model validation: channel layout, network shape, atomic save") {
    auto m1 = cynkp::NkpModel::createUntrained(cynkp::Mode::UpscaleRaster, cynkp::Preset::Tiny, 3e-3f, 1ull);
    REQUIRE(m1.ok());
    CHECK(cynkp::validateModelForMode(m1.value(), cynkp::Mode::UpscaleRaster).ok());
    CHECK_FALSE(cynkp::validateModelForMode(m1.value(), cynkp::Mode::DenoiseNative).ok());

    // A network that is not 32 -> 12 can be neither saved nor used by a session.
    auto bad = cynkp::NkpModel::createUntrained(cynkp::Mode::UpscaleRaster, cynkp::Preset::Tiny, 3e-3f, 2ull);
    REQUIRE(bad.ok());
    auto badCfg = cynkp::makeKpnNetworkConfig(cynkp::Preset::Tiny);
    badCfg.mlp.outputDim = 9u;
    auto badNet = cynnl::CpuNetwork::create(badCfg);
    REQUIRE(badNet.ok());
    bad.value().primaryNet = std::move(badNet.value());
    CHECK_FALSE(cynkp::validateModelForMode(bad.value(), cynkp::Mode::UpscaleRaster).ok());
    CHECK_FALSE(cynkp::serializeModel(bad.value()).ok());
    cynkp::CpuSessionConfig scfg{};
    scfg.mode = cynkp::Mode::UpscaleRaster;
    scfg.outputWidth = 8u;
    scfg.outputHeight = 8u;
    CHECK_FALSE(cynkp::CpuNkpSession::create(scfg, &bad.value()).ok());

    // Atomic save: the temporary file never survives a successful save.
    const auto dir = std::filesystem::temp_directory_path() / "cynkp_test_atomic_save";
    std::filesystem::create_directories(dir);
    const auto path = dir / "m.cynkp";
    REQUIRE(cynkp::saveModelToFile(m1.value(), path).ok());
    REQUIRE(cynkp::saveModelToFile(m1.value(), path).ok()); // overwrite
    CHECK(std::filesystem::exists(path));
    CHECK_FALSE(std::filesystem::exists(dir / "m.cynkp.tmp"));
    CHECK(cynkp::loadModelFromFile(path).ok());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("CpuNkpSession refuses misuse instead of crashing (C7, C8)") {
    auto model = cynkp::NkpModel::createUntrained(cynkp::Mode::UpscaleRaster, cynkp::Preset::Tiny, 3e-3f, 3ull);
    REQUIRE(model.ok());

    cynkp::SyntheticSceneConfig sc{};
    sc.inputWidth = 16u; sc.inputHeight = 16u;
    sc.outputWidth = 32u; sc.outputHeight = 32u;
    sc.numFrames = 2u;
    sc.seed = 11ull;
    const auto seq = cynkp::generateSyntheticSequence(cynkp::Mode::UpscaleRaster, sc);

    cynkp::CpuSessionConfig cfg{};
    cfg.mode = cynkp::Mode::UpscaleRaster;
    cfg.backend = cynkp::Backend::Analytical;
    cfg.outputWidth = 32u;
    cfg.outputHeight = 32u;
    auto sRes = cynkp::CpuNkpSession::create(cfg, nullptr);
    REQUIRE(sRes.ok());
    auto& sess = sRes.value();

    // No model: switching to NeuralCpu is refused, the session keeps working analytically.
    CHECK_FALSE(sess.setBackend(cynkp::Backend::NeuralCpu).ok());
    CHECK_FALSE(sess.setBackend(cynkp::Backend::NeuralGpuAuto).ok());
    cynkp::FrameOutputs out{};
    CHECK(sess.processFrame(seq[0].asFrameInputs(true), out).ok());

    // A model of the other channel layout is refused.
    auto ptModel = cynkp::NkpModel::createUntrained(cynkp::Mode::DenoiseNative, cynkp::Preset::Tiny, 3e-3f, 4ull);
    REQUIRE(ptModel.ok());
    CHECK_FALSE(sess.setModel(&ptModel.value()).ok());

    // Neural with a model, then setModel(nullptr) is refused while NeuralCpu is active.
    REQUIRE(sess.setModel(&model.value()).ok());
    REQUIRE(sess.setBackend(cynkp::Backend::NeuralCpu).ok());
    CHECK(sess.processFrame(seq[1].asFrameInputs(false), out).ok());
    CHECK_FALSE(sess.setModel(nullptr).ok());

    // setModel with another model rebuilds the inference workspaces (different hidden width).
    auto ultra = cynkp::NkpModel::createUntrained(cynkp::Mode::UpscaleRaster, cynkp::Preset::Ultra, 3e-3f, 5ull);
    REQUIRE(ultra.ok());
    REQUIRE(sess.setModel(&ultra.value()).ok());
    CHECK(sess.processFrame(seq[1].asFrameInputs(false), out).ok());
    for (const auto& c : out.colorHdr) {
        REQUIRE(std::isfinite(c.x));
    }

    // Undersized inputs and GT are reported, not read out of bounds.
    auto fi = seq[1].asFrameInputs(false);
    fi.depth = fi.depth.subspan(0, fi.depth.size() / 2u);
    CHECK(sess.processFrame(fi, out).code == cynkp::StatusCode::InvalidArgument);
    auto fi0 = seq[1].asFrameInputs(false);
    fi0.inputWidth = 0u;
    CHECK(sess.processFrame(fi0, out).code == cynkp::StatusCode::InvalidArgument);
    auto fiReact = seq[1].asFrameInputs(false);
    std::vector<float> tinyReactive(3u, 0.0f);
    fiReact.reactiveMask = tinyReactive;
    CHECK(sess.processFrame(fiReact, out).code == cynkp::StatusCode::InvalidArgument);

    cynkp::KpnTrainingBatch batch{};
    const std::span<const cynkp::Vec4> shortGt(seq[1].gtColorHdr.data(), 10u);
    CHECK(sess.extractTrainingBatches(fi0, seq[1].gtColorHdr, {}, batch).code == cynkp::StatusCode::InvalidArgument);
    CHECK(sess.extractTrainingBatches(seq[1].asFrameInputs(false), shortGt, {}, batch).code == cynkp::StatusCode::InvalidArgument);
    // commit without extract, then with logits of the wrong size
    std::vector<float> logits(32u * 32u * cynkp::kKpnOutputDim, 0.0f);
    CHECK_FALSE(sess.commitTrainingHistory(batch, logits).ok());
    REQUIRE(sess.extractTrainingBatches(seq[1].asFrameInputs(false), seq[1].gtColorHdr, {}, batch).ok());
    CHECK_FALSE(sess.commitTrainingHistory(batch, std::span<const float>(logits.data(), 12u)).ok());
    CHECK(sess.commitTrainingHistory(batch, logits).ok());
}

TEST_CASE("Modes 2/3 on the CPU: missing albedos fall back to (1, 0, 0), Mode 3 runs") {
    for (const cynkp::Mode mode : {cynkp::Mode::DenoiseNative, cynkp::Mode::JointDenoiseUpscale}) {
        cynkp::SyntheticSceneConfig sc{};
        sc.inputWidth = 16u; sc.inputHeight = 16u;
        sc.outputWidth = (mode == cynkp::Mode::DenoiseNative) ? 16u : 32u;
        sc.outputHeight = sc.outputWidth;
        sc.numFrames = 3u;
        sc.gtSpp = 4u;
        sc.seed = 21ull;
        const auto seq = cynkp::generateSyntheticSequence(mode, sc);

        auto model = cynkp::NkpModel::createUntrained(mode, cynkp::Preset::Tiny, 3e-3f, 6ull);
        REQUIRE(model.ok());
        for (const cynkp::Backend be : {cynkp::Backend::Analytical, cynkp::Backend::NeuralCpu}) {
            cynkp::CpuSessionConfig cfg{};
            cfg.mode = mode;
            cfg.backend = be;
            cfg.outputWidth = sc.outputWidth;
            cfg.outputHeight = sc.outputHeight;
            auto sRes = cynkp::CpuNkpSession::create(cfg, &model.value());
            REQUIRE(sRes.ok());
            cynkp::FrameOutputs out{};
            for (uint32_t f = 0u; f < seq.size(); ++f) {
                auto fi = seq[f].asFrameInputs(f == 0u);
                fi.diffuseAlbedoOut = {};
                fi.specularAlbedoOut = {};
                fi.emissiveOut = {};
                REQUIRE(sRes.value().processFrame(fi, out).ok());
            }
            REQUIRE(out.colorHdr.size() == out.denoisedDiff.size());
            for (size_t i = 0; i < out.colorHdr.size(); ++i) {
                REQUIRE(std::isfinite(out.colorHdr[i].x));
                CHECK(out.colorHdr[i].x == doctest::Approx(out.denoisedDiff[i].x));
                CHECK(out.colorHdr[i].y == doctest::Approx(out.denoisedDiff[i].y));
                CHECK(out.colorHdr[i].z == doctest::Approx(out.denoisedDiff[i].z));
            }
        }
    }
}

TEST_CASE("Training history matches inference history exactly (C6)") {
    // Session A runs processFrame with the master (non-EMA) weights; session B runs the training
    // helpers (extract -> infer with the same weights -> commit). Both must hold the same history,
    // so their next processFrame outputs are identical.
    for (const cynkp::Mode mode : {cynkp::Mode::UpscaleRaster, cynkp::Mode::JointDenoiseUpscale}) {
        const bool isPt = cynkp::modeHasSeparateSpecular(mode);
        cynkp::SyntheticSceneConfig sc{};
        sc.inputWidth = 16u; sc.inputHeight = 16u;
        sc.outputWidth = 32u; sc.outputHeight = 32u;
        sc.numFrames = 5u;
        sc.gtSpp = 4u;
        sc.seed = 31ull;
        const auto seq = cynkp::generateSyntheticSequence(mode, sc);
        auto model = cynkp::NkpModel::createUntrained(mode, cynkp::Preset::Tiny, 3e-3f, 8ull);
        REQUIRE(model.ok());

        cynkp::CpuSessionConfig cfg{};
        cfg.mode = mode;
        cfg.backend = cynkp::Backend::NeuralCpu;
        cfg.outputWidth = sc.outputWidth;
        cfg.outputHeight = sc.outputHeight;
        cfg.useEmaWeights = false;
        auto aRes = cynkp::CpuNkpSession::create(cfg, &model.value());
        auto bRes = cynkp::CpuNkpSession::create(cfg, &model.value());
        REQUIRE(aRes.ok());
        REQUIRE(bRes.ok());
        auto& a = aRes.value();
        auto& b = bRes.value();

        const uint32_t nOut = sc.outputWidth * sc.outputHeight;
        cynkp::KpnTrainingBatch bp{}, bs{};
        std::vector<float> lp(static_cast<size_t>(nOut) * cynkp::kKpnOutputDim);
        std::vector<float> ls(lp.size());
        cynkp::FrameOutputs outA{}, outB{};
        const uint32_t last = static_cast<uint32_t>(seq.size()) - 1u;
        for (uint32_t f = 0u; f < last; ++f) {
            const auto fi = seq[f].asFrameInputs(f == 0u);
            REQUIRE(a.processFrame(fi, outA).ok());
            const auto& gtP = isPt ? seq[f].gtDiffuseDemod : seq[f].gtColorHdr;
            REQUIRE(b.extractTrainingBatches(fi, gtP, seq[f].gtSpecularDemod, bp, isPt ? &bs : nullptr).ok());
            REQUIRE(model.value().primaryNet.tryInfer(bp.features, lp, nOut, false).ok());
            if (isPt) {
                REQUIRE(model.value().specularNet->tryInfer(bs.features, ls, nOut, false).ok());
            }
            REQUIRE(b.commitTrainingHistory(bp, lp, isPt ? &bs : nullptr,
                                            isPt ? std::span<const float>(ls) : std::span<const float>{}).ok());
        }
        REQUIRE(a.processFrame(seq[last].asFrameInputs(false), outA).ok());
        REQUIRE(b.processFrame(seq[last].asFrameInputs(false), outB).ok());
        REQUIRE(outA.colorHdr.size() == outB.colorHdr.size());
        float maxDiff = 0.0f;
        for (size_t i = 0; i < outA.colorHdr.size(); ++i) {
            maxDiff = std::max(maxDiff, std::fabs(outA.colorHdr[i].x - outB.colorHdr[i].x));
            maxDiff = std::max(maxDiff, std::fabs(outA.colorHdr[i].y - outB.colorHdr[i].y));
            maxDiff = std::max(maxDiff, std::fabs(outA.colorHdr[i].z - outB.colorHdr[i].z));
        }
        MESSAGE(std::string(cynkp::modeName(mode)), ": max |inference - training-history| = ", maxDiff);
        CHECK(maxDiff <= 1e-5f);
    }
}
