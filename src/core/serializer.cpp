// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#include "cynkp/core/serializer.hpp"
#include "cynnl/core/serializer.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <string>

namespace cynkp {

namespace {

constexpr char kMagic[8] = {'C', 'Y', 'N', 'K', 'P', '\0', '\r', '\n'};

constexpr uint32_t kMaxSections = 16u;
constexpr uint16_t kKnownFlags = kCynkpFlagHasSpecular | kCynkpFlagUseWideBlend;

struct RawSection {
    char tag[4];
    std::vector<uint8_t> payload;
};

Status validateKpnNetwork(const cynnl::CpuNetwork& net, const char* name) {
    const cynnl::NetworkConfig& c = net.config();
    if (c.encoding.type != cynnl::EncodingType::Identity || c.encoding.inputDim != kKpnInputDim ||
        c.mlp.outputDim != kKpnOutputDim || c.networkCount != 1u) {
        return Status::error(StatusCode::InvalidFormat,
                             std::string(name) + " network is not a CyNKP KPN (identity 32 -> MLP -> 12, one network)");
    }
    return Status::success();
}

} // namespace

Status validateModelForMode(const NkpModel& model, Mode mode) {
    if (modeHasSeparateSpecular(model.mode) != modeHasSeparateSpecular(mode)) {
        return Status::error(StatusCode::InvalidArgument,
                             "Model channel layout does not match the session mode (Mode 1 vs Modes 2/3)");
    }
    if (auto st = validateKpnNetwork(model.primaryNet, "Primary"); !st.ok()) return st;
    if (modeHasSeparateSpecular(model.mode) != model.specularNet.has_value()) {
        return Status::error(StatusCode::InvalidFormat,
                             "Specular network must be present in Modes 2/3 and absent in Mode 1");
    }
    if (model.specularNet.has_value()) {
        if (auto st = validateKpnNetwork(*model.specularNet, "Specular"); !st.ok()) return st;
    }
    const KpnHyperParams& hp = model.hyperParams;
    if (!std::isfinite(hp.gammaMin) || !std::isfinite(hp.gammaMax) || !std::isfinite(hp.sharpenMax) ||
        !(hp.gammaMin > 0.0f) || !(hp.gammaMin < hp.gammaMax) || hp.sharpenMax < 0.0f) {
        return Status::error(StatusCode::InvalidFormat,
                             "Invalid KPN hyper-parameters (need finite 0 < gammaMin < gammaMax, sharpenMax >= 0)");
    }
    return Status::success();
}

Result<NkpModel> NkpModel::createUntrained(Mode mode, Preset preset, float learningRate, uint64_t seed) {
    NkpModel model{};
    model.mode = mode;
    model.preset = preset;
    model.hyperParams.useWideBlend = modeHasSeparateSpecular(mode);
    model.metadata.gammaMin = model.hyperParams.gammaMin;
    model.metadata.gammaMax = model.hyperParams.gammaMax;
    model.metadata.sharpenMax = model.hyperParams.sharpenMax;

    auto cfgPrimary = makeKpnNetworkConfig(preset, learningRate, seed);
    auto netRes = cynnl::CpuNetwork::create(cfgPrimary);
    if (!netRes.ok()) {
        return netRes.status();
    }
    model.primaryNet = std::move(netRes.value());

    if (modeHasSeparateSpecular(mode)) {
        auto cfgSpec = makeKpnNetworkConfig(preset, learningRate, seed + 1337ull);
        auto specRes = cynnl::CpuNetwork::create(cfgSpec);
        if (!specRes.ok()) {
            return specRes.status();
        }
        model.specularNet = std::move(specRes.value());
    }

    return model;
}

Result<std::vector<uint8_t>> serializeModel(const NkpModel& model, cynnl::SaveFlags nnFlags) {
    // Never write a file deserializeModel would refuse.
    if (auto st = validateModelForMode(model, model.mode); !st.ok()) return st;
    std::vector<RawSection> sections;

    // 1. META section
    {
        RawSection s{{'M', 'E', 'T', 'A'}, {}};
        s.payload.resize(sizeof(CynkpMetadata));
        CynkpMetadata meta = model.metadata;
        meta.gammaMin = model.hyperParams.gammaMin;
        meta.gammaMax = model.hyperParams.gammaMax;
        meta.sharpenMax = model.hyperParams.sharpenMax;
        std::memcpy(s.payload.data(), &meta, sizeof(CynkpMetadata));
        sections.push_back(std::move(s));
    }

    // 2. NNDF section (Primary / Diffuse .cynnl payload)
    {
        auto nnBytes = cynnl::serializeNetwork(model.primaryNet, nnFlags);
        if (!nnBytes.ok()) {
            return nnBytes.status();
        }
        sections.push_back(RawSection{{'N', 'N', 'D', 'F'}, std::move(nnBytes.value())});
    }

    // 3. Optional NNSP section (Specular .cynnl payload)
    const bool hasSpec = model.specularNet.has_value();
    if (hasSpec) {
        auto nnBytes = cynnl::serializeNetwork(*model.specularNet, nnFlags);
        if (!nnBytes.ok()) {
            return nnBytes.status();
        }
        sections.push_back(RawSection{{'N', 'N', 'S', 'P'}, std::move(nnBytes.value())});
    }

    // Layout: [Header (64)] [Section Table (32 * count)] [64-byte aligned payloads]
    const uint64_t tableEnd = sizeof(CynkpFileHeader) + sections.size() * sizeof(CynkpSectionEntry);
    uint64_t cursor = cynnl::alignUp64(tableEnd, kCynkpSectionAlignment);

    std::vector<CynkpSectionEntry> entries(sections.size());
    for (size_t i = 0; i < sections.size(); ++i) {
        entries[i] = CynkpSectionEntry{};
        std::memcpy(entries[i].tag, sections[i].tag, 4);
        entries[i].flags = 0u;
        entries[i].offset = cursor;
        entries[i].byteSize = sections[i].payload.size();
        entries[i].crc32 = cynnl::crc32(sections[i].payload);
        cursor = cynnl::alignUp64(cursor + entries[i].byteSize, kCynkpSectionAlignment);
    }

    std::vector<uint8_t> out(static_cast<size_t>(cursor), 0u);

    // Copy section table and payloads
    std::memcpy(out.data() + sizeof(CynkpFileHeader),
                entries.data(),
                entries.size() * sizeof(CynkpSectionEntry));

    for (size_t i = 0; i < sections.size(); ++i) {
        if (!sections[i].payload.empty()) {
            std::memcpy(out.data() + entries[i].offset,
                        sections[i].payload.data(),
                        sections[i].payload.size());
        }
    }

    CynkpFileHeader hdr{};
    std::memcpy(hdr.magic, kMagic, sizeof(kMagic));
    hdr.formatVersion = kCynkpFormatVersion;
    hdr.mode = static_cast<uint8_t>(model.mode);
    hdr.preset = static_cast<uint8_t>(model.preset);
    hdr.flags = 0u;
    if (hasSpec) hdr.flags |= kCynkpFlagHasSpecular;
    if (modeHasSeparateSpecular(model.mode)) hdr.flags |= kCynkpFlagUseWideBlend;
    hdr.inputDim = kKpnInputDim;
    hdr.outputDim = kKpnOutputDim;
    hdr.sectionCount = static_cast<uint32_t>(sections.size());
    hdr.headerSize = static_cast<uint32_t>(sizeof(CynkpFileHeader));
    hdr.totalFileSize = cursor;
    hdr.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(
        out.data() + sizeof(CynkpFileHeader), out.size() - sizeof(CynkpFileHeader)));
    hdr.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(&hdr), 44u));

    std::memcpy(out.data(), &hdr, sizeof(CynkpFileHeader));
    return out;
}

Result<NkpModel> deserializeModel(std::span<const uint8_t> bytes) {
    if (bytes.size() < sizeof(CynkpFileHeader)) {
        return Status::error(StatusCode::InvalidFormat, "CyNKP buffer too small for header");
    }

    CynkpFileHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(CynkpFileHeader));

    if (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0) {
        return Status::error(StatusCode::InvalidFormat, "Invalid CyNKP magic bytes");
    }
    if (hdr.formatVersion != kCynkpFormatVersion) {
        return Status::error(StatusCode::Unsupported, "Unsupported CyNKP format version");
    }
    if (hdr.headerSize != sizeof(CynkpFileHeader)) {
        return Status::error(StatusCode::InvalidFormat, "Unexpected CyNKP headerSize");
    }
    if (hdr.totalFileSize != bytes.size()) {
        return Status::error(StatusCode::InvalidFormat, "CyNKP totalFileSize mismatch");
    }

    const uint32_t expectedHdrCrc = cynnl::crc32(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(&hdr), 44u));
    if (hdr.headerCrc32 != expectedHdrCrc) {
        return Status::error(StatusCode::ChecksumMismatch, "CyNKP header CRC32 mismatch");
    }

    const uint32_t expectedPayloadCrc = cynnl::crc32(bytes.subspan(sizeof(CynkpFileHeader)));
    if (hdr.payloadCrc32 != expectedPayloadCrc) {
        return Status::error(StatusCode::ChecksumMismatch, "CyNKP payload CRC32 mismatch");
    }

    if (hdr.sectionCount == 0u || hdr.sectionCount > kMaxSections) {
        return Status::error(StatusCode::InvalidFormat, "Invalid CyNKP section count");
    }
    const uint64_t tableEnd = sizeof(CynkpFileHeader) + static_cast<uint64_t>(hdr.sectionCount) * sizeof(CynkpSectionEntry);
    if (tableEnd > bytes.size()) {
        return Status::error(StatusCode::InvalidFormat, "CyNKP section table truncated");
    }
    if (hdr.inputDim != kKpnInputDim || hdr.outputDim != kKpnOutputDim) {
        return Status::error(StatusCode::InvalidFormat, "CyNKP header dimensions are not 32 -> 12");
    }
    if ((hdr.flags & ~kKnownFlags) != 0u) {
        return Status::error(StatusCode::InvalidFormat, "Unknown CyNKP header flags");
    }
    if (hdr.mode > static_cast<uint8_t>(Mode::JointDenoiseUpscale) ||
        hdr.preset > static_cast<uint8_t>(Preset::Ultra)) {
        return Status::error(StatusCode::InvalidFormat, "Invalid mode or preset in CyNKP header");
    }

    NkpModel model{};
    model.mode = static_cast<Mode>(hdr.mode);
    model.preset = static_cast<Preset>(hdr.preset);
    const bool isPtMode = modeHasSeparateSpecular(model.mode);
    if (((hdr.flags & kCynkpFlagUseWideBlend) != 0u) != isPtMode ||
        ((hdr.flags & kCynkpFlagHasSpecular) != 0u) != isPtMode) {
        return Status::error(StatusCode::InvalidFormat, "CyNKP header flags do not match its mode");
    }
    model.hyperParams.useWideBlend = isPtMode;

    bool hasMeta = false;
    bool hasPrimary = false;
    bool hasSpecular = false;
    for (uint32_t i = 0u; i < hdr.sectionCount; ++i) {
        CynkpSectionEntry ent{};
        std::memcpy(&ent,
                    bytes.data() + sizeof(CynkpFileHeader) + static_cast<size_t>(i) * sizeof(CynkpSectionEntry),
                    sizeof(CynkpSectionEntry));

        // Overflow-free bounds: the payload lies after the section table and inside the file.
        if (ent.offset < tableEnd || ent.offset > bytes.size() || ent.byteSize > bytes.size() - ent.offset ||
            (ent.offset % kCynkpSectionAlignment) != 0u) {
            return Status::error(StatusCode::InvalidFormat, "CyNKP section out of bounds");
        }
        const auto payload = bytes.subspan(static_cast<size_t>(ent.offset), static_cast<size_t>(ent.byteSize));
        if (cynnl::crc32(payload) != ent.crc32) {
            return Status::error(StatusCode::ChecksumMismatch, "CyNKP section CRC32 mismatch");
        }

        auto takeOnce = [](bool& seen) {
            if (seen) return false;
            seen = true;
            return true;
        };
        if (std::memcmp(ent.tag, "META", 4) == 0) {
            if (!takeOnce(hasMeta)) return Status::error(StatusCode::InvalidFormat, "Duplicate META section");
            if (payload.size() != sizeof(CynkpMetadata)) {
                return Status::error(StatusCode::InvalidFormat, "META section has the wrong size");
            }
            std::memcpy(&model.metadata, payload.data(), sizeof(CynkpMetadata));
            if (model.metadata.featureSchemaVersion != 1u) {
                return Status::error(StatusCode::Unsupported, "Unsupported CyNKP feature schema version");
            }
            model.hyperParams.gammaMin = model.metadata.gammaMin;
            model.hyperParams.gammaMax = model.metadata.gammaMax;
            model.hyperParams.sharpenMax = model.metadata.sharpenMax;
        } else if (std::memcmp(ent.tag, "NNDF", 4) == 0) {
            if (!takeOnce(hasPrimary)) return Status::error(StatusCode::InvalidFormat, "Duplicate NNDF section");
            auto netRes = cynnl::deserializeNetwork(payload);
            if (!netRes.ok()) {
                return netRes.status();
            }
            model.primaryNet = std::move(netRes.value());
        } else if (std::memcmp(ent.tag, "NNSP", 4) == 0) {
            if (!takeOnce(hasSpecular)) return Status::error(StatusCode::InvalidFormat, "Duplicate NNSP section");
            auto netRes = cynnl::deserializeNetwork(payload);
            if (!netRes.ok()) {
                return netRes.status();
            }
            model.specularNet = std::move(netRes.value());
        }
        // Unknown tags are skipped (forward compatibility); their CRC was still checked.
    }

    if (!hasMeta || !hasPrimary) {
        return Status::error(StatusCode::InvalidFormat, "CyNKP file missing a required META or NNDF section");
    }
    if (auto st = validateModelForMode(model, model.mode); !st.ok()) {
        return Status::error(StatusCode::InvalidFormat, st.message);
    }

    return model;
}

Status saveModelToFile(const NkpModel& model,
                       const std::filesystem::path& path,
                       cynnl::SaveFlags nnFlags) {
    auto bytesRes = serializeModel(model, nnFlags);
    if (!bytesRes.ok()) {
        return bytesRes.status();
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    // Write a sibling temporary file, then rename it over the target: readers never observe a
    // truncated model and a failed write leaves the previous file intact.
    std::filesystem::path tmpPath = path;
    tmpPath += ".tmp";
    {
        std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return Status::error(StatusCode::IoError, "Failed to open file for writing: " + tmpPath.string());
        }
        const auto& buf = bytesRes.value();
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::error_code ec;
            std::filesystem::remove(tmpPath, ec);
            return Status::error(StatusCode::IoError, "Failed to write CyNKP model file: " + tmpPath.string());
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmpPath, path, ec);
    if (ec) {
        std::error_code ec2;
        std::filesystem::remove(tmpPath, ec2);
        return Status::error(StatusCode::IoError, "Failed to replace " + path.string() + ": " + ec.message());
    }
    return Status::success();
}

Result<NkpModel> loadModelFromFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return Status::error(StatusCode::IoError, "Failed to open CyNKP file: " + path.string());
    }
    const auto sz = ifs.tellg();
    if (sz < 0) {
        return Status::error(StatusCode::IoError, "Failed to stat CyNKP file: " + path.string());
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0) {
        ifs.read(reinterpret_cast<char*>(bytes.data()), sz);
    }
    if (!ifs.good()) {
        return Status::error(StatusCode::IoError, "Failed to read CyNKP file: " + path.string());
    }
    return deserializeModel(bytes);
}

} // namespace cynkp
