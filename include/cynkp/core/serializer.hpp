// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynkp/core/kpn.hpp"
#include "cynkp/core/types.hpp"
#include "cynnl/core/network.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace cynkp {

inline constexpr uint32_t kCynkpFormatVersion    = 1u;
inline constexpr uint64_t kCynkpSectionAlignment = 64ull;

inline constexpr uint16_t kCynkpFlagHasSpecular  = 1u << 0;
inline constexpr uint16_t kCynkpFlagUseWideBlend = 1u << 1;

struct CynkpFileHeader {
    char     magic[8];       // "CYNKP\0\r\n"
    uint32_t formatVersion;  // 1
    uint8_t  mode;           // Mode enum
    uint8_t  preset;         // Preset enum
    uint16_t flags;          // kCynkpFlag*
    uint32_t inputDim;       // 32
    uint32_t outputDim;      // 12
    uint32_t sectionCount;
    uint32_t headerSize;     // 64
    uint64_t totalFileSize;
    uint32_t payloadCrc32;   // CRC32 over [headerSize .. totalFileSize)
    uint32_t headerCrc32;    // CRC32 over [0 .. 44)
    uint8_t  reserved[16];
};
static_assert(sizeof(CynkpFileHeader) == 64, "CynkpFileHeader must be 64 bytes");

struct CynkpSectionEntry {
    char     tag[4];         // META, NNDF (Primary/Diffuse .cynnl), NNSP (Specular .cynnl)
    uint32_t flags;
    uint64_t offset;         // 64-byte aligned offset from start of file
    uint64_t byteSize;
    uint32_t crc32;
    uint32_t reserved;
};
static_assert(sizeof(CynkpSectionEntry) == 32, "CynkpSectionEntry must be 32 bytes");

struct CynkpMetadata {
    uint32_t featureSchemaVersion = 1u;
    uint32_t trainSteps           = 0u;
    float    gammaMin             = 0.5f;
    float    gammaMax             = 3.5f;
    float    sharpenMax           = 0.5f;
    float    valPsnrDb            = 0.0f;
    float    valSsim              = 0.0f;
    uint32_t reserved             = 0u;
};
static_assert(sizeof(CynkpMetadata) == 32, "CynkpMetadata must be 32 bytes");

// Complete serializable CyNKP model bundle (zero Vulkan dependency)
struct NkpModel {
    Mode mode = Mode::UpscaleRaster;
    Preset preset = Preset::Balanced;
    KpnHyperParams hyperParams{};
    CynkpMetadata metadata{};
    cynnl::CpuNetwork primaryNet;                 // Mode 1: Upscale KPN; Modes 2/3: Diffuse KPN
    std::optional<cynnl::CpuNetwork> specularNet; // Modes 2/3: Specular KPN

    [[nodiscard]] static Result<NkpModel> createUntrained(
        Mode mode, Preset preset, float learningRate = 3e-3f, uint64_t seed = 42ull);
};

// Checks that `model` can drive a session of `mode`: same channel layout (Mode 1 vs Modes 2/3,
// specular network present iff the mode needs it), identity encoding 32 -> MLP -> 12 logits for
// every network, a single network per CpuNetwork, finite clamp/sharpen hyper-parameters with
// 0 < gammaMin < gammaMax. Used by deserializeModel and by the CPU / Vulkan sessions.
[[nodiscard]] Status validateModelForMode(const NkpModel& model, Mode mode);

[[nodiscard]] Result<std::vector<uint8_t>> serializeModel(
    const NkpModel& model,
    cynnl::SaveFlags nnFlags = cynnl::SaveFlags::Default);

[[nodiscard]] Result<NkpModel> deserializeModel(std::span<const uint8_t> bytes);

// Writes to `<path>.tmp` then renames it over `path`, so a crash never leaves a truncated model.
[[nodiscard]] Status saveModelToFile(
    const NkpModel& model,
    const std::filesystem::path& path,
    cynnl::SaveFlags nnFlags = cynnl::SaveFlags::Default);

[[nodiscard]] Result<NkpModel> loadModelFromFile(const std::filesystem::path& path);

} // namespace cynkp
