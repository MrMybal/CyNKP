---
id: models
title: Model files
description: Save, load and validate version 1 .cynkp bundles.
section: CyNKP
order: 5
parent: overview
revision: 1
---

## Load and save {#load-save}

Include `cynkp/core/serializer.hpp` and link `cynkp::core`. `loadModelFromFile(path)` returns `Result<NkpModel>`. `saveModelToFile(model, path)` returns `Status`. In-memory alternatives are `serializeModel(model)` and `deserializeModel(bytes)`. Check status before using a result. A CPU session borrows `NkpModel`; a Vulkan session copies the networks on upload.

## Container layout {#format}

Format version 1 has a 64-byte header (`CynkpFileHeader`) with magic `CYNKP\0\r\n`, mode, preset, flags, dimensions (32 inputs / 12 outputs), section count, total size and IEEE CRC32 checks. Section table records (`CynkpSectionEntry`) are 32 bytes; payloads are aligned to 64 bytes and carry their own CRC32.

| Tag | Payload |
| --- | --- |
| `META` | Feature schema, training steps, clamp/sharpen bounds and validation PSNR/SSIM. |
| `NNDF` | Primary/upscaling or diffuse network as embedded `.cynnl` bytes. |
| `NNSP` | Specular network for denoising/joint layouts. |

## Validation and compatibility {#validation}

`validateModelForMode(model, mode)` checks channel layout and each embedded network. The loader rejects invalid/duplicate/missing sections, out-of-bounds or unaligned payloads, CRC mismatch, unknown flags/schema, incompatible network dimensions/encoding and nonfinite or inconsistent hyperparameters. A file from another feature schema should be retrained or converted by an explicitly compatible producer; renaming its extension is insufficient.

`saveModelToFile` writes a temporary sibling before renaming it over the destination, to avoid replacing an existing model with a truncated write. Neural sessions need an appropriate model; analytical sessions need none. Models created with `NkpModel::createUntrained` have not learned useful filter controls.
