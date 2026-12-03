---
id: modes
title: Modes and pipeline
description: Select buffers and filtering rules for the three modes.
section: CyNKP
order: 2
parent: overview
revision: 1
---

## Choose a mode {#choose-mode}

| Mode | Inputs at input resolution | Output-resolution inputs |
| --- | --- | --- |
| `UpscaleRaster` | Jittered HDR color, linear depth, world normal/roughness, UV motion vectors; optional reactive mask. | None. |
| `DenoiseNative` | Demodulated diffuse and specular, specular hit distance in `.w`, depth, normal/roughness, motion. | Optional diffuse/specular albedo and emissive; input and output dimensions match. |
| `JointDenoiseUpscale` | Same noisy channels as native denoising, at lower resolution. | Optional full-resolution diffuse/specular albedo and emissive. |

## Reconstruction {#pipeline}

The common loop uses Halton(2,3) jitter, closest-depth 3×3 motion dilation, a three-level 1×/2×/4× feature pyramid and five-tap Catmull-Rom history reprojection in Karis-tonemapped YCoCg space. Depth and normal disagreement reject disoccluded history. The KPN predicts spatial weights, temporal blending and adaptive clamp controls on the output grid.

Upscaling adds adaptive anti-ringing sharpening. Denoising and joint reconstruction use separate diffuse/specular networks, then optional edge-stopping A-Trous steps 1, 2 and 4 and albedo/emissive remodulation. The joint mode accumulates directly on the target grid, avoiding two consecutive temporal loops.

Diffuse reprojection follows surface motion. With camera matrices, specular reprojection can use virtual hit-distance motion. This correction is disabled for sky depth at or beyond `0.9 × farZ`. Without camera matrices, it is not enabled.

## Backends {#backends}

`Backend::Analytical` uses no model. CPU neural evaluation uses `NeuralCpu`. Vulkan options are `NeuralGpuAuto`, `NeuralGpuFp16`, `NeuralGpuDp4a`, `NeuralGpuCoopMat` and `NeuralGpuCoopVec`; capabilities depend on the device and CyNNL. Auto selects supported paths; selecting an unsupported explicit backend can return an error.

All neural profiles use 32 inputs and 12 output logits. Keep model mode and channel layout consistent with the session; see [models](doc:models#validation).
