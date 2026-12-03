---
id: overview
title: CyNKP
description: Choose a reconstruction mode and integrate CyNKP into a renderer.
section: CyNKP
order: 0
revision: 1
---

## Start here {#getting-started}

CyNKP 0.1.0 is a C++20 reconstruction library built on CyNNL 0.3. It combines temporal reprojection with predicted filter controls for raster upscaling, path-tracing denoising and their joint execution. It provides a CPU reference, optional Vulkan 1.3 compute sessions and a C++ training tool.

1. [Build the CPU configuration](doc:build#cpu) to work without a GPU dependency.
2. [Choose a mode](doc:modes#choose-mode) that matches the renderer's input buffers.
3. [Run the CPU example](doc:integration#cpu-example), then bind your renderer's data.
4. [Train and save a model](doc:training#cli), or start with the analytical backend.

## Filter controls {#controls}

A 32-feature MLP produces 12 logits: nine 3×3 softmax weights, a sigmoid temporal factor, an adaptive smooth YCoCg variance-clamp width in [0.5, 3.5], and sharpening in [0, 0.5] for upscaling or a wide/A-Trous strength for denoising. Tiny uses two hidden layers of 16 units, Balanced two of 32 and Ultra three of 64, with LeakyReLU hidden activation.

Only the normalized spatial blend has the basic convex-combination property. Temporal history, nonlinear transforms and sharpening mean this is not a global energy-conservation or color-bound guarantee. The Karis transform caps luminance near 2000.

## Navigation {#topics}

- [Build and dependencies](doc:build)
- [Modes and reconstruction pipeline](doc:modes)
- [Public API and frame integration](doc:integration)
- [Training](doc:training)
- [Model files](doc:models)
- [Performance measurements](doc:performance)
- [Troubleshooting](doc:troubleshooting)

CyNKP is MIT licensed. The generated reader uses CyDoc 0.2.0; its license does not replace CyNKP's license. This is a source distribution without prebuilt binaries or pretrained model downloads.
