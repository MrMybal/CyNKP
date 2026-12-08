---
id: troubleshooting
title: Troubleshooting
description: Resolve dependency, input, history and backend errors.
section: CyNKP
order: 7
parent: overview
revision: 2
---

## CyNNL not found {#dependency}

Point `CYNNL_DIR` at a CyNNL 0.4 source tree containing `CMakeLists.txt`, or select the installed-package mode and set `CMAKE_PREFIX_PATH`. An older dependency is refused: CyNNL 0.2 lacks the split-training/shader interfaces, and 0.3 fails the 0.4 version check (`find_package` uses same-minor compatibility; `cynkp/core/types.hpp` checks an `add_subdirectory` tree). Reconfigure after changing the dependency.

## Shader compilation fails {#shader}

Read the exact Slang capability error. Use the compiler version expected by CyNNL, including cooperative-vector compilation support. For a CPU-only integration, configure `CYNKP_ENABLE_VULKAN=OFF`; this removes the shader build entirely.

## InvalidArgument or missing output {#inputs}

Check buffer element counts, resolutions, required channels and model layout. Native denoising uses equal input/output dimensions. A neural backend requires a valid model; use `Backend::Analytical` to start without one. Check the returned status rather than submitting a failed GPU recording.

## Ghosting after camera changes {#history}

Reset history at camera cuts and verify UV-motion sign (`prevUV = curUV + motion`), linear depth, normal space and jitter units. Feed consecutive frame indices and preserve buffer lifetimes. Specular virtual motion needs correct camera matrices and hit distance; it is disabled for sky.

## Unexpected color or slow performance {#quality}

Check that diffuse/specular radiance is demodulated and output albedo/emissive buffers use the target grid. Compare with the analytical backend on identical frames. Inspect `activeBackend()` and per-pass timestamps; a cross-vendor fallback may be much slower than cooperative vectors on the original NVIDIA reference. Train and measure on held-out data representative of your engine.
