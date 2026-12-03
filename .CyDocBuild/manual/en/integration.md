---
id: integration
title: Frame integration and public API
description: Create sessions, bind frame data and synchronize Vulkan work.
section: CyNKP
order: 3
parent: overview
revision: 1
---

## Minimal CPU example {#cpu-example}

Link this program to `cynkp::core`. It generates two small raster frames and reconstructs them analytically without a model.

```cpp
#include <cynkp/core/session_cpu.hpp>
#include <cynkp/core/synthetic_scene.hpp>

int main() {
    cynkp::SyntheticSceneConfig scene;
    scene.inputWidth = scene.inputHeight = 32;
    scene.outputWidth = scene.outputHeight = 64;
    scene.numFrames = 2;
    auto frames = cynkp::generateSyntheticSequence(cynkp::Mode::UpscaleRaster, scene);

    cynkp::CpuSessionConfig config;
    config.backend = cynkp::Backend::Analytical;
    config.outputWidth = config.outputHeight = 64;
    auto result = cynkp::CpuNkpSession::create(config);
    if (!result.ok()) return 1;

    cynkp::FrameOutputs output;
    for (const auto& frame : frames) {
        if (!result.value().processFrame(frame.asFrameInputs(frame.frameIndex == 0), output).ok())
            return 2;
    }
    return output.colorHdr.size() == 64 * 64 ? 0 : 3;
}
```

## Frame conventions {#frame-data}

Include `cynkp/core/types.hpp` and `cynkp/core/session_cpu.hpp`. `FrameInputs` borrows spans; keep their storage alive for the call. Supply at least input-width × input-height elements in required buffers. Color and normal/roughness are `Vec4`; depth is linear view-space `float`; motion is `Vec2` in UV units with `prevUV = curUV + motion`. Jitter is in input pixels, normally in [-0.5, 0.5).

For denoising, diffuse/specular radiance is demodulated; specular `.w` stores hit distance. Albedo and emissive buffers use output resolution. Each is optional independently: absent diffuse albedo defaults to 1, absent specular albedo and emissive to 0. An absent reactive mask defaults to zero. `FrameOutputs` owns its output vectors.

## Sessions and models {#sessions}

`CpuNkpSession::create(config, model)` returns `Result<CpuNkpSession>`. Check `.ok()` before `.value()`. `processFrame`, `setModel` and `setBackend` return `Status`; inspect its `message` on failure. A CPU neural session needs a model that outlives the session or its next model change. `resetHistory()` or `FrameInputs::resetHistory` clears stale accumulation after camera cuts.

A session is not thread-safe. Use one session from one thread at a time; separate sessions may execute concurrently. A failed model/backend change leaves the CPU session unchanged.

## Vulkan recording {#vulkan-recording}

Include `cynkp/vk/session_vk.hpp` and link `cynkp::vk`. `VkNkpSession::create` takes the host's `cynnl::vk::VkContext`, configuration and optional model/upload queue/pool. A neural model is copied to GPU buffers during upload. The host retains its Vulkan instance, device, queue and buffer ownership.

Bind `VkFrameBindings` with non-owning CyNNL `BufferSlice`s. Set `VkFrameUniforms` to reflect the bindings. Make host input writes visible to compute reads before `recordFrame`; add the appropriate compute-write barrier before consuming outputs. Check its `Status`; do not submit an unusable command buffer after recording fails.

If `maxFramesInFlight > 0`, call `beginFrame(slot)` only after the previous use of that slot completes. Synchronize queue use and session access externally. `runFrameSync` provides a synchronous upload/execute/download helper. `activeBackend`, `isCoopVecOptimalLayoutActive` and `allocatedDeviceMemoryBytes` expose the selected path and resource usage. `decodeTimings` turns the session's 12 timestamp slots into per-pass milliseconds.
