---
id: performance
title: Performance measurements
description: Interpret the original measurements and run the benchmark.
section: CyNKP
order: 6
parent: overview
revision: 1
---

## Measurement scope {#scope}

The tables retain the measurements from the original project README. They have not been remeasured for this documentation update. Timings are device/driver/clock dependent; quality uses the supplied synthetic scene, not production-engine footage.

## Numerical differences {#parity}

Mean CPU/GPU output differences on the original RTX 3090 and AMD integrated GPU runs:

| Test | NVIDIA RTX 3090 (`meanDiff`) | AMD Radeon iGPU (`meanDiff`) |
|---|---|---|
| Analytical Mode 1 (Upscale) | `2.09e-8` | `2.15e-8` |
| Analytical Mode 2 (Denoise + Hit-Dist MV + A-Trous) | `8.06e-8` | `5.60e-8` |
| Neural KPN `gpu-fp16` (inline zero-copy) | `4.82e-6` | `4.82e-6` |
| Neural KPN `gpu-dp4a` (inline INT8) | `2.63e-6` | `2.72e-6` |
| Neural KPN `gpu-coopmat` (CyNNL CoopMat) | `7.90e-6` | `2.93e-5` |
| Neural KPN `gpu-coopvec` (inline Optimal Layout) | `7.90e-6` | *(unsupported)* |
| KPN loss gradients, 1 frame (pred / grad max diff, Mode 1 / Modes 2-3) | `1.19e-7` / `4.14e-6` / `2.49e-6` | *(not re-measured with CyNNL 0.3)* |
| KPN loss gradients, 3 frames incl. reprojected temporal term (grad max diff, Mode 1 / Modes 2-3) | `6.00e-6` / `1.07e-6`, identical CPU/GPU loss | *(not re-measured)* |

The gradient rows distinguish single-frame and reprojected temporal losses. Entries marked unsupported or not remeasured should not be read as a validated feature on that device.

## Held-out quality {#quality}

The GPU quality run uses 10 training frames, 14 epochs, Balanced models and RTX 3090. Validation changes the noise seed and advances the animation beyond training. Each quality cell gives PSNR / SSIM and, where reported, disocclusion error.

| Mode & Resolution | Raw / Bilinear Baseline | Analytical Fallback | **CyNKP Neural (Balanced)** | Gain vs Analytical |
|---|---|---|---|---|
| **Mode 1** `UpscaleRaster` (128→256) | 25.89 dB / SSIM 0.802 / Disocc 0.0347 | 28.44 dB / SSIM 0.857 / Disocc 0.0417 | **28.89 dB / SSIM 0.896 / Disocc 0.0363** | **+0.45 dB**, +0.039 SSIM, **-13% disocc error** |
| **Mode 2** `DenoiseNative` (128² 1 SPP) | 17.03 dB / SSIM 0.378 | 22.25 dB / SSIM 0.799 | **24.61 dB / SSIM 0.841** | **+2.36 dB**, +0.042 SSIM |
| **Mode 3** `JointDenoiseUpscale` (128→256 1 SPP) | 18.24 dB / SSIM 0.384 | 22.17 dB / SSIM 0.749 | **24.64 dB / SSIM 0.788** | **+2.48 dB**, +0.039 SSIM |

Mode 1's held-out gain is +0.45 dB, below the earlier +0.67 dB on training frames. The small CPU Tiny Mode 1 run (32×32 input, 8 frames, 14 epochs) is 0.35 dB below analytical in held-out PSNR but +0.14 in SSIM; CPU Mode 2 is +1.8 dB. Former 256→512 training-frame results are not reproduced here.

## Constant-buffer timings {#constant}

RTX 3090 Vulkan timestamp queries, milliseconds per frame, using constant `vkCmdFillBuffer` inputs. These are not end-to-end rendering costs.

| Mode | Resolution | Preset | Backend | DilMV | Pyr | Repr | **KPN** | A-Trous | Remod | **Total (ms)** |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `upscale` | 540p→1080p | — | `analytical` | 0.019 | 0.066 | 0.705 | 0.387 | — | 0.078 | **1.254** |
| `upscale` | 540p→1080p | `tiny` (2×16) | `gpu-coopvec` | 0.019 | 0.066 | 0.705 | **0.980** | — | 0.080 | **1.849** |
| `upscale` | 540p→1080p | `balanced` (2×32) | `gpu-coopvec` | 0.019 | 0.067 | 0.703 | **1.341** | — | 0.078 | **2.207** |
| `upscale` | 540p→1080p | `balanced` (2×32) | `gpu-coopmat` | 0.019 | 0.066 | 0.679 | 5.069 | — | 0.077 | 5.910 |
| `upscale` | 540p→1080p | `balanced` (2×32) | `gpu-dp4a` | 0.016 | 0.067 | 0.659 | 3.546 | — | 0.079 | 4.367 |
| `upscale` | 540p→1080p | `balanced` (2×32) | `gpu-fp16` | 0.018 | 0.065 | 0.656 | 7.535 | — | 0.080 | 8.355 |
| `upscale` | 540p→1080p | `ultra` (3×64) | `gpu-coopvec` | 0.019 | 0.066 | 0.705 | 5.034 | — | 0.078 | 5.901 |
| `upscale` | 720p→1440p | `balanced` (2×32) | `gpu-coopvec` | 0.028 | 0.116 | 1.414 | **2.069** | — | 0.344 | **3.971** |
| `upscale` | 1080p→4K | `balanced` (2×32) | `gpu-coopvec` | 0.063 | 0.261 | 3.287 | **5.623** | — | 0.306 | **9.543** |
| `denoise` | 1080p | — | `analytical` | 0.063 | 0.511 | 1.763 | 1.043 | 1.085 | 0.305 | 4.772 |
| `denoise` | 1080p | `tiny` (2×16) | `gpu-coopvec` | 0.065 | 0.510 | 2.129 | **1.689** | 1.080 | 0.307 | **5.782** |
| `denoise` | 1080p | `balanced` (2×32) | `gpu-coopvec` | 0.062 | 0.512 | 2.041 | **2.669** | 0.876 | 0.523 | **6.684** |
| `denoise` | 1440p | `balanced` (2×32) | `gpu-coopvec` | 0.110 | 0.904 | 3.540 | **4.328** | 1.759 | 0.760 | **11.402** |
| `joint` | 540p→1080p | `tiny` (2×16) | `gpu-coopvec` | 0.019 | 0.132 | 1.444 | **1.391** | 0.886 | 0.307 | **4.181** |
| `joint` | 540p→1080p | `balanced` (2×32) | `gpu-coopvec` | 0.019 | 0.130 | 1.446 | **2.147** | 1.102 | 0.310 | **5.154** |
| `joint` | 720p→1440p | `balanced` (2×32) | `gpu-coopvec` | 0.032 | 0.233 | 2.603 | **3.793** | 1.642 | 0.546 | **8.849** |
| `joint` | 1080p→4K | `balanced` (2×32) | `gpu-coopvec` | 0.064 | 0.507 | 5.511 | **9.399** | 4.199 | 1.684 | **21.364** |

The original comparison observed reprojection about 0.2 ms slower at 1080p output (about 1.2 ms at 4K) while per-pixel records grew from 112 to 128 bytes. That correlation does not isolate a cause. Clocks introduce run-to-run variation of a few percent.

## Moving synthetic scene {#moving}

Real uploaded frames with a moving camera and occluder, 1 SPP noise in path-tracing modes, and 1080p output. Camera matrices are not bound, so virtual specular motion is off.

| Mode | Resolution | Preset | Backend | DilMV | Pyr | Repr | **KPN** | A-Trous | Remod | **Total (ms)** |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `upscale` | 540p→1080p | — | `analytical` | 0.019 | 0.066 | 0.903 | 0.390 | — | 0.293 | **1.672** |
| `upscale` | 540p→1080p | `balanced` (2×32) | `gpu-coopvec` | 0.021 | 0.068 | 0.940 | **1.335** | — | 0.077 | **2.442** |
| `denoise` | 1080p | — | `analytical` | 0.066 | 0.509 | 1.755 | 1.040 | 1.070 | 0.306 | **4.746** |
| `denoise` | 1080p | `balanced` (2×32) | `gpu-coopvec` | 0.068 | 0.517 | 2.103 | **2.712** | 1.106 | 0.318 | **6.824** |
| `joint` | 540p→1080p | — | `analytical` | 0.020 | 0.129 | 1.814 | 0.767 | 1.087 | 0.306 | **4.122** |
| `joint` | 540p→1080p | `balanced` (2×32) | `gpu-coopvec` | 0.021 | 0.129 | 1.675 | **2.657** | 1.105 | 0.309 | **5.896** |

## Cross-vendor reference {#cross-vendor}

AMD Radeon(TM) Graphics, two-compute-unit integrated GPU, 540p→1080p:

| Preset | Backend | KPN (ms) | Total (ms) | Speedup vs FP16 |
|---|---|---:|---:|---:|
| — | `analytical` | 12.55 | 45.22 | *(0 ms ML fallback)* |
| `tiny` (2×16) | `gpu-dp4a` | **119.17** | **152.01** | **2.5×** vs FP16 (298.0 ms) |
| `balanced` (2×32) | `gpu-coopmat` | **193.66** | **225.20** | **3.9×** vs FP16 (750.6 ms) |
| `balanced` (2×32) | `gpu-dp4a` | **200.51** | **227.93** | **3.7×** vs FP16 (750.6 ms) |

## Run the benchmark {#run}

Build with Vulkan and `CYNKP_BUILD_BENCHMARKS=ON`, then select a device by index or name:

```sh
./build/vk-release/bench/cynkp-bench --filter RTX --quick
./build/vk-release/bench/cynkp-bench --filter RTX --dump-images out/ppm --dump-only
```

PPM outputs include the reference, noisy input, analytical and neural results for all three modes, and alpha/disocclusion visualization. Keep scene, preset, backend, warmup and hardware consistent for comparisons.
