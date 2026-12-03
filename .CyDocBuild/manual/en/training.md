---
id: training
title: Training models
description: Train with the C++ CLI or supply external sequences.
section: CyNKP
order: 4
parent: overview
revision: 1
---

## Training CLI {#cli}

```sh
./build/cpu-release/cynkp-train --backend cpu --mode upscale --preset tiny --in-res 64x64 --out-res 128x128 --frames 8 --epochs 14 --out upscale.cynkp
./build/vk-release/cynkp-train --backend gpu --mode denoise --preset balanced --in-res 128x128 --frames 12 --epochs 16 --out denoise.cynkp
```

Use `--backend auto|gpu|cpu`, `--mode upscale|denoise|joint` and `--preset tiny|balanced|ultra`. `--in-res WxH` selects the input dimensions. `--out-res WxH` defaults to 2× input for upscaling/joint and equal dimensions for denoising. Native denoising requires matching dimensions. Other controls are `--frames`, `--epochs`, `--gt-spp`, `--lr`, `--device` and `--out`; run `--help` for defaults.

The output is a `.cynkp` bundle. The CLI reports initial/final KPN loss and analytical/neural PSNR, SSIM and disocclusion MAE on a separate validation sequence. It changes the noise seed and uses a later, non-overlapping part of the animation.

## Library entry point {#library}

Include `cynkp/train/trainer.hpp`, link `cynkp::train` and call:

```cpp
Result<TrainReport> trainNkpModel(
    const TrainConfig& cfg,
    std::span<const SyntheticFrame> sequence,
    std::span<const SyntheticFrame> validation = {});
```

Provide a validation sequence with the same resolutions. If it is empty, the report measures training frames instead; `TrainReport::heldOutValidation` distinguishes those cases. Use `makeValidationSceneConfig` for the supplied synthetic scene, or construct representative external sequences and targets yourself. The built-in scene includes a moving camera/occluder, glossy sphere, checkerboard surfaces and high-SPP references.

## Differentiable KPN {#gradients}

The network emits raw logits with `Activation::None` and `LossType::External`. CyNKP differentiates its softmax gather, sigmoid temporal blend, smooth clamp and sharpening/wide blend. The loss combines HDR relative Charbonnier, 2D spatial-gradient Charbonnier and a temporal-stability term whose previous ground truth is reprojected along motion.

CPU training uses `CpuNetwork::infer`, `computeKpnLossAndGrads` and `trainStepFromOutputGrad`. GPU training records `recordTrainForward`, KPN forward/loss-gradient passes and `recordTrainBackward` (Adam and EMA). The external gradient scale is `lossGradScale / N`, for a mean per-pixel loss. GPU losses use fixed-order workgroup reduction and host summation.

Inference and training share the per-pixel reconstruction rules. History length is capped at 32; luminance moments use the noisy center blended by effective alpha; A-Trous guidance uses spatial variance before four history samples, then temporal variance. Training evaluates raw predictions while inference clamps negatives to zero. No Python, PyTorch or CUDA training stack is needed.
