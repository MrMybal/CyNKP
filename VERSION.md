# CyNKP 0.1.0

Source distribution. This version identifies the CMake project; CyNNL 0.3 and the CyDoc 0.2.0 documentation toolchain have independent versions.

## Included

- CPU reference and optional Vulkan/Slang compute implementations of temporal upscaling, native denoising and joint denoising/upscaling.
- Analytical fallback and neural backends, Tiny/Balanced/Ultra models, C++ training CLI and `.cynkp` format version 1.
- CyNNL 0.3 split training with externally supplied output gradients, shared inference/training KPN rules and held-out synthetic validation.
- English and French offline manuals and build/integration guidance.

## Limits

- Build from source; this publication does not include prebuilt application binaries or pretrained model downloads.
- CyNNL 0.3 is currently available in the local development checkout; the CyNNL GitHub `main` still contains 0.2. A fresh clone of that branch is insufficient for this CyNKP snapshot.
- The Vulkan path requires Vulkan 1.3, a suitable Slang compiler and device support for the selected backend. Cooperative vectors are vendor-specific; an analytical or another supported neural backend can be selected.
- Synthetic-scene quality and hardware-specific timings are examples, not guarantees for an engine or every GPU. Training on representative data is the integrator's responsibility.
- One session must be externally synchronized. CPU sessions borrow their model. The Vulkan host retains device, queue and input/output-buffer ownership.
- CyNKP caps luminance in its Karis transform at approximately 2000. It does not claim global energy conservation or a convex-hull bound for the complete temporal/sharpening pipeline.

The [issue tracker](https://github.com/MrMybal/CyNKP/issues) is the place to report problems. These notes describe current limitations; they do not assert that every defect has been catalogued.
