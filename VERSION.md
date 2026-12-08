# CyNKP 0.1.0

Source distribution. This version identifies the CMake project; CyNNL 0.4 and the CyDoc 0.2.0 documentation toolchain have independent versions.

## Included

- CPU reference and optional Vulkan/Slang compute implementations of temporal upscaling, native denoising and joint denoising/upscaling.
- Analytical fallback and neural backends, Tiny/Balanced/Ultra models, C++ training CLI and `.cynkp` format version 1.
- CyNNL split training (introduced in 0.3, built against 0.4) with externally supplied output gradients, shared inference/training KPN rules and held-out synthetic validation.
- English and French offline manuals and build/integration guidance.

## Limits

- Build from source; this publication does not include prebuilt application binaries or pretrained model downloads.
- CyNKP requires CyNNL 0.4.x (validated with the local development checkout at revision `4b3812b8ad0faa3276dbea9f70422735d066866f`); CyNNL 0.3 and earlier are refused at configure or compile time. Build against a CyNNL 0.4 tree, not an older published branch.
- The Vulkan path requires Vulkan 1.3, a suitable Slang compiler and device support for the selected backend. Cooperative vectors are vendor-specific; an analytical or another supported neural backend can be selected.
- Synthetic-scene quality and hardware-specific timings are examples, not guarantees for an engine or every GPU. Training on representative data is the integrator's responsibility.
- One session must be externally synchronized. CPU sessions borrow their model. The Vulkan host retains device, queue and input/output-buffer ownership.
- CyNKP caps luminance in its Karis transform at approximately 2000. It does not claim global energy conservation or a convex-hull bound for the complete temporal/sharpening pipeline.

The [issue tracker](https://github.com/MrMybal/CyNKP/issues) is the place to report problems. These notes describe current limitations; they do not assert that every defect has been catalogued.
