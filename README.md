<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual</a><br>
      <a href="https://github.com/MrMybal/CyNKP">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyNKP</strong></td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br><strong>SOURCE DISTRIBUTION</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNKP — Cy Neural Kernel Prediction</h1>

A C++20 library for rendering-engine developers who need neural path-tracing denoising and temporal super-resolution. CyNKP predicts filter controls with small CyNNL networks, with an analytical fallback and an optional Vulkan 1.3/Slang compute implementation.

> **Source distribution · 0.1.0**
>
> Build from source with CyNNL 0.4. See the [version notes and limitations](VERSION.md) and [issue tracker](https://github.com/MrMybal/CyNKP/issues). No prebuilt binaries or pretrained model downloads accompany this source publication.

## How it works

Instead of predicting RGB directly, the network produces nine normalized spatial weights, a temporal blend factor, a variance-clamp width and an adaptive sharpening or wide-filter strength. Reprojection, history validation and optional A-Trous filtering turn those controls into the reconstructed HDR image.

| Mode | API value | Purpose |
| --- | --- | --- |
| Temporal upscaling | `Mode::UpscaleRaster` | Reconstruct an output-resolution image from jittered raster input. |
| Native denoising | `Mode::DenoiseNative` | Filter diffuse/specular path-tracing radiance at native resolution. |
| Joint reconstruction | `Mode::JointDenoiseUpscale` | Denoise and upscale in one temporal loop with output-resolution albedo remodulation. |

The spatial softmax weights are nonnegative and sum to one. That property alone does not bound the full temporal, clamping and sharpening pipeline or guarantee global energy conservation.

## Features

- **Three model presets:** Tiny (2×16), Balanced (2×32), Ultra (3×64), with 32 input features and 12 output logits.
- **CPU and GPU:** `cynkp::core`, `cynkp::vk` and `cynkp::train`; analytical, CPU neural and hardware-dependent Vulkan neural backends.
- **C++ training:** exact KPN output gradients through CyNNL 0.4 split training; a synthetic animated scene and separate validation sequence.
- **Engine integration:** borrowed CPU views and Vulkan `BufferSlice` inputs, host-owned device/queue, explicit history reset and frame synchronization.
- **Model files:** versioned `.cynkp` bundles with aligned sections, CRC32 checks and defensive validation.
- **Benchmarks:** per-pass GPU timestamps and PPM export. See the manual for the original hardware-specific [performance measurements](Documentation/Documentation.html#/en/performance).

---

## Installation

CyNKP is a source library. Use a C++20 compiler, CMake 3.23+ and Ninja. CPU-only builds do not need Vulkan. The optional GPU path also needs a Vulkan 1.3-capable device/driver and a Slang compiler supporting the selected shader capabilities. Windows and Linux build jobs are provided; other targets require integrator validation.

Place a CyNNL **0.3** source tree beside CyNKP, then build the CPU configuration. The CyNNL GitHub `main` branch currently provides **0.2**, which cannot build this snapshot; use the local 0.3 checkout (revision `48208809c274b5b555663325e891bd58ecf72580`) until that version is published.

```sh
git clone https://github.com/MrMybal/CyNKP.git
cd CyNKP
```

```sh
cmake -B build/cpu-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNKP_ENABLE_VULKAN=OFF
cmake --build build/cpu-release --parallel
ctest --test-dir build/cpu-release --output-on-failure
```

On Windows, run from a Visual Studio developer environment. Single-configuration Ninja builds place `.exe` tools in the same directories shown here.

## Sources, build and integration

<details>
<summary>Vulkan build and CMake options</summary>

```sh
cmake -B build/vk-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNKP_ENABLE_VULKAN=ON
cmake --build build/vk-release --parallel
ctest --test-dir build/vk-release --output-on-failure
```

An installed CyNNL 0.4 package can be selected with `-DCYNKP_USE_INSTALLED_CYNNL=ON` and the appropriate `CMAKE_PREFIX_PATH`. Tests, benchmarks and the CLI are controlled by `CYNKP_BUILD_TESTS`, `CYNKP_BUILD_BENCHMARKS` and `CYNKP_BUILD_TOOLS`.

</details>

```cmake
add_subdirectory(external/CyNKP)
target_link_libraries(my_engine PRIVATE cynkp::core) # or cynkp::vk / cynkp::train
```

Use `CpuNkpSession::create` / `processFrame` or `VkNkpSession::create` / `recordFrame`. Check every returned status; reset history after a camera cut. CPU sessions borrow their model; keep it alive. Synchronize each session externally. The Vulkan host must make input writes visible before recording and make output writes visible before consuming the result.

The [offline manual](Documentation/Documentation.html#/en/overview) includes complete setup, frame conventions, a small CPU example, training, model files and troubleshooting. Download/clone the repository and open `Documentation/Documentation.html`, keeping `DocData/` beside it.

### Train a model

```sh
./build/cpu-release/cynkp-train --backend cpu --mode upscale --preset tiny --in-res 64x64 --out-res 128x128 --frames 8 --epochs 14 --out upscale.cynkp
./build/vk-release/cynkp-train --backend gpu --mode denoise --preset balanced --in-res 128x128 --frames 12 --epochs 16 --out denoise.cynkp
```

The CLI always generates a separate held-out validation sequence. Quality on the synthetic scene is not a guarantee for engine content; use representative training and validation data for integration.

---

## License

CyNKP uses the [MIT license](LICENSE). Existing copyright and third-party notices are retained.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL 0.4](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Required CPU core; optional Vulkan runtime and shader/training helpers. |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 or MIT](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) | Vulkan headers supplied through CyNNL. |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/zeux/volk/blob/master/LICENSE.md) | Optional Vulkan loader supplied through CyNNL. |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 with LLVM exception and component notices](https://github.com/shader-slang/slang/blob/master/LICENSE) | Build-time compiler for the optional GPU path; respect the compiler distribution's notices. |
| [doctest 2.4.11](https://github.com/doctest/doctest) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Tests only. |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/notices/CyDoc-LICENSE.txt) | Documentation generation and distributed offline reader. |
| [Prism](https://github.com/PrismJS/prism) | [MIT](Documentation/DocData/notices/Prism-LICENSE.txt) | Documentation code highlighting at generation time. |
| [marked](https://github.com/markedjs/marked) | [MIT and historical Markdown notice](Documentation/DocData/notices/marked-LICENSE.txt) | Documentation Markdown compilation. |
| [esbuild](https://github.com/evanw/esbuild) | [MIT](Documentation/DocData/notices/esbuild-LICENSE.txt) | Documentation bundling at generation time. |

This table indexes the principal components and their scope. Preserve the full notices supplied by each dependency when redistributing it.

## References

- [English manual](Documentation/Documentation.html#/en/overview) · [French manual](Documentation/Documentation.html#/fr/overview)
- [Version notes](VERSION.md) · [Issues](https://github.com/MrMybal/CyNKP/issues)
- [CyNNL](https://github.com/MrMybal/CyNNL) · [Public headers](include/cynkp)
