---
id: build
title: Build and dependencies
description: Build the CPU core or enable Vulkan and Slang.
section: CyNKP
order: 1
parent: overview
revision: 1
---

## Requirements {#requirements}

Use a C++20 compiler, CMake 3.23+ and Ninja. Place CyNNL 0.3 and CyNKP in sibling directories. The current CyNNL GitHub `main` is 0.2 and is incompatible with this snapshot. Use the local 0.3 checkout at revision `48208809c274b5b555663325e891bd58ecf72580` until it is published. A Windows build needs a Visual Studio developer environment. Windows and Linux CI configurations are included; support for another target must be validated in the integrating project.

```sh
git clone https://github.com/MrMybal/CyNKP.git
cd CyNKP
```

## CPU build {#cpu}

```sh
cmake -B build/cpu-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNKP_ENABLE_VULKAN=OFF
cmake --build build/cpu-release --parallel
ctest --test-dir build/cpu-release --output-on-failure
```

The core has no Vulkan dependency. `cynkp-train --help` lists the training options. Under Windows, append `.exe` to executables when needed.

## Vulkan build {#vulkan}

Install a Vulkan 1.3-capable driver and a Slang compiler with the capabilities required by CyNNL and the chosen backend. The default build compiles cooperative-vector variants as well as portable fallback variants; an old Slang release may therefore fail even if your GPU does not support cooperative vectors.

```sh
cmake -B build/vk-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNKP_ENABLE_VULKAN=ON
cmake --build build/vk-release --parallel
ctest --test-dir build/vk-release --output-on-failure
```

## CMake integration {#cmake}

```cmake
add_subdirectory(external/CyNKP)
target_link_libraries(my_engine PRIVATE cynkp::core)
```

Set `CYNNL_DIR` to the CyNNL source tree, or use `CYNKP_USE_INSTALLED_CYNNL=ON` with `CMAKE_PREFIX_PATH` pointing to an installed CyNNL 0.3 package. Public targets are `cynkp::core`, `cynkp::vk` (GPU build) and `cynkp::train`. The Vulkan target is provided only when Vulkan is enabled.

| Option | Role |
| --- | --- |
| `CYNKP_ENABLE_VULKAN` | Build Vulkan sessions and GPU training support. |
| `CYNKP_BUILD_TESTS` | Build CPU tests and optional Vulkan tests; fetches doctest 2.4.11. |
| `CYNKP_BUILD_BENCHMARKS` | Build `cynkp-bench` when Vulkan is enabled. |
| `CYNKP_BUILD_TOOLS` | Build the `cynkp-train` CLI. |
| `CYNKP_PUBLIC_SLANG_DIR` | Public Slang module directory, normally `shaders/public`. |

CyNNL provides shader compilation helpers, Vulkan headers and the volk loader. Retain the dependency licenses when distributing those components. Tests require doctest; it is not a runtime dependency of the core.
