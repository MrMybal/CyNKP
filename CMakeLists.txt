cmake_minimum_required(VERSION 3.23)

project(CyNKP
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Kernel Prediction - Real-time Neural Path Tracing Denoiser & Temporal Super-Resolution (C++20 + Slang + Vulkan 1.3)"
    LANGUAGES C CXX
)

set(_cynkp_is_top_level OFF)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(_cynkp_is_top_level ON)
endif()

option(CYNKP_ENABLE_VULKAN    "Build Vulkan 1.3 + Slang runtime (cynkp_vk)" ON)
option(CYNKP_BUILD_TESTS      "Build unit, parity, and quality tests"       ${_cynkp_is_top_level})
option(CYNKP_BUILD_BENCHMARKS "Build Vulkan benchmarks (requires Vulkan)"   ${_cynkp_is_top_level})
option(CYNKP_BUILD_TOOLS      "Build cynkp-train CLI tool"                  ${_cynkp_is_top_level})

option(CYNKP_USE_INSTALLED_CYNNL "Use an installed CyNNL package (find_package) instead of CYNNL_DIR" OFF)
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL"
    CACHE PATH "Path to the CyNNL 0.4 source tree (used when CYNKP_USE_INSTALLED_CYNNL=OFF)")

set(CYNKP_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
    CACHE PATH "Directory containing CyNKP public Slang modules (import cynkp;)")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Dependency on CyNNL 0.4 (zero duplication, never modifies CyNNL)
#   - default: add_subdirectory(CYNNL_DIR)
#   - CYNKP_USE_INSTALLED_CYNNL=ON: find_package(CyNNL 0.4 CONFIG REQUIRED)
#     (CyNNL's package uses SameMinorVersion: 0.4.x only. cynkp/core/types.hpp checks the version
#     of an add_subdirectory tree at compile time.)
# Both provide cynnl::core / cynnl::vk and the cynnl_add_slang_shader() helper.
# ---------------------------------------------------------------------------
if(NOT TARGET cynnl::core)
    if(CYNKP_USE_INSTALLED_CYNNL)
        if(CYNKP_ENABLE_VULKAN)
            find_package(CyNNL 0.4 CONFIG REQUIRED COMPONENTS vk)
        else()
            find_package(CyNNL 0.4 CONFIG REQUIRED)
        endif()
    else()
        if(NOT EXISTS "${CYNNL_DIR}/CMakeLists.txt")
            message(FATAL_ERROR "CyNKP: CyNNL not found at CYNNL_DIR='${CYNNL_DIR}'. Pass -DCYNNL_DIR=../CyNNL "
                                "or -DCYNKP_USE_INSTALLED_CYNNL=ON.")
        endif()
        set(CYNNL_ENABLE_VULKAN    ${CYNKP_ENABLE_VULKAN} CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_TESTS      OFF                    CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_BENCHMARKS OFF                    CACHE BOOL "" FORCE)
        set(CYNNL_INSTALL          OFF                    CACHE BOOL "" FORCE)
        add_subdirectory("${CYNNL_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/_cynnl" EXCLUDE_FROM_ALL)
    endif()
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(FetchDeps)

# ---------------------------------------------------------------------------
# Warning / optimization flags helper
# ---------------------------------------------------------------------------
function(cynkp_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus /MP)
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Target: cynkp_core (ALIAS cynkp::core, pure C++20, zero Vulkan dependency)
# ---------------------------------------------------------------------------
add_library(cynkp_core STATIC
    src/core/math.cpp
    src/core/features.cpp
    src/core/kpn.cpp
    src/core/serializer.cpp
    src/core/session_cpu.cpp
    src/core/synthetic_scene.cpp
    src/core/metrics.cpp
)
add_library(cynkp::core ALIAS cynkp_core)

target_include_directories(cynkp_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        # cynkp_constants.h: the constants shared by the C++ reference and the Slang shaders.
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/shaders/public>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(cynkp_core PUBLIC cynnl::core)
set_target_properties(cynkp_core PROPERTIES CYNKP_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public")
cynkp_configure_target(cynkp_core)

# ---------------------------------------------------------------------------
# Target: cynkp_vk (ALIAS cynkp::vk, Phase 2 - optional when CYNKP_ENABLE_VULKAN=ON)
# ---------------------------------------------------------------------------
if(CYNKP_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Target: cynkp_train (ALIAS cynkp::train) + CLI cynkp-train
# ---------------------------------------------------------------------------
add_library(cynkp_train STATIC
    src/train/trainer.cpp
)
add_library(cynkp::train ALIAS cynkp_train)

target_include_directories(cynkp_train
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(cynkp_train PUBLIC cynkp::core)
if(CYNKP_ENABLE_VULKAN AND TARGET cynkp::vk)
    target_link_libraries(cynkp_train PUBLIC cynkp::vk)
    target_compile_definitions(cynkp_train PUBLIC CYNKP_HAS_VULKAN=1)
else()
    target_compile_definitions(cynkp_train PUBLIC CYNKP_HAS_VULKAN=0)
endif()
cynkp_configure_target(cynkp_train)

if(CYNKP_BUILD_TOOLS)
    add_executable(cynkp-train src/train/cynkp_train_cli.cpp)
    target_link_libraries(cynkp-train PRIVATE cynkp::train)
    cynkp_configure_target(cynkp-train)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(CYNKP_BUILD_TESTS)
    enable_testing()

    add_executable(cynkp-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_math_and_format.cpp
        tests/cpu/test_kpn_grad_check.cpp
        tests/cpu/test_cpu_convergence.cpp
        tests/cpu/test_robustness.cpp
    )
    target_link_libraries(cynkp-tests-cpu PRIVATE cynkp::train doctest::doctest)
    cynkp_configure_target(cynkp-tests-cpu)
    add_test(NAME cynkp-tests-cpu COMMAND cynkp-tests-cpu)

    if(CYNKP_ENABLE_VULKAN AND TARGET cynkp::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks (Phase 3)
# ---------------------------------------------------------------------------
if(CYNKP_BUILD_BENCHMARKS AND CYNKP_ENABLE_VULKAN AND TARGET cynkp::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()
