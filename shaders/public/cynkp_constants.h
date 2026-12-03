// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT
//
// Constants shared by the C++ reference and the Slang shaders of CyNKP: the single source of the
// values both sides must agree on. Plain preprocessor macros, so that this one file is included
// as is by C++ (cynkp/core/types.hpp) and by Slang (#include "cynkp_constants.h").

#ifndef CYNKP_CONSTANTS_H
#define CYNKP_CONSTANTS_H

// KPN network interface
#define CYNKP_KPN_INPUT_DIM   32   // features per pixel (multiple of 16: no padding)
#define CYNKP_KPN_OUTPUT_DIM  12   // 9 kernel logits + alpha + gamma + extra
#define CYNKP_KPN_KERNEL_TAPS 9    // 3x3 softmax kernel

// Temporal history
#define CYNKP_HISTORY_MAX_LEN          32.0f // accumulated length clamp
#define CYNKP_HISTORY_LEN_NORM         16.0f // feature 20 = min(histLen / 16, 1)
#define CYNKP_HISTORY_MIN_TEMPORAL_LEN 4.0f  // shorter history: A-Trous guide = spatial variance

// Depth at or beyond this fraction of the camera far plane is sky: no virtual specular motion.
#define CYNKP_SKY_DEPTH_FRACTION 0.9f

// Karis inverse: luminance is clamped below 1 before 1 / (1 - l), which caps the reconstructed
// HDR luminance at l / (1 - l) = 1999 (about 11 stops above 1.0) and keeps it finite.
#define CYNKP_KARIS_MAX_LUMA 0.9995f

// remodulate_output.slang flags (one per optional buffer)
#define CYNKP_REMOD_DIFF_ALBEDO 1u
#define CYNKP_REMOD_SPEC_ALBEDO 2u
#define CYNKP_REMOD_EMISSIVE    4u
#define CYNKP_REMOD_WRITE_DIFF  8u
#define CYNKP_REMOD_WRITE_SPEC  16u

#endif // CYNKP_CONSTANTS_H
