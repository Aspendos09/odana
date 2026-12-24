// Ternary and 1-bit block decoders for Bonsai (PTQ1_0, Q1_0_g128) and
// LoyalAI Pack of Pups (ternary + 2-bit step, 8-bit, Engram/PLE)
// (ARCHITECTURE 16.11, RESEARCH 38). Libc-free so it builds for WASM too.
//
// Inputs: packed bytes of `n` values (multiple of CodecTraits::block_values).
// Outputs: float32 values at `dst`, or row byte count via ExtendedRowBytes().
// Leaves to others: FWHT/Hadamard activation transform (core/quants/hadamard),
// Vulkan compute kernels (quant_decode.glsl, hadamard.comp).

#pragma once

#include <stdint.h>

#include "quants/codec.h"

namespace odana::quants {

// Default 2-bit step delta table for Pack of Pups ternary blocks.
inline constexpr float kDefaultPupStepLevels[4] = {-0.5f, -0.15f, 0.15f, 0.5f};

/// Bytes of one row of `n` values for an extended codec id (>= 1000), or -1.
int64_t ExtendedRowBytes(uint32_t codec_id, int64_t n);

/// Dequantizes `n` values of an extended codec id (>= 1000) into `dst`.
/// `step_levels`, when non-null, overrides kDefaultPupStepLevels for
/// kCodecPupTernary.
bool DequantizeExtended(uint32_t codec_id, const uint8_t* src, int64_t n,
                        float* dst, const float step_levels[4] = nullptr);

}  // namespace odana::quants
