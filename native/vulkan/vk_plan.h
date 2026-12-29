// GPU-free dry-run planner for the Vulkan backend (ARCHITECTURE 16.3): walks
// the model graph from GGUF headers alone through a virtual Backend that
// records every OpKey, passes it to Select(), and reports variants, fallback
// reasons, estimated bytes/FLOPs, and unsupported ops. No Vulkan headers.
//
// Inputs: a parsed gguf::File (header only is enough), DeviceFacts, Tuning,
// fast_math flag, context length, optional PerfDb*.
// Outputs: formatted plan text (RunPlan) and synthetic device profiles
// (SyntheticProfile).
// Leaves to others: reading GGUF headers from disk (cli.cpp, c_api.cpp).
//
// Extending: add a new architecture branch in RunPlan when a new core model
// class is added; add a synthetic profile entry in SyntheticProfile as needed.

#ifndef ODANA_NATIVE_VULKAN_VK_PLAN_H_
#define ODANA_NATIVE_VULKAN_VK_PLAN_H_

#include <cstdint>
#include <string>
#include <string_view>

#include "gguf/gguf.h"
#include "vulkan/vk_device_profile.h"
#include "vulkan/vk_select.h"

namespace odana::vulkan {

/// Returns synthetic DeviceFacts for well-known profile names:
/// "rdna2", "gcn3" ("polaris", "amd-gcn"), "nvidia", "intel", "v3d",
/// "lavapipe".
DeviceFacts SyntheticProfile(std::string_view name, bool* ok);

/// Nominal streaming read bandwidth (GB/s) for a synthetic profile, or 0.
double SyntheticBandwidthGbs(const DeviceFacts& facts);

/// Walks the model graph of `file` (header only) for n=1 (decode) and
/// n=min(512, context) (prompt) and returns a deterministic --plan report.
/// `unsupported_out`, when non-null, receives the count of unsupported ops.
std::string RunPlan(const gguf::File& file, const DeviceFacts& facts,
                    const Tuning& tuning, bool fast_math, int32_t context,
                    const PerfDb* db = nullptr, int* unsupported_out = nullptr,
                    int* fallbacks_out = nullptr);

/// Header-only model recipe report (ARCHITECTURE 18.1, 18.3). Emits JSON when
/// `as_json` is true, else human-readable text. Sets `*supported_out` to true
/// when the model dispatches via a specialized class or GraphModel.
std::string FormatRecipeReport(const gguf::File& file, bool as_json,
                               bool* supported_out = nullptr);

/// Header-only GGUF loader (reads only up to header_size, never maps weights).
/// Returns "" on success, else an error message.
std::string ReadGgufHeaderOnly(const char* path, std::string* storage,
                               gguf::File* out);

}  // namespace odana::vulkan

#endif  // ODANA_NATIVE_VULKAN_VK_PLAN_H_
