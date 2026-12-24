// Per-problem Vulkan auto-tuner (ARCHITECTURE 16.5): collects unique tunable
// OpKeys from a model's --plan run, checks candidate tuning parameters on the
// GPU against the GPU exact path (never full-size CPU, ARCHITECTURE 16.10),
// times winners (warm-up + >= 5 repeats, <= 2 s budget per key), and saves them
// to the user Perf DB.
//
// Inputs: VkBackend&, parsed gguf::File, PerfDb path, fast_math flag.
// Outputs: summary text + persisted user Perf DB records.
// Leaves to others: executing model graphs (vk_plan.cpp), storing records
// (vk_perfdb.cpp).
//
// Extending: add a new candidate list in CandidateListFor() for a new tunable.

#ifndef ODANA_NATIVE_VULKAN_VK_TUNE_H_
#define ODANA_NATIVE_VULKAN_VK_TUNE_H_

#include <cstdint>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "vulkan/vk_device_profile.h"
#include "vulkan/vk_perfdb.h"
#include "vulkan/vk_select.h"

namespace odana::vulkan {

/// Returns eligible candidate PerfDbRecords for `key` on `facts`/`tuning`.
std::vector<PerfDbRecord> CandidatesFor(const OpKey& key,
                                        const DeviceFacts& facts,
                                        const Tuning& base);

/// Runs --tune for the unique tunable OpKeys of `file`, validates accuracy
/// against the exact reference mode, writes winners to `db_path`, and returns
/// a human-readable summary report.
std::string RunTuneForModel(const gguf::File& file, const DeviceFacts& facts,
                            const Tuning& base, bool fast_math, int32_t context,
                            const std::string& db_path, PerfDb* db,
                            std::string_view build_id = {},
                            std::string_view driver_ver = {});

}  // namespace odana::vulkan

#endif  // ODANA_NATIVE_VULKAN_VK_TUNE_H_
