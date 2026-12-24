// Declarative HuggingFace / LoyalAI Pack of Pups -> canonical GGUF name &
// metadata mapping table (ARCHITECTURE 16.11).
//
// Inputs: HF tensor names ("model.layers.0.self_attn.q_proj.weight") or
// config.json / pack.json objects.
// Outputs: canonical GGUF names ("blk.0.attn_q.weight") and mapped metadata.

#ifndef ODANA_NATIVE_IO_HF_MAPPING_H_
#define ODANA_NATIVE_IO_HF_MAPPING_H_

#include <string>
#include <string_view>

#include "io/safetensors.h"

namespace odana::io {

/// Translates an HF / Llama-style tensor name to canonical GGUF tensor name.
/// Returns the input unchanged if no rule matches.
[[nodiscard]] std::string MapHfTensorName(std::string_view hf_name,
                                          std::string_view arch = "qwen3");

/// Populates canonical GGUF metadata keys on `src` from a loaded HF
/// config.json object (supports qwen3, qwen2, qwen35, llama prefixes).
void ApplyHfConfigMapping(SafetensorsSource* src);

/// Parses a LoyalAI pack.json manifest and lists shard filenames in order.
[[nodiscard]] std::vector<std::string> PackJsonShards(
    std::string_view pack_json_text);

}  // namespace odana::io

#endif  // ODANA_NATIVE_IO_HF_MAPPING_H_
