// Qwen3.5 GGUF packing variants (ARCHITECTURE 4.6.1): rewrites the tensor
// table of a parsed qwen35 file so every converter variant looks like the
// layout Qwen35::FindWeights reads.
//
// Input: a parsed gguf::File (architecture qwen35) and its overrides.
// Output: the same File with
//   - each fused blk.i.attn_qkv_gate.weight replaced by two row slices of the
//     same bytes, blk.i.attn_qkv.weight (conv_channels rows) and
//     blk.i.attn_gate.weight (inner rows);
//   - each fused blk.i.ssm_beta_alpha.weight replaced by blk.i.ssm_beta.weight
//     and blk.i.ssm_alpha.weight (v_heads rows each, beta first);
//   - the tensors of MTP (NextN) blocks, blk.i with i >= block_count -
//     nextn_predict_layers, dropped (not loaded until MTP decoding exists).
// No tensor bytes are copied: new TensorInfos point into the same data with
// names in TensorInfo::alias (strings from `allocator`, alive as long as the
// File is used).
// Leaves to others: reading the weights (Qwen35::Init) and uploading them
// (every backend reads the rewritten table unchanged).
//
// Extending: another fused pair is one more FusedPair row in
// qwen35_layout.cpp (fused name, first and second part with their row counts).

#pragma once

#include "base/heap.h"
#include "gguf/gguf.h"
#include "models/gguf_lookup.h"
#include "models/model.h"

namespace odana::models {

/// Rewrites file's tensor table as described above. kOk also when nothing is
/// fused and there is no MTP block (the table is then left as it is) or when
/// the config cannot be read (Qwen35::Init reports that). kShapeMismatch when
/// a fused tensor's rows are not the sum of its parts; kOutOfMemory.
InitStatus NormalizeQwen35Layout(gguf::File* file, Allocator& allocator,
                                 Span<const KvOverride> overrides = {});

}  // namespace odana::models
