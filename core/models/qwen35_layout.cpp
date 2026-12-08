// Qwen3.5 GGUF packing variants (see qwen35_layout.h, ARCHITECTURE 4.6.1).

#include "models/qwen35_layout.h"

#include "gguf/ggml_types.h"
#include "models/gguf_lookup.h"
#include "models/qwen35.h"

namespace odana::models {
namespace {

/// Which part of a fused tensor: its name suffix and row count.
enum class Part : uint8_t { kQkv, kGate, kBeta, kAlpha };

/// A fused tensor and its two parts, first part first in the rows.
struct FusedPair {
  Str fused;
  Str first;
  Part first_part;
  Str second;
  Part second_part;
};

// [attn_qkv | attn_gate] and [ssm_beta | ssm_alpha] (RESEARCH 27).
constexpr FusedPair kFusedPairs[] = {
    {"attn_qkv_gate.weight"_str, "attn_qkv.weight"_str, Part::kQkv,
     "attn_gate.weight"_str, Part::kGate},
    {"ssm_beta_alpha.weight"_str, "ssm_beta.weight"_str, Part::kBeta,
     "ssm_alpha.weight"_str, Part::kAlpha},
};
constexpr uint64_t kPairCount = sizeof(kFusedPairs) / sizeof(kFusedPairs[0]);

/// Rows of one part for config c.
constexpr int64_t PartRows(const Qwen35Config& c, Part part) {
  switch (part) {
    case Part::kQkv:
      return c.conv_channels();
    case Part::kGate:
      return c.inner;
    case Part::kBeta:
    case Part::kAlpha:
      return c.v_heads;
  }
  return 0;
}

/// The name of tensor t (its alias when the table was rewritten before).
Str TensorName(const gguf::File& file, const gguf::TensorInfo& t) {
  const uint8_t* p =
      t.alias != nullptr ? t.alias : file.bytes.data + t.name_offset;
  return {reinterpret_cast<const char*>(p), t.name_size};
}

/// Block index of a "blk.<i>.<suffix>" name and the suffix; false for other
/// names (token_embd.weight, output_norm.weight, ...).
bool SplitBlockName(Str name, int64_t* block, Str* suffix) {
  constexpr Str kPrefix = "blk."_str;
  if (name.size <= kPrefix.size) return false;
  for (uint64_t i = 0; i < kPrefix.size; ++i) {
    if (name.data[i] != kPrefix.data[i]) return false;
  }
  uint64_t pos = kPrefix.size;
  int64_t value = 0;
  const uint64_t digits_start = pos;
  while (pos < name.size && name.data[pos] >= '0' && name.data[pos] <= '9') {
    value = value * 10 + (name.data[pos] - '0');
    ++pos;
  }
  if (pos == digits_start || pos >= name.size || name.data[pos] != '.') {
    return false;
  }
  *block = value;
  *suffix = {name.data + pos + 1, name.size - pos - 1};
  return true;
}

/// Index into kFusedPairs of a fused suffix, or kPairCount.
uint64_t FusedIndex(Str suffix) {
  for (uint64_t i = 0; i < kPairCount; ++i) {
    if (SameText(suffix, kFusedPairs[i].fused)) return i;
  }
  return kPairCount;
}

/// What happens to one tensor of the original table.
enum class Action : uint8_t { kKeep, kSplit, kDrop };

/// The action for tensor t: drop MTP blocks, split fused tensors of the main
/// body (unless the file also has the separate first part), keep the rest.
Action ActionFor(const gguf::File& file, const gguf::TensorInfo& t,
                 const Qwen35Config& c, uint64_t* pair) {
  int64_t block = 0;
  Str suffix{};
  if (!SplitBlockName(TensorName(file, t), &block, &suffix)) {
    return Action::kKeep;
  }
  if (block >= c.layers) return Action::kDrop;
  *pair = FusedIndex(suffix);
  if (*pair == kPairCount) return Action::kKeep;
  Name separate;
  separate.Add("blk."_str).Add(block).Add("."_str).Add(kFusedPairs[*pair].first);
  return HasWeight(file, separate.view()) ? Action::kKeep : Action::kSplit;
}

/// Bytes of one row of a 2D tensor of `type` with `cols` values per row; 0
/// for a type or width the GGUF reader would not accept.
uint64_t RowBytes(uint32_t type, int64_t cols) {
  const gguf::GgmlTypeTraits* traits = gguf::TraitsOf(type);
  if (traits == nullptr || traits->block_size == 0 || cols <= 0 ||
      uint64_t(cols) % traits->block_size != 0) {
    return 0;
  }
  return uint64_t(cols) / traits->block_size * traits->type_size;
}

/// Copies "blk.<block>.<suffix>" into names at *used; returns its view.
Str StoreName(Span<char> names, uint64_t* used, int64_t block, Str suffix) {
  Name name;
  name.Add("blk."_str).Add(block).Add("."_str).Add(suffix);
  const Str view = name.view();
  char* out = names.data + *used;
  for (uint64_t i = 0; i < view.size; ++i) out[i] = view.data[i];
  *used += view.size;
  return {out, view.size};
}

/// A row slice [first_row, first_row + rows) of fused 2D tensor t, named
/// `name`. Rows of a GGUF block type never share a block, so the slice is the
/// bytes of those rows; row offsets stay even (every block size is even), as
/// the CPU backend's FP16 block scales need.
gguf::TensorInfo Slice(const gguf::TensorInfo& t, uint64_t row_bytes,
                       int64_t first_row, int64_t rows, Str name) {
  gguf::TensorInfo s = t;
  s.dims[1] = rows;
  s.offset = t.offset + uint64_t(first_row) * row_bytes;
  s.nbytes = uint64_t(rows) * row_bytes;
  s.alias = reinterpret_cast<const uint8_t*>(name.data);
  s.name_size = name.size;
  return s;
}

}  // namespace

InitStatus NormalizeQwen35Layout(gguf::File* file, Allocator& allocator,
                                 Span<const KvOverride> overrides) {
  Qwen35Config c;
  if (ReadQwen35Config(*file, &c, overrides) != InitStatus::kOk) {
    return InitStatus::kOk;  // Qwen35::Init reports the bad config
  }
  // Count the new table and the name bytes before allocating.
  uint64_t count = 0, name_bytes = 0;
  bool changed = false;
  for (const gguf::TensorInfo& t : file->tensors) {
    uint64_t pair = kPairCount;
    switch (ActionFor(*file, t, c, &pair)) {
      case Action::kKeep:
        ++count;
        break;
      case Action::kDrop:
        changed = true;
        break;
      case Action::kSplit:
        count += 2;
        name_bytes += 2 * kNameCapacity;
        changed = true;
        break;
    }
  }
  if (!changed) return InitStatus::kOk;
  Span<gguf::TensorInfo> table = AllocateSpan<gguf::TensorInfo>(allocator, count);
  Span<char> names = AllocateSpan<char>(allocator, name_bytes > 0 ? name_bytes : 1);
  if ((count > 0 && table.empty()) || names.empty()) {
    return InitStatus::kOutOfMemory;
  }
  uint64_t out = 0, used = 0;
  for (const gguf::TensorInfo& t : file->tensors) {
    uint64_t pair = kPairCount;
    const Action action = ActionFor(*file, t, c, &pair);
    if (action == Action::kKeep) table[out++] = t;
    if (action != Action::kSplit) continue;
    const FusedPair& p = kFusedPairs[pair];
    const int64_t rows_a = PartRows(c, p.first_part);
    const int64_t rows_b = PartRows(c, p.second_part);
    const uint64_t row_bytes = RowBytes(t.type, t.dims[0]);
    if (t.n_dims != 2 || row_bytes == 0 || t.dims[1] != rows_a + rows_b) {
      return InitStatus::kShapeMismatch;
    }
    int64_t block = 0;
    Str suffix{};
    SplitBlockName(TensorName(*file, t), &block, &suffix);
    table[out++] = Slice(t, row_bytes, 0, rows_a,
                         StoreName(names, &used, block, p.first));
    table[out++] = Slice(t, row_bytes, rows_a, rows_b,
                         StoreName(names, &used, block, p.second));
  }
  file->tensors = table;
  return InitStatus::kOk;
}

}  // namespace odana::models
