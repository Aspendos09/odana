// Qwen3.5 GGUF packing variants (see qwen35_layout.h, ARCHITECTURE 4.6.1).

#include "models/qwen35_layout.h"

#include "gguf/ggml_types.h"
#include "models/blocks/deltanet.h"
#include "models/gguf_lookup.h"

namespace odana::models {
namespace {

struct LayoutDims {
  int64_t layers = 0;
  int64_t k_heads = 0;
  int64_t v_heads = 0;
  int64_t state = 0;
  int64_t inner = 0;
  constexpr int64_t conv_channels() const {
    return blocks::DeltaNetConvChannels(k_heads, state, inner);
  }
};

bool ReadLayoutDims(const gguf::File& file, Span<const KvOverride> overrides,
                    LayoutDims* out) {
  const auto read_i = [&](Str key, int64_t* dst, bool required) {
    if (const KvOverride* ov = FindOverride(overrides, key)) {
      if (ov->type != OverrideType::kInt) return false;
      *dst = ov->int_value;
      return true;
    }
    double v = 0;
    if (Number(file, key, &v)) {
      *dst = int64_t(v);
      return true;
    }
    return !required;
  };
  int64_t total = 0, nextn = 0;
  if (!read_i("qwen35.block_count"_str, &total, true) ||
      !read_i("qwen35.nextn_predict_layers"_str, &nextn, false) ||
      !read_i("qwen35.ssm.group_count"_str, &out->k_heads, true) ||
      !read_i("qwen35.ssm.time_step_rank"_str, &out->v_heads, true) ||
      !read_i("qwen35.ssm.state_size"_str, &out->state, true) ||
      !read_i("qwen35.ssm.inner_size"_str, &out->inner, true)) {
    return false;
  }
  if (nextn < 0 || nextn >= total) return false;
  out->layers = total - nextn;
  return out->layers > 0 && out->k_heads > 0 && out->v_heads > 0 &&
         out->state > 0 && out->inner == out->v_heads * out->state;
}

enum class Part : uint8_t { kQkv, kGate, kBeta, kAlpha };

struct FusedPair {
  Str fused;
  Str first;
  Part first_part;
  Str second;
  Part second_part;
};

constexpr FusedPair kFusedPairs[] = {
    {"attn_qkv_gate.weight"_str, "attn_qkv.weight"_str, Part::kQkv,
     "attn_gate.weight"_str, Part::kGate},
    {"ssm_beta_alpha.weight"_str, "ssm_beta.weight"_str, Part::kBeta,
     "ssm_alpha.weight"_str, Part::kAlpha},
};
constexpr uint64_t kPairCount = sizeof(kFusedPairs) / sizeof(kFusedPairs[0]);

constexpr int64_t PartRows(const LayoutDims& c, Part part) {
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

Str TensorName(const gguf::File& file, const gguf::TensorInfo& t) {
  const uint8_t* p =
      t.alias != nullptr ? t.alias : file.bytes.data + t.name_offset;
  return {reinterpret_cast<const char*>(p), t.name_size};
}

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

uint64_t FusedIndex(Str suffix) {
  for (uint64_t i = 0; i < kPairCount; ++i) {
    if (SameText(suffix, kFusedPairs[i].fused)) return i;
  }
  return kPairCount;
}

enum class Action : uint8_t { kKeep, kSplit };

Action ActionFor(const gguf::File& file, const gguf::TensorInfo& t,
                 const LayoutDims& c, uint64_t* pair) {
  int64_t block = 0;
  Str suffix{};
  if (!SplitBlockName(TensorName(file, t), &block, &suffix)) {
    return Action::kKeep;
  }
  // Keep MTP blocks (block >= c.layers) intact so --spec-mtp can load them;
  // VRAM upload skips them when MTP is disabled.
  if (block >= c.layers) return Action::kKeep;
  *pair = FusedIndex(suffix);
  if (*pair == kPairCount) return Action::kKeep;
  Name separate;
  separate.Add("blk."_str).Add(block).Add("."_str).Add(kFusedPairs[*pair].first);
  return HasWeight(file, separate.view()) ? Action::kKeep : Action::kSplit;
}

uint64_t RowBytes(uint32_t type, int64_t cols) {
  const gguf::GgmlTypeTraits* traits = gguf::TraitsOf(type);
  if (traits == nullptr || traits->block_size == 0 || cols <= 0 ||
      uint64_t(cols) % traits->block_size != 0) {
    return 0;
  }
  return uint64_t(cols) / traits->block_size * traits->type_size;
}

Str StoreName(Span<char> names, uint64_t* used, int64_t block, Str suffix) {
  Name name;
  name.Add("blk."_str).Add(block).Add("."_str).Add(suffix);
  const Str view = name.view();
  char* out = names.data + *used;
  for (uint64_t i = 0; i < view.size; ++i) out[i] = view.data[i];
  *used += view.size;
  return {out, view.size};
}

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
  LayoutDims c{};
  if (!ReadLayoutDims(*file, overrides, &c)) {
    return InitStatus::kOk;
  }
  uint64_t count = 0, name_bytes = 0;
  bool changed = false;
  for (const gguf::TensorInfo& t : file->tensors) {
    uint64_t pair = kPairCount;
    switch (ActionFor(*file, t, c, &pair)) {
      case Action::kKeep:
        ++count;
        break;
      case Action::kSplit:
        count += 2;
        name_bytes += 2 * kNameCapacity;
        changed = true;
        break;
    }
  }
  if (!changed) return InitStatus::kOk;
  Span<gguf::TensorInfo> table =
      AllocateSpan<gguf::TensorInfo>(allocator, count);
  Span<char> names =
      AllocateSpan<char>(allocator, name_bytes > 0 ? name_bytes : 1);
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
