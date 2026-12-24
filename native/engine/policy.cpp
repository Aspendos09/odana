// Property-based performance policy (see policy.h).

#include "engine/policy.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

#include "models/gguf_lookup.h"

namespace odana::engine {
namespace {

Str StringKv(const gguf::File& file, Str key) {
  const gguf::Kv* kv = gguf::FindKey(file, key);
  if (kv == nullptr || kv->type != gguf::ValueType::kString) return {};
  const uint64_t size = LoadLe<uint64_t>(file.bytes.data + kv->value_offset);
  return {reinterpret_cast<const char*>(file.bytes.data + kv->value_offset + 8),
          size};
}

int64_t BlockIndexOf(std::string_view name, std::string_view* rest) {
  constexpr std::string_view kPrefix = "blk.";
  if (!name.starts_with(kPrefix)) return -1;
  int64_t idx = 0;
  size_t at = kPrefix.size();
  for (; at < name.size() && name[at] >= '0' && name[at] <= '9'; ++at) {
    idx = idx * 10 + (name[at] - '0');
  }
  if (at == kPrefix.size() || at >= name.size() || name[at] != '.') return -1;
  *rest = name.substr(at + 1);
  return idx;
}

std::string Lower(std::string_view s) {
  std::string out(s);
  for (char& ch : out) ch = char(std::tolower(static_cast<unsigned char>(ch)));
  return out;
}

std::string_view Trim(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' ||
                        s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' ||
                        s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return s;
}

std::string FileStem(std::string_view path) {
  const size_t slash = path.find_last_of("/\\");
  std::string_view name =
      slash == std::string_view::npos ? path : path.substr(slash + 1);
  if (name.ends_with(".gguf")) name.remove_suffix(5);
  return std::string(name);
}

std::string NormalizeFormat(std::string_view cell) {
  const std::string low = Lower(cell);
  if (low.find("q8") != std::string::npos) return "kv_q8";
  if (low.find("fp16") != std::string::npos ||
      low.find("f16") != std::string::npos) {
    return "kv_f16";
  }
  return low;
}

bool ParseDoubleDecimal(std::string_view s, double* out) {
  std::string buf(Trim(s));
  // docs/quality.md uses Turkish decimal comma (e.g. "0,0033").
  for (char& ch : buf) {
    if (ch == ',') ch = '.';
  }
  char* end = nullptr;
  const double v = std::strtod(buf.c_str(), &end);
  if (end == buf.c_str() || *end != '\0') return false;
  *out = v;
  return true;
}

// Compiled-in mirror of verified KL < 0.01 rows in docs/quality.md.
constexpr std::string_view kDefaultQualityMd =
    "| Qwen4-35B-A3B UD-IQ2_XXS | `--fast`, FP16 KV | ~2,2K token | 0,008 |\n"
    "| Qwen4-35B-A3B UD-IQ2_XXS | `--fast`, Q8 KV | ~2,2K token | 0,0033 |\n"
    "| Qwen4-35B-A3B UD-IQ2_XXS | `--fast`, Q8 KV | ~4,5K token | 0,0035 |\n"
    "| Qwen3-1.7B-Q4_K_M | `cpu-fast`, FP16 KV | 21 token | 0,003377 |\n"
    "| Qwen3-1.7B-Q4_K_M | `cpu-fast`, Q8_0 KV | 21 token | 0,001963 |\n"
    "| Qwen3.5-4B-Q4_K_M | `cpu-fast`, FP16 KV | 20 token | 0,000261 |\n"
    "| Qwen3.5-4B-Q4_K_M | `cpu-fast`, Q8_0 KV | 20 token | 0,000214 |\n"
    "| Qwen3.5-2B-Q4_K_M | `cpu-fast`, FP16 KV | 20 token | 0,000523 |\n"
    "| Qwen3.5-2B-Q4_K_M | `cpu-fast`, Q8_0 KV | 20 token | 0,001911 |\n"
    "| Qwen3.5-0.8B-Q4_K_M | `cpu-fast`, FP16 KV | 20 token | 0,000352 |\n"
    "| Qwen3.5-0.8B-Q4_K_M | `cpu-fast`, Q8_0 KV | 20 token | 0,000283 |\n"
    "| Qwen3.5-9B-Q4_K_M | `--fast`, Q8 KV | 1914 token | 0,001497 |\n"
    "| Inkling-2-Mini-UD-IQ2_XXS | `--fast`, Q8 KV | 2235 token | 0,024442 |\n";

}  // namespace

bool QualityTable::LoadFromMarkdown(std::string_view text) {
  entries.clear();
  size_t pos = 0;
  while (pos < text.size()) {
    size_t end = text.find('\n', pos);
    if (end == std::string_view::npos) end = text.size();
    const std::string_view line = Trim(text.substr(pos, end - pos));
    pos = end + 1;
    if (line.size() < 2 || line.front() != '|') continue;
    // Split pipe-delimited cells.
    std::vector<std::string_view> cells;
    size_t c = 1;
    while (c < line.size()) {
      size_t bar = line.find('|', c);
      if (bar == std::string_view::npos) break;
      cells.push_back(Trim(line.substr(c, bar - c)));
      c = bar + 1;
    }
    if (cells.size() < 4) continue;
    double kl = 0.0;
    if (!ParseDoubleDecimal(cells[3], &kl)) continue;  // header / separator
    entries.push_back({std::string(cells[0]), NormalizeFormat(cells[1]), kl});
  }
  return !entries.empty();
}

void QualityTable::LoadDefaults() {
  (void)LoadFromMarkdown(kDefaultQualityMd);
}

void QualityTable::LoadFromEnvOrDefaults() {
  if (const char* path = std::getenv("ODANA_QUALITY_FILE"); path && path[0]) {
    std::ifstream in(path);
    if (in) {
      std::ostringstream ss;
      ss << in.rdbuf();
      if (LoadFromMarkdown(ss.str())) return;
    }
  }
  LoadDefaults();
}

bool QualityTable::AllowsDefault(std::string_view model_name,
                                 std::string_view format) const {
  if (model_name.empty()) return false;
  const std::string low_name = Lower(model_name);
  const std::string norm_fmt = NormalizeFormat(format);
  for (const QualityEntry& e : entries) {
    if (e.format != norm_fmt || e.max_kl >= kQualityKlThreshold) continue;
    const std::string pat = Lower(e.model_pattern);
    // Match substring either way (e.g. "Qwen4-35B-A3B" inside GGUF name/stem).
    if (!pat.empty() && (low_name.find(pat) != std::string::npos ||
                         pat.find(low_name) != std::string::npos)) {
      return true;
    }
    // Also match matching prefix tokens (model family + size) when spaces/dashes
    // differ slightly.
    std::string norm_pat = pat;
    std::string norm_n = low_name;
    for (char& ch : norm_pat) {
      if (ch == ' ' || ch == '_') ch = '-';
    }
    for (char& ch : norm_n) {
      if (ch == ' ' || ch == '_') ch = '-';
    }
    if (!norm_pat.empty() && (norm_n.find(norm_pat) != std::string::npos ||
                              norm_pat.find(norm_n) != std::string::npos)) {
      return true;
    }
  }
  return false;
}

ModelProperties ExtractModelProperties(const gguf::File& file,
                                       std::string_view file_path) {
  ModelProperties p{};
  const Str prefix = StringKv(file, "general.architecture"_str);
  const Str gname = StringKv(file, "general.name"_str);
  if (gname.size > 0) {
    p.model_name.assign(gname.data, gname.size);
  } else if (!file_path.empty()) {
    p.model_name = FileStem(file_path);
  }

  const auto key = [&](const char* suffix) {
    return std::string(prefix.data, prefix.size) + "." + suffix;
  };
  const auto num = [&](const char* suffix, double* out) {
    const std::string k = key(suffix);
    return models::Number(file, {k.data(), k.size()}, out);
  };
  const auto arr_num = [&](const char* suffix, uint64_t idx, double* out) {
    const std::string k = key(suffix);
    return models::ArrayNumber(file, {k.data(), k.size()}, idx, out);
  };

  double block_count = 0, nextn = 0, ctx = 0;
  (void)num("block_count", &block_count);
  (void)num("nextn_predict_layers", &nextn);
  (void)num("context_length", &ctx);
  p.nextn_layers = int64_t(nextn);
  p.trunk_blocks = std::max<int64_t>(0, int64_t(block_count) - p.nextn_layers);
  p.trained_context = int64_t(ctx);

  // Detect host-only embedding / PLE tables generically from metadata.
  double ple_layers = 0;
  if (num("ple.layers", &ple_layers) ||
      arr_num("ple.layers", 0, &ple_layers)) {
    p.host_only_embedding = true;
  }

  // Generic KV cache size per token from <prefix>.attention.* metadata.
  double kv_heads = 0, head_dim = 0, head_dim_swa = 0, index_dim = 0;
  double interval = 0, shared_kv = 0, sliding_window = 0;
  (void)num("attention.head_count_kv", &kv_heads);
  (void)num("attention.key_length", &head_dim);
  (void)num("attention.key_length_swa", &head_dim_swa);
  (void)num("attention.indexer.key_length", &index_dim);
  (void)num("full_attention_interval", &interval);
  (void)num("attention.shared_kv_layers", &shared_kv);
  (void)num("attention.sliding_window", &sliding_window);
  if (kv_heads <= 0) {
    double heads = 0;
    (void)num("attention.head_count", &heads);
    kv_heads = heads;
  }
  if (head_dim <= 0) {
    double embd = 0, heads = 0;
    (void)num("embedding_length", &embd);
    (void)num("attention.head_count", &heads);
    if (embd > 0 && heads > 0) head_dim = embd / heads;
  }
  if (head_dim_swa <= 0) head_dim_swa = head_dim;

  const int64_t kv_blocks =
      (shared_kv > 0 && shared_kv < p.trunk_blocks)
          ? p.trunk_blocks - int64_t(shared_kv)
          : p.trunk_blocks;
  constexpr double kFloatBytes = 4.0;
  for (int64_t i = 0; i < kv_blocks; ++i) {
    double recurrent = 0;
    const bool has_rec = arr_num("attention.recurrent_layers", uint64_t(i),
                                 &recurrent);
    bool is_full_attn = true;
    if (has_rec) {
      is_full_attn = (recurrent == 0.0);
    } else if (interval > 0) {
      is_full_attn = ((i + 1) % int64_t(interval) == 0);
    }
    if (!is_full_attn) continue;
    double swa_flag = 0;
    const bool has_swa_pat = arr_num("attention.sliding_window_pattern",
                                     uint64_t(i), &swa_flag);
    const bool is_swa = has_swa_pat && sliding_window > 0 && swa_flag != 0.0;
    const double d = is_swa ? head_dim_swa : head_dim;
    p.kv_values_per_token += int64_t(2.0 * kv_heads * d);
    double ratio = 0;
    if (arr_num("attention.compress_ratios", uint64_t(i), &ratio) &&
        ratio > 0.0 && index_dim > 0.0) {
      p.extra_context_bytes_per_token +=
          int64_t(index_dim * kFloatBytes * (1.0 + 1.0 / ratio));
    }
  }

  // Classify tensors into non-expert vs per-block MoE experts.
  for (uint64_t i = 0; i < file.tensors.size; ++i) {
    const gguf::TensorInfo& t = file.tensors[i];
    const std::string_view name(
        reinterpret_cast<const char*>(file.bytes.data + t.name_offset),
        size_t(t.name_size));
    if (p.host_only_embedding && name == "token_embd.weight") continue;
    std::string_view rest;
    const int64_t block = BlockIndexOf(name, &rest);
    if (block >= 0 && block >= p.trunk_blocks && p.trunk_blocks > 0) continue;
    p.total_weight_bytes += int64_t(t.nbytes);
    if (block >= 0 && rest.starts_with("ffn_") &&
        rest.ends_with("_exps.weight")) {
      p.has_moe_experts = true;
      if (p.expert_bytes_per_block.size() <= size_t(block)) {
        p.expert_bytes_per_block.resize(size_t(block) + 1, 0);
      }
      p.expert_bytes_per_block[size_t(block)] += int64_t(t.nbytes);
    } else {
      p.non_expert_bytes += int64_t(t.nbytes);
    }
  }
  return p;
}

int64_t EstimateContextBytes(const ModelProperties& props, int64_t context,
                             double kv_bytes_per_value) {
  const double per_tok =
      double(props.kv_values_per_token) * kv_bytes_per_value +
      double(props.extra_context_bytes_per_token);
  return int64_t(per_tok * double(context));
}

EnginePolicy ComputePolicy(const ModelProperties& props,
                           int64_t free_vram_bytes, bool fast_math,
                           int32_t requested_context,
                           const QualityTable& quality,
                           int64_t host_ram_bytes) {
  EnginePolicy pol{};
  pol.max_context = requested_context;
  if (props.trained_context > 0 && pol.max_context > props.trained_context) {
    pol.max_context = int32_t(props.trained_context);
  }
  // Quality-gated default: Q8 KV only when docs/quality.md records KL < 0.01.
  pol.kv_q8_default = fast_math && quality.AllowsDefault(props.model_name, "kv_q8");
  const double kv_bpv = !fast_math
                            ? 4.0
                            : (pol.kv_q8_default ? kPolicyQ8KvBytesPerValue
                                                 : kPolicyF16KvBytesPerValue);
  pol.context_bytes = EstimateContextBytes(props, pol.max_context, kv_bpv);

  if (free_vram_bytes > 0) {
    const int64_t kv_room =
        free_vram_bytes - props.non_expert_bytes - kPolicyActivationReserveBytes;
    if (pol.context_bytes > kv_room && host_ram_bytes > 0) {
      constexpr int64_t kHostReserveBytes = int64_t(2) << 30;  // 2 GiB OS margin
      const int64_t overflow = pol.context_bytes - std::max<int64_t>(0, kv_room);
      if (host_ram_bytes - kHostReserveBytes >= overflow) {
        pol.hybrid_kv = true;
        pol.kv_vram_budget_bytes = std::max<int64_t>(0, kv_room);
      }
    }
  }

  if (props.has_moe_experts && free_vram_bytes > 0) {
    const int64_t kv_in_vram = pol.hybrid_kv
                                   ? std::min(pol.context_bytes,
                                              pol.kv_vram_budget_bytes)
                                   : pol.context_bytes;
    int64_t left = free_vram_bytes - props.non_expert_bytes - kv_in_vram -
                   kPolicyActivationReserveBytes;
    pol.moe_gpu_layers = -1;
    for (size_t b = 0; b < props.expert_bytes_per_block.size(); ++b) {
      left -= props.expert_bytes_per_block[b];
      if (left < 0) {
        pol.moe_gpu_layers = int64_t(b);
        break;
      }
    }
  } else {
    pol.moe_gpu_layers = -1;
  }
  return pol;
}

}  // namespace odana::engine
