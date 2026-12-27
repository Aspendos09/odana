// Model-free Vulkan primitive benchmark (--bench-ops) and real GPU
// accuracy-gated autotuner (--tune-ops / MODEL --tune --vulkan)
// (ARCHITECTURE 18.5).

#include "vulkan/vk_bench_ops.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "quants/dequant.h"
#include "vulkan/vk_backend.h"
#include "vulkan/vk_internal.h"
#include "vulkan/vk_perfdb.h"
#include "vulkan/vk_plan.h"
#include "vulkan/vk_select.h"
#include "vulkan/vk_tune.h"

namespace odana::vulkan {
namespace {

constexpr uint32_t kGgmlBf16 = 30;
using internal::kGgmlF32;
using internal::kGgmlIq2Xxs;
using internal::kGgmlIq4Xs;
using internal::kGgmlMxfp4;
using internal::kGgmlQ2_0;
using internal::kGgmlQ4_0;
using internal::kGgmlQ4_1;
using internal::kGgmlQ4K;
using internal::kGgmlQ5_0;
using internal::kGgmlQ5_1;
using internal::kGgmlQ5K;
using internal::kGgmlQ6K;
using internal::kGgmlQ8_0;

constexpr int64_t kMiB = int64_t(1) << 20;
constexpr int64_t kColdTargetBytes = 144 * kMiB;  // > 96 MB Infinity Cache
constexpr int64_t kColdMaxBytes = 256 * kMiB;
constexpr int kColdMaxSlots = 16;
constexpr int kGpuRepeats = 5;
constexpr int kQuickRepeats = 2;
constexpr double kGpuKeyBudgetS = 2.0;
constexpr double kCpuKeyBudgetS = 8.0;
constexpr uint16_t kFp16Small = 0x211fu;  // ~0.01f, finite positive
constexpr char kBuildId[] = "odana-vk";

uint32_t NextRand(uint32_t& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

void WriteU16(std::vector<std::byte>& buf, size_t off, uint16_t v) {
  buf[off] = std::byte(v & 0xffu);
  buf[off + 1] = std::byte((v >> 8u) & 0xffu);
}

std::vector<float> MakeSyntheticFloats(int64_t count, uint32_t seed,
                                       float scale = 0.25f) {
  std::vector<float> out(size_t(std::max<int64_t>(0, count)));
  uint32_t st = seed == 0 ? 1u : seed;
  for (float& v : out) {
    const float u = float(NextRand(st) & 0xffffu) / 32768.0f - 1.0f;
    v = u * scale;
  }
  return out;
}

Span<const float> AsCSpan(const std::vector<float>& v) {
  return {v.data(), uint64_t(v.size())};
}

Span<float> AsMSpan(std::vector<float>& v) {
  return {v.data(), uint64_t(v.size())};
}

std::string JsonEscape(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

std::vector<std::string_view> SplitComma(std::string_view s) {
  std::vector<std::string_view> out;
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(',', pos);
    if (comma == std::string_view::npos) comma = s.size();
    std::string_view tok = s.substr(pos, comma - pos);
    while (!tok.empty() && tok.front() == ' ') tok.remove_prefix(1);
    while (!tok.empty() && tok.back() == ' ') tok.remove_suffix(1);
    if (!tok.empty()) out.push_back(tok);
    pos = comma + 1;
  }
  return out;
}

std::string LowerAscii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  }
  return out;
}

const char* TypeShortName(uint32_t t) {
  switch (t) {
    case kGgmlF32:
      return "f32";
    case kGgmlBf16:
      return "bf16";
    case kGgmlQ4_0:
      return "q4_0";
    case kGgmlQ4_1:
      return "q4_1";
    case kGgmlQ5_0:
      return "q5_0";
    case kGgmlQ5_1:
      return "q5_1";
    case kGgmlQ8_0:
      return "q8_0";
    case kGgmlQ4K:
      return "q4_k";
    case kGgmlQ5K:
      return "q5_k";
    case kGgmlQ6K:
      return "q6_k";
    case kGgmlQ2_0:
      return "q2_0";
    case kGgmlIq4Xs:
      return "iq4_xs";
    case kGgmlIq2Xxs:
      return "iq2_xxs";
    case kGgmlMxfp4:
      return "mxfp4";
    default:
      return "other";
  }
}

enum class BenchKind : uint8_t {
  kLinear,
  kAttention,
  kDeltaNet,
  kNorm,
  kPointwise,
};

struct BenchCase {
  std::string name;
  BenchKind kind = BenchKind::kLinear;
  uint32_t ggml_type = kGgmlQ4K;
  int64_t rows = 0;
  int64_t cols = 0;
  int64_t n = 1;
  int64_t heads = 0;
  int64_t kv_heads = 0;
  int64_t head_dim = 128;
  int64_t ctx_len = 0;
  int64_t k_heads = 0;
  int64_t v_heads = 0;
  int64_t k_dim = 0;
  int64_t v_dim = 0;
};

bool MatchesFilter(const BenchCase& bc,
                   const std::vector<std::string>& filters) {
  if (filters.empty()) return true;
  std::string op_name;
  switch (bc.kind) {
    case BenchKind::kLinear:
      op_name = "linear";
      break;
    case BenchKind::kAttention:
      op_name = "attention";
      break;
    case BenchKind::kDeltaNet:
      op_name = "deltanet";
      break;
    case BenchKind::kNorm:
      op_name = "norm";
      break;
    case BenchKind::kPointwise:
      op_name = "pointwise";
      break;
  }
  const std::string tname = TypeShortName(bc.ggml_type);
  const std::string full = op_name + ":" + tname;
  for (const std::string& f : filters) {
    if (f == "all" || f == op_name || f == full) return true;
  }
  return false;
}

std::vector<BenchCase> DefaultBenchCases(bool is_cpu, bool quick,
                                         std::string_view ops_filter) {
  std::vector<std::string> filters;
  for (std::string_view tok : SplitComma(ops_filter)) {
    filters.push_back(LowerAscii(tok));
  }
  const bool compact = is_cpu || quick;
  std::vector<BenchCase> all;

  const std::array<uint32_t, 14> lin_types = {
      kGgmlQ4K,   kGgmlQ5K,   kGgmlQ6K,  kGgmlQ8_0,  kGgmlQ4_0,
      kGgmlQ4_1,  kGgmlQ5_0,  kGgmlQ5_1, kGgmlQ2_0,  kGgmlIq4Xs,
      kGgmlIq2Xxs, kGgmlMxfp4, kGgmlBf16, kGgmlF32};
  const int64_t l_rows = compact ? 256 : 4096;
  const int64_t l_cols = compact ? 256 : 4096;
  const int64_t l_prompt = compact ? 16 : 512;
  for (uint32_t t : lin_types) {
    const std::string ts = TypeShortName(t);
    all.push_back({"linear_" + ts + "_dec", BenchKind::kLinear, t, l_rows,
                   l_cols, 1});
    all.push_back({"linear_" + ts + "_pp", BenchKind::kLinear, t, l_rows,
                   l_cols, l_prompt});
  }

  if (compact) {
    all.push_back({"attn_g4_d128_dec", BenchKind::kAttention, kGgmlF32, 0, 0, 1,
                   8, 2, 128, 64});
    all.push_back({"attn_g3_d128_pp", BenchKind::kAttention, kGgmlF32, 0, 0, 8,
                   6, 2, 128, 64});
    all.push_back({"deltanet_dec", BenchKind::kDeltaNet, kGgmlF32, 0, 0, 1, 0,
                   0, 0, 0, 2, 4, 32, 32});
    all.push_back({"rmsnorm_dec", BenchKind::kNorm, kGgmlF32, 1, 256, 1});
    all.push_back(
        {"jit_pointwise_pp", BenchKind::kPointwise, kGgmlF32, 16, 256, 16});
  } else {
    struct AttnShapeDef {
      const char* label;
      int64_t h;
      int64_t kv;
      int64_t hd;
    };
    const std::array<AttnShapeDef, 5> shapes = {{
        {"g4_d128", 32, 8, 128},
        {"g3_d128", 24, 8, 128},
        {"g6_d128", 24, 4, 128},
        {"g8_d128", 32, 4, 128},
        {"g4_d256", 16, 4, 256},
    }};
    for (const AttnShapeDef& s : shapes) {
      all.push_back({std::string("attn_") + s.label + "_pp512",
                     BenchKind::kAttention, kGgmlF32, 0, 0, 512, s.h, s.kv,
                     s.hd, 512});
      all.push_back({std::string("attn_") + s.label + "_dec4k",
                     BenchKind::kAttention, kGgmlF32, 0, 0, 1, s.h, s.kv, s.hd,
                     4096});
    }
    all.push_back({"deltanet_dec", BenchKind::kDeltaNet, kGgmlF32, 0, 0, 1, 0,
                   0, 0, 0, 16, 32, 128, 128});
    all.push_back({"deltanet_pp64", BenchKind::kDeltaNet, kGgmlF32, 0, 0, 64, 0,
                   0, 0, 0, 16, 32, 128, 128});
    all.push_back({"rmsnorm_dec", BenchKind::kNorm, kGgmlF32, 1, 4096, 1});
    all.push_back({"rmsnorm_pp512", BenchKind::kNorm, kGgmlF32, 512, 4096, 512});
    all.push_back(
        {"jit_pointwise_pp512", BenchKind::kPointwise, kGgmlF32, 512, 4096,
         512});
  }

  std::vector<BenchCase> out;
  for (const BenchCase& bc : all) {
    if (MatchesFilter(bc, filters)) out.push_back(bc);
  }
  return out;
}

std::string ParseRooflineSummary(std::string_view csv) {
  std::string out;
  size_t pos = csv.find('\n');
  if (pos == std::string_view::npos) return out;
  ++pos;
  while (pos < csv.size()) {
    size_t end = csv.find('\n', pos);
    if (end == std::string_view::npos) end = csv.size();
    std::string line(csv.substr(pos, end - pos));
    pos = end + 1;
    char kernel[32]{}, unit[32]{};
    double work = 0, us = 0, rate = 0;
    int ok = 0;
    if (std::sscanf(line.c_str(), "%31[^,],%31[^,],%lf,%lf,%lf,%d", kernel,
                    unit, &work, &us, &rate, &ok) != 6) {
      continue;
    }
    if (std::strcmp(kernel, "roof_read") == 0 ||
        std::strcmp(kernel, "roof_fp16") == 0 ||
        std::strcmp(kernel, "roof_int8") == 0 ||
        std::strcmp(kernel, "roof_dispatch") == 0) {
      char seg[96]{};
      if (std::strcmp(unit, "dispatch") == 0) {
        std::snprintf(seg, sizeof(seg), "%s=%.2fus ", kernel, us / work);
      } else if (std::strcmp(unit, "byte") == 0) {
        std::snprintf(seg, sizeof(seg), "%s=%.1fGB/s ", kernel, rate);
      } else {
        std::snprintf(seg, sizeof(seg), "%s=%.1fT ", kernel, rate / 1e3);
      }
      out += seg;
    }
  }
  return out;
}

std::string FormatBenchOutput(const VkBackend& vk, bool fast_math,
                              const std::string& roof_summary,
                              const std::vector<BenchOpResult>& results,
                              BenchOutputFormat format) {
  const GpuFamily fam = ClassifyFamily(vk.facts());
  if (format == BenchOutputFormat::kCsv) {
    std::string csv =
        "name,op,type,rows,cols,n,variant,tier,best_us,roof_us,lost_us,"
        "efficiency,gbps,tflops,cold_slots\n";
    char buf[384]{};
    for (const BenchOpResult& r : results) {
      std::snprintf(buf, sizeof(buf),
                    "%s,%s,%u,%lld,%lld,%lld,%s,%s,%.3f,%.3f,%.3f,%.6f,%.2f,"
                    "%.3f,%d\n",
                    r.name.c_str(), r.op.c_str(), r.ggml_type,
                    (long long)r.rows, (long long)r.cols, (long long)r.n,
                    r.variant.c_str(), r.tier.c_str(), r.best_us, r.roof_us,
                    r.lost_us, r.efficiency, r.gbps, r.tflops, r.cold_slots);
      csv += buf;
    }
    return csv;
  }
  if (format == BenchOutputFormat::kJson) {
    std::string j = "{\n";
    j += "  \"device\": \"" + JsonEscape(vk.device_name()) + "\",\n";
    j += "  \"family\": \"" + JsonEscape(FamilyName(fam)) + "\",\n";
    j += "  \"driver\": \"" + JsonEscape(vk.driver_version()) + "\",\n";
    j += std::string("  \"fast_math\": ") + (fast_math ? "true" : "false") +
         ",\n";
    j += "  \"roofline\": \"" + JsonEscape(roof_summary) + "\",\n";
    j += "  \"results\": [\n";
    char buf[512]{};
    for (size_t i = 0; i < results.size(); ++i) {
      const BenchOpResult& r = results[i];
      std::snprintf(
          buf, sizeof(buf),
          "    {\"name\":\"%s\",\"op\":\"%s\",\"type\":%u,\"rows\":%lld,"
          "\"cols\":%lld,\"n\":%lld,\"variant\":\"%s\",\"tier\":\"%s\","
          "\"best_us\":%.3f,\"roof_us\":%.3f,\"lost_us\":%.3f,"
          "\"efficiency\":%.6f,\"gbps\":%.2f,\"tflops\":%.3f,"
          "\"cold_slots\":%d}%s\n",
          JsonEscape(r.name).c_str(), JsonEscape(r.op).c_str(), r.ggml_type,
          (long long)r.rows, (long long)r.cols, (long long)r.n,
          JsonEscape(r.variant).c_str(), JsonEscape(r.tier).c_str(), r.best_us,
          r.roof_us, r.lost_us, r.efficiency, r.gbps, r.tflops, r.cold_slots,
          i + 1 < results.size() ? "," : "");
      j += buf;
    }
    j += "  ]\n}\n";
    return j;
  }
  std::string out = "bench-ops: device=" + vk.device_name() +
                    " family=" + FamilyName(fam) +
                    " fast=" + (fast_math ? "1" : "0") + "\n";
  if (!roof_summary.empty()) out += "roofline: " + roof_summary + "\n";
  out +=
      "\nname                       variant           tier        best_us   "
      "roof_us   lost_us    eff    GB/s  TFLOP  slots\n";
  char line[256]{};
  for (const BenchOpResult& r : results) {
    const char mark = r.efficiency < 0.80 ? '!' : ' ';
    std::snprintf(line, sizeof(line),
                  "%-26s %-17s %-7s %c %9.1f %9.1f %9.1f %5.1f%% %7.1f %6.2f "
                  "%4d\n",
                  r.name.c_str(), r.variant.c_str(), r.tier.c_str(), mark,
                  r.best_us, r.roof_us, r.lost_us, 100.0 * r.efficiency, r.gbps,
                  r.tflops, r.cold_slots);
    out += line;
  }
  return out;
}

bool CheckAccuracy(std::span<const float> ref, std::span<const float> out,
                   double tol, double* out_rel_err) {
  if (ref.size() != out.size() || ref.empty()) return false;
  double max_ref = 0.0;
  double max_diff = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(out[i]) || !std::isfinite(ref[i])) return false;
    max_ref = std::max(max_ref, std::abs(double(ref[i])));
    max_diff = std::max(max_diff, std::abs(double(out[i]) - double(ref[i])));
  }
  const double rel = max_diff / (1.0 + max_ref);
  if (out_rel_err) *out_rel_err = rel;
  return rel <= tol;
}

struct PerfDbOverrideGuard {
  VkBackend* vk = nullptr;
  explicit PerfDbOverrideGuard(VkBackend* b, const PerfDb* db) : vk(b) {
    vk->SetPerfDbOverride(db);
  }
  ~PerfDbOverrideGuard() { vk->SetPerfDbOverride(nullptr); }
};

struct OpEvalData {
  OpKey key{};
  int64_t ctx_len = 64;
  int64_t heads = 0;
  int64_t kv_heads = 0;
  int64_t head_dim = 128;
};

bool RunOpOnce(VkBackend& vk, const OpEvalData& ev,
               const std::vector<backend::Weight>& ring_w, int slot,
               backend::Tensor x, backend::Tensor y, backend::Tensor q,
               backend::Tensor k_in, backend::Tensor v_in,
               backend::Tensor keys, backend::Tensor values) {
  if (ev.key.op == Op::kLinear || ev.key.op == Op::kLinearMany) {
    const backend::Weight& w = ring_w[size_t(slot) % ring_w.size()];
    vk.Linear(w, {x, 0}, ev.key.n, backend::Norm{},
              backend::Output::kOverwrite, {y, 0});
    return true;
  }
  if (ev.key.op == Op::kAttention) {
    const int64_t kv_len = ev.ctx_len;
    const int64_t n = ev.key.n;
    const int32_t first_pos = int32_t(std::max<int64_t>(0, kv_len - n));
    backend::AttentionShape sh{};
    sh.heads = ev.heads;
    sh.kv_heads = ev.kv_heads;
    sh.head_dim = ev.head_dim;
    sh.scale = 1.0f / std::sqrt(float(ev.head_dim));
    vk.Attention(q, n, keys, values, sh, first_pos, y);
    return true;
  }
  (void)k_in;
  (void)v_in;
  return false;
}

std::string TuneKeyListOnGpu(VkBackend& vk,
                             const std::vector<OpEvalData>& eval_keys,
                             const TuneOpsOptions& opts) {
  const bool compact = vk.is_cpu_device() || opts.quick;
  const int repeats = compact ? kQuickRepeats : kGpuRepeats;
  const double budget_s = vk.is_cpu_device() ? kCpuKeyBudgetS : kGpuKeyBudgetS;
  const GpuFamily fam = ClassifyFamily(vk.facts());
  const Tuning base = TuningFor(vk.facts());

  (void)vk.RooflineCsv();
  vk.EnableProfiling(true);

  PerfDb db;
  db.LoadSystemDefaults();
  if (!opts.perfdb_path.empty()) {
    (void)db.LoadUserFile(opts.perfdb_path, kBuildId, vk.driver_version());
  }

  std::string out = "tune-ops: device=" + vk.device_name() +
                    " family=" + FamilyName(fam) +
                    " driver=" + vk.driver_version() + "\n";
  out +=
      "op         type   rows   cols     n  cands rej  winner             "
      "best_us   roof_us    eff\n";

  const auto t_total0 = std::chrono::steady_clock::now();
  int tuned_count = 0;

  for (const OpEvalData& ev : eval_keys) {
    OpKey key = ev.key;
    key.fast_math = opts.fast_math;
    const std::vector<PerfDbRecord> cands =
        CandidatesFor(key, vk.facts(), base);
    if (cands.empty()) continue;

    // 1. Reference pass on GPU exact (FP32) path (ARCHITECTURE 16.10).
    if (!vk.ReconfigureTuning(base, /*fast_math=*/false)) continue;
    vk.ClearSyntheticState();

    std::vector<backend::Weight> ref_w;
    backend::Tensor x{}, y{}, q{}, k_in{}, v_in{}, keys{}, values{};
    double op_bytes = 0.0;
    double op_flops = 0.0;
    int cold_slots = 1;

    if (key.op == Op::kLinear || key.op == Op::kLinearMany) {
      const int64_t wbytes =
          quants::RowBytes(key.ggml_type, key.cols) * key.rows;
      cold_slots =
          ColdRingSlots(wbytes, vk.is_cpu_device(), opts.quick,
                        vk.FreeDeviceBytes());
      const std::vector<std::byte> raw =
          MakeSyntheticWeightBytes(key.ggml_type, key.rows, key.cols, 13u);
      auto w0 = vk.AddSyntheticWeight(key.ggml_type, key.rows, key.cols, raw);
      if (!w0) continue;
      ref_w.push_back(*w0);
      x = vk.Allocate(key.n, key.cols);
      y = vk.Allocate(key.n, key.rows);
      const auto x_host = MakeSyntheticFloats(key.n * key.cols, 17u);
      vk.Upload(x, AsCSpan(x_host));
      op_bytes = double(wbytes) + double(key.n * key.cols) * 4.0;
      op_flops = 2.0 * double(key.rows) * double(key.cols) * double(key.n);
    } else if (key.op == Op::kAttention) {
      const int64_t kvd = ev.kv_heads * ev.head_dim;
      q = vk.Allocate(key.n, ev.heads * ev.head_dim);
      k_in = vk.Allocate(ev.ctx_len, kvd);
      v_in = vk.Allocate(ev.ctx_len, kvd);
      keys = vk.AllocateKv(ev.ctx_len, kvd);
      values = vk.AllocateKv(ev.ctx_len, kvd);
      y = vk.Allocate(key.n, ev.heads * ev.head_dim);
      const auto q_host =
          MakeSyntheticFloats(key.n * ev.heads * ev.head_dim, 23u);
      const auto k_host = MakeSyntheticFloats(ev.ctx_len * kvd, 29u);
      const auto v_host = MakeSyntheticFloats(ev.ctx_len * kvd, 31u);
      vk.Upload(q, AsCSpan(q_host));
      vk.Upload(k_in, AsCSpan(k_host));
      vk.Upload(v_in, AsCSpan(v_host));
      vk.WriteKv(k_in, v_in, ev.ctx_len, ev.head_dim, 0, keys, values);
      const double kv_bpv = opts.fast_math ? 2.0 : 4.0;
      op_bytes = double(2 * ev.ctx_len * kvd) * kv_bpv;
      op_flops = 4.0 * double(ev.heads * ev.head_dim) *
                 double(ev.ctx_len * key.n);
    } else {
      continue;
    }

    (void)RunOpOnce(vk, ev, ref_w, 0, x, y, q, k_in, v_in, keys, values);
    vk.SyncDevice();
    std::vector<float> ref_out(size_t(y.size()));
    vk.ReadRows(y, 0, y.rows, AsMSpan(ref_out));

    // 2. Upload cold-cache weight ring once for candidate timing.
    std::vector<backend::Weight> ring_w = ref_w;
    if (key.op == Op::kLinear && cold_slots > 1) {
      for (int s = 1; s < cold_slots; ++s) {
        const std::vector<std::byte> raw = MakeSyntheticWeightBytes(
            key.ggml_type, key.rows, key.cols, uint32_t(13 + s * 7));
        auto ws =
            vk.AddSyntheticWeight(key.ggml_type, key.rows, key.cols, raw);
        if (!ws) break;
        ring_w.push_back(*ws);
      }
      cold_slots = int(ring_w.size());
    }

    // 3. Reallocate KV in target fast format when tuning attention.
    if (key.op == Op::kAttention && opts.fast_math) {
      if (!vk.ReconfigureTuning(base, /*fast_math=*/true)) continue;
      const int64_t kvd = ev.kv_heads * ev.head_dim;
      keys = vk.AllocateKv(ev.ctx_len, kvd);
      values = vk.AllocateKv(ev.ctx_len, kvd);
      vk.WriteKv(k_in, v_in, ev.ctx_len, ev.head_dim, 0, keys, values);
    }

    const double tol = opts.fast_math ? 0.05 : 1e-3;
    const auto key_t0 = std::chrono::steady_clock::now();
    bool has_winner = false;
    PerfDbRecord winner{};
    double winner_us = std::numeric_limits<double>::infinity();
    int checked = 0;
    int rejected = 0;

    for (const PerfDbRecord& cand : cands) {
      const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        key_t0)
              .count();
      if (has_winner && elapsed > budget_s) break;

      const Tuning ct = ApplyRecordTuning(base, cand);
      if (!vk.ReconfigureTuning(ct, opts.fast_math)) {
        ++rejected;
        continue;
      }
      PerfDb single;
      single.enabled = true;
      single.SetUserRecord(cand);
      PerfDbOverrideGuard guard(&vk, &single);

      // Accuracy gate against GPU exact FP32 output (slot 0).
      vk.ResetProfile();
      (void)RunOpOnce(vk, ev, ring_w, 0, x, y, q, k_in, v_in, keys, values);
      vk.SyncDevice();
      std::vector<float> got(size_t(y.size()));
      vk.ReadRows(y, 0, y.rows, AsMSpan(got));
      double rel_err = 0.0;
      ++checked;
      if (!CheckAccuracy(ref_out, got, tol, &rel_err)) {
        ++rejected;
        continue;
      }

      // Warm-up + timed repeats rotating through cold-cache slots.
      vk.ResetProfile();
      (void)RunOpOnce(vk, ev, ring_w, 0, x, y, q, k_in, v_in, keys, values);
      vk.SyncDevice();
      double best_us = std::numeric_limits<double>::infinity();
      for (int r = 0; r < repeats; ++r) {
        vk.ResetProfile();
        (void)RunOpOnce(vk, ev, ring_w, r % cold_slots, x, y, q, k_in, v_in,
                        keys, values);
        vk.SyncDevice();
        const double us = vk.LastKernelTimeUs();
        if (us > 0.0 && us < best_us) best_us = us;
      }
      if (best_us < winner_us) {
        winner_us = best_us;
        winner = cand;
        has_winner = true;
      }
    }

    if (has_winner) {
      db.SetUserRecord(winner);
      ++tuned_count;
      const double roof_us = vk.CeilingUs(op_bytes, op_flops);
      const double eff = winner_us > 0.0 ? roof_us / winner_us : 0.0;
      char row[256]{};
      std::snprintf(row, sizeof(row),
                    "%-10s %4u %6lld %6lld %5lld %6d %3d  %-18s %9.1f %9.1f "
                    "%5.1f%%\n",
                    OpName(key.op), key.ggml_type, (long long)key.rows,
                    (long long)key.cols, (long long)key.n, checked, rejected,
                    VariantName(winner.variant), winner_us, roof_us,
                    100.0 * eff);
      out += row;
    }
    vk.ClearSyntheticState();
  }

  const double total_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total0)
          .count();
  if (!opts.perfdb_path.empty() && tuned_count > 0) {
    (void)db.SaveUserFile(opts.perfdb_path, kBuildId, vk.driver_version());
  }
  char footer[200]{};
  std::snprintf(footer, sizeof(footer),
                "tuned %d key(s) in %.2f s; db=%s\n", tuned_count, total_s,
                opts.perfdb_path.c_str());
  out += footer;
  if (opts.emit_system_db && tuned_count > 0) {
    out += "\n" + PerfDb::FormatText(db.user_records, kBuildId,
                                     vk.driver_version());
  }
  return out;
}

}  // namespace

int ColdRingSlots(int64_t weight_bytes, bool is_cpu, bool quick,
                  int64_t free_vram_bytes) {
  if (is_cpu || quick || weight_bytes <= 0) return 1;
  int64_t budget = kColdMaxBytes;
  if (free_vram_bytes > 0) {
    budget = std::min(budget, free_vram_bytes / 4);
  }
  const int64_t max_slots = std::max<int64_t>(
      1, std::min<int64_t>(kColdMaxSlots, budget / weight_bytes));
  const int64_t need = (kColdTargetBytes + weight_bytes - 1) / weight_bytes;
  return int(std::clamp<int64_t>(need, 1, max_slots));
}

std::vector<std::byte> MakeSyntheticWeightBytes(uint32_t ggml_type,
                                                int64_t rows, int64_t cols,
                                                uint32_t seed) {
  const int64_t rb = quants::RowBytes(ggml_type, cols);
  if (rows <= 0 || cols <= 0 || rb <= 0) return {};
  std::vector<std::byte> buf(size_t(rb * rows));
  uint32_t st = seed == 0 ? 1u : seed;

  if (ggml_type == kGgmlF32) {
    const std::vector<float> vals = MakeSyntheticFloats(rows * cols, seed, 0.08f);
    std::memcpy(buf.data(), vals.data(), buf.size());
    return buf;
  }
  if (ggml_type == kGgmlBf16) {
    const std::vector<float> vals = MakeSyntheticFloats(rows * cols, seed, 0.08f);
    for (size_t i = 0; i < vals.size(); ++i) {
      uint32_t bits = 0;
      std::memcpy(&bits, &vals[i], sizeof(bits));
      WriteU16(buf, i * 2, uint16_t(bits >> 16));
    }
    return buf;
  }

  for (std::byte& b : buf) b = std::byte(NextRand(st) & 0xffu);
  const auto* traits = gguf::TraitsOf(ggml_type);
  if (traits == nullptr || traits->block_size == 0) return buf;
  const size_t block_bytes = traits->type_size;
  const size_t total_blocks = buf.size() / block_bytes;
  for (size_t b = 0; b < total_blocks; ++b) {
    const size_t off = b * block_bytes;
    switch (ggml_type) {
      case kGgmlQ4_1:
      case kGgmlQ5_1:
      case kGgmlQ4K:
      case kGgmlQ5K:
        WriteU16(buf, off, kFp16Small);
        WriteU16(buf, off + 2, kFp16Small);
        break;
      case internal::kGgmlQ2K:
        WriteU16(buf, off + 80, kFp16Small);
        WriteU16(buf, off + 82, kFp16Small);
        break;
      case internal::kGgmlQ3K:
        WriteU16(buf, off + 108, kFp16Small);
        break;
      case kGgmlQ6K:
        WriteU16(buf, off + 208, kFp16Small);
        break;
      case kGgmlMxfp4:
        buf[off] = std::byte(125u);
        break;
      case internal::kGgmlNvfp4:
        for (size_t k = 0; k < 4; ++k) buf[off + k] = std::byte(0x28u);
        break;
      default:
        WriteU16(buf, off, kFp16Small);
        break;
    }
  }
  return buf;
}

std::string RunBenchOps(const BenchOpsOptions& opts, std::string* out_error) {
  VkBackend vk;
  if (const std::string err = vk.InitSynthetic(opts.fast_math); !err.empty()) {
    if (out_error) *out_error = err;
    return "";
  }
  const std::string roof_csv = vk.RooflineCsv();
  const std::string roof_summary = ParseRooflineSummary(roof_csv);
  vk.EnableProfiling(true);

  const bool compact = vk.is_cpu_device() || opts.quick;
  const int repeats = compact ? kQuickRepeats : kGpuRepeats;
  const std::vector<BenchCase> cases =
      DefaultBenchCases(vk.is_cpu_device(), opts.quick, opts.ops_filter);
  std::vector<BenchOpResult> results;
  results.reserve(cases.size());

  for (const BenchCase& bc : cases) {
    BenchOpResult res{};
    res.name = bc.name;
    res.ggml_type = bc.ggml_type;
    res.rows = bc.rows;
    res.cols = bc.cols;
    res.n = bc.n;
    res.cold_slots = 1;

    if (bc.kind == BenchKind::kLinear) {
      res.op = "linear";
      const int64_t wbytes =
          quants::RowBytes(bc.ggml_type, bc.cols) * bc.rows;
      const int slots =
          ColdRingSlots(wbytes, vk.is_cpu_device(), opts.quick,
                        vk.FreeDeviceBytes());
      std::vector<backend::Weight> ring_w;
      for (int s = 0; s < slots; ++s) {
        const auto raw = MakeSyntheticWeightBytes(
            bc.ggml_type, bc.rows, bc.cols, uint32_t(101 + s * 17));
        auto w = vk.AddSyntheticWeight(bc.ggml_type, bc.rows, bc.cols, raw);
        if (!w) break;
        ring_w.push_back(*w);
      }
      if (ring_w.empty()) continue;
      res.cold_slots = int(ring_w.size());
      const backend::Tensor x = vk.Allocate(bc.n, bc.cols);
      const backend::Tensor y = vk.Allocate(bc.n, bc.rows);
      const auto x_host = MakeSyntheticFloats(bc.n * bc.cols, 7u);
      vk.Upload(x, AsCSpan(x_host));
      OpKey key{};
      key.op = Op::kLinear;
      key.ggml_type = bc.ggml_type;
      key.rows = bc.rows;
      key.cols = bc.cols;
      key.n = bc.n;
      key.fast_math = opts.fast_math;
      key.has_q8_input = opts.fast_math && vk.facts().int_dot &&
                         bc.n >= kSelGemmMinTokens &&
                         (bc.ggml_type == kSelTypeQ8_0
                              ? (bc.cols % kSelMmqQ8_0ColStep == 0)
                              : (IsKQuantType(bc.ggml_type) &&
                                 bc.cols % kSelSuperBlockValues == 0));
      const Choice ch =
          SelectWithDb(key, vk.facts(), vk.tuning(), nullptr);
      res.variant = VariantName(ch.variant);
      res.tier = TierName(ch.tier);
      res.bytes = double(wbytes) + double(bc.n * bc.cols) * 4.0;
      res.flops = 2.0 * double(bc.rows) * double(bc.cols) * double(bc.n);

      vk.Linear(ring_w[0], {x, 0}, bc.n, backend::Norm{},
                backend::Output::kOverwrite, {y, 0});
      vk.SyncDevice();
      double best = std::numeric_limits<double>::infinity();
      for (int r = 0; r < repeats; ++r) {
        vk.ResetProfile();
        vk.Linear(ring_w[size_t(r) % ring_w.size()], {x, 0}, bc.n,
                  backend::Norm{}, backend::Output::kOverwrite, {y, 0});
        vk.SyncDevice();
        const double us = vk.LastKernelTimeUs();
        if (us > 0.0 && us < best) best = us;
      }
      res.best_us = std::isfinite(best) ? best : 0.0;
    } else if (bc.kind == BenchKind::kAttention) {
      res.op = "attention";
      res.rows = bc.heads;
      res.cols = bc.ctx_len;
      const int64_t kvd = bc.kv_heads * bc.head_dim;
      const backend::Tensor q = vk.Allocate(bc.n, bc.heads * bc.head_dim);
      const backend::Tensor k_in = vk.Allocate(bc.ctx_len, kvd);
      const backend::Tensor v_in = vk.Allocate(bc.ctx_len, kvd);
      const backend::Tensor keys = vk.AllocateKv(bc.ctx_len, kvd);
      const backend::Tensor values = vk.AllocateKv(bc.ctx_len, kvd);
      const backend::Tensor y = vk.Allocate(bc.n, bc.heads * bc.head_dim);
      const auto q_host =
          MakeSyntheticFloats(bc.n * bc.heads * bc.head_dim, 11u);
      const auto k_host = MakeSyntheticFloats(bc.ctx_len * kvd, 13u);
      const auto v_host = MakeSyntheticFloats(bc.ctx_len * kvd, 19u);
      vk.Upload(q, AsCSpan(q_host));
      vk.Upload(k_in, AsCSpan(k_host));
      vk.Upload(v_in, AsCSpan(v_host));
      vk.WriteKv(k_in, v_in, bc.ctx_len, bc.head_dim, 0, keys, values);
      const int32_t first_pos = int32_t(std::max<int64_t>(0, bc.ctx_len - bc.n));
      backend::AttentionShape sh{};
      sh.heads = bc.heads;
      sh.kv_heads = bc.kv_heads;
      sh.head_dim = bc.head_dim;
      sh.scale = 1.0f / std::sqrt(float(bc.head_dim));
      OpKey key{};
      key.op = Op::kAttention;
      key.layout = opts.fast_math ? Layout::kKvF16 : Layout::kKvF32;
      key.n = bc.n;
      key.group = bc.heads / bc.kv_heads;
      key.head_dim = bc.head_dim;
      key.fast_math = opts.fast_math;
      const Choice ch =
          SelectWithDb(key, vk.facts(), vk.tuning(), nullptr);
      res.variant = VariantName(ch.variant);
      res.tier = TierName(ch.tier);
      const double kv_bpv = opts.fast_math ? 2.0 : 4.0;
      res.bytes = double(2 * bc.ctx_len * kvd) * kv_bpv;
      res.flops = 4.0 * double(bc.heads * bc.head_dim) *
                  double(bc.ctx_len * bc.n);
      vk.Attention(q, bc.n, keys, values, sh, first_pos, y);
      vk.SyncDevice();
      double best = std::numeric_limits<double>::infinity();
      for (int r = 0; r < repeats; ++r) {
        vk.ResetProfile();
        vk.Attention(q, bc.n, keys, values, sh, first_pos, y);
        vk.SyncDevice();
        const double us = vk.LastKernelTimeUs();
        if (us > 0.0 && us < best) best = us;
      }
      res.best_us = std::isfinite(best) ? best : 0.0;
    } else if (bc.kind == BenchKind::kDeltaNet) {
      res.op = "deltanet";
      res.rows = bc.v_heads;
      res.cols = bc.v_dim;
      const int64_t kd = bc.k_heads * bc.k_dim;
      const int64_t vd = bc.v_heads * bc.v_dim;
      const int64_t qkv_cols = 2 * kd + vd;
      const backend::Tensor qkv = vk.Allocate(bc.n, qkv_cols);
      const backend::Tensor alpha = vk.Allocate(bc.n, bc.v_heads);
      const backend::Tensor beta = vk.Allocate(bc.n, bc.v_heads);
      const backend::Tensor state =
          vk.Allocate(bc.v_heads, bc.k_dim * bc.v_dim);
      const backend::Tensor out = vk.Allocate(bc.n, vd);
      const auto qkv_host = MakeSyntheticFloats(bc.n * qkv_cols, 37u, 0.1f);
      const auto a_host = MakeSyntheticFloats(bc.n * bc.v_heads, 41u, 0.1f);
      const auto b_host = MakeSyntheticFloats(bc.n * bc.v_heads, 43u, 0.1f);
      vk.Upload(qkv, AsCSpan(qkv_host));
      vk.Upload(alpha, AsCSpan(a_host));
      vk.Upload(beta, AsCSpan(b_host));
      const auto dt_raw =
          MakeSyntheticWeightBytes(kGgmlF32, 1, bc.v_heads, 47u);
      const auto dec_raw =
          MakeSyntheticWeightBytes(kGgmlF32, 1, bc.v_heads, 53u);
      auto dt_bias = vk.AddSyntheticWeight(kGgmlF32, 1, bc.v_heads, dt_raw);
      auto decay = vk.AddSyntheticWeight(kGgmlF32, 1, bc.v_heads, dec_raw);
      if (!dt_bias || !decay) continue;
      backend::DeltaNetShape sh{bc.k_heads, bc.v_heads, bc.k_dim, bc.v_dim,
                                1e-6f};
      res.variant = "gated_delta_net";
      res.tier = "fast";
      res.bytes = double(bc.v_heads * bc.k_dim * bc.v_dim) * 8.0 +
                  double(bc.n * (qkv_cols + vd)) * 4.0;
      res.flops = double(bc.n) * double(bc.v_heads * bc.k_dim * bc.v_dim) * 6.0;
      vk.GatedDeltaNet(qkv, alpha, beta, bc.n, *dt_bias, *decay, sh, state,
                       out);
      vk.SyncDevice();
      double best = std::numeric_limits<double>::infinity();
      for (int r = 0; r < repeats; ++r) {
        vk.ResetProfile();
        vk.GatedDeltaNet(qkv, alpha, beta, bc.n, *dt_bias, *decay, sh, state,
                         out);
        vk.SyncDevice();
        const double us = vk.LastKernelTimeUs();
        if (us > 0.0 && us < best) best = us;
      }
      res.best_us = std::isfinite(best) ? best : 0.0;
    } else if (bc.kind == BenchKind::kNorm) {
      res.op = "norm";
      const backend::Tensor x = vk.Allocate(bc.n, bc.cols);
      const backend::Tensor y = vk.Allocate(bc.n, bc.cols);
      const auto x_host = MakeSyntheticFloats(bc.n * bc.cols, 61u);
      vk.Upload(x, AsCSpan(x_host));
      const auto nw_raw = MakeSyntheticWeightBytes(kGgmlF32, 1, bc.cols, 67u);
      auto nw = vk.AddSyntheticWeight(kGgmlF32, 1, bc.cols, nw_raw);
      if (!nw) continue;
      backend::Norm norm{*nw, 1e-6f, true};
      res.variant = "rms_norm";
      res.tier = "fast";
      res.bytes = double(bc.n * bc.cols) * 8.0 + double(bc.cols) * 4.0;
      res.flops = double(bc.n * bc.cols) * 4.0;
      vk.BenchRmsNorm(x, bc.n, norm, y);
      vk.SyncDevice();
      double best = std::numeric_limits<double>::infinity();
      for (int r = 0; r < repeats; ++r) {
        vk.ResetProfile();
        vk.BenchRmsNorm(x, bc.n, norm, y);
        vk.SyncDevice();
        const double us = vk.LastKernelTimeUs();
        if (us > 0.0 && us < best) best = us;
      }
      res.best_us = std::isfinite(best) ? best : 0.0;
    } else if (bc.kind == BenchKind::kPointwise) {
      res.op = "pointwise";
      std::vector<float> buf = MakeSyntheticFloats(bc.n * bc.cols, 71u);
      std::vector<float> bias = MakeSyntheticFloats(bc.cols, 73u, 0.05f);
      std::vector<float> res_v = MakeSyntheticFloats(bc.n * bc.cols, 79u);
      res.variant = "jit_fused_pw";
      res.tier = "fast";
      res.bytes = double(bc.n * bc.cols) * 12.0 + double(bc.cols) * 4.0;
      res.flops = double(bc.n * bc.cols) * 5.0;
      const uint32_t flags = kFpWithBias | kFpActSilu | kFpWithScale |
                             kFpWithResidual;
      if (!vk.RunJitFusedPointwise(flags, buf, bias, res_v, 0.9f, 0.0f)) {
        continue;
      }
      const auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < repeats; ++r) {
        (void)vk.RunJitFusedPointwise(flags, buf, bias, res_v, 0.9f, 0.0f);
      }
      const double avg_us =
          std::chrono::duration<double, std::micro>(
              std::chrono::steady_clock::now() - t0)
              .count() /
          double(repeats);
      res.best_us = std::max(0.1, avg_us);
    }

    res.roof_us = vk.CeilingUs(res.bytes, res.flops);
    res.lost_us = std::max(0.0, res.best_us - res.roof_us);
    res.efficiency = res.best_us > 0.0 ? res.roof_us / res.best_us : 0.0;
    res.gbps = res.best_us > 0.0 ? (res.bytes / (res.best_us * 1e3)) : 0.0;
    res.tflops = res.best_us > 0.0 ? (res.flops / (res.best_us * 1e6)) : 0.0;
    results.push_back(std::move(res));
    vk.ClearSyntheticState();
  }

  std::sort(results.begin(), results.end(),
            [](const BenchOpResult& a, const BenchOpResult& b) {
              return a.lost_us > b.lost_us;
            });
  return FormatBenchOutput(vk, opts.fast_math, roof_summary, results,
                           opts.format);
}

std::string RunTuneOpsGpu(const TuneOpsOptions& opts, std::string* out_error) {
  VkBackend vk;
  if (const std::string err = vk.InitSynthetic(opts.fast_math); !err.empty()) {
    if (out_error) *out_error = err;
    return "";
  }
  const std::vector<BenchCase> cases =
      DefaultBenchCases(vk.is_cpu_device(), opts.quick, opts.ops_filter);
  std::vector<OpEvalData> evals;
  for (const BenchCase& bc : cases) {
    if (bc.kind == BenchKind::kLinear) {
      OpEvalData ev{};
      ev.key.op = Op::kLinear;
      ev.key.ggml_type = bc.ggml_type;
      ev.key.rows = bc.rows;
      ev.key.cols = bc.cols;
      ev.key.n = bc.n;
      ev.key.fast_math = opts.fast_math;
      ev.key.has_q8_input = opts.fast_math && vk.facts().int_dot &&
                            bc.n >= kSelGemmMinTokens;
      evals.push_back(ev);
    } else if (bc.kind == BenchKind::kAttention) {
      OpEvalData ev{};
      ev.key.op = Op::kAttention;
      ev.key.layout = opts.fast_math ? Layout::kKvF16 : Layout::kKvF32;
      ev.key.n = bc.n;
      ev.key.group = bc.heads / bc.kv_heads;
      ev.key.head_dim = bc.head_dim;
      ev.key.fast_math = opts.fast_math;
      ev.ctx_len = bc.ctx_len;
      ev.heads = bc.heads;
      ev.kv_heads = bc.kv_heads;
      ev.head_dim = bc.head_dim;
      evals.push_back(ev);
    }
  }
  return TuneKeyListOnGpu(vk, evals, opts);
}

std::string RunTuneModelGpu(const gguf::File& file, bool fast_math,
                            int32_t context, const TuneOpsOptions& opts,
                            std::string* out_error) {
  VkBackend vk;
  if (const std::string err = vk.InitSynthetic(fast_math); !err.empty()) {
    if (out_error) *out_error = err;
    return "";
  }
  const std::string plan =
      RunPlan(file, vk.facts(), TuningFor(vk.facts()), fast_math, context,
              nullptr);
  std::vector<OpEvalData> evals;
  std::set<std::string> seen;
  size_t pos = 0;
  while (pos < plan.size()) {
    size_t end = plan.find('\n', pos);
    if (end == std::string::npos) end = plan.size();
    const std::string line = plan.substr(pos, end - pos);
    pos = end + 1;
    char op_s[32]{};
    unsigned type = 0;
    long long rows = 0, cols = 0, n = 0, calls = 0;
    if (std::sscanf(line.c_str(), "%31s %u %lld %lld %lld %lld", op_s, &type,
                    &rows, &cols, &n, &calls) != 6) {
      continue;
    }
    const std::string_view opv(op_s);
    if (opv != "linear" && opv != "attention") continue;
    char sk[128]{};
    std::snprintf(sk, sizeof(sk), "%s:%u:%lld:%lld:%lld", op_s, type, rows,
                  cols, n);
    if (!seen.insert(sk).second) continue;

    OpEvalData ev{};
    ev.key.ggml_type = type;
    ev.key.rows = rows;
    ev.key.cols = cols;
    ev.key.n = n;
    ev.key.fast_math = fast_math;
    if (opv == "linear") {
      ev.key.op = Op::kLinear;
      ev.key.has_q8_input = fast_math && vk.facts().int_dot &&
                            n >= kSelGemmMinTokens;
    } else {
      ev.key.op = Op::kAttention;
      ev.key.layout = fast_math ? Layout::kKvF16 : Layout::kKvF32;
      ev.key.group = std::max<int64_t>(1, rows);
      ev.key.head_dim = kSelFaHeadDim;
      ev.heads = ev.key.group * 2;
      ev.kv_heads = 2;
      ev.head_dim = kSelFaHeadDim;
      ev.ctx_len = std::max<int64_t>(64, std::min<int64_t>(context, cols));
    }
    evals.push_back(ev);
  }
  return TuneKeyListOnGpu(vk, evals, opts);
}

}  // namespace odana::vulkan
