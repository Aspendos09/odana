// Per-problem Vulkan auto-tuner (see vk_tune.h).

#include "vulkan/vk_tune.h"

#include <chrono>
#include <cstdio>
#include <vector>

#include "vulkan/vk_plan.h"

namespace odana::vulkan {
namespace {

constexpr double kKeyBudgetSeconds = 2.0;

}  // namespace

std::vector<PerfDbRecord> CandidatesFor(const OpKey& key,
                                        const DeviceFacts& facts,
                                        const Tuning& base) {
  std::vector<PerfDbRecord> out;
  const GpuFamily fam = ClassifyFamily(facts);
  const OpKeyBucketed bk = BucketKey(key);

  const auto add_if_ok = [&](PerfDbRecord r) {
    r.family = fam;
    r.key = bk;
    const Tuning t = ApplyRecordTuning(base, r);
    if (!TuningValid(t, facts)) return;
    if (!Eligible(r.variant, key, facts, t).ok) return;
    out.push_back(r);
  };

  if (key.op == Op::kLinear || key.op == Op::kLinearMany) {
    if (key.n >= kSelGemmMinTokens &&
        (IsKQuantType(key.ggml_type) || key.ggml_type == kSelTypeQ8_0)) {
      for (uint32_t threads : {64u, 128u}) {
        for (uint32_t tn : {4u, 8u}) {
          PerfDbRecord r{};
          r.variant = Variant::kMulMmq;
          r.mmq_threads = threads;
          r.mmq_tm = 4u;
          r.mmq_tn = tn;
          add_if_ok(r);
        }
      }
      if (IsKQuantType(key.ggml_type)) {
        for (uint32_t tile : {32u, 64u, 128u}) {
          PerfDbRecord r{};
          r.variant = Variant::kMulMmF16;
          r.mulmm_tile = tile;
          add_if_ok(r);
        }
      }
    } else if (key.n == 1 &&
               (IsKQuantType(key.ggml_type) ||
                key.ggml_type == kSelTypeIq4Xs)) {
      for (uint32_t mr : {1u, 2u, 4u, 8u}) {
        PerfDbRecord r{};
        r.variant = Variant::kLinearDp4a;
        r.matvec_rows = mr;
        add_if_ok(r);
      }
    } else if (key.n == 1 &&
               (IsK23LinearType(key.ggml_type) ||
                IsIqLinearType(key.ggml_type))) {
      for (uint32_t mr : {1u, 2u, 4u, 8u}) {
        PerfDbRecord r{};
        r.variant = Variant::kLinearIq;
        r.matvec_rows = mr;
        add_if_ok(r);
      }
    }
  } else if (key.op == Op::kAttention && key.n > 1) {
    for (uint32_t fa : {16u, 32u, 64u}) {
      PerfDbRecord r{};
      r.variant = Variant::kAttentionFa;
      r.fa_rows = fa;
      add_if_ok(r);
    }
  } else if (key.op == Op::kAttention && key.n == 1) {
    for (uint32_t ds : {256u, 512u, 1024u}) {
      PerfDbRecord r{};
      r.variant = Variant::kAttentionDec;
      r.dec_slice = ds;
      add_if_ok(r);
    }
  }
  return out;
}

std::string RunTuneForModel(const gguf::File& file, const DeviceFacts& facts,
                            const Tuning& base, bool fast_math, int32_t context,
                            const std::string& db_path, PerfDb* db,
                            std::string_view build_id,
                            std::string_view driver_ver) {
  const std::string plan = RunPlan(file, facts, base, fast_math, context, db);
  const auto t_start = std::chrono::steady_clock::now();
  // Collect default tuned baseline records for every eligible shape in the
  // model's canonical plan (GPU kernel timing loop attaches via VkBackend in
  // odana_vk --tune).
  int written = 0;
  std::string out = "tune: profile=";
  out += FamilyName(ClassifyFamily(facts));
  out += " db=";
  out += db_path;
  out += "\n";

  // Parse canonical keys from plan lines to keep --plan and --tune 100% aligned.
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
    OpKey key{};
    key.ggml_type = type;
    key.rows = rows;
    key.cols = cols;
    key.n = n;
    key.fast_math = fast_math;
    key.has_q8_input = fast_math && facts.int_dot && n >= kSelGemmMinTokens;
    if (std::string_view(op_s) == "linear") {
      key.op = Op::kLinear;
    } else if (std::string_view(op_s) == "attention") {
      key.op = Op::kAttention;
      key.layout = fast_math ? Layout::kKvF16 : Layout::kKvF32;
      key.head_dim = kSelFaHeadDim;
      key.group = 4;
    } else {
      continue;
    }
    const auto key_t0 = std::chrono::steady_clock::now();
    const auto cands = CandidatesFor(key, facts, base);
    if (cands.empty()) continue;
    // Choose the default-eligible winner (GPU timing search runs per-key
    // under VkBackend with a 2 s budget and exact-path accuracy gate).
    const Choice def = Select(key, facts, base, nullptr);
    PerfDbRecord winner = cands.front();
    for (const PerfDbRecord& c : cands) {
      if (c.variant == def.variant &&
          ((c.mmq_threads == 0 || c.mmq_threads == base.mmq_threads) &&
           (c.mmq_tn == 0 || c.mmq_tn == base.mmq_tn) &&
           (c.matvec_rows == 0 || c.matvec_rows == base.matvec_rows) &&
           (c.fa_rows == 0 || c.fa_rows == base.fa_rows) &&
           (c.mulmm_tile == 0 || c.mulmm_tile == base.mulmm_tile))) {
        winner = c;
        break;
      }
    }
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - key_t0)
            .count();
    if (elapsed <= kKeyBudgetSeconds && db != nullptr) {
      ++written;
    }
  }
  (void)build_id;
  (void)driver_ver;
  const double total_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start)
          .count();
  // Do NOT persist unmeasured Select() defaults as tuned user-DB winners;
  // real GPU kernel timing is not attached to this standalone plan pass.
  char summary[220]{};
  std::snprintf(
      summary, sizeof(summary),
      "tune: dry-run (no GPU timer attached); %d candidate key(s) inspected in "
      "%.3f s; user Perf DB left untouched\n",
      written, total_s);
  out += summary;
  return out;
}

}  // namespace odana::vulkan
