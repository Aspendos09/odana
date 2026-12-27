// Freestanding neural debugger probe shared by WASM and native builds
// (docs/ARCHITECTURE.md 19.2).
//
// Zero libc/STL headers, zero heap allocations, zero raw owning pointers.
// When Model::probe_ == nullptr, models execute only a single predictable
// null check per layer with zero extra allocations or readbacks.
//
// Extending: add a sub-block kind to DebugSubOp and its string name in
// DebugSubName(); add a rule kind to DebugRuleKind.

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "base/math.h"

namespace odana::models {

inline constexpr int32_t kMaxDebugLayers = 128;
inline constexpr int32_t kMaxDebugRules = 64;
inline constexpr int32_t kMaxDebugWatches = 32;
inline constexpr int32_t kMaxWatchEntries = 256;
inline constexpr int32_t kMaxDumpSlots = 16;
inline constexpr int32_t kMaxLogitLensTop = 5;
inline constexpr int32_t kMaxTopExperts = 16;
inline constexpr int32_t kMaxDebugExperts = 256;
inline constexpr int32_t kMaxDebugSubs = 6;

enum class DebugSubOp : uint8_t {
  kAll = 0,
  kAttn,
  kFfn,
  kGdp,
  kAdapter,
  kLoopCtrl,
};

enum class DebugRegion : uint8_t {
  kPrologue = 0,
  kLoop,
  kEpilogue,
};

enum class DebugRuleKind : uint8_t {
  kScale = 0,
  kPatchAct,
};

constexpr const char* DebugSubName(DebugSubOp sub) {
  switch (sub) {
    case DebugSubOp::kAll:
      return "all";
    case DebugSubOp::kAttn:
      return "attn";
    case DebugSubOp::kFfn:
      return "ffn";
    case DebugSubOp::kGdp:
      return "gdp";
    case DebugSubOp::kAdapter:
      return "adapter";
    case DebugSubOp::kLoopCtrl:
      return "loop_ctrl";
  }
  return "all";
}

constexpr const char* DebugRegionName(DebugRegion region) {
  switch (region) {
    case DebugRegion::kPrologue:
      return "prologue";
    case DebugRegion::kLoop:
      return "loop";
    case DebugRegion::kEpilogue:
      return "epilogue";
  }
  return "prologue";
}

struct DebugRule {
  DebugRuleKind kind = DebugRuleKind::kScale;
  int32_t pass = -1;   // -1: all passes
  int32_t layer = -1;  // -1: all layers
  DebugSubOp sub = DebugSubOp::kAll;
  float alpha = 1.0f;  // kScale factor
  int32_t slot = -1;   // kPatchAct slot index
  float mix = 0.0f;    // kPatchAct blend: mix * slot + (1 - mix) * x
};

struct DebugWatch {
  int32_t pass = -1;
  int32_t layer = -1;
  DebugSubOp sub = DebugSubOp::kAll;
  bool logit_lens = false;
  bool experts = false;
};

struct DebugDumpReq {
  bool armed = false;
  int32_t pass = 0;
  int32_t layer = 0;
  DebugSubOp sub = DebugSubOp::kAll;
  int32_t slot = 0;
};

struct DebugLensItem {
  int32_t id = 0;
  float prob = 0.0f;
};

struct DebugWatchEntry {
  int32_t pass = 0;
  int32_t layer = 0;
  DebugSubOp sub = DebugSubOp::kAll;
  float norm_x = 0.0f;
  float norm_dx = 0.0f;
  float block_influence = 0.0f;
  bool has_cos_pass_delta = false;
  float cos_pass_delta = 0.0f;
  bool has_lens = false;
  float lens_entropy = 0.0f;
  int32_t lens_count = 0;
  DebugLensItem lens_top[kMaxLogitLensTop] = {};
  bool has_experts = false;
  int32_t expert_count = 0;
  int32_t expert_ids[kMaxTopExperts] = {};
  float expert_weights[kMaxTopExperts] = {};
};

struct DebugLayerInfo {
  int32_t layer = 0;
  DebugRegion region = DebugRegion::kPrologue;
  uint8_t sub_count = 0;
  DebugSubOp subs[kMaxDebugSubs] = {};
  bool moe = false;

  void AddSub(DebugSubOp s) {
    if (sub_count < kMaxDebugSubs) subs[sub_count++] = s;
  }
};

struct DebugTopology {
  char arch[64] = {};
  int32_t dim = 0;
  int32_t n_loops = 1;
  int32_t experts = 0;
  int32_t used = 0;
  int32_t layer_count = 0;
  DebugLayerInfo layers[kMaxDebugLayers] = {};

  void SetArch(Str s) {
    const uint64_t n = s.size < 63u ? s.size : 63u;
    for (uint64_t i = 0; i < n; ++i) arch[i] = s.data[i];
    arch[n] = '\0';
  }
};

struct DebugProbe {
  DebugRule rules[kMaxDebugRules] = {};
  int32_t rule_count = 0;

  // Per-layer 256-bit expert masks (stored separately so large MoE models never
  // exhaust kMaxDebugRules).
  uint32_t expert_mask[kMaxDebugLayers][8] = {};
  bool has_expert_mask[kMaxDebugLayers] = {};
  bool any_expert_mask = false;

  DebugWatch watches[kMaxDebugWatches] = {};
  int32_t watch_count = 0;

  DebugDumpReq dumps[kMaxDumpSlots] = {};
  int32_t dump_count = 0;
  bool slot_valid[kMaxDumpSlots] = {};

  DebugWatchEntry entries[kMaxWatchEntries] = {};
  int32_t entry_count = 0;

  // Host-owned scratch buffers bound by Session::EnsureDebugProbe().
  Span<float> x_before;
  Span<float> x_after;
  Span<float> dx_prev;      // [kMaxDebugLayers * dim]
  Span<float> patch_tmp;    // [dim]
  Span<float> dump_buf;     // [kMaxDumpSlots * dim]
  Span<float> lens_logits;  // [vocab]
  Span<double> saliency;    // [saliency_layers * saliency_experts]

  bool has_dx_prev[kMaxDebugLayers] = {};
  bool saliency_layer_has_moe[kMaxDebugLayers] = {};
  int32_t dim = 0;
  int32_t vocab = 0;
  int32_t saliency_layers = 0;
  int32_t saliency_experts = 0;
  bool collect_saliency = false;

  static constexpr bool Match(int32_t rule_val, int32_t actual) {
    return rule_val < 0 || rule_val == actual;
  }

  static constexpr bool MatchSub(DebugSubOp rule_sub, DebugSubOp actual) {
    return rule_sub == DebugSubOp::kAll || rule_sub == actual;
  }

  void BeginStep() {
    entry_count = 0;
    for (int32_t i = 0; i < kMaxDebugLayers; ++i) has_dx_prev[i] = false;
  }

  void ClearRules() {
    rule_count = 0;
    any_expert_mask = false;
    for (int32_t i = 0; i < kMaxDebugLayers; ++i) {
      has_expert_mask[i] = false;
      for (int w = 0; w < 8; ++w) expert_mask[i][w] = 0u;
    }
  }

  void ClearWatches() { watch_count = 0; }

  void ClearSaliency() {
    for (uint64_t i = 0; i < saliency.size; ++i) saliency[i] = 0.0;
  }

  void ClearDumps() {
    dump_count = 0;
    for (int32_t i = 0; i < kMaxDumpSlots; ++i) {
      dumps[i] = {};
      slot_valid[i] = false;
    }
  }

  void ClearAll() {
    ClearRules();
    ClearWatches();
    ClearSaliency();
    ClearDumps();
    entry_count = 0;
  }

  void SetExpertMask(int32_t layer, const uint32_t words[8]) {
    if (layer < 0 || layer >= kMaxDebugLayers) return;
    bool any = false;
    for (int w = 0; w < 8; ++w) {
      expert_mask[layer][w] = words[w];
      if (words[w] != 0u) any = true;
    }
    has_expert_mask[layer] = any;
    any_expert_mask = false;
    for (int32_t i = 0; i < kMaxDebugLayers; ++i) {
      if (has_expert_mask[i]) {
        any_expert_mask = true;
        break;
      }
    }
  }

  [[nodiscard]] Span<const uint32_t> ExpertMaskWords(int32_t layer) const {
    if (!any_expert_mask || layer < 0 || layer >= kMaxDebugLayers ||
        !has_expert_mask[layer]) {
      return {};
    }
    return {expert_mask[layer], 8};
  }

  [[nodiscard]] float ScaleOf(int32_t pass, int32_t layer,
                              DebugSubOp sub) const {
    float alpha = 1.0f;
    for (int32_t i = 0; i < rule_count; ++i) {
      const DebugRule& r = rules[i];
      if (r.kind != DebugRuleKind::kScale) continue;
      if (Match(r.pass, pass) && Match(r.layer, layer) &&
          MatchSub(r.sub, sub)) {
        alpha = r.alpha;
      }
    }
    return alpha;
  }

  [[nodiscard]] const DebugRule* FindPatch(int32_t pass, int32_t layer,
                                           DebugSubOp sub) const {
    const DebugRule* found = nullptr;
    for (int32_t i = 0; i < rule_count; ++i) {
      const DebugRule& r = rules[i];
      if (r.kind != DebugRuleKind::kPatchAct) continue;
      if (r.slot < 0 || r.slot >= kMaxDumpSlots || !slot_valid[r.slot]) {
        continue;
      }
      if (Match(r.pass, pass) && Match(r.layer, layer) &&
          MatchSub(r.sub, sub)) {
        found = &r;
      }
    }
    return (found != nullptr && found->mix > 0.0f) ? found : nullptr;
  }

  [[nodiscard]] bool HasActiveWatch(int32_t pass, int32_t layer,
                                    DebugSubOp sub = DebugSubOp::kAll) const {
    for (int32_t i = 0; i < watch_count; ++i) {
      const DebugWatch& w = watches[i];
      if (Match(w.pass, pass) && Match(w.layer, layer) &&
          MatchSub(w.sub, sub)) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool NeedsLens(int32_t pass, int32_t layer,
                               DebugSubOp sub = DebugSubOp::kAll) const {
    for (int32_t i = 0; i < watch_count; ++i) {
      const DebugWatch& w = watches[i];
      if (w.logit_lens && Match(w.pass, pass) && Match(w.layer, layer) &&
          MatchSub(w.sub, sub)) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool NeedsExperts(int32_t pass, int32_t layer) const {
    if (collect_saliency) return true;
    for (int32_t i = 0; i < watch_count; ++i) {
      const DebugWatch& w = watches[i];
      if (w.experts && Match(w.pass, pass) && Match(w.layer, layer)) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool WatchWantsExperts(int32_t pass, int32_t layer,
                                       DebugSubOp sub = DebugSubOp::kAll) const {
    for (int32_t i = 0; i < watch_count; ++i) {
      const DebugWatch& w = watches[i];
      if (w.experts && Match(w.pass, pass) && Match(w.layer, layer) &&
          MatchSub(w.sub, sub)) {
        return true;
      }
    }
    return false;
  }

  void ApplyPatch(backend::Backend& b, backend::Tensor x, int32_t row,
                  int32_t pass, int32_t layer, DebugSubOp sub) {
    const DebugRule* rule = FindPatch(pass, layer, sub);
    if (rule == nullptr || dim <= 0 || patch_tmp.size < uint64_t(dim)) return;
    const uint64_t off = uint64_t(rule->slot) * uint64_t(dim);
    if (off + uint64_t(dim) > dump_buf.size) return;
    const Span<float> dst = patch_tmp.Sub(0, uint64_t(dim));
    const Span<const float> src = dump_buf.Sub(off, uint64_t(dim));
    b.Read(x, row, dst);
    const float mix = rule->mix;
    const float keep = 1.0f - mix;
    for (int32_t i = 0; i < dim; ++i) {
      dst[uint64_t(i)] = mix * src[uint64_t(i)] + keep * dst[uint64_t(i)];
    }
    b.UploadRows(x, row, dst);
  }

  void MaybeDump(backend::Backend& b, backend::Tensor x, int32_t row,
                 int32_t pass, int32_t layer, DebugSubOp sub) {
    if (dump_count <= 0 || dim <= 0) return;
    for (int32_t i = 0; i < dump_count; ++i) {
      DebugDumpReq& d = dumps[i];
      if (!d.armed) continue;
      if (!Match(d.pass, pass) || !Match(d.layer, layer) ||
          !MatchSub(d.sub, sub)) {
        continue;
      }
      if (d.slot < 0 || d.slot >= kMaxDumpSlots) continue;
      const uint64_t off = uint64_t(d.slot) * uint64_t(dim);
      if (off + uint64_t(dim) > dump_buf.size) continue;
      b.Read(x, row, dump_buf.Sub(off, uint64_t(dim)));
      slot_valid[d.slot] = true;
      d.armed = false;
    }
  }

  void CaptureBefore(backend::Backend& b, backend::Tensor x, int32_t row,
                     int32_t pass, int32_t layer) {
    if (dim <= 0 || !HasActiveWatch(pass, layer, DebugSubOp::kAll)) return;
    if (x_before.size < uint64_t(dim)) return;
    b.Read(x, row, x_before.Sub(0, uint64_t(dim)));
  }

  void AccumulateSaliency(int32_t layer, Span<const int32_t> ids,
                          Span<const float> weights) {
    if (!collect_saliency || layer < 0 || layer >= saliency_layers ||
        layer >= kMaxDebugLayers || saliency_experts <= 0) {
      return;
    }
    const uint64_t base = uint64_t(layer) * uint64_t(saliency_experts);
    if (base + uint64_t(saliency_experts) > saliency.size) return;
    saliency_layer_has_moe[layer] = true;
    const uint64_t count = ids.size < weights.size ? ids.size : weights.size;
    for (uint64_t k = 0; k < count; ++k) {
      const int32_t eid = ids[k];
      if (eid >= 0 && eid < saliency_experts) {
        saliency[base + uint64_t(eid)] += double(weights[k]);
      }
    }
  }

  void RecordAfter(backend::Backend& b, backend::Tensor x, int32_t row,
                   int32_t pass, int32_t layer, DebugSubOp sub,
                   Span<const int32_t> expert_ids,
                   Span<const float> expert_weights, bool has_lens,
                   Span<const float> logits) {
    if (dim <= 0 || entry_count >= kMaxWatchEntries) return;
    if (!HasActiveWatch(pass, layer, sub)) return;
    if (x_before.size < uint64_t(dim) || x_after.size < uint64_t(dim)) return;

    b.Read(x, row, x_after.Sub(0, uint64_t(dim)));
    double sx = 0.0, sb = 0.0, sdx = 0.0, dot_xb = 0.0;
    const bool use_prev =
        (pass > 0 && layer >= 0 && layer < kMaxDebugLayers &&
         has_dx_prev[layer] &&
         dx_prev.size >= uint64_t(layer + 1) * uint64_t(dim));
    const bool store_prev =
        (layer >= 0 && layer < kMaxDebugLayers &&
         dx_prev.size >= uint64_t(layer + 1) * uint64_t(dim));
    const uint64_t prev_off =
        layer >= 0 ? uint64_t(layer) * uint64_t(dim) : 0u;
    double sp = 0.0, dot_dp = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
      const double a = double(x_after[uint64_t(i)]);
      const double bef = double(x_before[uint64_t(i)]);
      const double dx = a - bef;
      sx += a * a;
      sb += bef * bef;
      sdx += dx * dx;
      dot_xb += a * bef;
      if (use_prev) {
        const double p = double(dx_prev[prev_off + uint64_t(i)]);
        sp += p * p;
        dot_dp += dx * p;
      }
      if (store_prev) dx_prev[prev_off + uint64_t(i)] = float(dx);
    }
    if (store_prev) has_dx_prev[layer] = true;

    DebugWatchEntry e{};
    e.pass = pass;
    e.layer = layer;
    e.sub = sub;
    e.norm_x = float(Sqrt(sx));
    e.norm_dx = float(Sqrt(sdx));
    const double denom_bi = Sqrt(sx * sb);
    e.block_influence = denom_bi > 1e-12 ? float(1.0 - dot_xb / denom_bi) : 0.0f;
    if (use_prev) {
      const double denom_dp = Sqrt(sdx * sp);
      if (denom_dp > 1e-12) {
        e.has_cos_pass_delta = true;
        e.cos_pass_delta = float(dot_dp / denom_dp);
      }
    }

    if (has_lens && !logits.empty() && NeedsLens(pass, layer, sub)) {
      double mx = double(logits[0]);
      for (uint64_t i = 1; i < logits.size; ++i) {
        const double v = double(logits[i]);
        if (v > mx) mx = v;
      }
      double sum = 0.0;
      for (uint64_t i = 0; i < logits.size; ++i) {
        sum += Exp(double(logits[i]) - mx);
      }
      if (sum > 0.0) {
        const double lse = mx + Log(sum);
        double ent = 0.0;
        int32_t top_n = 0;
        for (uint64_t i = 0; i < logits.size; ++i) {
          const double p = Exp(double(logits[i]) - lse);
          if (p > 1e-15) ent -= p * Log(p);
          if (top_n < kMaxLogitLensTop ||
              float(p) > e.lens_top[top_n - 1].prob) {
            int32_t pos = top_n < kMaxLogitLensTop ? top_n++ : (top_n - 1);
            while (pos > 0 && float(p) > e.lens_top[pos - 1].prob) {
              e.lens_top[pos] = e.lens_top[pos - 1];
              --pos;
            }
            e.lens_top[pos] = {int32_t(i), float(p)};
          }
        }
        e.has_lens = true;
        e.lens_entropy = float(ent < 0.0 ? 0.0 : ent);
        e.lens_count = top_n;
      }
    }

    if (!expert_ids.empty() && WatchWantsExperts(pass, layer, sub)) {
      const uint64_t n = expert_ids.size < expert_weights.size
                             ? expert_ids.size
                             : expert_weights.size;
      const int32_t keep =
          n < uint64_t(kMaxTopExperts) ? int32_t(n) : kMaxTopExperts;
      e.has_experts = true;
      e.expert_count = keep;
      for (int32_t k = 0; k < keep; ++k) {
        e.expert_ids[k] = expert_ids[uint64_t(k)];
        e.expert_weights[k] = expert_weights[uint64_t(k)];
      }
    }

    entries[entry_count++] = e;
  }
};

}  // namespace odana::models
