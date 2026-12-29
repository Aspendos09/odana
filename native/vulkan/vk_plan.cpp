// GPU-free dry-run planner (see vk_plan.h).

#include "vulkan/vk_plan.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "backend/backend.h"
#include "base/heap.h"
#include "engine/policy.h"
#include "engine/runtime_config.h"
#include "models/dory2.h"
#include "models/gguf_lookup.h"
#include "models/graph_model.h"
#include "models/inkling2.h"
#include "models/qwen35_layout.h"
#include "models/qwen4exp.h"
#include "models/recipe.h"
#include "quants/dequant.h"
#include "vulkan/vk_perfdb.h"

namespace odana::vulkan {
namespace {

constexpr int32_t kPlanMaxBatch = 512;
constexpr double kBytesPerFloat = 4.0;
constexpr double kF16KvBytes = 2.0;
constexpr double kQ8KvBytes = 144.0 / 128.0;

Str ArchOf(const gguf::File& file) {
  const gguf::Kv* kv = gguf::FindKey(file, "general.architecture"_str);
  if (kv == nullptr || kv->type != gguf::ValueType::kString) return {};
  const uint64_t size = LoadLe<uint64_t>(file.bytes.data + kv->value_offset);
  return {reinterpret_cast<const char*>(file.bytes.data + kv->value_offset + 8),
          size};
}

double WeightBytes(const backend::Weight& w) {
  if (w.rows <= 0 || w.cols <= 0) return 0.0;
  return double(quants::RowBytes(w.type, w.cols)) * double(w.rows);
}

struct PlanRowKey {
  uint8_t phase;  // 0: decode, 1: prompt
  Op op;
  uint32_t type;
  Layout layout;
  int64_t rows;
  int64_t cols;
  int64_t n;
  int64_t group;
  int64_t experts;
  int64_t head_dim;

  bool operator<(const PlanRowKey& o) const {
    return std::tie(phase, op, type, layout, rows, cols, n, group, experts,
                    head_dim) < std::tie(o.phase, o.op, o.type, o.layout,
                                         o.rows, o.cols, o.n, o.group,
                                         o.experts, o.head_dim);
  }
};

struct PlanRowStats {
  Choice choice;
  int64_t calls = 0;
  double bytes = 0.0;
  double flops = 0.0;
};

class PlanBackend final : public backend::Backend {
 public:
  PlanBackend(const DeviceFacts& facts, const Tuning& tuning, bool fast_math,
              bool kv_q8, const PerfDb* db)
      : facts_(facts),
        tuning_(tuning),
        fast_math_(fast_math),
        kv_q8_(kv_q8),
        db_(db) {}

  void SetPhase(uint8_t phase) { phase_ = phase; }

  [[nodiscard]] bool IsDryRun() const override { return true; }

  [[nodiscard]] bool Supports(backend::Feature) const override { return true; }

  [[nodiscard]] backend::Tensor Allocate(int64_t rows, int64_t cols) override {
    const uint32_t id = next_id_++;
    kv_format_.push_back(Layout::kKvF32);
    activation_bytes_ += double(rows * cols) * kBytesPerFloat;
    return {id, rows, cols};
  }

  [[nodiscard]] backend::Tensor AllocateKv(int64_t rows,
                                           int64_t cols) override {
    const uint32_t id = next_id_++;
    const Layout fmt = !fast_math_ ? Layout::kKvF32
                                   : (kv_q8_ ? Layout::kKvQ8 : Layout::kKvF16);
    kv_format_.push_back(fmt);
    const double bpv = fmt == Layout::kKvQ8
                           ? kQ8KvBytes
                           : (fmt == Layout::kKvF16 ? kF16KvBytes : 4.0);
    kv_bytes_ += double(rows * cols) * bpv;
    return {id, rows, cols};
  }

  void Upload(backend::Tensor, Span<const float>) override {}
  void UploadRows(backend::Tensor, int64_t, Span<const float>) override {}
  void Read(backend::Tensor, int64_t, Span<float>) override {}
  void ReadRows(backend::Tensor, int64_t, int64_t, Span<float>) override {}
  [[nodiscard]] int32_t Argmax(backend::Tensor, int64_t) override { return 0; }
  void Embed(const backend::Weight&, Span<const int32_t>,
             backend::Tensor) override {}

  void Linear(const backend::Weight& w, backend::Rows, int64_t n,
              backend::Norm, backend::Output, backend::Rows) override {
    OpKey k{};
    k.op = Op::kLinear;
    k.ggml_type = w.type;
    k.rows = w.rows;
    k.cols = w.cols;
    k.n = n;
    k.fast_math = fast_math_;
    k.has_q8_input = fast_math_ && facts_.int_dot && n >= kSelGemmMinTokens &&
                     (w.type == kSelTypeQ8_0
                          ? (w.cols % kSelMmqQ8_0ColStep == 0)
                          : (IsKQuantType(w.type) &&
                             w.cols % kSelSuperBlockValues == 0));
    Record(k, WeightBytes(w), 2.0 * double(w.rows) * double(w.cols) * n);
  }

  void GateUp(const backend::Weight& gate, const backend::Weight& up,
              backend::Tensor, int64_t n, backend::Norm,
              backend::Tensor) override {
    OpKey k{};
    k.op = Op::kGateUp;
    k.ggml_type = gate.type;
    k.ggml_type2 = up.type;
    k.rows = gate.rows;
    k.cols = gate.cols;
    k.n = n;
    k.fast_math = fast_math_;
    const auto mmq_ok = [&](uint32_t t, int64_t cols) {
      return t == kSelTypeQ8_0 ? (cols % kSelMmqQ8_0ColStep == 0)
                               : (IsKQuantType(t) &&
                                  cols % kSelSuperBlockValues == 0);
    };
    k.has_q8_input = fast_math_ && facts_.int_dot && n >= kSelGemmMinTokens &&
                     mmq_ok(gate.type, gate.cols) && mmq_ok(up.type, up.cols);
    const double bytes = WeightBytes(gate) + WeightBytes(up);
    const double flops = 4.0 * double(gate.rows) * double(gate.cols) * n;
    Record(k, bytes, flops);
  }

  void NormRope(backend::Tensor, int64_t, backend::Norm, int64_t,
                backend::Tensor, int32_t, backend::Rows) override {}

  void Attention(backend::Tensor, int64_t n, backend::Tensor keys,
                 backend::Tensor, const backend::AttentionShape& shape,
                 int32_t first_position, backend::Tensor) override {
    OpKey k{};
    k.op = Op::kAttention;
    k.layout = KvOf(keys.id);
    k.rows = shape.heads;
    k.cols = int64_t(first_position) + n;
    k.n = n;
    k.group = shape.kv_heads > 0 ? shape.heads / shape.kv_heads : 0;
    k.head_dim = shape.head_dim;
    k.fast_math = fast_math_;
    const double bpv = k.layout == Layout::kKvQ8
                           ? kQ8KvBytes
                           : (k.layout == Layout::kKvF16 ? kF16KvBytes : 4.0);
    const double bytes = 2.0 * double(k.cols * keys.cols) * bpv;
    const double flops =
        4.0 * double(shape.heads * shape.head_dim) * double(n * k.cols);
    Record(k, bytes, flops);
  }

  void HeadNormRope(backend::Heads, int64_t, backend::Norm, int64_t, int64_t,
                    backend::Tensor, int32_t, backend::Rows) override {}
  void CopyRows(backend::Tensor, int64_t, backend::Rows) override {}
  void CopyRowRange(backend::Rows, int64_t, backend::Rows) override {}
  void SigmoidGate(backend::Tensor, int64_t, backend::Heads, int64_t) override {
  }
  void CausalConvSilu(backend::Tensor, int64_t, const backend::Weight&,
                      backend::Tensor, backend::Tensor) override {}
  void GatedDeltaNet(backend::Tensor, backend::Tensor, backend::Tensor, int64_t,
                     const backend::Weight&, const backend::Weight&,
                     const backend::DeltaNetShape&, backend::Tensor,
                     backend::Tensor) override {}
  void GatedRmsNorm(backend::Tensor, int64_t, backend::Norm, int64_t,
                    backend::Tensor) override {}
  void RmsNormRows(backend::Tensor, int64_t, backend::Norm,
                   backend::Rows) override {}
  void DepthMix(backend::Tensor, int64_t, int64_t, backend::Tensor, int64_t,
                const backend::Weight&, float, backend::Tensor,
                int64_t) override {}
  void ShortConv(backend::Tensor, int64_t, const backend::Weight&,
                 backend::Tensor, int64_t, backend::Tensor, backend::Tensor,
                 backend::Rows) override {}
  void ClipQKV(backend::Tensor, backend::Tensor, backend::Tensor,
               backend::Tensor, int64_t, const backend::Weight&,
               const backend::Weight&, const backend::ClipShape&, int32_t,
               backend::Tensor, backend::Tensor) override {}

  void RelAttention(backend::Tensor, backend::Tensor, backend::Tensor,
                    int64_t n, backend::Tensor keys, backend::Tensor,
                    const backend::Weight&,
                    const backend::RelAttentionShape& shape,
                    int32_t first_position, backend::Tensor) override {
    OpKey k{};
    k.op = Op::kRelAttention;
    k.layout = KvOf(keys.id);
    k.rows = shape.heads;
    const int64_t last = int64_t(first_position) + n;
    k.cols = (shape.window > 0 && shape.window < last) ? shape.window : last;
    k.n = n;
    k.group = shape.kv_heads > 0 ? shape.heads / shape.kv_heads : 0;
    k.head_dim = 128;
    k.n_rel = shape.n_rel;
    k.fast_math = fast_math_;
    const double bpv = k.layout == Layout::kKvQ8
                           ? kQ8KvBytes
                           : (k.layout == Layout::kKvF16 ? kF16KvBytes : 4.0);
    const double bytes = 2.0 * double(k.cols * keys.cols) * bpv;
    const double flops = 4.0 * double(shape.heads * 128) * double(n * k.cols);
    Record(k, bytes, flops);
  }

  void LoopControl(backend::Rows, backend::Rows, int64_t,
                   const backend::Weight&, const backend::Weight&,
                   const backend::Weight&, float, backend::Rows) override {}
  void Softcap(backend::Tensor, int64_t, float) override {}

  void MoeFfn(backend::Tensor, int64_t n, backend::Norm,
              const backend::Weight& router, const backend::Weight&,
              const backend::Weight& gate_up, const backend::Weight&,
              const backend::Weight& down, const backend::Weight&,
              const backend::MoeShape& shape, backend::Output,
              backend::Rows) override {
    (void)router;
    OpKey k{};
    k.op = Op::kMoeExperts;
    k.ggml_type = gate_up.type;
    k.ggml_type2 = down.type;
    k.layout = Layout::kFusedGateUp;
    k.rows = shape.ff;
    k.cols = gate_up.cols;
    k.n = n;
    k.experts = shape.experts;
    k.used = shape.used;
    k.fast_math = fast_math_;
    const double exp_frac =
        shape.experts > 0
            ? std::min(1.0, double(n * shape.used) / double(shape.experts))
            : 1.0;
    const double bytes = (WeightBytes(gate_up) + WeightBytes(down)) * exp_frac;
    const double flops =
        6.0 * double(n * shape.used) * double(shape.ff) * double(gate_up.cols);
    Record(k, bytes, flops);
  }

  void CopyColumns(backend::Tensor, int64_t, int64_t,
                   backend::Tensor) override {}
  void HcNorm(backend::Tensor, int64_t, int64_t, backend::Norm,
              backend::Tensor) override {}
  void HcLowRank(backend::Tensor, int64_t, int64_t, backend::Tensor,
                 backend::Tensor) override {}
  void HcMixMean(backend::Tensor, backend::Tensor, int64_t, int64_t,
                 backend::Tensor) override {}
  void HcCombine(backend::Tensor, backend::Tensor, backend::Tensor, int64_t,
                 int64_t) override {}
  void PleGate(backend::Tensor, backend::Tensor, backend::Tensor, int64_t,
               int64_t, backend::Tensor) override {}
  void DilatedConvSiluAdd(backend::Tensor, int64_t, const backend::Weight&,
                          int64_t, backend::Tensor, backend::Tensor,
                          backend::Tensor) override {}
  void SigmoidGatedRmsNorm(backend::Tensor, int64_t, backend::Norm, int64_t,
                           backend::Tensor) override {}

  void MoeSoftmaxFfn(backend::Tensor, int64_t n, const backend::Weight& router,
                     const backend::Weight& gate, const backend::Weight& up,
                     const backend::Weight& down, int64_t used, backend::Output,
                     backend::Rows) override {
    const int64_t experts = router.rows;
    const int64_t ff = experts > 0 ? gate.rows / experts : 0;
    OpKey k{};
    k.op = Op::kMoeExperts;
    k.ggml_type = gate.type;
    k.ggml_type2 = down.type;
    k.layout = Layout::kSplitGateUp;
    k.rows = ff;
    k.cols = gate.cols;
    k.n = n;
    k.experts = experts;
    k.used = used;
    k.fast_math = fast_math_;
    const double exp_frac =
        experts > 0 ? std::min(1.0, double(n * used) / double(experts)) : 1.0;
    const double bytes =
        (WeightBytes(gate) + WeightBytes(up) + WeightBytes(down)) * exp_frac;
    const double flops = 6.0 * double(n * used) * double(ff) * double(gate.cols);
    Record(k, bytes, flops);
  }

  void ScaleRowsBySigmoid(backend::Tensor, int64_t, backend::Tensor) override {}
  void IndexerPool(backend::Tensor, int64_t, int64_t, int64_t, backend::Norm,
                   int64_t, backend::Tensor, backend::Tensor) override {}

  void QsaAttention(backend::Tensor q, int64_t n, backend::Tensor keys,
                    backend::Tensor values, const backend::AttentionShape& shape,
                    int32_t first_position, backend::Tensor, backend::Tensor,
                    const backend::QsaShape& qsa,
                    backend::Tensor out) override {
    const int64_t last_visible = (int64_t(first_position) + n) / qsa.ratio;
    if (last_visible <= qsa.top_blocks) {
      Attention(q, n, keys, values, shape, first_position, out);
      return;
    }
    OpKey k{};
    k.op = Op::kQsaAttention;
    k.layout = KvOf(keys.id);
    k.rows = shape.heads;
    k.cols = qsa.top_blocks * qsa.ratio + qsa.ratio;
    k.n = n;
    k.group = shape.kv_heads > 0 ? shape.heads / shape.kv_heads : 0;
    k.head_dim = shape.head_dim;
    k.index_heads = qsa.index_heads;
    k.index_dim = qsa.index_dim;
    k.fast_math = fast_math_;
    const double bpv = k.layout == Layout::kKvQ8
                           ? kQ8KvBytes
                           : (k.layout == Layout::kKvF16 ? kF16KvBytes : 4.0);
    const double bytes = 2.0 * double(k.cols * keys.cols) * bpv;
    const double flops =
        4.0 * double(shape.heads * shape.head_dim) * double(n * k.cols);
    Record(k, bytes, flops);
  }

  const std::map<PlanRowKey, PlanRowStats>& rows() const { return rows_; }
  int fallbacks() const { return fallbacks_; }
  int unsupported() const { return unsupported_; }
  double kv_bytes() const { return kv_bytes_; }
  double activation_bytes() const { return activation_bytes_; }

 private:
  Layout KvOf(uint32_t id) const {
    if (id == 0 || id >= kv_format_.size()) return Layout::kKvF32;
    return kv_format_[id];
  }

  void Record(const OpKey& k, double bytes, double flops) {
    const Choice c = SelectWithDb(k, facts_, tuning_, db_);
    if (k.fast_math && c.tier != Tier::kFast) {
      if (c.tier == Tier::kUnsupported) {
        ++unsupported_;
      } else {
        ++fallbacks_;
      }
    } else if (c.tier == Tier::kUnsupported) {
      ++unsupported_;
    }
    const PlanRowKey rk{phase_, k.op,    k.ggml_type, k.layout,   k.rows,
                        k.cols, k.n,     k.group,     k.experts,  k.head_dim};
    PlanRowStats& s = rows_[rk];
    s.choice = c;
    ++s.calls;
    s.bytes += bytes;
    s.flops += flops;
  }

  DeviceFacts facts_;
  Tuning tuning_;
  bool fast_math_ = false;
  bool kv_q8_ = false;
  const PerfDb* db_ = nullptr;
  uint8_t phase_ = 0;
  uint32_t next_id_ = 1;
  std::vector<Layout> kv_format_{Layout::kKvF32};
  std::map<PlanRowKey, PlanRowStats> rows_;
  int fallbacks_ = 0;
  int unsupported_ = 0;
  double kv_bytes_ = 0.0;
  double activation_bytes_ = 0.0;
};

}  // namespace

DeviceFacts SyntheticProfile(std::string_view name, bool* ok) {
  if (ok != nullptr) *ok = true;
  DeviceFacts f{};
  if (name == "rdna2" || name == "amd-rdna") {
    f.vendor_id = kVendorAmd;
    f.subgroup_size = 32;
    f.min_subgroup = 32;
    f.max_subgroup = 64;
    f.size_control = true;
    f.fp16 = true;
    f.int_dot = true;
    f.max_workgroup_threads = 1024;
    f.max_shared_bytes = 65536;
    return f;
  }
  if (name == "gcn3" || name == "polaris" || name == "amd-gcn") {
    f.vendor_id = kVendorAmd;
    f.subgroup_size = 64;
    f.min_subgroup = 64;
    f.max_subgroup = 64;
    f.size_control = false;
    f.fp16 = true;
    f.int_dot = false;
    f.max_workgroup_threads = 1024;
    f.max_shared_bytes = 32768;
    return f;
  }
  if (name == "nvidia") {
    f.vendor_id = kVendorNvidia;
    f.subgroup_size = 32;
    f.min_subgroup = 32;
    f.max_subgroup = 32;
    f.fp16 = true;
    f.int_dot = true;
    f.max_workgroup_threads = 1024;
    f.max_shared_bytes = 49152;
    return f;
  }
  if (name == "intel") {
    f.vendor_id = kVendorIntel;
    f.subgroup_size = 16;
    f.min_subgroup = 8;
    f.max_subgroup = 32;
    f.size_control = true;
    f.fp16 = true;
    f.int_dot = true;
    f.max_workgroup_threads = 1024;
    f.max_shared_bytes = 65536;
    return f;
  }
  if (name == "v3d" || name == "broadcom-v3d") {
    f.vendor_id = kVendorBroadcom;
    f.subgroup_size = 16;
    f.min_subgroup = 16;
    f.max_subgroup = 16;
    f.fp16 = false;
    f.int_dot = false;
    f.max_workgroup_threads = 256;
    f.max_shared_bytes = 16384;
    return f;
  }
  if (name == "lavapipe" || name == "software") {
    f.vendor_id = kVendorMesa;
    f.is_cpu = true;
    f.subgroup_size = 8;
    f.min_subgroup = 8;
    f.max_subgroup = 8;
    f.fp16 = false;
    f.int_dot = false;
    f.max_workgroup_threads = 1024;
    f.max_shared_bytes = 32768;
    return f;
  }
  if (ok != nullptr) *ok = false;
  return f;
}

double SyntheticBandwidthGbs(const DeviceFacts& facts) {
  switch (ClassifyFamily(facts)) {
    case GpuFamily::kAmdRdna:
      return 380.0;  // RX 6700 XT measured roof_read (RESEARCH 11.9)
    case GpuFamily::kAmdGcn:
      return 256.0;  // RX 580 8 GB GDDR5 (256-bit @ 8 Gbps)
    case GpuFamily::kBroadcomV3d:
      return 12.5;
    default:
      return 0.0;
  }
}

std::string ReadGgufHeaderOnly(const char* path, std::string* storage,
                               gguf::File* out) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return "cannot open file";
  const uint64_t file_size = uint64_t(in.tellg());
  in.seekg(0, std::ios::beg);
  uint64_t read_bytes = std::min<uint64_t>(file_size, 1ull << 20);
  for (;;) {
    storage->resize(size_t(read_bytes));
    in.seekg(0, std::ios::beg);
    if (!in.read(storage->data(), std::streamsize(read_bytes))) {
      return "failed reading GGUF header";
    }
    const Bytes view{reinterpret_cast<const uint8_t*>(storage->data()),
                     storage->size()};
    const gguf::Status st = gguf::Parse(view, file_size, Heap(), out);
    if (st == gguf::Status::kOk) return "";
    if (st != gguf::Status::kNeedMore) {
      return std::string("GGUF: ") + gguf::StatusName(st);
    }
    const uint64_t next = std::min<uint64_t>(
        file_size, std::max<uint64_t>(out->need, read_bytes * 2));
    if (next <= read_bytes) return "GGUF header truncated";
    read_bytes = next;
  }
}

std::string RunPlan(const gguf::File& file, const DeviceFacts& facts,
                    const Tuning& tuning, bool fast_math, int32_t context,
                    const PerfDb* db, int* unsupported_out,
                    int* fallbacks_out) {
  const Str arch = ArchOf(file);
  const std::string arch_name(arch.data, arch.size);
  const engine::ModelProperties props = engine::ExtractModelProperties(file);
  engine::QualityTable quality;
  quality.LoadFromEnvOrDefaults();
  const engine::EnginePolicy policy =
      engine::ComputePolicy(props, 0, fast_math, context, quality, 0);
  const bool kv_q8 = policy.kv_q8_default;
  gguf::File plan_file = file;
  if (models::SameText(arch, "qwen35"_str)) {
    (void)models::NormalizeQwen35Layout(&plan_file, Heap());
  }
  PlanBackend be(facts, tuning, fast_math, kv_q8, db);
  models::Dory2 d2;
  models::Inkling2 ink;
  models::Qwen4 q4;
  models::GraphModel gm;
  models::Model* model = nullptr;
  models::InitStatus st = models::InitStatus::kUnsupportedBackend;
  const int32_t batch = std::min<int32_t>(kPlanMaxBatch, context);
  const bool force_graph = engine::EnvFlag("ODANA_FORCE_GRAPH_MODEL");

  if (!force_graph && models::SameText(arch, "inkling2_loop"_str)) {
    st = ink.Init(plan_file, be, Heap(), context, batch);
    model = &ink;
  } else if (!force_graph && models::SameText(arch, "qwen4exp"_str)) {
    st = q4.Init(plan_file, be, Heap(), context, batch, models::HostTable{});
    model = &q4;
  } else if (!force_graph && models::SameText(arch, "dory2"_str)) {
    st = d2.Init(plan_file, be, Heap(), context, batch);
    model = &d2;
  } else {
    models::RecipeDiagnostic diag{};
    st = gm.Init(plan_file, be, Heap(), context, batch, {}, &diag);
    model = &gm;
    if (st != models::InitStatus::kOk) {
      if (unsupported_out) *unsupported_out = 1;
      if (fallbacks_out) *fallbacks_out = 0;
      std::string err = "plan: arch=" + arch_name +
                        " profile=" + FamilyName(ClassifyFamily(facts)) +
                        " fast=" + (fast_math ? "1" : "0") +
                        " ctx=" + std::to_string(context) +
                        " fallbacks=0 unsupported=1\nerror: unsupported "
                        "architecture";
      if (diag.missing_key.view().size > 0) {
        const Str mk = diag.missing_key.view();
        err += " (missing key: " + std::string(mk.data, mk.size) + ")";
      } else if (diag.unrecognized_count > 0) {
        err += " (unrecognized tensors: ";
        for (uint32_t i = 0; i < diag.unrecognized_count; ++i) {
          if (i > 0) err += ", ";
          const Str u = diag.unrecognized[i].view();
          err.append(u.data, u.size);
        }
        err += ")";
      }
      err += "\n";
      return err;
    }
  }
  if (st != models::InitStatus::kOk) {
    if (unsupported_out) *unsupported_out = 1;
    if (fallbacks_out) *fallbacks_out = 0;
    return "plan: arch=" + arch_name +
           " profile=" + FamilyName(ClassifyFamily(facts)) +
           " fast=" + (fast_math ? "1" : "0") +
           " ctx=" + std::to_string(context) +
           " fallbacks=0 unsupported=1\nerror: model init failed (status " +
           std::to_string(int(st)) + ")\n";
  }

  const int32_t prompt_n =
      int32_t(std::min<int64_t>(batch, model->max_context()));
  std::vector<int32_t> prompt(size_t(prompt_n), 0);
  be.SetPhase(0);
  (void)model->Forward({prompt.data(), 1}, 0);
  be.SetPhase(1);
  (void)model->Forward({prompt.data(), uint64_t(prompt_n)}, 0);

  if (unsupported_out) *unsupported_out = be.unsupported();
  if (fallbacks_out) *fallbacks_out = be.fallbacks();

  std::string out;
  char line[512]{};
  std::snprintf(line, sizeof(line),
                "plan: arch=%s profile=%s fast=%d ctx=%lld fallbacks=%d "
                "unsupported=%d\n",
                arch_name.c_str(), FamilyName(ClassifyFamily(facts)),
                fast_math ? 1 : 0, static_cast<long long>(model->max_context()),
                be.fallbacks(), be.unsupported());
  out += line;
  std::snprintf(line, sizeof(line),
                "memory: kv_mb=%.2f activations_mb=%.2f\n",
                be.kv_bytes() / (1024.0 * 1024.0),
                be.activation_bytes() / (1024.0 * 1024.0));
  out += line;

  const double bw_gbs = SyntheticBandwidthGbs(facts);
  for (uint8_t phase : {uint8_t(0), uint8_t(1)}) {
    double phase_bytes = 0.0, phase_flops = 0.0;
    std::snprintf(line, sizeof(line),
                  "\n[%s]\n%-14s %4s %7s %7s %5s %5s %-18s %-11s %9s %s\n",
                  phase == 0 ? "decode n=1" : "prompt", "op", "type", "rows",
                  "cols", "n", "calls", "variant", "tier", "MB", "reason");
    out += line;
    for (const auto& [rk, rs] : be.rows()) {
      if (rk.phase != phase) continue;
      phase_bytes += rs.bytes;
      phase_flops += rs.flops;
      std::string reason = rs.choice.reason ? rs.choice.reason : "";
      if (rs.choice.rejected && rs.choice.rejected[0] != '\0') {
        reason += " (rejected: ";
        reason += rs.choice.rejected;
        reason += ")";
      }
      std::snprintf(
          line, sizeof(line),
          "%-14s %4u %7lld %7lld %5lld %5lld %-18s %-11s %9.2f reason=%s\n",
          OpName(rk.op), rk.type, static_cast<long long>(rk.rows),
          static_cast<long long>(rk.cols), static_cast<long long>(rk.n),
          static_cast<long long>(rs.calls), VariantName(rs.choice.variant),
          TierName(rs.choice.tier), rs.bytes / (1024.0 * 1024.0),
          reason.c_str());
      out += line;
    }
    if (bw_gbs > 0.0 && phase == 0 && phase_bytes > 0.0) {
      const double roof_tps = (bw_gbs * 1e9) / phase_bytes;
      std::snprintf(line, sizeof(line),
                    "decode ceiling (%.0f GB/s): %.1f MB/tok, %.2f GFLOP/tok "
                    "-> %.1f tok/s\n",
                    bw_gbs, phase_bytes / (1024.0 * 1024.0), phase_flops / 1e9,
                    roof_tps);
      out += line;
    } else if (phase == 1 && phase_flops > 0.0) {
      std::snprintf(line, sizeof(line), "prompt totals: %.1f MB, %.2f GFLOP\n",
                    phase_bytes / (1024.0 * 1024.0), phase_flops / 1e9);
      out += line;
    }
  }
  return out;
}

namespace {

bool IsSpecializedArch(Str arch) {
  return models::SameText(arch, "inkling2_loop"_str) ||
         models::SameText(arch, "qwen4exp"_str) ||
         models::SameText(arch, "dory2"_str);
}

std::string JsonEscape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        out += c;
        break;
    }
  }
  return out;
}

}  // namespace

std::string FormatRecipeReport(const gguf::File& file, bool as_json,
                               bool* supported_out) {
  const Str arch = ArchOf(file);
  const std::string arch_name(arch.data, arch.size);
  gguf::File plan_file = file;
  if (models::SameText(arch, "qwen35"_str)) {
    (void)models::NormalizeQwen35Layout(&plan_file, Heap());
  }
  const bool specialized = IsSpecializedArch(arch);
  models::ModelRecipe recipe{};
  models::RecipeDiagnostic diag{};
  const models::InitStatus st =
      models::DeriveRecipeFromGguf(plan_file, Heap(), &recipe, &diag);
  const bool graph_ok = (st == models::InitStatus::kOk);
  const bool supported = specialized || graph_ok;
  if (supported_out != nullptr) *supported_out = supported;
  const std::string dispatch =
      specialized ? "specialized" : (graph_ok ? "graph_model" : "unsupported");

  std::string missing_key;
  std::vector<std::string> unrecognized;
  if (!specialized) {
    if (diag.missing_key.view().size > 0) {
      const Str mk = diag.missing_key.view();
      missing_key.assign(mk.data, mk.size);
    }
    unrecognized.reserve(diag.unrecognized_count);
    for (uint32_t i = 0; i < diag.unrecognized_count; ++i) {
      const Str u = diag.unrecognized[i].view();
      unrecognized.emplace_back(u.data, u.size);
    }
  }

  if (as_json) {
    std::string out;
    out += "{\n";
    out += "  \"arch\": \"" + JsonEscape(arch_name) + "\",\n";
    out += "  \"dispatch\": \"" + dispatch + "\",\n";
    out += "  \"supported\": " + std::string(supported ? "true" : "false") + ",\n";
    out += "  \"layers\": " + std::to_string(recipe.layers_count) + ",\n";
    out += "  \"dim\": " + std::to_string(recipe.dim) + ",\n";
    out += "  \"vocab\": " + std::to_string(recipe.vocab) + ",\n";
    out += "  \"tied_output\": " +
           std::string(recipe.tied_output ? "true" : "false") + ",\n";
    out += "  \"final_softcap\": " + std::to_string(recipe.final_softcap) + ",\n";
    out += "  \"missing_key\": \"" + JsonEscape(missing_key) + "\",\n";
    out += "  \"unrecognized_tensors\": [";
    for (size_t i = 0; i < unrecognized.size(); ++i) {
      if (i > 0) out += ", ";
      out += "\"" + JsonEscape(unrecognized[i]) + "\"";
    }
    out += "],\n";
    out += "  \"layer_specs\": [";
    if (graph_ok) {
      for (uint64_t i = 0; i < recipe.layers.size; ++i) {
        const models::LayerRecipe& l = recipe.layers[i];
        if (i > 0) out += ",";
        out += "\n    {\"index\": " + std::to_string(i) +
               ", \"mixer\": \"" + models::MixerKindName(l.mixer) + "\"" +
               ", \"ffn\": \"" + models::FfnKindName(l.ffn) + "\"" +
               ", \"heads\": " + std::to_string(l.heads) +
               ", \"kv_heads\": " + std::to_string(l.kv_heads) +
               ", \"head_dim\": " + std::to_string(l.head_dim) +
               ", \"ffn_dim\": " + std::to_string(l.ffn_dim) +
               ", \"qk_norm\": " + (l.has_qk_norm ? "true" : "false") +
               ", \"has_v\": " + (l.has_v ? "true" : "false") +
               ", \"rope\": " + (l.use_rope ? "true" : "false") +
               ", \"sliding_window\": " + std::to_string(l.sliding_window) +
               ", \"attn_softcap\": " + std::to_string(l.attn_softcap) +
               ", \"post_attn_norm\": " + (l.has_post_attn_norm ? "true" : "false") +
               ", \"post_ffn_norm\": " + (l.has_post_ffn_norm ? "true" : "false") +
               "}";
      }
      if (recipe.layers.size > 0) out += "\n  ";
    }
    out += "]\n}\n";
    return out;
  }

  std::string out;
  out += "recipe: arch=" + arch_name + " dispatch=" + dispatch +
         " supported=" + (supported ? "1" : "0") +
         " layers=" + std::to_string(recipe.layers_count) +
         " dim=" + std::to_string(recipe.dim) +
         " vocab=" + std::to_string(recipe.vocab) + "\n";
  if (!missing_key.empty()) {
    out += "missing_key: " + missing_key + "\n";
  }
  if (!unrecognized.empty()) {
    out += "unrecognized_tensors:";
    for (const std::string& t : unrecognized) out += " " + t;
    out += "\n";
  }
  if (graph_ok) {
    for (uint64_t i = 0; i < recipe.layers.size; ++i) {
      const models::LayerRecipe& l = recipe.layers[i];
      char buf[256]{};
      std::snprintf(
          buf, sizeof(buf),
          "  blk.%llu: mixer=%s ffn=%s heads=%lld/%lld hd=%lld ffn_dim=%lld "
          "qk_norm=%d has_v=%d rope=%d swa=%d post_attn=%d post_ffn=%d\n",
          static_cast<unsigned long long>(i), models::MixerKindName(l.mixer),
          models::FfnKindName(l.ffn), static_cast<long long>(l.heads),
          static_cast<long long>(l.kv_heads),
          static_cast<long long>(l.head_dim),
          static_cast<long long>(l.ffn_dim), l.has_qk_norm ? 1 : 0,
          l.has_v ? 1 : 0, l.use_rope ? 1 : 0, int(l.sliding_window),
          l.has_post_attn_norm ? 1 : 0, l.has_post_ffn_norm ? 1 : 0);
      out += buf;
    }
  }
  return out;
}

}  // namespace odana::vulkan
