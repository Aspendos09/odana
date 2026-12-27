// Native fast CPU backend (ARCHITECTURE 5.1.1): multi-threaded, runtime
// ISA-aware CPU backend implementing backend::Backend with:
//   - CpuPool low-latency fork-join workers (--threads / ODANA_THREADS)
//   - CpuSelect pure selector + fallback logging (ARCHITECTURE 16.2)
//   - CpuRoofline size-aware read curve + FP32/FP16/SDOT peaks + barrier cost
//     and LostCsv / PrintLost (ARCHITECTURE 16.4)
//   - Optional unprivileged Linux perf_event_open(2) PMU (ODANA_CPU_PMU=1)
//   - Demand-paged anonymous mmap KV cache (FP16 default, Q8_0 via --kv-q8)
//     for maximum context in 8 GB RAM without startup RSS bloat
//   - Optional load-time 4-row weight repacking with MADV_DONTNEED so RSS
//     stays ~1x model size instead of 2x
//
// Extending: add fast ARM64/x86 SIMD kernels in cpu_kernels_*.cpp and dispatch
// them from the corresponding methods via Select().

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "backend/backend.h"
#include "base/bytes.h"
#include "cpu/cpu_attention.h"
#include "cpu/cpu_pmu.h"
#include "cpu/cpu_pool.h"
#include "cpu/cpu_select.h"
#include "gguf/gguf.h"

namespace odana::cpu {

enum class ProfileKind : uint8_t {
  kMatmul,
  kAttention,
  kNorm,
  kOther,
};

struct ProfileKey {
  std::string kernel;
  uint32_t type = 0;
  int64_t rows = 0;
  int64_t cols = 0;
  int64_t n = 0;

  bool operator<(const ProfileKey& o) const {
    return std::tie(kernel, type, rows, cols, n) <
           std::tie(o.kernel, o.type, o.rows, o.cols, o.n);
  }
};

struct ProfileTotals {
  ProfileKind kind = ProfileKind::kOther;
  int64_t calls = 0;
  double us = 0.0;
  double flops = 0.0;
  double bytes = 0.0;
};

/// Bytes per value of a KV cache format (Q8_0: 34 bytes per 32 values).
inline constexpr double KvBytesPerValue(KvFormat fmt) {
  switch (fmt) {
    case KvFormat::kFp32:
      return 4.0;
    case KvFormat::kFp16:
      return 2.0;
    case KvFormat::kQ8_0:
      return 34.0 / 32.0;
  }
  return 4.0;
}

/// Computes the maximum context length that fits in available host RAM for a
/// GGUF model (ARCHITECTURE 16.6: pure function of model metadata and bytes,
/// zero model names). Returns fallback when metadata is missing.
[[nodiscard]] int32_t ComputeMaxCpuContext(const gguf::File& file,
                                           uint64_t model_bytes,
                                           KvFormat kv_format,
                                           int32_t fallback_ctx,
                                           uint64_t avail_override = 0);

/// Reads /proc/meminfo MemAvailable on Linux; 0 on failure or other OS.
[[nodiscard]] uint64_t ReadAvailableRamBytes();

class CpuFastBackend final : public backend::Backend {
 public:
  CpuFastBackend() = default;
  CpuFastBackend(const CpuFastBackend&) = delete;
  CpuFastBackend& operator=(const CpuFastBackend&) = delete;
  ~CpuFastBackend();

  /// Attaches mapped GGUF tensor data, initializes worker pool and ISA facts.
  void Attach(const gguf::File& file, Bytes data, int num_threads = 0);

  [[nodiscard]] const CpuFacts& facts() const { return facts_; }
  [[nodiscard]] KvFormat kv_format() const { return kv_format_; }
  [[nodiscard]] uint64_t avail_ram_before_repack() const {
    return avail_ram_before_repack_;
  }
  [[nodiscard]] std::string Describe() const;

  // Profiling & roofline (matches VkBackend API, ARCHITECTURE 16.4).
  void EnableProfiling(bool enable);
  void ResetProfile();
  [[nodiscard]] std::string ProfileCsv() const;
  [[nodiscard]] std::string RooflineCsv();
  [[nodiscard]] std::string LostCsv();
  void PrintProfile(int steps);
  void PrintLost(int steps);
  [[nodiscard]] double profile_wall_us() const { return profile_wall_us_; }
  [[nodiscard]] double RoofTimeUs(double bytes, double flops) const;

  // backend::Backend interface.
  [[nodiscard]] backend::Tensor Allocate(int64_t rows, int64_t cols) override;
  [[nodiscard]] backend::Tensor AllocateKv(int64_t rows, int64_t cols) override;
  [[nodiscard]] backend::Tensor AllocateState(int64_t rows,
                                              int64_t cols) override;
  void Upload(backend::Tensor t, Span<const float> values) override;
  void UploadRows(backend::Tensor t, int64_t first_row,
                  Span<const float> values) override;
  void Read(backend::Tensor t, int64_t row, Span<float> out) override;
  void ReadRows(backend::Tensor t, int64_t first_row, int64_t rows,
                Span<float> out) override;
  [[nodiscard]] int64_t TensorBytes(backend::Tensor t) const override;
  [[nodiscard]] bool ReadBytesAt(backend::Tensor t, uint64_t offset,
                                 Span<uint8_t> out) override;
  [[nodiscard]] bool UploadBytesAt(backend::Tensor t, uint64_t offset,
                                   Span<const uint8_t> src) override;
  [[nodiscard]] int32_t Argmax(backend::Tensor t, int64_t row) override;
  void Embed(const backend::Weight& w, Span<const int32_t> tokens,
             backend::Tensor out) override;
  void Linear(const backend::Weight& w, backend::Rows x, int64_t n,
              backend::Norm norm, backend::Output mode,
              backend::Rows y) override;
  void LinearMany(Span<const backend::Weight> weights, backend::Rows x,
                  int64_t n, backend::Norm norm,
                  Span<const backend::Rows> outputs) override;
  void GateUp(const backend::Weight& gate, const backend::Weight& up,
              backend::Tensor x, int64_t n, backend::Norm norm,
              backend::Tensor out) override;
  void NormRope(backend::Tensor x, int64_t n, backend::Norm norm,
                int64_t head_dim, backend::Tensor table, int32_t first_position,
                backend::Rows out) override;
  void Attention(backend::Tensor q, int64_t n, backend::Tensor keys,
                 backend::Tensor values, const backend::AttentionShape& shape,
                 int32_t first_position, backend::Tensor out) override;

  [[nodiscard]] bool Supports(backend::Feature feature) const override {
    return feature == backend::Feature::kRecurrent ||
           feature == backend::Feature::kVision ||
           feature == backend::Feature::kQwen4 ||
           feature == backend::Feature::kInkling;
  }
  void HeadNormRope(backend::Heads x, int64_t n, backend::Norm norm,
                    int64_t head_dim, int64_t rope_dims, backend::Tensor table,
                    int32_t first_position, backend::Rows out) override;
  void CopyRows(backend::Tensor src, int64_t n, backend::Rows dst) override;
  void CopyRowRange(backend::Rows src, int64_t n, backend::Rows dst) override;
  void SigmoidGate(backend::Tensor y, int64_t n, backend::Heads gate,
                   int64_t head_dim) override;
  void CausalConvSilu(backend::Tensor x, int64_t n,
                      const backend::Weight& kernel, backend::Tensor state,
                      backend::Tensor out) override;
  void GatedDeltaNet(backend::Tensor qkv, backend::Tensor alpha,
                     backend::Tensor beta, int64_t n,
                     const backend::Weight& dt_bias,
                     const backend::Weight& decay,
                     const backend::DeltaNetShape& shape, backend::Tensor state,
                     backend::Tensor out) override;
  void GatedRmsNorm(backend::Tensor x, int64_t n, backend::Norm norm,
                    int64_t head_dim, backend::Tensor z) override;
  void RmsNormRows(backend::Tensor x, int64_t n, backend::Norm norm,
                   backend::Rows out) override;
  void HadamardTransform(backend::Tensor x, int64_t n, int64_t block_size,
                         const backend::Weight* signs,
                         backend::Tensor out) override;

  // Feature::kVision (ARCHITECTURE 4.8).
  void LayerNorm(backend::Tensor x, int64_t n, const backend::Weight& w,
                 const backend::Weight& b, float eps,
                 backend::Rows out) override;
  void AddBias(backend::Rows y, int64_t n,
               const backend::Weight& bias) override;
  void AddScaled(backend::Tensor x, int64_t n, const backend::Weight& scale,
                 backend::Rows y) override;
  void Gelu(backend::Tensor x, int64_t n, backend::GeluKind kind) override;
  void EmbedBlend(const backend::Weight& table, Span<const int32_t> index,
                  Span<const float> weights, int64_t taps,
                  backend::Tensor out) override;
  void Rope(backend::Heads x, int64_t n, int64_t head_dim, int64_t rope_dims,
            backend::Tensor table, int64_t table_first, backend::Rows out,
            bool normal_pairs = false) override;
  void FullAttention(backend::Heads q, backend::Heads k, backend::Heads v,
                     int64_t n, const backend::AttentionShape& shape,
                     backend::Tensor out) override;

  // Feature::kQwen4 (ARCHITECTURE 4.10.1).
  void CopyColumns(backend::Tensor src, int64_t n, int64_t first_col,
                   backend::Tensor dst) override;
  void HcNorm(backend::Tensor x, int64_t n, int64_t hc, backend::Norm norm,
              backend::Tensor out) override;
  void HcLowRank(backend::Tensor v, int64_t n, int64_t hc, backend::Tensor lo,
                 backend::Tensor weights) override;
  void HcMixMean(backend::Tensor xn, backend::Tensor gate, int64_t n,
                 int64_t hc, backend::Tensor out) override;
  void HcCombine(backend::Tensor res, backend::Tensor block,
                 backend::Tensor weights, int64_t n, int64_t hc) override;
  void PleGate(backend::Tensor key, backend::Tensor query,
               backend::Tensor value, int64_t n, int64_t hc,
               backend::Tensor out) override;
  void DilatedConvSiluAdd(backend::Tensor x, int64_t n,
                          const backend::Weight& kernel, int64_t dilation,
                          backend::Tensor state, backend::Tensor add,
                          backend::Tensor out) override;
  void SigmoidGatedRmsNorm(backend::Tensor x, int64_t n, backend::Norm norm,
                           int64_t head_dim, backend::Tensor z) override;
  void MoeSoftmaxFfn(backend::Tensor x, int64_t n,
                     const backend::Weight& router, const backend::Weight& gate,
                     const backend::Weight& up, const backend::Weight& down,
                     int64_t used, backend::Output mode,
                     backend::Rows out) override;
  void SetMoeDebugHook(const backend::MoeDebugHook* hook) override {
    moe_debug_hook_ = hook;
  }
  void ScaleRowsBySigmoid(backend::Tensor y, int64_t n,
                          backend::Tensor s) override;
  void IndexerPool(backend::Tensor raw, int64_t first_block, int64_t blocks,
                   int64_t ratio, backend::Norm norm, int64_t rope_dims,
                   backend::Tensor table, backend::Tensor pooled) override;
  void QsaAttention(backend::Tensor q, int64_t n, backend::Tensor keys,
                    backend::Tensor values, const backend::AttentionShape& shape,
                    int32_t first_position, backend::Tensor index_q,
                    backend::Tensor pooled, const backend::QsaShape& qsa,
                    backend::Tensor out) override;

  // Feature::kInkling (ARCHITECTURE 5.3.8).
  void MoeFfn(backend::Tensor x, int64_t n, backend::Norm norm,
              const backend::Weight& router, const backend::Weight& probs_bias,
              const backend::Weight& gate_up,
              const backend::Weight& gate_up_scale, const backend::Weight& down,
              const backend::Weight& down_scale,
              const backend::MoeShape& shape, backend::Output mode,
              backend::Rows out) override;
  void DepthMix(backend::Tensor stack, int64_t blocks, int64_t stack_stride,
                backend::Tensor cur, int64_t n, const backend::Weight& query,
                float eps, backend::Tensor out, int64_t out_stride) override;
  void ShortConv(backend::Tensor x, int64_t n, const backend::Weight& kernel,
                 backend::Tensor dyn, int64_t head_size, backend::Tensor state,
                 backend::Tensor residual, backend::Rows out) override;
  void ClipQKV(backend::Tensor q, backend::Tensor r, backend::Tensor k,
               backend::Tensor v, int64_t n, const backend::Weight& q_clip,
               const backend::Weight& r_clip, const backend::ClipShape& shape,
               int32_t first_position, backend::Tensor keys,
               backend::Tensor values) override;
  void RelAttention(backend::Tensor q, backend::Tensor r,
                    backend::Tensor sinks, int64_t n, backend::Tensor keys,
                    backend::Tensor values, const backend::Weight& rel_bias,
                    const backend::RelAttentionShape& shape,
                    int32_t first_position, backend::Tensor out) override;
  void LoopControl(backend::Rows x, backend::Rows m, int64_t n,
                   const backend::Weight& down, const backend::Weight& gain,
                   const backend::Weight& forget, float eps,
                   backend::Rows out) override;
  void Softcap(backend::Tensor x, int64_t count, float cap) override;
  void Clamp(backend::Tensor x, int64_t count, float lo, float hi) override;
  void Copy2D(backend::Tensor src, int64_t src_stride, int64_t src_offset,
              backend::Tensor dst, int64_t dst_stride, int64_t dst_offset,
              int64_t rows, int64_t cols) override;
  void ElemBinary(backend::Tensor a, int64_t a_offset, backend::Tensor b,
                  int64_t b_offset, int64_t count, uint32_t op,
                  float scale_a = 1.0f, float scale_b = 1.0f,
                  int64_t b_wrap = 0) override;

 private:
  struct MmapDeleter {
    size_t bytes = 0;
    void operator()(uint8_t* p) const;
  };
  struct AlignedDeleter {
    void operator()(uint8_t* p) const;
  };
  struct Buffer {
    std::unique_ptr<uint8_t[]> heap;
    std::unique_ptr<uint8_t, MmapDeleter> mmap;
    uint64_t bytes = 0;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t row_bytes = 0;
    KvFormat format = KvFormat::kFp32;
    [[nodiscard]] uint8_t* data() { return heap ? heap.get() : mmap.get(); }
    [[nodiscard]] const uint8_t* data() const {
      return heap ? heap.get() : mmap.get();
    }
  };

  void FreeBuffers();
  [[nodiscard]] int64_t RowBytesFor(int64_t cols, KvFormat fmt) const;
  [[nodiscard]] const uint8_t* WeightPtr(const backend::Weight& w) const;
  [[nodiscard]] const float* F32Weight(const backend::Weight& w) const;
  [[nodiscard]] float* F32Data(backend::Tensor t) {
    return reinterpret_cast<float*>(buffers_[t.id].data());
  }
  [[nodiscard]] const float* F32Data(backend::Tensor t) const {
    return reinterpret_cast<const float*>(buffers_[t.id].data());
  }
  [[nodiscard]] const float* NormalizedRows(backend::Tensor x, int64_t first,
                                            int64_t n, backend::Norm norm);
  void LoadKvRow(const Buffer& src, int64_t row, int64_t kv_head, int64_t d,
                 float* dst) const;
  void StoreKvRow(Buffer& dst, int64_t row, const float* src, int64_t cols);
  void RecordProfile(const char* kernel, uint32_t type, int64_t rows,
                     int64_t cols, int64_t n, ProfileKind kind, double us,
                     double flops, double bytes);

  [[nodiscard]] const void* FindRepacked(uint32_t tensor_index) const;
  void PrepareRepackedWeights();
  void FreeRepacked();

  void MatmulDispatch(const backend::Weight& w, const float* input, int64_t n,
                      float* y, int64_t y_stride, backend::Output mode,
                      const char* op_tag, bool input_quantized = false);
  void GemmRepacked(const backend::Weight& w, const void* strips, int64_t n,
                    float* y, int64_t y_stride, bool add);
  void QuantizeInputFor(uint32_t type, const float* input, int64_t n,
                        int64_t cols);

  const gguf::File* file_ = nullptr;
  Bytes data_;
  CpuFacts facts_{};
  KvFormat kv_format_ = KvFormat::kFp16;
  bool gdn_fp16_ = false;
  uint64_t avail_ram_before_repack_ = 0;
  CpuPool pool_;
  CpuPmu pmu_;

  std::vector<Buffer> buffers_;  // slot 0 reserved (invalid tensor)
  struct RepackedWeight {
    std::unique_ptr<uint8_t, AlignedDeleter> ptr;
    uint64_t bytes = 0;
    uint32_t type = 0;
    int64_t rows = 0;
    int64_t cols = 0;
  };
  std::vector<RepackedWeight> repacked_;  // indexed by GGUF tensor index
  std::vector<float> norm_scratch_;
  std::vector<float> gate_up_scratch_;
#if defined(__aarch64__)
  std::vector<arm64::BlockQ8K> q8k_scratch_;  // BlockQ8K array on ARM64
  std::vector<arm64::PanelQ8K> q8k_packed_;   // PanelQ8K tiles [tile][block][p]
#endif
  std::vector<uint8_t> q8_0_scratch_;  // Q8_0 array on ARM64
  std::vector<float> moe_probs_, moe_g_, moe_u_, moe_y_;
  std::vector<uint8_t> moe_chosen_;
  std::vector<float> dilated_w_, dilated_win_;
  std::vector<float> ctrl_cat_, ctrl_g_, ctrl_gv_, ctrl_fv_;
  // Per-thread scratch to avoid heap allocations inside ParallelFor.
  std::vector<std::vector<float>> thread_row_;
  std::vector<std::vector<float>> thread_scores_;
  std::vector<std::vector<float>> thread_kv_tmp_;
  std::vector<AttentionScratch> attention_scratch_;

  // Profiling & roofline state.
  bool profiling_ = false;
  double profile_wall_us_ = 0.0;
  std::map<ProfileKey, ProfileTotals> profile_;
  std::string roofline_csv_;
  std::vector<std::pair<double, double>> roof_read_curve_;  // (bytes, us)
  double roof_peak_ops_per_us_ = 0.0;
  double roof_barrier_us_ = 0.0;
  PmuSample last_pmu_{};
  const backend::MoeDebugHook* moe_debug_hook_ = nullptr;
};

}  // namespace odana::cpu
