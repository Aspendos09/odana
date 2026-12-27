// Vulkan 1.1+ Compute backend for local GPUs (AMD, NVIDIA, Intel, Pi 5 v3dv,
// and Lavapipe CPU for GPU-free tests). Docs: docs/ARCHITECTURE.md section 5.3.
//
// Modern C++20 design:
//   - Move-only RAII types (ScopedDynLib, VkBufferAlloc, VkPipelineObj) own
//     every OS/Vulkan handle; each backend owns its function table (VkFns) — no
//     manual teardown loops or raw void* members.
//   - Zero heap allocations during inference: fixed std::array buffers on the
//     stack for Vulkan queries/descriptors, std::span for buffer views,
//     std::optional for fallible creation.
//   - ReBAR / AMD SAM (RESEARCH.md section 10): when DEVICE_LOCAL |
//     HOST_VISIBLE | HOST_COHERENT exceeds 256 MiB, weights upload directly via
//     memcpy with no staging buffer; otherwise DEVICE_LOCAL + staging is used.
//   - Single-submit batched command buffer: 1 vkQueueSubmit per token.
//
// Extending: a new quant format is a .comp shader in native/vulkan/shaders/,
// an entry in build.zig's vk_shaders table, and a PipelineSpec in
// vk_backend.cpp.

#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>

#include "backend/backend.h"
#include "gguf/gguf.h"
#include "vulkan/vk_device_profile.h"
#include "vulkan/vk_fns.h"
#include "vulkan/vk_perfdb.h"
#include "vulkan/vk_shader_jit.h"

namespace odana::vulkan {

/// Where VkBackend::Init puts a weight tensor (ARCHITECTURE 4.10.1
/// decision 1): device-local memory; host-visible system memory the GPU
/// reads over PCIe (MoE experts that do not fit in VRAM; same kernels); or
/// nowhere (tensors the model never runs, e.g. an MTP block).
enum class WeightPlace : uint8_t { kDevice, kHost, kSkip };
/// Chooses the places given the free VRAM bytes (VkBackend::Init).
using PlaceWeights = std::function<std::vector<WeightPlace>(int64_t)>;

/// Move-only RAII owner for a dynamically loaded shared library (dlopen /
/// LoadLibraryA) so Vulkan needs no link-time vendor SDK.
class ScopedDynLib {
 public:
  ScopedDynLib() = default;
  ScopedDynLib(const ScopedDynLib&) = delete;
  ScopedDynLib& operator=(const ScopedDynLib&) = delete;
  ScopedDynLib(ScopedDynLib&& other) noexcept
      : handle_(std::exchange(other.handle_, 0)) {}
  ScopedDynLib& operator=(ScopedDynLib&& other) noexcept {
    if (this != &other) {
      Reset();
      handle_ = std::exchange(other.handle_, 0);
    }
    return *this;
  }
  ~ScopedDynLib() { Reset(); }

  [[nodiscard]] bool Open(const char* name);
  [[nodiscard]] uintptr_t Symbol(const char* name) const;
  void Reset();

 private:
  uintptr_t handle_ = 0;
};

/// Move-only RAII owner for a Vulkan storage/transfer buffer + its device
/// memory and optional persistent host mapping.
class VkBufferAlloc {
 public:
  VkBufferAlloc() = default;
  /// fns: the table of the backend that created the buffer (must outlive it).
  VkBufferAlloc(const VkFns* fns, VkDevice device, VkBuffer handle,
                VkDeviceMemory memory, VkDeviceSize size,
                std::span<std::byte> mapped = {})
      : fns_(fns),
        device_(device),
        handle_(handle),
        memory_(memory),
        size_(size),
        mapped_(mapped) {}
  VkBufferAlloc(const VkBufferAlloc&) = delete;
  VkBufferAlloc& operator=(const VkBufferAlloc&) = delete;
  VkBufferAlloc(VkBufferAlloc&& other) noexcept
      : fns_(std::exchange(other.fns_, nullptr)),
        device_(std::exchange(other.device_, VK_NULL_HANDLE)),
        handle_(std::exchange(other.handle_, VK_NULL_HANDLE)),
        memory_(std::exchange(other.memory_, VK_NULL_HANDLE)),
        size_(std::exchange(other.size_, 0)),
        mapped_(std::exchange(other.mapped_, std::span<std::byte>{})) {}
  VkBufferAlloc& operator=(VkBufferAlloc&& other) noexcept {
    if (this != &other) {
      Reset();
      fns_ = std::exchange(other.fns_, nullptr);
      device_ = std::exchange(other.device_, VK_NULL_HANDLE);
      handle_ = std::exchange(other.handle_, VK_NULL_HANDLE);
      memory_ = std::exchange(other.memory_, VK_NULL_HANDLE);
      size_ = std::exchange(other.size_, 0);
      mapped_ = std::exchange(other.mapped_, std::span<std::byte>{});
    }
    return *this;
  }
  ~VkBufferAlloc() { Reset(); }

  void Unmap();
  void Reset();

  [[nodiscard]] VkBuffer handle() const { return handle_; }
  [[nodiscard]] VkDeviceSize size() const { return size_; }
  [[nodiscard]] std::span<std::byte> mapped() const { return mapped_; }

 private:
  const VkFns* fns_ = nullptr;
  VkDevice device_ = VK_NULL_HANDLE;
  VkBuffer handle_ = VK_NULL_HANDLE;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
  VkDeviceSize size_ = 0;
  std::span<std::byte> mapped_{};
};

/// Move-only RAII owner for a Vulkan compute pipeline and its layouts.
class VkPipelineObj {
 public:
  VkPipelineObj() = default;
  /// fns: the table of the backend that created the pipeline.
  VkPipelineObj(const VkFns* fns, VkDevice device,
                VkDescriptorSetLayout set_layout, VkPipelineLayout layout,
                VkPipeline handle)
      : fns_(fns),
        device_(device),
        set_layout_(set_layout),
        layout_(layout),
        handle_(handle) {}
  VkPipelineObj(const VkPipelineObj&) = delete;
  VkPipelineObj& operator=(const VkPipelineObj&) = delete;
  VkPipelineObj(VkPipelineObj&& other) noexcept
      : fns_(std::exchange(other.fns_, nullptr)),
        device_(std::exchange(other.device_, VK_NULL_HANDLE)),
        set_layout_(std::exchange(other.set_layout_, VK_NULL_HANDLE)),
        layout_(std::exchange(other.layout_, VK_NULL_HANDLE)),
        handle_(std::exchange(other.handle_, VK_NULL_HANDLE)) {}
  VkPipelineObj& operator=(VkPipelineObj&& other) noexcept {
    if (this != &other) {
      Reset();
      fns_ = std::exchange(other.fns_, nullptr);
      device_ = std::exchange(other.device_, VK_NULL_HANDLE);
      set_layout_ = std::exchange(other.set_layout_, VK_NULL_HANDLE);
      layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
      handle_ = std::exchange(other.handle_, VK_NULL_HANDLE);
    }
    return *this;
  }
  ~VkPipelineObj() { Reset(); }

  void Reset();

  [[nodiscard]] VkDescriptorSetLayout set_layout() const { return set_layout_; }
  [[nodiscard]] VkPipelineLayout layout() const { return layout_; }
  [[nodiscard]] VkPipeline handle() const { return handle_; }

 private:
  const VkFns* fns_ = nullptr;
  VkDevice device_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipeline handle_ = VK_NULL_HANDLE;
};

class VkBackend final : public backend::Backend {
 public:
  VkBackend() = default;
  VkBackend(const VkBackend&) = delete;
  VkBackend& operator=(const VkBackend&) = delete;
  ~VkBackend();

  /// Initializes Vulkan, selects the device (ODANA_VK_DEVICE=cpu forces
  /// Lavapipe/CPU; otherwise prefers discrete GPU), compiles pipelines, and
  /// uploads the model weights from `file`/`tensor_data`. place_weights:
  /// called once the device exists with its free VRAM bytes; returns one
  /// place per tensor of file (empty: all kDevice), chosen by the caller,
  /// which knows the model (ARCHITECTURE 4.10.1 decision 1). F16 weights are
  /// widened to F32 on upload. Returns "" on success, else an error message.
  [[nodiscard]] std::string Init(const gguf::File& file, Bytes tensor_data,
                                 bool fast_math = false,
                                 const PlaceWeights& place_weights = {});
  /// Bytes of VRAM free for this process now (VK_EXT_memory_budget when the
  /// device has it).
  [[nodiscard]] int64_t FreeDeviceBytes() const;
  /// Before Init: whether --fast keeps KV caches in Q8 while ODANA_KV_Q8 is
  /// unset (the engine turns it on for Qwen4, RESEARCH 36).
  void SetKvQ8Default(bool on) { kv_q8_default_ = on; }
  /// Hybrid VRAM + Host RAM KV cache limits (ARCHITECTURE 4.10.1):
  /// kv_gpu_layers >= 0 keeps the first N KV layer pairs in VRAM and spills
  /// the rest to host-visible coherent RAM; budget >= 0 spills automatically
  /// once cumulative KV bytes exceed the budget.
  void SetKvGpuLayers(int32_t layers) { kv_gpu_layers_ = layers; }
  void SetKvVramBudget(int64_t bytes) { kv_vram_budget_ = bytes; }
  [[nodiscard]] int64_t kv_host_bytes() const { return kv_host_bytes_; }
  [[nodiscard]] bool kv_q8() const { return kv_q8_; }
  /// Compiles (or reuses from cache) a runtime-specialized GLSL compute shader
  /// via ShaderJit (RAM-only /dev/shm compilation, ARCHITECTURE 18.2).
  [[nodiscard]] VkPipelineObj* GetOrJitPipeline(
      const ShaderJitKey& key, uint32_t binding_count, uint32_t push_bytes,
      uint32_t subgroup_size = 0, uint32_t min_subgroup = 1,
      std::span<const uint32_t> spec = {});
  /// Runs fused_pointwise.comp compiled on demand via ShaderJit on host spans.
  [[nodiscard]] bool RunJitFusedPointwise(
      uint32_t flags, std::span<float> inout, std::span<const float> bias,
      std::span<const float> residual, float scale, float softcap,
      uint64_t* out_compiles = nullptr);
  [[nodiscard]] const ShaderJitStats& jit_stats() const {
    return shader_jit_.stats();
  }

  [[nodiscard]] const std::string& device_name() const { return device_name_; }
  [[nodiscard]] const std::string& driver_version() const {
    return driver_version_;
  }
  [[nodiscard]] const DeviceFacts& facts() const { return facts_; }
  [[nodiscard]] const Tuning& tuning() const { return tuning_; }
  [[nodiscard]] bool is_cpu_device() const { return is_cpu_device_; }
  /// Public wrapper around the measured size-aware ceiling (ARCHITECTURE 16.4).
  [[nodiscard]] double CeilingUs(double bytes, double flops) const {
    return RoofTimeUs(bytes, flops);
  }
  /// Model-free initialization for --bench-ops / --tune-ops (no GGUF needed).
  [[nodiscard]] std::string InitSynthetic(bool fast_math = false);
  /// Rebuilds compute pipelines with a new Tuning and fast_math flag.
  [[nodiscard]] bool ReconfigureTuning(const Tuning& t, bool fast_math);
  /// Overrides the active PerfDb during autotuner candidate evaluation.
  void SetPerfDbOverride(const PerfDb* db) { perf_db_override_ = db; }
  /// Uploads a synthetic weight tensor (for model-free benchmarks/tuning).
  [[nodiscard]] std::optional<backend::Weight> AddSyntheticWeight(
      uint32_t ggml_type, int64_t rows, int64_t cols,
      std::span<const std::byte> data);
  /// Clears all uploaded synthetic weights/tensors and resets profiling state.
  void ClearSyntheticState();
  /// Sum of recorded GPU timestamp microseconds in the current profile map.
  [[nodiscard]] double LastKernelTimeUs() const;
  /// Submits any pending commands and waits for the GPU to become idle.
  void SyncDevice() { Flush(); }
  /// Runs a simple RMSNorm dispatch for primitive benchmarking.
  void BenchRmsNorm(backend::Tensor x, int64_t n, backend::Norm norm,
                    backend::Tensor out);
  /// One line: GPU family, subgroup sizes, features and the tuning in use
  /// (ARCHITECTURE 5.3.11).
  [[nodiscard]] std::string device_profile() const {
    return DescribeProfile(facts_, tuning_);
  }
  [[nodiscard]] bool rebar_active() const { return rebar_active_; }
  [[nodiscard]] bool fast_math() const { return fast_math_; }
  /// Per-dispatch GPU timing (vkCmdWriteTimestamp), aggregated by kernel
  /// and shape (ARCHITECTURE 5.3.1). Off by default: it adds two timestamps
  /// per dispatch.
  void EnableProfiling(bool enable);
  void ResetProfile();
  /// Human-readable table per kernel and shape, times divided by `steps`.
  void PrintProfile(int steps) const;
  /// The aggregated profile as CSV with a header line:
  /// kernel,kind,rows,cols,n,calls,us,flops,bytes (us, flops, bytes summed
  /// over calls; kind is matmul, attention, norm or other).
  [[nodiscard]] std::string ProfileCsv() const;
  /// GPU span of the profiled work in microseconds: per submitted command
  /// buffer, last end stamp minus first begin stamp, summed. With the
  /// isolated profile (a barrier before every begin stamp, ARCHITECTURE
  /// 16.4) the kernel times add up to at most this.
  [[nodiscard]] double profile_wall_us() const { return profile_wall_us_; }
  /// The profile against this device's ceilings (ARCHITECTURE 16.4) as CSV:
  /// the ProfileCsv columns plus roof_us (calls x the time the per-call bytes
  /// take at the size-aware read ceiling, or the per-call FLOPs at the best
  /// compute peak, whichever is longer), lost_us = us - roof_us and
  /// efficiency = roof_us / us; rows sorted by lost_us, largest first.
  /// Measures the ceilings first if needed, keeping the profile.
  [[nodiscard]] std::string LostCsv();
  /// The LostCsv rows as a table on stderr, times divided by `steps`, with
  /// the step's total and ceiling time.
  void PrintLost(int steps);
  /// Measured ceilings of this device (ARCHITECTURE 5.3.3) as CSV with a
  /// header line: kernel,unit,work,us,rate,ok. Rows: roof_read (byte),
  /// roof_read_size (byte, one row per size of the size-aware read curve,
  /// each run on a region not read before),
  /// roof_fp32 (flop), roof_fp16 (flop, only with FP16), roof_mix (flop: FP16
  /// products summed in FP32, only with FP16), roof_int8 (op, only
  /// with DP4A); us is the fastest of 5 runs, rate = work / us / 1e3 (G/s),
  /// ok = 1 when the kernel's checksum matched. Computed once, then cached;
  /// clears the kernel profile. Empty when the device has no timestamps.
  [[nodiscard]] std::string RooflineCsv();

  [[nodiscard]] backend::Tensor Allocate(int64_t rows, int64_t cols) override;
  /// FP16 cache in --fast (half_kv from the start), else Allocate.
  [[nodiscard]] backend::Tensor AllocateKv(int64_t rows, int64_t cols) override;
  [[nodiscard]] backend::Tensor AllocateKv(int64_t rows, int64_t cols,
                                           backend::KvSlotSpec spec) override;
  /// Device bytes of all tensors (activations, caches; not weights).
  [[nodiscard]] int64_t tensor_bytes() const { return tensor_bytes_; }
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
  void QkvNormRope(const backend::Weight& wq, const backend::Weight& wk,
                   const backend::Weight& wv, backend::Tensor x, int64_t n,
                   backend::Norm input_norm, backend::Norm q_norm,
                   backend::Norm k_norm, int64_t head_dim,
                   backend::Tensor table, int32_t first_position,
                   backend::Tensor q, backend::Tensor k_scratch,
                   backend::Tensor keys, backend::Tensor values) override;

  // Feature::kRecurrent (Qwen3.5, ARCHITECTURE 5.3.6): exact and --fast (Q5_K,
  // Q8_0 and the recurrent operations stay FP32; KV stays FP32).
  [[nodiscard]] bool Supports(backend::Feature feature) const override {
    return feature == backend::Feature::kRecurrent ||
           feature == backend::Feature::kInkling ||
           feature == backend::Feature::kDeviceTokens ||
           feature == backend::Feature::kVision ||
           feature == backend::Feature::kQwen4;
  }

  // Feature::kDeviceTokens: chained greedy decode (ARCHITECTURE 5.3.10).
  void ArgmaxToDevice(backend::Tensor t, int64_t row) override;
  [[nodiscard]] bool CanEmbedFromDevice(uint32_t type) const override;
  void EmbedFromDevice(const backend::Weight& w, backend::Tensor out) override;
  [[nodiscard]] backend::StepTicket SubmitStep() override;
  [[nodiscard]] int32_t WaitToken(backend::StepTicket ticket) override;
  /// Host waits on submitted work since the last reset (Flush with work in
  /// flight, WaitToken on a step not yet reclaimed), and how many WaitToken
  /// calls found a later step already submitted (chained decode overlaps).
  struct HostWaits {
    int64_t waits = 0;
    int64_t overlapped = 0;
  };
  [[nodiscard]] HostWaits host_waits() const { return host_waits_; }
  void ResetHostWaits() { host_waits_ = {}; }
  void HeadNormRope(backend::Heads x, int64_t n, backend::Norm norm,
                    int64_t head_dim, int64_t rope_dims, backend::Tensor table,
                    int32_t first_position, backend::Rows out) override;
  /// One head_norm_rope_kv dispatch: FP16 cache in --fast (head_norm_rope_kv16,
  /// read by the FP16 attention kernels), FP32 in exact (ARCHITECTURE 5.3.6).
  void HeadNormRopeQKV(backend::Heads q, backend::Norm q_norm,
                       backend::Rows q_out, backend::Heads k,
                       backend::Norm k_norm, backend::Rows k_out,
                       backend::Tensor v, backend::Rows v_out, int64_t n,
                       int64_t head_dim, int64_t rope_dims,
                       backend::Tensor table, int32_t first_position) override;
  void RmsNormRows(backend::Tensor x, int64_t n, backend::Norm norm,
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
  void RelAttention(backend::Tensor q, backend::Tensor r, backend::Tensor sinks,
                    int64_t n, backend::Tensor keys, backend::Tensor values,
                    const backend::Weight& rel_bias,
                    const backend::RelAttentionShape& shape,
                    int32_t first_position, backend::Tensor out) override;
  using ControlJob = backend::Backend::ControlJob;
  /// One loop_ctrl down and one apply dispatch for up to three controllers
  /// that share x, m and out tensors (ARCHITECTURE 5.3.8); others one by one.
  void LoopControlMany(Span<const ControlJob> jobs, int64_t n,
                       float eps) override;
  void LoopControl(backend::Rows x, backend::Rows m, int64_t n,
                   const backend::Weight& down, const backend::Weight& gain,
                   const backend::Weight& forget, float eps,
                   backend::Rows out) override;
  void Softcap(backend::Tensor x, int64_t count, float cap) override;
  void Clamp(backend::Tensor x, int64_t count, float lo, float hi) override;
  void Copy2D(backend::Tensor src, int64_t src_stride, int64_t src_offset,
              backend::Tensor dst, int64_t dst_stride, int64_t dst_offset,
              int64_t rows, int64_t cols) override;
  void WriteKv(backend::Tensor k, backend::Tensor v, int64_t n,
               int64_t head_dim, int32_t first_position, backend::Tensor keys,
               backend::Tensor values) override;
  void ElemBinary(backend::Tensor a, int64_t a_offset, backend::Tensor b,
                  int64_t b_offset, int64_t count, uint32_t op,
                  float scale_a = 1.0f, float scale_b = 1.0f,
                  int64_t b_wrap = 0) override;

  // Feature::kVision (ARCHITECTURE 4.8). EmbedBlend runs on the host from
  // the mapped F32 table and uploads the rows, as Embed does.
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
  void HadamardTransform(backend::Tensor x, int64_t n, int64_t block_size,
                         const backend::Weight* signs,
                         backend::Tensor out) override;
  /// FP32 tensors only (not an FP16 KV cache).
  void CopyRows(backend::Tensor src, int64_t n, backend::Rows dst) override;
  void CopyRowRange(backend::Rows src, int64_t n, backend::Rows dst) override;
  void MoeFfn(backend::Tensor x, int64_t n, backend::Norm norm,
              const backend::Weight& router, const backend::Weight& probs_bias,
              const backend::Weight& gate_up,
              const backend::Weight& gate_up_scale, const backend::Weight& down,
              const backend::Weight& down_scale, const backend::MoeShape& shape,
              backend::Output mode, backend::Rows out) override;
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

  // Feature::kQwen4 (ARCHITECTURE 4.10.1; vk_qwen4.cpp).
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
  void SetMoeDebugHook(const backend::MoeDebugHook* hook) override {
    moe_debug_hook_ = hook;
  }

 private:
  /// One decode row of QsaAttention: gathers the selected rows (qsa_select
  /// already ran) into contiguous scratch caches and runs the dense decode
  /// attention over them. max_positions: Positions row stride.
  void QsaDecodeAttention(backend::Tensor q, backend::Tensor keys,
                          backend::Tensor values,
                          const backend::AttentionShape& shape,
                          int32_t first_position, const backend::QsaShape& qsa,
                          int64_t max_positions, backend::Tensor out);
  /// One qwen4_rows.comp dispatch over `elements` outputs; pc: the shader's
  /// push constants {n, a, b, c, d}; written: the tensor whose version
  /// moves.
  void DispatchQwen4Rows(const VkPipelineObj& p, const char* name,
                         backend::Tensor a, backend::Tensor b,
                         backend::Tensor c, std::array<uint32_t, 5> pc,
                         int64_t elements, backend::Tensor written);
  /// Selected experts' gate or up projection (MOE_PROJ) into moe_h_.
  void DispatchMoeProj(const backend::Weight& w, int64_t experts,
                       VkBuffer x_buf, uint32_t x_first, int64_t n,
                       int64_t used, bool up);
  struct TensorRecord {
    enum class KvFormat : uint8_t { kF32, kF16, kQ8, kTurbo4, kTurboD4 };
    int64_t rows = 0;
    int64_t cols = 0;
    VkBufferAlloc buf{};
    uint64_t version = 0;
    // Rows hold FP32, packed FP16, Q8_0 (144 B/128), or TurboQuant 4-bit (68 B/128).
    KvFormat kv_fmt = KvFormat::kF32;
  };

  struct WeightRecord {
    uint32_t type = 0;
    int64_t cols = 0;
    int64_t rows = 0;
    VkBufferAlloc buf{};
  };

  struct NormCache {
    uint32_t x_id = 0;
    uint64_t x_version = 0;
    int64_t x_first = 0;
    int64_t n = 0;
    uint32_t norm_index = 0;
    float eps = 0.0f;
    bool valid = false;
  };

  struct InputBinding {
    VkBuffer buffer = VK_NULL_HANDLE;
    uint32_t x_first = 0;
  };

  [[nodiscard]] bool LoadLoader();
  [[nodiscard]] bool CreateDevice();
  [[nodiscard]] bool CreatePipelines();
  [[nodiscard]] bool CreateMoeDecPipelines();
  /// --fast decode MoE through moe_dec.comp (DP4A, ARCHITECTURE 5.3.9) is
  /// available for these expert types and widths.
  [[nodiscard]] bool UseMoeDec(int gate_slot, int down_slot, int64_t cols,
                               int64_t ff, int64_t used) const;
  /// Steps 3-4 of MoeFfn for decode: X and H to Q8_1, moe_dec gate_up, down.
  void MoeDecode(const InputBinding& in, int64_t n,
                 const backend::Weight& gate_up,
                 const backend::Weight& gate_up_scale,
                 const backend::Weight& down, const backend::Weight& down_scale,
                 const backend::MoeShape& shape, backend::Output mode,
                 backend::Rows out, int gate_slot, int down_slot);
  /// Prompt form of MoeSoftmaxFfn steps 3-4 (n >= kMoeGemmMinTokens): entries
  /// sorted by expert (moe_sort), tiled GEMMs for gate, up and down
  /// (moe_mm.comp MOE_MM_PROJ / MOE_MM_DOWN), weighted slot sum
  /// (moe_combine). Ids and weights are routed already.
  void MoeSplitPrompt(const InputBinding& in, int64_t n,
                      const backend::Weight& gate, const backend::Weight& up,
                      const backend::Weight& down, int64_t experts,
                      int64_t used, backend::Output mode, backend::Rows out,
                      bool use_f16);
  ///First memory type in type_bits with all `want` flags and none of
  /// `avoid`; UINT32_MAX when none.
  [[nodiscard]] uint32_t FindMemoryType(uint32_t type_bits,
                                        VkMemoryPropertyFlags want,
                                        VkMemoryPropertyFlags avoid = 0) const;
  /// avoid_device_local: host memory only, never the ReBAR window (whose
  /// types are also HOST_VISIBLE): WeightPlace::kHost must not take VRAM.
  [[nodiscard]] std::optional<VkBufferAlloc> CreateBuffer(
      VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
      bool map_memory, bool avoid_device_local = false);
  [[nodiscard]] std::optional<VkBufferAlloc> UploadBytes(
      std::span<const std::byte> src);
  /// src in a new host-visible, non-device-local buffer (WeightPlace::kHost).
  [[nodiscard]] std::optional<VkBufferAlloc> UploadBytesHost(
      std::span<const std::byte> src);
  bool EnsureStaging(VkDeviceSize size);
  /// Grows readback_ (device -> host copies: Read, ReadRows, ReadBytes) to at
  /// least size bytes. Prefers HOST_CACHED memory: the CPU reads uncached
  /// (write-combined) memory at ~170 MB/s on the RX 6700 XT, which made one
  /// logits row of Inkling 2 Mini cost 4.7 ms per token (RESEARCH 30).
  void EnsureReadback(VkDeviceSize size);
  void EnsureScratchNorm(VkDeviceSize bytes);
  void EnsureAttnScratch(VkDeviceSize bytes);
  // MoeFfn for n >= kMoeGemmMinTokens: moe_sort, moe_mm gate_up and down,
  // moe_combine (ARCHITECTURE 5.3.8). Ids and weights are routed already.
  void MoePrompt(const InputBinding& in, int64_t n,
                 const backend::Weight& gate_up,
                 const backend::Weight& gate_up_scale,
                 const backend::Weight& down, const backend::Weight& down_scale,
                 const backend::MoeShape& shape, backend::Output mode,
                 backend::Rows out, int gate_slot, int down_slot);
  // RelAttention for one token on FP16 ring caches: rel_attention_dec over
  // key slices, then attention_reduce_sink (ARCHITECTURE 5.3.8).
  void RelAttentionDecode(backend::Tensor q, backend::Tensor r,
                          backend::Tensor sinks, backend::Tensor keys,
                          backend::Tensor values,
                          const backend::Weight& rel_bias,
                          const backend::RelAttentionShape& shape,
                          int32_t first_position, backend::Tensor out);
  void EnsureGateScratch(VkDeviceSize bytes);
  void EnsureQ8Scratch(VkDeviceSize bytes);
  bool EnsureQ8Shadow(VkDeviceSize bytes);
  /// gate_up_q4k_dp4a block counters: `count` zeroed uints.
  [[nodiscard]] VkBuffer GateUpCounters(int64_t count);
  void EnsureVScratch(VkDeviceSize bytes);
  // barrier = false leaves the closing barrier to the caller (LinearMany
  // prepares both input forms, then waits once).
  [[nodiscard]] VkBuffer PrepareInputQ8(uint32_t x_id, int64_t x_first,
                                        int64_t n, backend::Norm norm,
                                        bool barrier = true);
  [[nodiscard]] VkBuffer QuantizeInputQ8(InputBinding in, int64_t cols,
                                         int64_t n);

  /// What a profiled dispatch is, for grouping and for TFLOPS / GB/s.
  enum class ProfileKind : uint8_t { kMatmul, kAttention, kNorm, kOther };

  /// One dispatch as the profiler sees it. flops: arithmetic of the
  /// operation as defined by its shapes (2 per multiply-add; padding and
  /// recomputation not counted); bytes: weights and activations it must read
  /// and write at least once.
  struct Stamp {
    const char* kernel = "";
    ProfileKind kind = ProfileKind::kOther;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t n = 0;
    double flops = 0;
    double bytes = 0;
  };

  /// Totals of one (kernel, kind, rows, cols, n) group.
  struct ProfileTotals {
    uint64_t calls = 0;
    double us = 0;
    double flops = 0;
    double bytes = 0;
  };
  using ProfileKey =
      std::tuple<std::string, ProfileKind, int64_t, int64_t, int64_t>;

  /// Stamp for a matrix product of `n` tokens with one weight.
  [[nodiscard]] Stamp MatmulStamp(const char* kernel, const backend::Weight& w,
                                  int64_t n) const;
  /// Stamp for normalization-like work over n rows of `cols` floats.
  [[nodiscard]] static Stamp RowsStamp(const char* kernel, ProfileKind kind,
                                       int64_t n, int64_t cols);
  /// Two products sharing one input (fused kernels): rows and work added.
  [[nodiscard]] static Stamp SumStamps(Stamp a, const Stamp& b);
  /// The fused Q, K (and V when with_v) product.
  [[nodiscard]] Stamp QkvStamp(const char* kernel, const backend::Weight& wq,
                               const backend::Weight& wk,
                               const backend::Weight& wv, bool with_v,
                               int64_t n) const;
  /// Causal attention of n query rows starting at first_position.
  [[nodiscard]] static Stamp AttentionStamp(
      const char* kernel, const backend::AttentionShape& shape, int64_t n,
      int32_t first_position, int64_t kv_cols, double kv_bytes_per_elem);

  void BeginCmd();
  /// Requests a compute-to-compute barrier after the dispatches recorded so
  /// far. With lazy barriers (ARCHITECTURE 5.3.12) it is only recorded when
  /// the next dispatch touches a buffer one of those dispatches touched
  /// (BindBuffers), or before any other command, submit or host read.
  void Barrier();
  /// Records the compute-to-compute barrier now and forgets the touched
  /// buffers (the body of the eager Barrier).
  void EmitBarrier();
  /// Records the requested barrier if one is pending.
  void EmitPendingBarrier() {
    if (barrier_pending_) EmitBarrier();
  }
  /// Barrier() plus the transfer stage: around buffer copies and fills.
  void TransferBarrier();
  void Flush();
  /// Ends and submits the current command buffer without waiting.
  void SubmitCurrent();
  /// Waits for command slot `slot`'s fence. A failed wait (device lost) is
  /// fatal with a message instead of a silent hang; a wait past
  /// kFenceReportNs prints once, so a stalled GPU shows up in the log.
  void WaitFence(int slot);
  /// Moves to the next ring slot, waiting for it first if still in flight.
  void NextCmdSlot();
  void ClearDescCache();
  void StampBegin(const Stamp& stamp);
  void StampEnd();
  [[nodiscard]] VkDescriptorSet BindBuffers(const VkPipelineObj& p,
                                            std::span<const VkBuffer> bufs);
  /// Builds a compute pipeline; `name` labels its statistics.
  /// `subgroup_size` (lanes, 0 = no preference) is the size the kernel is
  /// tuned for; `min_subgroup` the smallest size it is correct with (e.g. its
  /// subgroupClustered* cluster). PickSubgroup decides what to require; when
  /// no size the device offers is correct, no pipeline is built (nullopt,
  /// with a message), so the caller falls back or fails instead of running a
  /// wrong kernel (ARCHITECTURE 5.3.11). `spec` gives specialization
  /// constants 0 .. spec.size() - 1 (uint32 each; tuned tile / workgroup
  /// sizes, e.g. local_size_x_id = 0).
  [[nodiscard]] std::optional<VkPipelineObj> CreateComputePipeline(
      const char* name, std::span<const uint32_t> spv, uint32_t binding_count,
      uint32_t push_bytes, uint32_t subgroup_size = 0,
      uint32_t min_subgroup = 1, std::span<const uint32_t> spec = {});
  /// Subgroup size asked for by the kernels tuned for wave32 on RDNA2:
  /// tuning_.wave (TuningFor the device, ODANA_VK_TUNE / ODANA_VK_MMQ_SUBGROUP
  /// overrides; 0 = the driver's choice).
  uint32_t MmqSubgroupSize() const;
  /// Fills facts_ and tuning_ from the chosen device and the environment;
  /// false (tune_error_ set) for a malformed ODANA_VK_TUNE.
  /// tuning_ = TuningFor(facts_) plus ODANA_VK_MMQ_SUBGROUP and the
  /// ODANA_VK_TUNE overrides `tune`; false for a bad override.
  bool ApplyDeviceTuning(const char* tune);
  bool ReadDeviceProfile(bool is_cpu_dev);
  /// Runs one roofline kernel (a warm-up, then kRoofRepeats timed runs of
  /// `groups` workgroups) and returns its fastest GPU time in microseconds.
  /// GPU time (us, best of kRoofRepeats) of `count` one-workgroup
  /// dispatches of p in one command buffer, with a compute barrier after
  /// each when `barriers` (roofline roof_dispatch rows).
  double TimeDispatchChain(const char* name, const VkPipelineObj& p,
                           std::span<const VkBuffer> bufs,
                           std::span<const std::byte> push, uint32_t count,
                           bool barriers);
  /// `run_pushes`, when given, holds one push constant block per run (warm-up
  /// first), e.g. a different read offset per run.
  double TimeRoofKernel(
      const char* name, const VkPipelineObj& p, std::span<const VkBuffer> bufs,
      std::span<const std::byte> push, uint32_t groups,
      const std::vector<std::vector<std::byte>>* run_pushes = nullptr);
  /// Ceiling time in microseconds of one dispatch that reads `bytes` and
  /// computes `flops` (ARCHITECTURE 16.4): the longer of the read time from
  /// the measured size curve (linear between measured sizes, the smallest
  /// size's time below it, the largest size's rate above it) and flops at
  /// the best measured compute peak.
  [[nodiscard]] double RoofTimeUs(double bytes, double flops) const;
  /// Prints the driver's statistics (registers, LDS, occupancy) of a pipeline
  /// to stderr (VK_KHR_pipeline_executable_properties).
  void PrintPipelineStats(const char* name, VkPipeline pipeline) const;
  /// True when ODANA_VK_PIPELINE_ISA names this pipeline (with
  /// ODANA_VK_PIPELINE_STATS=1): its driver ISA is then captured and printed.
  [[nodiscard]] bool IsaWanted(const char* name) const;
  /// Prints the driver's internal representations (e.g. AMD GPU assembly) of
  /// one pipeline executable to stderr.
  void PrintPipelineIsa(const VkPipelineExecutableInfoKHR& exec) const;
  [[nodiscard]] InputBinding PrepareInput(uint32_t x_id, int64_t x_first,
                                          int64_t n, backend::Norm norm,
                                          bool barrier = true);
  void DispatchLinear(const backend::Weight& w, InputBinding in, int64_t n,
                      backend::Output mode, backend::Rows y, bool with_barrier,
                      VkBuffer q8_buf = VK_NULL_HANDLE,
                      VkBuffer dst_override = VK_NULL_HANDLE);
  /// Float-input matvec of an Inkling weight type (linear_iq.comp; slot from
  /// IqSlot): dst rows y_first .. y_first + n - 1 (+)= W x, one token per
  /// workgroup z, any n.
  // A 4-rows-per-workgroup DP4A matvec p (LinearPC, bindings W, Q8_1 X, Y)
  // over n tokens; X is quantized here unless q8_buf already holds it.
  void DispatchLinearDp4a(const backend::Weight& w, const VkPipelineObj& p,
                          const char* name, InputBinding in, int64_t n,
                          backend::Output mode, VkBuffer dst, uint32_t y_first,
                          bool with_barrier, VkBuffer q8_buf);
  void DispatchLinearIq(const backend::Weight& w, size_t slot, InputBinding in,
                        int64_t n, backend::Output mode, VkBuffer dst,
                        uint32_t y_first, bool with_barrier);
  /// t = a scratch tensor of at least rows x cols floats (reallocated when
  /// smaller; the old one is not freed).
  void EnsureScratch(backend::Tensor& t, int64_t rows, int64_t cols);
  /// One MoE-stage dispatch with its bindings, push constants and stamp,
  /// followed by a barrier.
  void DispatchMoe(const VkPipelineObj& p, std::span<const VkBuffer> bufs,
                   const void* pc, uint32_t pc_bytes, uint32_t gx, uint32_t gy,
                   uint32_t gz, const Stamp& stamp);
  /// Profile stamp of a MoE expert stage: the selected experts' bytes and
  /// flops for n tokens.
  [[nodiscard]] Stamp MoeStamp(const char* kernel, const backend::Weight& w,
                               const backend::MoeShape& shape, int64_t n) const;
  void DispatchMulMm(const backend::Weight& w, InputBinding in, int64_t n,
                     backend::Output mode, VkBuffer dst_buf, uint32_t y_first,
                     bool with_barrier, VkBuffer q8_buf = VK_NULL_HANDLE);
  // True when the --fast int8 MMQ GEMM applies to w for an n-token batch
  // (ARCHITECTURE 5.3.2): DP4A on, n >= kGemmMinTokens, whole Q4_K/Q6_K
  // super-blocks. DispatchMulMm uses it when given a Q8_1 input.
  bool UseMmq(const backend::Weight& w, int64_t n) const;
  /// True when --fast feeds w a Q8_1 input (DP4A matvec or int8 MMQ): DP4A
  /// on, whole super-blocks, a K-quant type with int8 kernels.
  [[nodiscard]] bool UsesQ8Input(const backend::Weight& w, int64_t n) const;
  /// True when the --fast prompt attention runs as attention_fa_f16
  /// (ARCHITECTURE 5.3.4): FP16 math, n > 1, head_dim 128, 64 % group == 0,
  /// and ODANA_VK_ATTN is not "serial".
  bool UseFlashAttention(const backend::AttentionShape& shape, int64_t n,
                         TensorRecord::KvFormat kv_fmt) const;
  /// True when one-token --fast decode attention runs as attention_dec_*
  /// (ARCHITECTURE 5.3.5): FP16 math, n == 1, head_dim 128, group <= 4,
  /// and ODANA_VK_ATTN is not "serial".
  bool UseDecodeAttention(const backend::AttentionShape& shape, int64_t n,
                          TensorRecord::KvFormat kv_fmt) const;
  /// Records attention_fa_{f16,kv8,turbo} over bufs = {Q, K, V, out}.
  void DispatchFlashAttention(std::span<const VkBuffer> bufs,
                              const backend::AttentionShape& shape, int64_t n,
                              int32_t first_position, int64_t kv_cols,
                              TensorRecord::KvFormat kv_fmt);
  /// Inkling FlashAttention-2 prompt path (rel_attention_fa_{f16,kv8,turbo}).
  void DispatchRelFlashAttention(backend::Tensor q, backend::Tensor r,
                                 backend::Tensor sinks, int64_t n,
                                 backend::Tensor keys, backend::Tensor values,
                                 const backend::Weight& rel_bias,
                                 const backend::RelAttentionShape& shape,
                                 int32_t first_position, backend::Tensor out,
                                 TensorRecord::KvFormat kv_fmt);
  /// In-place inverse Hadamard rotation on TurboQuant attention output.
  void DispatchTurboUnrotate(backend::Tensor out, int64_t n);
  /// Binds p with bufs and push constants pc, dispatches (gx, gy, gz) under a
  /// profile stamp, then a barrier; the Qwen3.5 operations' common tail.
  void DispatchSimple(const VkPipelineObj& p, std::span<const VkBuffer> bufs,
                      std::span<const std::byte> pc, const Stamp& stamp,
                      uint32_t gx, uint32_t gy, uint32_t gz,
                      bool with_barrier = true);
  /// HeadNormRope's recording; with_barrier = false leaves the closing
  /// barrier to the caller.
  void RecordHeadNormRope(backend::Heads x, int64_t n, backend::Norm norm,
                          int64_t head_dim, int64_t rope_dims,
                          backend::Tensor table, int32_t first_position,
                          backend::Rows out, bool with_barrier);
  void DispatchNormRope(backend::Tensor x, int64_t n, backend::Norm norm,
                        int64_t head_dim, backend::Tensor table,
                        int32_t first_position, backend::Rows out,
                        bool with_barrier);

  // Declaration order governs destruction order (reverse of declaration):
  // lib_ -> instance_ -> device_ -> pools/fence -> pipelines -> buffers.
  ScopedDynLib lib_{};
  // This backend's Vulkan functions (vk_fns.h); declared before every member
  // that holds handles, so it outlives their destructors.
  VkFns fns_{};
  VkInstance instance_ = VK_NULL_HANDLE;
  VkPhysicalDevice phys_ = VK_NULL_HANDLE;
  bool has_memory_budget_ = false;  // VK_EXT_memory_budget enabled
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t queue_family_ = 0;
  VkPhysicalDeviceMemoryProperties mem_props_{};
  std::string device_name_;
  bool rebar_active_ = false;
  bool fast_math_ = false;
  bool kv_q8_ = false;  // ODANA_KV_Q8=1 (or --kv-q8) with fast_math_
  bool kv_q8_default_ = false;  // SetKvQ8Default: used while ODANA_KV_Q8 is unset
  // ODANA_KV_TURBO: 0=off, 1=mixed (kTurbo4 on rows>2048, kQ8 on <=2048), 2=all, 3=d4.
  int kv_turbo_mode_ = 0;
  bool has_int_dot_ = false;
  bool has_fp16_ = false;
  uint32_t subgroup_size_ = 0;
  // Range a pipeline may require (VK_EXT_subgroup_size_control); 0/0 when
  // the device cannot set it.
  uint32_t min_subgroup_size_ = 0;
  void ResetPipelines();
  const PerfDb* ActivePerfDb() const {
    return perf_db_override_ ? perf_db_override_ : &perf_db_;
  }
  bool is_cpu_device_ = false;  // Lavapipe or another CPU implementation
  std::string driver_version_;
  std::string roofline_csv_;    // RooflineCsv() cache
  // Size-aware read curve (bytes, us), ascending bytes, us non-decreasing
  // (RooflineCsv), and the best compute peak in operations per microsecond.
  std::vector<std::pair<double, double>> roof_read_curve_;
  double roof_peak_ops_per_us_ = 0;
  double profile_wall_us_ = 0;  // profile_wall_us()
  uint32_t max_subgroup_size_ = 0;
  // Device profile and tuning (ARCHITECTURE 5.3.11): set in CreateDevice.
  DeviceFacts facts_{};
  Tuning tuning_{};
  PerfDb perf_db_{};
  const PerfDb* perf_db_override_ = nullptr;
  TuneMode tune_mode_ = TuneMode::kUse;
  std::string tune_error_;  // malformed ODANA_VK_TUNE

  // Command buffer ring (ARCHITECTURE 5.3.7): Barrier() submits the current
  // buffer every submit_every_ barriers without waiting, so the GPU runs while
  // the CPU records the rest of the step; Flush() waits for all of them.
  // Command buffer ring: two per decode step (early submit, 5.3.7) times two
  // chained steps in flight (5.3.10), plus one being recorded.
  static constexpr int kCmdRing = 6;
  // Serial number of the last submission from each slot (SubmitCurrent),
  // so a StepTicket can tell whether its slot was reused (then it is done).
  std::array<uint64_t, kCmdRing> slot_serial_{};
  uint64_t submit_serial_ = 0;
  // Device token ring (ARCHITECTURE 5.3.10): argmax_final writes slot
  // token_serial_ % kTokenRing; EmbedFromDevice reads last_token_slot_.
  // Must be >= kCmdRing so chained submits cannot overwrite an in-flight slot.
  static constexpr uint32_t kTokenRing = kCmdRing;
  uint64_t token_serial_ = 0;
  uint32_t last_token_slot_ = 0;
  HostWaits host_waits_{};
  /// argmax.comp partial (value, index) pairs of row `row` of t into
  /// argmax_out_; returns the number of pairs (workgroups).
  uint32_t RecordArgmaxPartials(backend::Tensor t, int64_t row);
  /// Compute-to-host barrier: shader writes visible to host reads after the
  /// fence (the device token ring).
  void HostReadBarrier();
  std::array<VkCommandPool, kCmdRing> cmd_pools_{};
  std::array<VkCommandBuffer, kCmdRing> cmds_{};
  std::array<VkFence, kCmdRing> fences_{};
  std::array<bool, kCmdRing> in_flight_{};
  int cmd_slot_ = 0;
  int64_t tensor_bytes_ = 0;  // sum of Allocate / AllocateKv buffer sizes
  int64_t kv_vram_bytes_ = 0;
  int64_t kv_host_bytes_ = 0;
  int64_t kv_vram_budget_ = -1;  // -1 = unlimited
  int32_t kv_gpu_layers_ = -1;   // -1 = auto from budget
  int32_t kv_alloc_index_ = 0;   // K, V pairs allocated so far
  /// A tensor of bytes device bytes holding rows x cols values.
  [[nodiscard]] backend::Tensor AllocateBytes(int64_t rows, int64_t cols,
                                              VkDeviceSize bytes,
                                              TensorRecord::KvFormat kv_fmt,
                                              bool host_kv = false);
  uint32_t barriers_since_submit_ = 0;
  // Lazy barriers (ARCHITECTURE 5.3.12; ODANA_VK_LAZY_BARRIER=0 turns them
  // off, profiling turns them off): a requested barrier not yet recorded, and
  // the buffers bound by the dispatches since the last recorded barrier.
  bool lazy_barriers_ = true;
  bool barrier_pending_ = false;
  std::vector<VkBuffer> touched_;
  // ODANA_VK_SUBMIT_EVERY; 0 (default) = one submit per Flush. Early submit
  // measured no clear gain on 9B decode (RESEARCH 11.14), so it is opt-in.
  uint32_t submit_every_ = 0;
  // ODANA_VK_SUBMIT_FIRST=k: submit once per step, after its first k
  // barriers (the GPU starts while the rest is recorded; one extra command
  // buffer boundary per step). first_submitted_ resets in Flush.
  // Default 64 (measured, RESEARCH 21): Inkling decode +2.8%, Qwen3.5-9B
  // +0.3%; 16 / 32 / 160 / 400 were slower. 0 turns it off.
  static constexpr uint32_t kDefaultSubmitFirst = 64;
  uint32_t submit_first_ = kDefaultSubmitFirst;
  bool first_submitted_ = false;
  // Rows of the step being recorded (the largest n Linear / LinearMany saw
  // since the last Flush): above one, Barrier() submits every
  // kBatchSubmitEvery barriers so no submission nears the OS GPU timeout.
  // 64 barriers is 2-3 Qwen4 layers, ~0.2 s of a 512-row chunk.
  static constexpr uint32_t kBatchSubmitEvery = 64;
  int64_t step_rows_ = 0;
  // ODANA_VK_HOST_TIMING=1: host time spent recording command buffers (from
  // BeginCmd to submit), in vkQueueSubmit and waiting on fences in Flush,
  // printed at shutdown; locates GPU idle time between tokens (RESEARCH 21).
  struct HostTiming {
    bool on = false;
    double record_us = 0, submit_us = 0, wait_us = 0;
    uint64_t submits = 0, flushes = 0;
    std::chrono::steady_clock::time_point record_start{};
  } host_timing_;
  VkCommandPool cmd_pool_ = VK_NULL_HANDLE;  // cmd_pools_[cmd_slot_]
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;     // cmds_[cmd_slot_]
  VkFence fence_ = VK_NULL_HANDLE;           // fences_[cmd_slot_]
  VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
  VkQueryPool query_pool_ = VK_NULL_HANDLE;
  float timestamp_period_ns_ = 0.0f;
  bool profiling_ = false;
  bool pipeline_stats_ = false;  // ODANA_VK_PIPELINE_STATS=1 and supported
  PFN_vkGetPipelineExecutablePropertiesKHR get_exec_props_ = nullptr;
  PFN_vkGetPipelineExecutableStatisticsKHR get_exec_stats_ = nullptr;
  PFN_vkGetPipelineExecutableInternalRepresentationsKHR get_exec_ir_ = nullptr;
  bool recording_ = false;
  // Storage buffers per pipeline: sizes the layouts, descriptor writes and
  // the cache key below (loop_ctrl apply: x, m, gate, 3 gains, 3 forgets,
  // out).
  static constexpr uint32_t kMaxBindings = 10;
  struct DescCacheEntry {
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    uint8_t count = 0;
    std::array<VkBuffer, kMaxBindings> bufs{};
    VkDescriptorSet set = VK_NULL_HANDLE;
  };
  std::array<DescCacheEntry, 4096> desc_cache_{};

  uint32_t desc_used_ = 0;
  uint32_t stamp_ops_ = 0;
  std::array<Stamp, 4096> stamp_kinds_{};  // this submit's dispatches
  std::map<ProfileKey, ProfileTotals> profile_;

  VkPipelineObj p_rms_norm_{};
  VkPipelineObj p_rms_norm_q8_1_{};
  VkPipelineObj p_quantize_q8_1_{};
  VkPipelineObj p_linear_q4k_{};
  VkPipelineObj p_linear_q6k_{};
  VkPipelineObj p_linear_q4k_dp4a_{};
  VkPipelineObj p_linear_q6k_dp4a_{};
  VkPipelineObj p_linear_iq4_xs_dp4a_{};  // --fast IQ4_XS (Inkling lm_head)
  VkPipelineObj p_mul_mm_q4k_{};
  VkPipelineObj p_mul_mm_q4k_f16_{};
  VkPipelineObj p_mul_mmq_q4k_{};  // int8 MMQ prompt GEMM (--fast, 5.3.2)
  VkPipelineObj p_mul_mmq_q6k_{};
  VkPipelineObj p_mul_mmq_q8_0_{};  // Inkling's Q8_0 projections
  VkPipelineObj p_mul_mm_q6k_{};
  VkPipelineObj p_mul_mm_q6k_f16_{};
  VkPipelineObj p_silu_mul_{};
  VkPipelineObj p_gate_up_q4k_{};
  VkPipelineObj p_gate_up_q4k_dp4a_{};
  VkPipelineObj p_qkv_q4k_{};
  VkPipelineObj p_qkv_q4k_dp4a_{};
  VkPipelineObj p_norm_rope_{};
  VkPipelineObj p_qk_norm_rope_kv16_{};
  VkPipelineObj p_attention_{};
  VkPipelineObj p_attention_split_{};
  VkPipelineObj p_attention_f16_{};
  VkPipelineObj p_attention_kv8_{};
  VkPipelineObj p_attention_turbo_{};
  VkPipelineObj p_attention_turbo_d4_{};
  VkPipelineObj p_attention_fa_f16_{};       // FlashAttention prompt (5.3.4)
  VkPipelineObj p_attention_fa_f16_d256_{};  // same, head_dim 256 (Qwen3.5)
  VkPipelineObj p_attention_fa_kv8_{};
  VkPipelineObj p_attention_fa_kv8_d256_{};
  VkPipelineObj p_attention_fa_turbo_{};
  VkPipelineObj p_attention_fa_turbo_d256_{};
  VkPipelineObj p_attention_fa_turbo_d4_{};
  VkPipelineObj p_attention_fa_turbo_d4_d256_{};
  VkPipelineObj p_attention_dec_f16_{};       // split-KV decode (5.3.5)
  VkPipelineObj p_attention_dec_f16_d256_{};  // the same for head_dim 256
  VkPipelineObj p_attention_dec_kv8_{};
  VkPipelineObj p_attention_dec_kv8_d256_{};
  VkPipelineObj p_attention_dec_turbo_{};
  VkPipelineObj p_attention_dec_turbo_d256_{};
  VkPipelineObj p_attention_dec_turbo_d4_{};
  VkPipelineObj p_attention_dec_turbo_d4_d256_{};
  VkPipelineObj p_attention_split_f16_{};
  VkPipelineObj p_attention_reduce_{};
  VkPipelineObj p_turbo_unrotate_{};
  VkPipelineObj p_argmax_{};
  VkPipelineObj p_argmax_final_{}, p_embed_iq4_xs_{};
  // Qwen3.5 (ARCHITECTURE 5.3.6).
  VkPipelineObj p_linear_q5k_{};
  VkPipelineObj p_mul_mm_q5k_{};
  VkPipelineObj p_linear_q5k_dp4a_{};  // --fast
  VkPipelineObj p_mul_mmq_q5k_{};      // --fast
  VkPipelineObj p_linear_q8_0_{};
  // One row per workgroup, its waves splitting the columns (few-row matvecs).
  VkPipelineObj p_linear_q8_0_split_k_{};
  VkPipelineObj p_head_norm_rope_{};
  VkPipelineObj p_head_norm_rope_kv_{};    // FP32 cache (exact)
  VkPipelineObj p_head_norm_rope_kv16_{};   // FP16 cache (--fast)
  VkPipelineObj p_head_norm_rope_kv8_{};    // Q8_0 cache (--fast --kv-q8)
  VkPipelineObj p_head_norm_rope_turbo_{};  // TurboQuant 4-bit cache (--kv-turbo)
  VkPipelineObj p_head_norm_rope_turbo_d4_{};  // Dual-Shell D4 4-bit cache (ODANA_KV_TURBO=d4)
  VkPipelineObj p_sigmoid_gate_{};
  VkPipelineObj p_causal_conv_silu_{};
  VkPipelineObj p_gated_delta_net_{};
  VkPipelineObj p_gated_rms_norm_{};
  // Qwen4 (ARCHITECTURE 4.10.1).
  VkPipelineObj p_sigmoid_gated_rms_norm_{};
  VkPipelineObj p_copy_columns_{};
  VkPipelineObj p_hc_low_rank_{};
  VkPipelineObj p_hc_mix_mean_{};
  VkPipelineObj p_hc_combine_{};
  VkPipelineObj p_scale_rows_sigmoid_{};
  VkPipelineObj p_hc_norm_{};
  VkPipelineObj p_ple_gate_{};
  VkPipelineObj p_dilated_conv_silu_add_{};
  VkPipelineObj p_indexer_pool_{};
  VkPipelineObj p_qsa_score_{};
  VkPipelineObj p_qsa_select_{};
  VkPipelineObj p_qsa_gather_{};
  VkPipelineObj p_qsa_attention_{};
  VkPipelineObj p_qsa_attention_kv16_{};
  VkPipelineObj p_qsa_attention_kv8_{};
  static constexpr size_t kMoeSplitTypes = 14;  // kMoeSplitGgmlTypes.size()
  std::array<VkPipelineObj, kMoeSplitTypes> p_moe_proj_{};
  std::array<VkPipelineObj, kMoeSplitTypes> p_moe_split_down_{};
  std::array<VkPipelineObj, kMoeSplitTypes> p_moe_mm_proj_{};
  std::array<VkPipelineObj, kMoeSplitTypes> p_moe_mm_split_down_{};
  std::array<VkPipelineObj, kMoeSplitTypes> p_moe_mm_proj_f16_{};
  std::array<VkPipelineObj, kMoeSplitTypes> p_moe_mm_split_down_f16_{};
  static constexpr size_t kTernaryCount = 4;    // kTernaryTypes.size()
  std::array<VkPipelineObj, kTernaryCount> p_linear_ternary_{};
  static constexpr size_t kMoeKQuantCount = 4;  // kMoeKQuantTypes.size()
  std::array<VkPipelineObj, kMoeKQuantCount> p_moe_kquant_gate_up_{};
  std::array<VkPipelineObj, kMoeKQuantCount> p_moe_kquant_down_{};
  VkPipelineObj p_embed_blend_{};
  backend::Tensor embed_blend_idx_{}, embed_blend_wts_{};
  // QSA scratch: block keys, chosen positions, counts (per query row).
  backend::Tensor qsa_keys_{}, qsa_positions_{}, qsa_counts_{};
  // A decode row's selected K / V rows, contiguous (qsa_gather.comp).
  backend::Tensor qsa_gather_k_{}, qsa_gather_v_{};
  // Single-row scratch when batched qsa_attention exceeds device LDS.
  backend::Tensor qsa_row_q_{}, qsa_row_out_{};
  // Inkling 2 Mini weight types (linear_iq.comp, ARCHITECTURE 5.3.8): one
  // matvec pipeline per type, slot from IqSlot(); the i-quant grids they read
  // (core/quants/iq_grids.h, binding 3).
  static constexpr size_t kIqTypes = 13;  // kIqGgmlTypes.size() (vk_internal.h)
  std::array<VkPipelineObj, kIqTypes> p_linear_iq_{};
  // linear_iq.comp SPLIT_K builds: F32 / BF16 products of few rows.
  VkPipelineObj p_linear_f32_split_k_{}, p_linear_bf16_split_k_{};
  // Extra linear_iq.comp builds (Q2_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1),
  // strided 2D copy, NoPE KV.
  static constexpr size_t kExtraLinearCount = 6;
  std::array<VkPipelineObj, kExtraLinearCount> p_linear_extra_{};
  VkPipelineObj p_copy_2d_{};
  VkPipelineObj p_write_kv_16_{}, p_write_kv_8_{};
  // MoeFfn (moe_route.comp, moe_iq.comp per type and stage).
  VkPipelineObj p_moe_route_{};
  // The other Inkling 2 Mini operations (ARCHITECTURE 5.3.8 step 3).
  VkPipelineObj p_rel_attention_{};
  VkPipelineObj p_rel_attention_kv16_{};
  VkPipelineObj p_rel_attention_kv8_{};
  VkPipelineObj p_rel_attention_turbo_{};
  VkPipelineObj p_rel_attention_turbo_d4_{};
  VkPipelineObj p_rel_attention_fa_f16_{};
  VkPipelineObj p_rel_attention_fa_kv8_{};
  VkPipelineObj p_rel_attention_fa_turbo_{};
  VkPipelineObj p_rel_attention_fa_turbo_d4_{};
  VkPipelineObj p_rel_attention_dec_{};        // split-KV decode, FP16 ring
  VkPipelineObj p_rel_attention_dec_kv8_{};    // split-KV decode, Q8_0 ring
  VkPipelineObj p_rel_attention_dec_turbo_{};  // split-KV decode, Turbo4 ring
  VkPipelineObj p_rel_attention_dec_turbo_d4_{};  // split-KV decode, D4 ring
  VkPipelineObj p_attention_reduce_sink_{};  // reduce plus a zero-logit sink
  VkPipelineObj p_clip_qkv_{};
  VkPipelineObj p_clip_qkv_kv16_{};
  VkPipelineObj p_clip_qkv_kv8_{};
  VkPipelineObj p_clip_qkv_turbo_{};
  VkPipelineObj p_clip_qkv_turbo_d4_{};
  VkPipelineObj p_depth_mix_partial_{}, p_depth_mix_apply_{};
  VkPipelineObj p_short_conv_{};
  VkPipelineObj p_loop_ctrl_down_{}, p_loop_ctrl_apply_{};
  VkPipelineObj p_loop_ctrl_down_bf16_{}, p_loop_ctrl_apply_bf16_{};
  VkPipelineObj p_f32_to_bf16_{};
  // --fast BF16 copies of F32 controller weights, by weight index, made on
  // first use (Bf16Copy); empty until then.
  std::vector<VkBufferAlloc> ctrl_bf16_;
  /// The BF16 copy of F32 weight w (made now on first use), or
  /// VK_NULL_HANDLE when w is not F32 or has an odd element count.
  VkBuffer Bf16Copy(const backend::Weight& w);
  /// Whether jobs fit one loop_ctrl dispatch pair (LoopControlMany).
  [[nodiscard]] bool CanMergeControls(Span<const ControlJob> jobs) const;
  VkPipelineObj p_softcap_{};
  VkPipelineObj p_clamp_{};
  VkPipelineObj p_elem_binary_{};
  // Vision encoder kernels (ARCHITECTURE 4.8).
  VkPipelineObj p_rope_only_{}, p_rope_only_normal_{}, p_layer_norm_{};
  VkPipelineObj p_add_bias_{}, p_add_scaled_{}, p_gelu_{};
  VkPipelineObj p_hadamard_128_{}, p_hadamard_512_{};
  VkPipelineObj p_full_attention_{};
  VkPipelineObj p_full_attention_f16_{};
  VkPipelineObj p_full_attention_f16_d64_{};
  VkPipelineObj p_mul_mm_bf16_{};  // opt-out: ODANA_VK_BF16_GEMM=0
  VkPipelineObj p_mul_mm_bf16_f16_{};
  VkPipelineObj p_mul_mm_f32_f16_{};
  bool bf16_gemm_ = true;
  // LoopControl scratch: the rank-64 gate g per token.
  backend::Tensor ctrl_gate_{};
  std::array<VkPipelineObj, kIqTypes> p_moe_gate_up_{};
  std::array<VkPipelineObj, kIqTypes> p_moe_down_{};
  // --fast decode with DP4A (moe_dec.comp, ARCHITECTURE 5.3.9); handle 0
  // for types without a SubDot (those use p_moe_gate_up_ / p_moe_down_).
  std::array<VkPipelineObj, kIqTypes> p_moe_dec_gate_up_{};
  std::array<VkPipelineObj, kIqTypes> p_moe_dec_down_{};
  // Prompt path (n >= kMoeGemmMinTokens): entries grouped by expert, tiled
  // GEMM per stage, slot sum (ARCHITECTURE 5.3.8).
  std::array<VkPipelineObj, kIqTypes> p_moe_mm_gate_up_{};
  std::array<VkPipelineObj, kIqTypes> p_moe_mm_down_{};
  std::array<VkPipelineObj, kIqTypes> p_moe_mm_gate_up_f16_{};
  std::array<VkPipelineObj, kIqTypes> p_moe_mm_down_f16_{};
  VkPipelineObj p_moe_sort_{};
  VkPipelineObj p_moe_combine_{};
  ShaderJit shader_jit_{};
  std::map<uint64_t, VkPipelineObj> jit_pipelines_;
  // MoeFfn scratch, grown to the largest n seen: router logits [n x
  // experts], ids and weights [n x used], expert activations
  // [n * used x ff].
  backend::Tensor moe_logits_{}, moe_ids_{}, moe_weights_{}, moe_h_{};
  // depth_mix.comp DEPTH_PARTIAL sums: [tokens * slices][kDepthMixValues].
  // Two partial-sum scratches used in turn, so consecutive independent
  // DepthMix calls (Inkling's message and attention mixes) share no buffer
  // and lazy barriers let them overlap (ARCHITECTURE 5.3.12).
  std::array<backend::Tensor, 2> depth_partials_{};
  uint32_t depth_slot_ = 0;
  // Prompt path: expert offsets and tile offsets (2 x (experts + 1)
  // uints), entries grouped by expert (n x used uints), and each
  // entry's down output before the slot sum (n x used x dim).
  backend::Tensor moe_offsets_{}, moe_order_{}, moe_d_{};
  VkBufferAlloc iq_grid_{};

  VkBufferAlloc staging_{};   // host -> device uploads (write-combined is fine)
  VkBufferAlloc readback_{};  // device -> host copies, HOST_CACHED if offered
  VkBufferAlloc norm_scratch_{};
  VkBufferAlloc attn_scratch_{};
  VkBufferAlloc gate_scratch_{};
  VkBufferAlloc q8_scratch_{};
  VkBufferAlloc v_scratch_{};
  VkBufferAlloc argmax_out_{};
  VkBufferAlloc device_tokens_{};  // kTokenRing uint32, host-visible
  NormCache norm_cache_{};
  // What q8_scratch_ holds when rms_norm_q8_1 wrote it (PrepareInputQ8).
  NormCache q8_norm_cache_{};
  // Q8_1 rows that a producer wrote next to its float output (decode GateUp
  // writes them to q8_shadow_): tensor x_id at version x_version, rows 0 ..
  // n - 1. PrepareInputQ8 returns q8_shadow_ instead of quantizing again.
  NormCache q8_shadow_key_{};
  VkBufferAlloc q8_shadow_{};
  backend::Tensor gate_up_count_{};

  Span<const gguf::TensorInfo> tensor_infos_{};
  Bytes tensor_data_{};
  std::vector<float> embed_scratch_;

  std::vector<WeightRecord> weights_;
  const backend::MoeDebugHook* moe_debug_hook_ = nullptr;
  std::vector<TensorRecord> tensors_;  // index 0 is unused sentinel
};

}  // namespace odana::vulkan
