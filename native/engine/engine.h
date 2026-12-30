// Native engine: memory-maps a GGUF file and runs the model graph named by
// general.architecture (core/models/qwen3 or qwen35) on the CPU reference
// backend (core/backend/cpu_backend) or Vulkan, with the native tokenizer
// (docs/ARCHITECTURE.md 4.3-4.5).
//
// Engine::Load(path) -> "" on success, else the reason. Forward(tokens,
// first_position) runs a prompt or one decode step and returns the greedy
// next token; Logits() the last token's vocab floats. The mapping is released
// by the destructor (RAII).
//
// Extending: a faster CPU path is another backend::Backend; another
// architecture is one more model member and one more case in Load.

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "backend/cpu_backend.h"
#include "cpu/cpu_fast_backend.h"
#include "engine/tokenizer.h"
#include "gguf/gguf.h"
#include "models/dory2.h"
#include "models/graph_model.h"
#include "models/inkling2.h"
#include "models/qwen4exp.h"
#ifdef ODANA_WITH_VULKAN
#include "vulkan/vk_backend.h"
#endif

namespace odana::engine {

// KV cache positions per backend (ARCHITECTURE 5.3.4), capped by the model's
// context_length; --ctx / ODANA_MAX_CONTEXT overrides. Coding tiers (--fast,
// FP16 KV): 32K (8 GB GPUs), 64K default (12 GB safe limit: 9B 5.3 + 2.1 GB,
// Inkling 7.9 + 2.1 GB with 8 global slots x 32 KB/token), 128K via --ctx
// 131072 (fits 12 GB on 4B/9B today; Inkling 128K awaits Q8_0 KV). CPU uses
// FP32 KV (~0.9 GB at 4096); Vulkan exact uses FP32 KV (half the positions).
inline constexpr int32_t kMaxContextCpu = 4096;
inline constexpr int32_t kMaxContextVulkanFast = 65536;
inline constexpr int32_t kMaxContextVulkanExact = 16384;
inline constexpr int32_t kMaxBatchCpu = 64;      // CPU prompt tokens/chunk
inline constexpr int32_t kMaxBatchVulkan = 512;  // Vulkan tiled GEMM chunk

/// A read-only memory mapping of a whole file; unmapped on destruction.
class MappedFile {
 public:
  MappedFile() = default;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  ~MappedFile();
  /// Maps path; false when it cannot be opened or mapped.
  [[nodiscard]] bool Open(const char* path);
  [[nodiscard]] Bytes bytes() const { return bytes_; }

 private:
  Bytes bytes_;
#ifdef _WIN32
  uintptr_t file_handle_ = 0;
  uintptr_t map_handle_ = 0;
#else
  void* mapping_ = nullptr;
#endif
};

class Engine {
 public:
  /// Maps and loads path. overrides: llama.cpp --override-kv text
  /// ("KEY=TYPE:VALUE,...", ARCHITECTURE 4.1) applied to the model config
  /// (qwen35 only for now). Returns "" on success, else the reason; a bad
  /// override is an error naming the line or key, never ignored.
  [[nodiscard]] std::string Load(const char* path, bool use_vulkan = false,
                                 bool fast_math = false,
                                 std::string overrides = {},
                                 bool enable_mtp = false);
  [[nodiscard]] std::string backend_info() const { return backend_info_; }
  void EnableProfiling(bool enable) {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) vk_backend_->EnableProfiling(enable);
#endif
    if (cpu_fast_backend_) cpu_fast_backend_->EnableProfiling(enable);
  }
  void ResetProfile() {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) vk_backend_->ResetProfile();
#endif
    if (cpu_fast_backend_) cpu_fast_backend_->ResetProfile();
  }
  /// Prints the per-kernel profile, then the lost-time table against the
  /// size-aware ceiling (VkBackend::PrintLost, ARCHITECTURE 16.4).
  void PrintProfile(int steps) {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) {
      vk_backend_->PrintProfile(steps);
      vk_backend_->PrintLost(steps);
    }
#endif
    if (cpu_fast_backend_) {
      cpu_fast_backend_->PrintProfile(steps);
      cpu_fast_backend_->PrintLost(steps);
    }
  }
  /// The profile against the device's ceilings as CSV (VkBackend::LostCsv);
  /// empty on the reference CPU backend.
  [[nodiscard]] std::string LostCsv() {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) return vk_backend_->LostCsv();
#endif
    if (cpu_fast_backend_) return cpu_fast_backend_->LostCsv();
    return "";
  }
  /// Device span of the profiled work, microseconds.
  [[nodiscard]] double ProfileWallUs() const {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) return vk_backend_->profile_wall_us();
#endif
    if (cpu_fast_backend_) return cpu_fast_backend_->profile_wall_us();
    return 0;
  }
  /// The backend's per-kernel profile as CSV; empty on the reference CPU
  /// backend, which has no profiler.
  [[nodiscard]] std::string ProfileCsv() const {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) return vk_backend_->ProfileCsv();
#endif
    if (cpu_fast_backend_) return cpu_fast_backend_->ProfileCsv();
    return "";
  }
  /// The active backend's measured ceilings as CSV; empty on the reference
  /// CPU backend.
  [[nodiscard]] std::string RooflineCsv() {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) return vk_backend_->RooflineCsv();
#endif
    if (cpu_fast_backend_) return cpu_fast_backend_->RooflineCsv();
    return "";
  }
  [[nodiscard]] int32_t Forward(std::span<const int32_t> tokens,
                                int32_t first_position) {
    return model_->Forward({tokens.data(), tokens.size()}, first_position);
  }
  [[nodiscard]] int32_t Step(int32_t token, int32_t position) {
    return model_->Step(token, position);
  }
  /// Image (non-token) rows (Model::ForwardEmbeddings, ARCHITECTURE 4.8).
  [[nodiscard]] int32_t ForwardEmbeddings(const models::EmbeddingInput& input,
                                          int32_t first_position) {
    return model_->ForwardEmbeddings(input, first_position);
  }
  /// Hidden width of the model's input rows.
  [[nodiscard]] int64_t hidden() const { return hidden_; }
  // Chained greedy decode (Model::CanChain, ARCHITECTURE 5.3.10).
  [[nodiscard]] bool CanChain() const { return model_->CanChain(); }
  [[nodiscard]] bool ChainStep(int32_t position) {
    return model_->ChainStep(position);
  }
  [[nodiscard]] int32_t ChainWait() { return model_->ChainWait(); }
  [[nodiscard]] bool ForwardGreedyAll(std::span<const int32_t> tokens,
                                      int32_t first_position,
                                      std::span<int32_t> out_tokens) {
    return model_->ForwardGreedyAll({tokens.data(), tokens.size()},
                                    first_position,
                                    {out_tokens.data(), out_tokens.size()});
  }
  [[nodiscard]] bool ForwardNoHead(std::span<const int32_t> tokens,
                                   int32_t first_position) {
    return model_->ForwardNoHead({tokens.data(), tokens.size()},
                                 first_position);
  }
  [[nodiscard]] bool HasMtp() const { return model_->HasMtp(); }
  [[nodiscard]] int32_t MtpDraft(int32_t next_token, int32_t position) {
    return model_->MtpDraft(next_token, position);
  }
  [[nodiscard]] int32_t MtpCachePos() const { return model_->MtpCachePos(); }
  void ResetMtpCache(int32_t position) { model_->ResetMtpCache(position); }
  /// Vulkan host waits since ResetHostWaits: {waits, overlapped} (zeros on
  /// the CPU backend).
  [[nodiscard]] std::pair<int64_t, int64_t> HostWaits() const {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) {
      const auto w = vk_backend_->host_waits();
      return {w.waits, w.overlapped};
    }
#endif
    return {0, 0};
  }
  void ResetHostWaits() {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) vk_backend_->ResetHostWaits();
#endif
  }
  [[nodiscard]] std::span<const float> Logits() {
    const Span<const float> logits = model_->Logits();
    return {logits.data, logits.size};
  }
  [[nodiscard]] std::span<const float> EarlyLogits() const {
    const Span<const float> logits = model_->EarlyLogits();
    return {logits.data, logits.size};
  }
  [[nodiscard]] std::span<const float> MidLogits() const {
    const Span<const float> logits = model_->MidLogits();
    return {logits.data, logits.size};
  }
  [[nodiscard]] int64_t vocab() const { return model_->vocab(); }
  /// Device bytes of the backend's tensors (Vulkan; 0 on the CPU backend).
  [[nodiscard]] int64_t tensor_bytes() const {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) return vk_backend_->tensor_bytes();
#endif
    return 0;
  }
  /// KV cache bytes spilled to host-visible coherent RAM (hybrid KV).
  [[nodiscard]] int64_t kv_host_bytes() const {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) return vk_backend_->kv_host_bytes();
#endif
    return 0;
  }
  /// Positions the loaded model can hold (see Model::max_context).
  [[nodiscard]] int64_t max_context() const { return model_->max_context(); }
  [[nodiscard]] const std::string& architecture() const {
    return architecture_;
  }
  [[nodiscard]] int64_t StateBytes() const { return model_->StateBytes(); }
  [[nodiscard]] bool SaveState(std::span<uint8_t> dst) {
    return model_->SaveState({dst.data(), dst.size()});
  }
  [[nodiscard]] bool RestoreState(std::span<const uint8_t> src,
                                  int32_t position) {
    return model_->RestoreState({src.data(), src.size()}, position);
  }
  /// Model::Mark and Rewind (ARCHITECTURE 4.12).
  static constexpr int kMarks = models::Model::kMarks;
  [[nodiscard]] int64_t MaxRewind() const { return model_->MaxRewind(); }
  [[nodiscard]] bool Mark(int index) { return model_->Mark(index); }
  [[nodiscard]] bool Rewind(int index, int32_t position) {
    return model_->Rewind(index, position);
  }
  /// Model::SetLoopContrast (LoopCD, ARCHITECTURE 4.12).
  [[nodiscard]] bool SetLoopContrast(models::LoopContrast mode, float omega,
                                     float sure) {
    return model_->SetLoopContrast(mode, omega, sure);
  }
  /// Optional neural debugger probe (ARCHITECTURE 19.2).
  void SetDebugProbe(models::DebugProbe* probe) {
    model_->SetDebugProbe(probe);
  }
  [[nodiscard]] models::DebugTopology DescribeTopology() const {
    return model_->DescribeTopology();
  }
  /// Model::ShiftState (ARCHITECTURE 4.12).
  [[nodiscard]] bool ShiftState(std::span<uint8_t> state, int64_t count) const {
    return model_->ShiftState({state.data(), state.size()}, count);
  }
  /// Model::SpliceState (ARCHITECTURE 4.12).
  [[nodiscard]] bool SpliceState(std::span<uint8_t> state,
                                 std::span<const uint8_t> earlier,
                                 int64_t first, int64_t end) const {
    return model_->SpliceState({state.data(), state.size()},
                               {earlier.data(), earlier.size()}, first, end);
  }
  /// Model::KvRowBytes / SaveKvRows / RestoreKvRows (ARCHITECTURE 4.7.2).
  [[nodiscard]] int64_t KvRowBytes() const { return model_->KvRowBytes(); }
  [[nodiscard]] bool SaveKvRows(int64_t first, int64_t count,
                                std::span<uint8_t> dst) {
    return model_->SaveKvRows(first, count, {dst.data(), dst.size()});
  }
  /// Model::SliceKvRows: a row range out of SaveKvRows bytes.
  [[nodiscard]] bool SliceKvRows(std::span<const uint8_t> src,
                                 int64_t src_count, int64_t first,
                                 int64_t count, std::span<uint8_t> dst) const {
    return model_->SliceKvRows({src.data(), src.size()}, src_count, first,
                               count, {dst.data(), dst.size()});
  }
  /// The mapped model file (to tell models apart, ARCHITECTURE 4.7.4).
  [[nodiscard]] std::span<const uint8_t> file_bytes() const {
    return {map_.bytes().data, map_.bytes().size};
  }
  [[nodiscard]] bool RestoreKvRows(int64_t first, int64_t count,
                                   std::span<const uint8_t> src) {
    return model_->RestoreKvRows(first, count, {src.data(), src.size()});
  }
  [[nodiscard]] const Tokenizer& tokenizer() const { return tokenizer_; }

 private:
  /// Parses overrides_text_ into overrides_; "" or the load error.
  [[nodiscard]] std::string ParseOverrides();
  /// Maps and parses parts 2..N of a split model whose first part is `path`
  /// ("<name>-00001-of-0000N.gguf", split.count = N in file_); "" or the
  /// load error. A file without split.count has no other parts.
  [[nodiscard]] std::string OpenSplitParts(const std::string& path);
  /// The tensor called name in any part, as host bytes (ARCHITECTURE
  /// 4.10.1: the PLE table is read on the CPU); empty bytes when absent.
  [[nodiscard]] models::HostTable HostTensor(Str name) const;

  /// Opens a safetensors file or directory (config.json / pack.json /
  /// model.safetensors.index.json / *.safetensors + optional tokenizer.json)
  /// and builds a gguf::File view backed by MappedFile shards.
  [[nodiscard]] std::string LoadSafetensors(const std::string& path,
                                            Bytes* out_tensor_data,
                                            bool* out_tokenizer_loaded);
  MappedFile map_;
  // Parts 2..N of a split model (index 0 is part 2) or safetensors shards.
  std::vector<std::unique_ptr<MappedFile>> part_maps_;
  std::vector<gguf::File> part_files_;
  // Synthetic GGUF metadata/tensor tables when loading safetensors.
  std::string st_meta_buf_;
  std::vector<std::string> st_mapped_names_;
  std::vector<uint8_t> st_data_arena_;  // used only for multi-shard safetensors
  bool st_loaded_ = false;
  std::string overrides_text_;     // owns the text overrides_ points into
  models::KvOverrides overrides_;  // parsed override-kv lines
  gguf::File file_;
  backend::CpuBackend cpu_backend_;
  std::optional<cpu::CpuFastBackend> cpu_fast_backend_;
#ifdef ODANA_WITH_VULKAN
  std::optional<vulkan::VkBackend> vk_backend_;
#endif
  models::Dory2 dory2_;
  models::Inkling2 inkling2_;
  models::Qwen4 qwen4_;
  models::GraphModel graph_model_;
  models::Model* model_ = &graph_model_;  // the one Load chose (non-owning)
  int64_t hidden_ = 0;              // <arch>.embedding_length
  Tokenizer tokenizer_;
  std::string architecture_;
  std::string backend_info_ = "cpu";
};

}  // namespace odana::engine
