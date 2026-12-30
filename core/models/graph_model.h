// Generic declarative decoder graph driven by ModelRecipe and method-oriented
// blocks (ARCHITECTURE 18.1, 18.4). Replaces separate qwen3, gemma4, and
// qwen35 model classes with one unified, freestanding executor.
//
// No libc/STL headers (wasm32-freestanding safe; zero raw owning pointers).
//
// Extending: add a new block call here when recipe.h gains a new MixerKind or
// FfnKind.

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "base/heap.h"
#include "gguf/gguf.h"
#include "models/gguf_lookup.h"
#include "models/model.h"
#include "models/recipe.h"

namespace odana::models {

class GraphModel final : public Model {
 public:
  [[nodiscard]] InitStatus Init(const gguf::File& file,
                                backend::Backend& backend, Allocator& allocator,
                                int32_t max_context, int32_t max_batch,
                                Span<const KvOverride> overrides = {},
                                RecipeDiagnostic* diag_out = nullptr,
                                bool enable_mtp = false);
  [[nodiscard]] int32_t Forward(Span<const int32_t> tokens,
                                int32_t first_position) override;
  [[nodiscard]] bool ForwardGreedyAll(Span<const int32_t> tokens,
                                      int32_t first_position,
                                      Span<int32_t> out_tokens) override;
  [[nodiscard]] bool ForwardNoHead(Span<const int32_t> tokens,
                                   int32_t first_position) override;
  [[nodiscard]] int32_t ForwardEmbeddings(const EmbeddingInput& input,
                                          int32_t first_position) override;
  [[nodiscard]] bool HasMtp() const override { return recipe_.has_mtp; }
  [[nodiscard]] int32_t MtpDraft(int32_t next_token, int32_t position) override;
  [[nodiscard]] int32_t MtpCachePos() const override { return mtp_pos_; }
  void ResetMtpCache(int32_t position) override {
    if (position <= 0) {
      mtp_pos_ = 0;
    } else if (position < mtp_pos_) {
      mtp_pos_ = position;
    }
  }
  [[nodiscard]] Span<const float> Logits() override;
  [[nodiscard]] int64_t vocab() const override { return recipe_.vocab; }
  [[nodiscard]] int64_t max_context() const override { return max_context_; }
  [[nodiscard]] int64_t StateBytes() const override;
  [[nodiscard]] bool SaveState(Span<uint8_t> dst) override;
  [[nodiscard]] bool RestoreState(Span<const uint8_t> src,
                                  int32_t position) override;
  [[nodiscard]] int64_t KvRowBytes() const override;
  [[nodiscard]] bool SaveKvRows(int64_t first, int64_t count,
                                Span<uint8_t> dst) override;
  [[nodiscard]] bool SliceKvRows(Span<const uint8_t> src, int64_t src_count,
                                 int64_t first, int64_t count,
                                 Span<uint8_t> dst) const override;
  [[nodiscard]] bool RestoreKvRows(int64_t first, int64_t count,
                                   Span<const uint8_t> src) override;
  [[nodiscard]] const ModelRecipe& recipe() const { return recipe_; }
  void SetDebugProbe(DebugProbe* probe) override { probe_ = probe; }
  [[nodiscard]] DebugTopology DescribeTopology() const override;

 private:
  static constexpr uint32_t kMaxRopeTables = 4;

  struct LayerState {  // trivial, allocated via AllocateSpan
    backend::Tensor keys;
    backend::Tensor values;
    backend::Tensor conv_state;
    backend::Tensor state;
    int32_t rope_table_idx;
  };

  struct RopeTable {
    int64_t dims = 0;
    double base = 0.0;
    backend::Tensor tensor{};
  };

  [[nodiscard]] InitStatus AllocateTensors(Allocator& allocator);
  [[nodiscard]] int32_t FindOrCreateRopeTable(int64_t dims, double base,
                                              Allocator& allocator);
  void ResetStates();
  [[nodiscard]] bool ValidStart(int64_t n, int32_t first_position) const;
  void RunAttention(const LayerRecipe& l, const LayerState& s, int32_t layer,
                    int64_t n, int32_t first_position,
                    backend::Tensor rope_table, int32_t table_first,
                    bool bidirectional);
  void RunFfn(const LayerRecipe& l, int32_t layer, int64_t n);
  void RunLayers(int64_t n, int32_t first_position, backend::Tensor rope_table,
                 int32_t table_first, bool bidirectional);
  void Chunk(Span<const int32_t> tokens, int32_t first_position);
  [[nodiscard]] int32_t HeadRow(int32_t row);
  [[nodiscard]] backend::Norm NormOf(const backend::Weight& w) const {
    return backend::Norm::With(w, recipe_.eps);
  }

  backend::Backend* backend_ = nullptr;  // non-owning; set by Init
  DebugProbe* probe_ = nullptr;          // non-owning; nullptr in production
  bool probe_last_chunk_ = false;
  ModelRecipe recipe_{};
  Span<LayerState> states_;
  Span<backend::Tensor> kv_caches_;
  RopeTable rope_tables_[kMaxRopeTables] = {};
  uint32_t rope_count_ = 0;

  int32_t max_context_ = 0;
  int32_t max_batch_ = 0;
  int32_t last_row_ = 0;
  int32_t next_position_ = 0;
  int32_t rope_offset_ = 0;
  int32_t mtp_pos_ = 0;

  backend::Tensor x_{}, h_{}, proj_{}, q_gate_{}, q_raw_{}, q_{};
  backend::Tensor k_raw_{}, k_rot_{}, v_raw_{}, attention_{};
  backend::Tensor ffn_hidden_{}, ffn_up_{}, ffn_out_{}, logits_{};
  backend::Tensor mrope_{};
  blocks::DeltaNetScratch dn_scratch_{};
  blocks::DensePleScratch ple_scratch_{};
  blocks::MtpScratch mtp_scratch_{};
  LayerState mtp_state_{};

  Span<float> logits_host_;
  Span<float> zeros_;
  Span<float> mrope_host_;
  Span<float> embed_host_;
};

}  // namespace odana::models
