// Qwen4 decoder graph (GGUF architecture "qwen4exp", Qwen4-35B-A3B), float32,
// over batches of tokens. Math: docs/ARCHITECTURE.md sections 4.10 and
// 4.10.1 (from llama.cpp src/models/qwen4exp.cpp); code layout follows
// core/models/qwen35.
//
// The residual is hc hyper-connection streams (hc * dim floats per token).
// Each block: [PLE on its layer] -> attention mixer -> Gated DeltaNet (3 of 4
// layers) or QSA gated attention -> combine -> FFN mixer -> MoE (softmax
// top-k + sigmoid-gated shared expert) -> combine. End: an output mixer
// without inject, then output.weight. The MTP block (the last
// nextn_predict_layers blocks) is not run.
//
// Inputs: a parsed gguf::File, a Backend that Supports(kRecurrent) and
// Supports(kQwen4), an Allocator for host tables, and the PLE table
// (per_layer_token_embd.weight) as host bytes: it is read on the CPU (16 rows
// per token) and never given to the backend, so it may live in another part
// of a split file. Forward accepts first_position 0 (restart) or the position
// right after the last token, as Qwen35.
//
// What it leaves to others: speed (kernels), sampling, images (the PLE image
// token), the MTP head.
//
// Extending: a model with several PLE layers needs one hash constant set per
// layer (llama.cpp supports one, as here).

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "base/heap.h"
#include "gguf/gguf.h"
#include "models/model.h"

namespace odana::models {

/// Largest PLE n-gram size and head count this engine holds (llama.cpp
/// LLAMA_MAX_PLE_NGRAM / LLAMA_MAX_PLE_HEADS are the same order; the real
/// file has 3 and 16).
inline constexpr int64_t kMaxPleNgram = 8;
inline constexpr int64_t kMaxPleHeads = 64;

/// Qwen4 hyperparameters (names follow the GGUF keys, ARCHITECTURE 4.10).
struct Qwen4Config {
  int64_t layers = 0;  // trunk blocks: block_count - nextn_predict_layers
  int64_t dim = 0, context = 0;
  int64_t heads = 0, kv_heads = 0, head_dim = 0, rope_dims = 0;
  int64_t experts = 0, used = 0;
  int64_t conv_kernel = 0, state = 0, k_heads = 0, v_heads = 0, inner = 0;
  int64_t hc = 0, low_rank = 0;
  int64_t index_heads = 0, index_dim = 0, index_top_k = 0;
  double rope_base = 0, eps = 0;
  // PLE (ple_layer < 0: none).
  int64_t ple_layer = -1, ngram = 0, heads_per_ngram = 0, ple_dim = 0;
  int64_t ple_conv = 0, eos = 0;
  uint64_t multipliers[kMaxPleNgram] = {};
  uint64_t offsets[kMaxPleHeads] = {};
  uint64_t vocab_sizes[kMaxPleHeads] = {};

  [[nodiscard]] constexpr int64_t conv_channels() const {
    return 2 * k_heads * state + inner;
  }
  [[nodiscard]] constexpr int64_t ple_heads() const {
    return (ngram - 1) * heads_per_ngram;
  }
};

/// A tensor read on the host: ggml type, values per row, rows, and its bytes.
struct HostTable {
  uint32_t type = 0;
  int64_t cols = 0;
  int64_t rows = 0;
  Span<const uint8_t> bytes;
};

/// Reads Qwen4Config from file; kMissingKey when a required key is absent or
/// a size is inconsistent.
[[nodiscard]] InitStatus ReadQwen4Config(const gguf::File& file,
                                         Qwen4Config* config);

/// Device bytes Qwen4::Init allocates that grow with the context, for
/// `context` positions: per QSA layer the K and V caches (kv_value_bytes per
/// value: 4 exact, 2 FP16, 1.125 Q8), the raw indexer keys and the block keys
/// (float). 0 when the config cannot be read. Lets the caller place experts
/// before the model exists (ARCHITECTURE 4.10.1 decision 1).
[[nodiscard]] int64_t Qwen4ContextBytes(const gguf::File& file,
                                        int64_t context,
                                        double kv_value_bytes);

/// The PLE table rows of the last token of `history` (oldest first, at least
/// one token): llama.cpp llm_graph_input_qwen4exp_ple::set_input. ctx[0] is
/// the token, ctx[s] the token s back; a missing predecessor, or an EOS at or
/// before it, reads as EOS. rows: config.ple_heads() entries.
void PleRows(const Qwen4Config& config, Span<const int32_t> history,
             Span<int64_t> rows);

class Qwen4 final : public Model {
 public:
  [[nodiscard]] InitStatus Init(const gguf::File& file,
                                backend::Backend& backend, Allocator& allocator,
                                int32_t max_context, int32_t max_batch,
                                HostTable ple_table);
  [[nodiscard]] int32_t Forward(Span<const int32_t> tokens,
                                int32_t first_position) override;
  [[nodiscard]] bool ForwardGreedyAll(Span<const int32_t> tokens,
                                      int32_t first_position,
                                      Span<int32_t> out_tokens) override;
  [[nodiscard]] bool ForwardNoHead(Span<const int32_t> tokens,
                                   int32_t first_position) override;
  [[nodiscard]] Span<const float> Logits() override;
  [[nodiscard]] int64_t vocab() const override { return output_.rows; }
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
  void SetDebugProbe(DebugProbe* probe) override { probe_ = probe; }
  [[nodiscard]] DebugTopology DescribeTopology() const override;

 private:
  /// One hyper-connection mixer's weights (inject absent for the output).
  struct Mixer {
    backend::Weight norm, down, up;
    bool inject;
  };
  struct Layer {  // trivial, so the array comes from AllocateSpan
    bool recurrent;
    int64_t ratio;  // QSA block size; 0: dense attention
    Mixer attn_mix, ffn_mix;
    // QSA gated attention.
    backend::Weight q, k, v, q_norm, k_norm, out;
    backend::Weight index_q, index_k, index_q_norm, index_k_norm;
    backend::Tensor keys, values;  // KV cache: max_context x kv_dim
    backend::Tensor index_raw;     // max_context x index_dim
    backend::Tensor pooled;        // block keys: max_context / ratio rows
    // Gated DeltaNet.
    backend::Weight qkv_gate, beta_alpha, conv, decay, dt_bias, ssm_norm,
        ssm_out;
    backend::Tensor conv_state;  // (conv_kernel - 1) x conv_channels
    backend::Tensor state;       // v_heads x (state * state)
    // PLE.
    bool ple;
    backend::Weight ple_key, ple_value, ple_norm_key, ple_norm_query,
        ple_norm_conv, ple_conv;
    backend::Tensor ple_state;  // (ple_conv - 1) * ngram x hc * dim
    // MoE.
    backend::Weight router, gate_exps, up_exps, down_exps;
    backend::Weight shexp_gate, gate_shexp, up_shexp, down_shexp;
  };
  [[nodiscard]] InitStatus FindWeights(const gguf::File& file);
  [[nodiscard]] InitStatus CheckShapes() const;
  [[nodiscard]] InitStatus AllocateTensors(Allocator& allocator);
  template <class Fn>
  bool VisitStateTensors(Fn&& fn) const;
  void ResetStates();
  [[nodiscard]] bool ValidStart(int64_t n, int32_t first_position) const;
  void Chunk(Span<const int32_t> tokens, int32_t first_position);
  /// Mixer m over n rows of `source` (hc streams): mixed_ and, with inject,
  /// the combine weights cw_.
  void Mix(const Mixer& m, backend::Tensor source, int64_t n);
  void Ple(const Layer& l, Span<const int32_t> tokens, int64_t n);
  void DeltaNet(const Layer& l, int64_t n);
  void Qsa(const Layer& l, int64_t n, int32_t first_position);
  void Moe(const Layer& l, int32_t layer, int64_t n,
           backend::MoeDebugHook* hook);
  /// Greedy token after row `row` (the output mixer and head).
  [[nodiscard]] int32_t HeadRow(int32_t row);
  /// Greedy token after row last_row_ (the output mixer and head).
  [[nodiscard]] int32_t Head();
  [[nodiscard]] backend::Norm NormOf(const backend::Weight& w) const {
    return backend::Norm::With(w, float(config_.eps));
  }

  backend::Backend* backend_ = nullptr;  // non-owning; set by Init
  DebugProbe* probe_ = nullptr;          // non-owning; nullptr in production
  bool probe_last_chunk_ = false;
  Qwen4Config config_;
  HostTable ple_table_;
  Span<Layer> layers_;
  Span<backend::Tensor> kv_caches_;  // per QSA layer: keys, values, index_raw
  backend::Weight embed_{}, output_{};
  Mixer head_mix_{};
  int32_t max_context_ = 0, max_batch_ = 0;
  int32_t next_position_ = 0;
  // PLE: the last ngram - 1 tokens before the next chunk (oldest first).
  int32_t ple_history_[kMaxPleNgram] = {};
  int32_t ple_history_size_ = 0;
  // Activations on the backend, max_batch rows each.
  backend::Tensor res_{}, xn_{}, v_{}, lo_{}, cw_{}, gate_{}, mixed_{}, block_{};
  backend::Tensor qkvz_{}, qkv_{}, conv_out_{}, z_{}, ba_{}, alpha_{}, beta_{},
      delta_out_{};
  backend::Tensor q_gate_{}, q_{}, k_{}, vv_{}, attention_{}, index_q_raw_{},
      index_q_{};
  backend::Tensor shexp_hidden_{}, shexp_gate_{};
  backend::Tensor ple_emb_{}, ple_key_{}, ple_value_{}, ple_gated_{};
  backend::Tensor head_res_{}, head_v_{};  // the output mixer's single row
  backend::Tensor logits_{};
  backend::Tensor rope_{};  // max_context x rope_dims: cosines, then sines
  Span<int32_t> embed_tokens_;  // each token hc times (stream copies)
  Span<float> ple_host_;        // max_batch x ple_heads * ple_dim
  Span<int64_t> ple_rows_;      // one token's table rows
  Span<int32_t> ple_window_;    // history + chunk tokens for the hash
  Span<float> logits_host_;
  Span<const float> zeros_;
  int32_t last_row_ = 0;
};

}  // namespace odana::models
