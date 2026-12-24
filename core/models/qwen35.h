// Qwen3.5 hybrid decoder graph (GGUF architecture "qwen35"), float32, over
// batches of tokens. Math: docs/ARCHITECTURE.md section 2.1; code layout:
// section 4.6.
//
// Layers: (i + 1) % full_attention_interval == 0 is gated full attention,
// every other layer is Gated DeltaNet (linear attention with a recurrent
// state). Each layer: x += Mixer(RMSNorm(x)), then x += FFN(RMSNorm(x)).
// End: logits = W_out RMSNorm(x), W_out = token_embd when output.weight is
// absent. Sizes come from qwen35.* keys through a declarative table
// (Qwen35Config); weights are named as in llama.cpp.
//
// Inputs: a parsed gguf::File, a Backend that Supports(Feature::kRecurrent),
// an Allocator for small host tables. Forward(tokens, first_position) accepts
// first_position 0 (the sequence restarts: recurrent states are cleared) or
// the position right after the last processed token; anything else is
// kInvalidInput, because a recurrent state cannot be rewound (prefix snapshots,
// ARCHITECTURE 6, will lift this). Prompts run in chunks of max_batch tokens.
//
// What it leaves to others: speed (chunked DeltaNet, GPU kernels), sampling.
//
// Extending: Bonsai (qwen35 + FWHT) is a config flag and one extra backend
// call before its matmuls, not a new class.

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "base/heap.h"
#include "gguf/gguf.h"
#include "models/gguf_lookup.h"
#include "models/model.h"

namespace odana::models {

/// Qwen3.5 hyperparameters (names follow the GGUF keys, ARCHITECTURE 2.1).
struct Qwen35Config {
  int64_t layers = 0, nextn_layers = 0, dim = 0, ffn = 0, context = 0;
  int64_t heads = 0, kv_heads = 0, head_dim = 0, rope_dims = 0;
  int64_t conv_kernel = 0, state = 0, k_heads = 0, v_heads = 0, inner = 0;
  int64_t full_attention_interval = 0;
  int64_t hadamard_block_size = 0;  // optional FWHT block size (0 = disabled)
  double rope_base = 0, eps = 0;
  // M-RoPE pairs for t, h, w (rope.dimension_sections; image tokens,
  // ARCHITECTURE 4.8). All zero: every pair uses t.
  int64_t sections[3] = {};

  /// Width of the DeltaNet q | k | v rows (conv channels).
  [[nodiscard]] constexpr int64_t conv_channels() const {
    return 2 * k_heads * state + inner;
  }
  [[nodiscard]] constexpr bool full_attention(int64_t layer) const {
    return (layer + 1) % full_attention_interval == 0;
  }
};

/// The first override that Qwen35Config cannot take: its key is not in the
/// qwen35 key table, or its type does not match the field (int for sizes,
/// float for rope base and epsilon). nullptr when all are usable. Engines call
/// it before Init to name the bad key in the load error (ARCHITECTURE 4.1).
[[nodiscard]] const KvOverride* UnusableQwen35Override(
    Span<const KvOverride> overrides);

/// Reads Qwen35Config from file, each key taken from overrides first
/// (llama.cpp --override-kv, ARCHITECTURE 4.1). kMissingKey when a required
/// key is absent, an override is unusable (see above) or a size is
/// inconsistent (e.g. inner != v_heads * state).
[[nodiscard]] InitStatus ReadQwen35Config(
    const gguf::File& file, Qwen35Config* config,
    Span<const KvOverride> overrides = {});

class Qwen35 final : public Model {
 public:
  /// overrides: parsed override-kv lines applied to the config (e.g.
  /// qwen35.block_count=int:4 runs only the first 4 blocks, ARCHITECTURE
  /// 8.0.1 T2); they must outlive Init only.
  [[nodiscard]] InitStatus Init(const gguf::File& file,
                                backend::Backend& backend, Allocator& allocator,
                                int32_t max_context, int32_t max_batch,
                                Span<const KvOverride> overrides = {},
                                bool enable_mtp = false);
  [[nodiscard]] int32_t Forward(Span<const int32_t> tokens,
                                int32_t first_position) override;
  [[nodiscard]] bool ForwardGreedyAll(Span<const int32_t> tokens,
                                      int32_t first_position,
                                      Span<int32_t> out_tokens) override;
  [[nodiscard]] bool ForwardNoHead(Span<const int32_t> tokens,
                                   int32_t first_position) override;
  [[nodiscard]] bool HasMtp() const override { return has_mtp_; }
  [[nodiscard]] int32_t MtpDraft(int32_t next_token, int32_t position) override;
  void ResetMtpCache(int32_t position) override {
    (void)position;
    mtp_pos_ = 0;
  }
  /// Image rows with M-RoPE positions (ARCHITECTURE 4.8).
  [[nodiscard]] int32_t ForwardEmbeddings(const EmbeddingInput& input,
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

 private:
  struct Layer {  // trivial, so the array comes from AllocateSpan
    bool full_attention;
    backend::Weight attn_norm, ffn_norm, gate, up, down;
    // Gated attention.
    backend::Weight q, k, v, q_norm, k_norm, out;
    backend::Tensor keys, values;  // KV cache: max_context x kv_dim
    // Gated DeltaNet.
    backend::Weight qkv, z, alpha, beta, conv, decay, dt_bias, ssm_norm,
        ssm_out;
    backend::Tensor conv_state;  // (conv_kernel - 1) x conv_channels
    backend::Tensor state;       // v_heads x (state * state)
  };
  struct MtpLayer {
    Layer block;  // full-attention + FFN on block config_.layers
    backend::Weight eh_proj, enorm, hnorm, shared_head_norm;
  };
  [[nodiscard]] InitStatus FindWeights(const gguf::File& file);
  [[nodiscard]] bool FindMtpWeights(const gguf::File& file);
  [[nodiscard]] InitStatus CheckShapes() const;
  [[nodiscard]] InitStatus AllocateTensors(Allocator& allocator);
  template <class Fn>
  bool VisitStateTensors(Fn&& fn) const;
  void ResetStates();
  void Chunk(Span<const int32_t> tokens, int32_t first_position);
  /// All layers over n rows already in x_; RoPE angles from row table_first
  /// + r of table.
  void Layers(int64_t n, int32_t first_position, backend::Tensor table,
              int32_t table_first);
  /// Fills mrope_ rows 0 .. n - 1 for positions start + input offsets.
  void FillImageRope(Span<const int32_t> positions, int64_t n, int64_t start);
  [[nodiscard]] bool ValidStart(int64_t n, int32_t first_position) const;
  /// Greedy token after row `row` (the output head).
  [[nodiscard]] int32_t HeadRow(int32_t row);
  /// Greedy token after row last_row_ (the output head).
  [[nodiscard]] int32_t Head();
  void GatedAttention(const Layer& l, int64_t n, int32_t first_position,
                      backend::Tensor table, int32_t table_first);
  void DeltaNet(const Layer& l, int64_t n);
  void FeedForward(const Layer& l, int64_t n);
  [[nodiscard]] backend::Norm NormOf(const backend::Weight& w) const {
    return backend::Norm::With(w, float(config_.eps));
  }

  backend::Backend* backend_ = nullptr;  // non-owning; set by Init
  Qwen35Config config_;
  Span<Layer> layers_;
  // The full-attention layers' keys and values, in layer order (KvRowBytes).
  Span<backend::Tensor> kv_caches_;
  backend::Weight embed_{}, output_norm_{}, output_{};
  int32_t max_context_ = 0, max_batch_ = 0;
  int32_t next_position_ = 0;  // the only first_position > 0 Forward accepts
  // RoPE position of cache row p for text tokens is p + rope_offset_ (<= 0;
  // images use fewer positions than rows, ARCHITECTURE 4.8). Saved with
  // the state snapshot.
  int32_t rope_offset_ = 0;
  // Activations on the backend, max_batch rows each.
  backend::Tensor x_{}, ffn_hidden_{};
  backend::Tensor q_gate_{}, q_{}, k_{}, v_{}, attention_{};  // gated attention
  backend::Tensor qkv_{}, mixed_{}, z_{}, alpha_{}, beta_{}, delta_out_{};
  backend::Tensor logits_{};  // one row: the last token
  backend::Tensor rope_{};    // max_context x rope_dims: cosines, then sines
  backend::Tensor mrope_{};   // max_batch x rope_dims: one image chunk's angles
  // Optional MTP (nextn_predict_layers >= 1) head state.
  bool enable_mtp_ = false;
  bool has_mtp_ = false;
  int32_t mtp_pos_ = 0;
  MtpLayer mtp_{};
  backend::Tensor mtp_e_{}, mtp_h_{}, mtp_normed_{}, mtp_eh_{};
  Span<float> mtp_host_;                 // 2 * dim host concat staging
  Span<float> mrope_host_, embed_host_;  // staging for mrope_ and x_
  Span<float> logits_host_;              // filled by Logits()
  Span<const float> zeros_;  // host zeros, as large as the largest state
  int32_t last_row_ = 0;     // row of x_ holding the last token
};

}  // namespace odana::models
