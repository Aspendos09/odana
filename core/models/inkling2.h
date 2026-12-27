// Inkling 2 Mini graph (GGUF architecture "inkling2_loop"), over batches of
// tokens. Math: docs/RESEARCH.md section 13.1 (from llama.cpp
// src/models/inkling2.cpp and inkling2-loop.cpp); code layout and backend
// operations: docs/ARCHITECTURE.md section 5.3.8.
//
// Layers 0 .. loop_start - 1 run once, loop_start .. loop_end - 1 run
// loop_count times (each pass restarts from the prelude output; passes > 0
// mix cross-pass messages into their inputs through learned controllers),
// loop_end .. layers - 1 run once: 48 layer applications for the 24 physical
// layers, sharing weights, each with its own KV cache and convolution states.
// A layer: depth mix of the block stack -> (controller) -> Q, K, V, R, sinks
// -> short convolutions of K and V -> clipping -> relative-bias attention with
// a sink -> sigmoid gate -> output projection + short convolution -> residual
// (or a new block every attn_res_block_size layers) -> depth mix ->
// (controller) -> MoE FFN -> short convolution -> residual. Output: depth mix,
// norm, lm_head on the last token, softcap, the unpadded vocabulary.
//
// Inputs: a parsed gguf::File, a Backend that Supports(Feature::kInkling), an
// Allocator for small host tables. Forward(tokens, first_position) accepts
// first_position 0 (states are cleared) or the position after the last
// processed token, like Qwen35 (convolution states cannot be rewound).
// Prompts run in chunks of max_batch tokens.
//
// KV caches: full-attention applications keep max_context rows; sliding ones
// a ring of window + max_batch rows (position p at row p % rows).
//
// What it leaves to others: speed (MoE GEMM for prompts, split attention),
// sampling, the tokenizer (engine).
//
// Extending: a non-looped Inkling 2 ("inkling2") is loop_count = 1 without
// controllers; set loop_start = loop_end = 0.

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "base/heap.h"
#include "gguf/gguf.h"
#include "models/gguf_lookup.h"
#include "models/model.h"

namespace odana::models {

/// Inkling 2 hyperparameters (GGUF keys inkling2_loop.*, RESEARCH 13).
struct Inkling2Config {
  static constexpr int64_t kMaxLayers = 64;
  int64_t layers = 0, dim = 0, heads = 0, kv_heads = 0, head_dim = 0;
  int64_t experts = 0, used = 0, ff = 0;
  int64_t vocab = 0, vocab_unpadded = 0, context = 0;
  int64_t loop_start = 0, loop_end = 0, loop_count = 1, gate_rank = 0;
  int64_t window = 0, conv = 0, block_size = 0, n_rel = 0, extent = 0;
  int64_t log_floor = 0;
  double eps = 0, qk_clip = 0, rel_clip = 0, log_alpha = 0, softcap = 0;
  double weights_scale = 0, situ_beta = 0, situ_linear_beta = 0;
  bool sliding[kMaxLayers] = {};

  /// Layer applications per token (cache slots): 24 + 2 * 12 = 48.
  [[nodiscard]] constexpr int64_t applications() const {
    return layers + (loop_count - 1) * (loop_end - loop_start);
  }
};

/// Reads Inkling2Config; kMissingKey when a key is missing or a size is
/// inconsistent (e.g. heads not a multiple of kv_heads, head_dim != 128).
[[nodiscard]] InitStatus ReadInkling2Config(const gguf::File& file,
                                            Inkling2Config* config);

class Inkling2 final : public Model {
 public:
  [[nodiscard]] InitStatus Init(const gguf::File& file,
                                backend::Backend& backend, Allocator& allocator,
                                int32_t max_context, int32_t max_batch);
  [[nodiscard]] int32_t Forward(Span<const int32_t> tokens,
                                int32_t first_position) override;
  [[nodiscard]] bool ForwardGreedyAll(Span<const int32_t> tokens,
                                      int32_t first_position,
                                      Span<int32_t> out_tokens) override;
  [[nodiscard]] bool ForwardNoHead(Span<const int32_t> tokens,
                                   int32_t first_position) override;
  [[nodiscard]] int32_t ForwardEmbeddings(const EmbeddingInput& input,
                                          int32_t first_position) override;
  [[nodiscard]] Span<const float> Logits() override;
  [[nodiscard]] Span<const float> EarlyLogits() const override;
  [[nodiscard]] Span<const float> MidLogits() const override;
  [[nodiscard]] int64_t vocab() const override {
    return config_.vocab_unpadded;
  }
  [[nodiscard]] int64_t max_context() const override { return max_context_; }
  [[nodiscard]] int64_t StateBytes() const override;
  [[nodiscard]] bool SaveState(Span<uint8_t> dst) override;
  [[nodiscard]] bool RestoreState(Span<const uint8_t> src,
                                  int32_t position) override;
  /// A ring holds window + batch rows: that many tokens past a mark overwrite
  /// only rows its window no longer sees.
  [[nodiscard]] int64_t MaxRewind() const override { return max_batch_; }
  [[nodiscard]] bool Mark(int index) override;
  [[nodiscard]] bool Rewind(int index, int32_t position) override;
  [[nodiscard]] bool ShiftState(Span<uint8_t> state,
                                int64_t count) const override;
  [[nodiscard]] bool SpliceState(Span<uint8_t> state,
                                 Span<const uint8_t> earlier, int64_t first,
                                 int64_t end) const override;
  [[nodiscard]] bool SetLoopContrast(LoopContrast mode, float omega,
                                     float sure) override;
  [[nodiscard]] int64_t KvRowBytes() const override;
  [[nodiscard]] bool SaveKvRows(int64_t first, int64_t count,
                                Span<uint8_t> dst) override;
  [[nodiscard]] bool SliceKvRows(Span<const uint8_t> src, int64_t src_count,
                                 int64_t first, int64_t count,
                                 Span<uint8_t> dst) const override;
  [[nodiscard]] bool RestoreKvRows(int64_t first, int64_t count,
                                   Span<const uint8_t> src) override;
  [[nodiscard]] bool CanChain() const override;
  [[nodiscard]] bool ChainStep(int32_t position) override;
  [[nodiscard]] int32_t ChainWait() override;
  void SetDebugProbe(DebugProbe* probe) override { probe_ = probe; }
  [[nodiscard]] DebugTopology DescribeTopology() const override;

 private:
  // Decode steps queued at once by ChainStep (ARCHITECTURE 5.3.10): fewer
  // than the backend's device token ring (4 slots).
  static constexpr int kMaxChain = 3;

  static constexpr int kControllers = 4;  // Q, K, V, FFN (llama.cpp order)
  static constexpr int kMaxBlocks = 8;    // depth_mix states - 1
  static constexpr int kStates = 4;       // convolution states of a Slot

  struct Layer {  // one physical layer; trivial for AllocateSpan
    bool sliding;
    backend::Weight q, k, v, out, gate, q_clip, sink, rel, rel_bias, rel_clip;
    backend::Weight k_conv, v_conv, attn_post_conv, ffn_post_conv;
    backend::Weight attn_norm, q_norm, k_norm, v_norm;  // sliding: attn_norm
    backend::Weight k_conv_proj, v_conv_proj;           // full attention only
    backend::Weight attn_res_query, ffn_res_query;      // first: rows 0 at 0
    backend::Weight ffn_norm, router, probs_bias, gate_up, gate_up_scale;
    backend::Weight down, down_scale;
    // Loop core layers only: message queries and controllers (rows 0 else).
    backend::Weight msg_query;
    backend::Weight ctrl_down[kControllers], ctrl_gain[kControllers],
        ctrl_forget[kControllers];
  };
  struct Slot {  // one layer application: its caches and states
    bool sliding;
    backend::Tensor keys, values;  // ring or full-context KV cache
    backend::Tensor k_state, v_state, attn_state, ffn_state;  // 3 x channels
  };
  /// The physical layer and pass of application `slot` order (visit order).
  struct Visit {
    int64_t layer;  // physical layer
    int64_t slot;   // cache slot (llama.cpp il)
    int64_t pass;   // loop pass (0 outside the loop core)
  };

  [[nodiscard]] InitStatus FindWeights(const gguf::File& file);
  [[nodiscard]] InitStatus AllocateTensors(Allocator& allocator);
  /// Calls fn(offset, rows, row bytes) for every sliding cache in a SaveState
  /// snapshot; false when state_bytes is not StateBytes().
  template <class Fn>
  bool VisitRings(uint64_t state_bytes, Fn&& fn) const;
  template <class Fn>
  bool VisitStateTensors(Fn&& fn) const;
  void ResetStates();
  /// Copies every convolution state to (keep) or from mark `index`.
  void CopyMark(int index, bool keep);
  /// Embeds tokens (or, when tokens is empty, one row from the device
  /// token) and runs all layer applications on n rows.
  void Chunk(Span<const int32_t> tokens, int64_t n, int32_t first_position);
  /// Runs all layer applications (prelude, loop core passes, epilogue) on x_.
  void Layers(int64_t n, int32_t first_position);
  /// Output head of the last chunk's last row: depth mix, lm_head, softcap.
  void Head();
  /// One layer application on x_ (n rows); `messages` when pass > 0.
  void ApplyLayer(const Visit& visit, int64_t n, int32_t first_position,
                  bool messages);
  /// The layers behind the loop core on x_ (n rows). keep: also stores what
  /// EarlyExit needs to run them again for the same position (one row).
  void Epilogue(int64_t n, int32_t first_position, bool keep);
  /// ClipQKV for layer l: q_, r_ in place, k and v into slot s's caches.
  void WriteKv(const Layer& l, const Slot& s, backend::Tensor k,
               backend::Tensor v, int64_t n, int32_t first_position);
  /// Copies the epilogue's convolution states to (keep) or from exit_states_;
  /// after: the set taken behind the real epilogue, else the one before it.
  void CopyExitStates(bool keep, bool after);
  /// LoopCD, one row: keeps a loop pass's stream and its blocks (from
  /// first_block on).
  void KeepPassTo(backend::Tensor x_dst, backend::Tensor blocks_dst,
                  int64_t first_block);
  /// Runs epilogue and head from a saved pass's stream into dst (leaves the
  /// caller to restore real epilogue states/KV via RestoreAfterEarlyExit).
  void RunEarlyExit(backend::Tensor x_src, backend::Tensor blocks_src,
                    Span<float> dst, int32_t position);
  void RestoreAfterEarlyExit(int32_t position);
  /// LoopCD kLogits, after the real step at `position`: epilogue and head on
  /// the first pass's stream, logits into exit_logits_host_. The convolution
  /// states and KV row `position` hold the real step's values again after it.
  void EarlyExit(int32_t position);
  /// h += omega * (h - h_1) on x_ and the core's blocks (from first_block on).
  void ContrastHidden(int64_t first_block);
  /// Reads logits_host_ and returns the greedy token plus p(top1) - p(top2).
  [[nodiscard]] bool Top2Lead(int32_t* top_out, double* lead_out) const;
  /// Fills logits_host_ with z + omega_a * (z - z_1), or with z when the model
  /// is sure (contrast_sure_); its argmax.
  [[nodiscard]] int32_t ContrastLogits(int32_t position);
  /// 3-pass sign-aware Aitken acceleration (aligned) / clamped fixed-point
  /// damping (oscillating); fills exit_logits_host_ (p1) & mid_logits_host_
  /// (p2).
  [[nodiscard]] int32_t ContrastAitken(int32_t position);
  /// Pushes x_ rows as the next block of the stack.
  void PushBlock(int64_t n);
  [[nodiscard]] backend::Norm NormOf(const backend::Weight& w) const {
    return backend::Norm::With(w, float(config_.eps));
  }

  backend::Backend* backend_ = nullptr;  // non-owning; set by Init
  Inkling2Config config_;
  Span<Layer> layers_;
  Span<Slot> slots_;
  // Full-attention slots' keys and values, in slot order (KvRowBytes).
  Span<backend::Tensor> kv_caches_;
  backend::Weight embed_{}, embed_norm_{}, output_{}, output_norm_{};
  backend::Weight output_res_query_{};
  int32_t max_context_ = 0, max_batch_ = 0;
  int32_t next_position_ = 0;
  int64_t blocks_ = 0;       // blocks on the stack
  int64_t bank_blocks_ = 0;  // blocks in bank_ (loop passes > 0)
  // Activations (max_batch rows unless noted).
  backend::Tensor x_{}, embed_rows_{};
  backend::Tensor stack_{};     // kMaxBlocks * max_batch rows: block b at b * B
  backend::Tensor mixed_{};     // 3 * max_batch rows: depth-mix outputs
  backend::Tensor ctl_{};       // 3 * max_batch rows: controlled inputs
  backend::Tensor messages_{};  // kControllers * max_batch rows
  backend::Tensor bank_{}, bank_out_{}, prelude_x_{};
  backend::Tensor q_{}, k_raw_{}, v_raw_{}, k_{}, v_{}, k_dyn_{}, v_dyn_{};
  backend::Tensor r_{}, sinks_{}, gate_{}, attention_{}, proj_{};
  backend::Tensor ffn_in_{}, moe_out_{};
  backend::Tensor logits_{};  // one row: the last token (padded vocabulary)
  Span<float> logits_host_;
  Span<const float> zeros_;  // host zeros for the convolution states
  // LoopCD: the first pass's stream (one row), its blocks (one row each) and
  // their first index; per epilogue layer the K and V rows ClipQKV was given
  // and the convolution states before and after the real step.
  LoopContrast contrast_ = LoopContrast::kOff;
  float contrast_omega_ = 0, contrast_sure_ = 1;
  bool contrasting_ = false;  // this Forward is contrasted
  bool contrasted_ = false;   // logits_host_ holds the last contrasted row
  bool early_valid_ = false;  // exit_logits_host_ matches the last Forward
  bool mid_valid_ = false;    // mid_logits_host_ matches the last Forward
  backend::Tensor exit_x_{}, exit_blocks_{};
  backend::Tensor mid_x_{}, mid_blocks_{};
  int64_t exit_first_block_ = 0;
  Span<backend::Tensor> exit_states_;  // 2 sets of kStates per epilogue layer
  Span<backend::Tensor> exit_kv_;      // K, V per epilogue layer, one row each
  Span<float> exit_logits_host_;
  Span<float> mid_logits_host_;
  // Convolution states of kMarks marks, slot after slot: K and V states
  // (kv_cols wide) and attention and FFN states (dim wide).
  backend::Tensor mark_kv_{}, mark_dim_{};
  int32_t mark_pos_[kMarks] = {-1, -1};
  int32_t last_row_ = 0;
  // Queued chained steps, oldest at chain_head_ (a ring of kMaxChain).
  backend::StepTicket chain_[kMaxChain] = {};
  int chain_head_ = 0, chain_count_ = 0;
  DebugProbe* probe_ = nullptr;  // non-owning; nullptr in production
  bool probe_last_chunk_ = false;
};

}  // namespace odana::models
