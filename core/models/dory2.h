// NVIDIA Nemotron Labs Dory 2.0 looped hybrid decoder (GGUF arch "dory2").
//
// Architecture (verified against real Dory2.0-4B GGUF and llama.cpp
// nemotron-academia reference):
//   - Physical layers: n_input + n_recurrent + n_output, typed by layer_pattern
//     ('-' = ReLU^2 FFN, '*' = NoPE GQA, 'M' = Householder-m Gated Delta
//     Product / GDP).
//   - Virtual execution: n_input layers, then n_loops passes over the
//     n_recurrent physical layers (conditioned on sinusoidal progress + budget
//     MLP, FiLM gamma/beta/gate + optional low-rank adapter + state update),
//     then n_output layers using the last loop's condition.
//   - KV sharing: only recurrent '*' attention KV is shared across loops when
//     recurrent_kv_cache_mode == "last_loop"; GDP conv/recurrent states are
//     always per virtual layer.
//   - Pure freestanding C++ (wasm32-safe, zero raw pointers).

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "base/heap.h"
#include "gguf/gguf.h"
#include "models/gguf_lookup.h"
#include "models/model.h"

namespace odana::models {

struct Dory2Config {
  int64_t block_count = 0;  // physical layer count
  int64_t context = 0;
  int64_t dim = 0;
  int64_t ffn = 0;
  int64_t heads = 0;
  int64_t kv_heads = 0;
  int64_t head_dim = 0;
  double eps = 0;
  int64_t n_input = 0;
  int64_t n_recurrent = 0;
  int64_t n_output = 0;
  int64_t n_loops = 0;
  int64_t max_loops = 0;
  int64_t n_cond = 0;
  int64_t adapter_rank = 0;
  bool input_mixing = false;
  bool share_recurrent_kv = false;  // true iff recurrent_kv_cache_mode=="last_loop"
  int64_t conv_kernel = 0;
  int64_t inner = 0;       // vd = hv * sv
  int64_t state_size = 0;  // sk (may differ from sv)
  int64_t v_heads = 0;     // hv
  int64_t k_heads = 0;     // hk
  int64_t m = 0;           // householder_count
  Str pattern{};           // non-owning pointer into GGUF string (or copy)

  [[nodiscard]] constexpr int64_t n_virtual() const {
    return n_input + n_recurrent * n_loops + n_output;
  }
  [[nodiscard]] constexpr int64_t k_dim() const { return k_heads * state_size; }
  [[nodiscard]] constexpr int64_t v_dim() const { return inner; }
  [[nodiscard]] constexpr int64_t sv() const { return inner / v_heads; }
  [[nodiscard]] constexpr int64_t conv_channels() const {
    return m * inner + (m + 1) * k_heads * state_size;
  }
};

[[nodiscard]] const KvOverride* UnusableDory2Override(
    Span<const KvOverride> overrides);

[[nodiscard]] InitStatus ReadDory2Config(
    const gguf::File& file, Dory2Config* config,
    Span<const KvOverride> overrides = {});

class Dory2 final : public Model {
 public:
  [[nodiscard]] InitStatus Init(const gguf::File& file,
                                backend::Backend& backend, Allocator& allocator,
                                int32_t max_context, int32_t max_batch,
                                Span<const KvOverride> overrides = {});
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
  struct LinearBias {
    backend::Weight w;
    backend::Weight b;
  };
  struct PhysLayer {
    char kind;  // '-', '*', 'M'
    backend::Weight attn_norm;
    // Loop conditioning (for p >= n_input).
    bool has_cond;
    LinearBias loop_gamma, loop_beta, loop_gate, adapter_gate;
    backend::Weight adapter_up, adapter_down;
    // '-' ReLU^2 FFN.
    backend::Weight ffn_up, ffn_down;
    // '*' NoPE GQA.
    backend::Weight wq, wk, wv, wo;
    // 'M' GDP.
    backend::Weight gdp_q, gdp_k, gdp_v, gdp_z;
    backend::Weight ssm_alpha, ssm_beta, ssm_a, ssm_dt, ssm_conv, ssm_norm,
        ssm_out;
  };
  struct VirtState {
    int32_t phys;
    int32_t cond_slot;    // row index in precomputed cond_layer_*_ tables
    int32_t cache_owner;  // first virtual layer owning shared KV buffer
    backend::Tensor keys, values;       // '*' layers
    backend::Tensor conv_state, state;  // 'M' layers
  };

  [[nodiscard]] InitStatus FindWeights(const gguf::File& file,
                                       Allocator& allocator);
  [[nodiscard]] InitStatus CheckShapes() const;
  [[nodiscard]] InitStatus AllocateTensors(Allocator& allocator);
  void PrecomputeConditions(Allocator& allocator);
  template <class Fn>
  bool VisitStateTensors(Fn&& fn) const;
  void ResetStates();
  void Chunk(Span<const int32_t> tokens, int32_t first_position);
  void RunLayer(const VirtState& vs, int32_t pass, int64_t n,
                int32_t first_position);
  void RunFfn(const PhysLayer& p, int64_t n);
  void RunAttention(const PhysLayer& p, const VirtState& vs, int64_t n,
                    int32_t first_position);
  void RunGdp(const PhysLayer& p, const VirtState& vs, int64_t n);
  [[nodiscard]] bool ValidStart(int64_t n, int32_t first_position) const;
  [[nodiscard]] int32_t HeadRow(int32_t row);
  [[nodiscard]] backend::Norm NormOf(const backend::Weight& w) const {
    return backend::Norm::With(w, float(config_.eps));
  }
  void LinearWithBias(const LinearBias& lb, backend::Tensor x, int64_t n,
                      backend::Rows out);

  backend::Backend* backend_ = nullptr;
  DebugProbe* probe_ = nullptr;  // non-owning; nullptr in production
  bool probe_last_chunk_ = false;
  Dory2Config config_;
  Span<uint8_t> pattern_buf_;  // owned copy of layer_pattern
  int32_t max_context_ = 0;
  int32_t max_batch_ = 0;
  int32_t next_position_ = 0;
  int32_t last_row_ = 0;
  int32_t n_cond_slots_ = 0;

  // Global weights.
  backend::Weight embed_, output_norm_, output_;
  LinearBias cond_up_, cond_down_;
  LinearBias entry_gamma_, entry_beta_, exit_gate_, input_mix_;
  LinearBias state_update_;
  backend::Weight entry_norm_, state_alpha_;

  Span<PhysLayer> phys_;
  Span<VirtState> virt_;

  // Precomputed conditioning tables (zero trig / matvecs during decode).
  backend::Tensor alpha_;            // [1, dim] softplus(state_alpha)
  backend::Tensor entry_gamma_tbl_;  // [n_loops, dim] (1 + linear)
  backend::Tensor entry_beta_tbl_;   // [n_loops, dim]
  backend::Tensor input_mix_tbl_;    // [n_loops, dim] (if input_mixing)
  backend::Tensor exit_gate_tbl_;    // [n_loops, dim] ((k==0?1:0) + linear)
  backend::Tensor layer_gamma_tbl_;  // [n_cond_slots, dim] (1 + linear)
  backend::Tensor layer_beta_tbl_;   // [n_cond_slots, dim]
  backend::Tensor layer_gate_tbl_;   // [n_cond_slots, dim] (1 + linear)
  backend::Tensor adapter_gate_tbl_; // [n_cond_slots, adapter_rank]

  // Activation scratch (all [max_batch, ...]).
  backend::Tensor x_, residual_, input_h_, state_, loop_input_, tmp_;
  backend::Tensor adapter_h_, ffn_h_;
  backend::Tensor q_, k_, v_, attn_out_;
  backend::Tensor gdp_q_, gdp_k_, gdp_v_, gdp_z_, gdp_alpha_, gdp_beta_;
  backend::Tensor gdp_mixed_, gdp_conv_, gdn_qkv_, gdn_alpha_, gdn_out_,
      gdp_out_;
  backend::Tensor cond_in_, cond_mid_, cond_cur_;
  backend::Tensor logits_;
  Span<float> logits_host_;
};

}  // namespace odana::models
