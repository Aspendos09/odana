// Method-oriented Gated DeltaNet / Gated Attention / Interleaved M-RoPE /
// NextN MTP building blocks (ARCHITECTURE 18.4). Zero model names, zero
// libc/STL headers (wasm32-freestanding safe; zero raw owning pointers).

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "base/math.h"

namespace odana::models::blocks {

/// Hyperparameters of a Gated DeltaNet / DeltaProduct recurrent mixer.
struct DeltaNetParams {
  int64_t conv_kernel = 0;
  int64_t state = 0;
  int64_t k_heads = 0;
  int64_t v_heads = 0;
  int64_t inner = 0;
  int64_t hadamard_block_size = 0;

  [[nodiscard]] constexpr int64_t conv_channels() const {
    return 2 * k_heads * state + inner;
  }
  [[nodiscard]] constexpr bool valid() const {
    return conv_kernel > 1 && state > 0 && k_heads > 0 && v_heads > 0 &&
           v_heads % k_heads == 0 && inner == v_heads * state &&
           hadamard_block_size >= 0;
  }
};

constexpr int64_t DeltaNetConvChannels(int64_t k_heads, int64_t state,
                                       int64_t inner) {
  return 2 * k_heads * state + inner;
}

constexpr int64_t DeltaProductConvChannels(int64_t m, int64_t k_heads,
                                           int64_t state, int64_t inner) {
  return m * inner + (m + 1) * k_heads * state;
}

static_assert(DeltaNetConvChannels(4, 16, 128) == 256);
static_assert(DeltaProductConvChannels(3, 2, 16, 32) == 224);

struct DeltaNetWeights {
  backend::Weight qkv, z, alpha, beta, conv, decay, dt_bias, ssm_norm, ssm_out;
};

struct DeltaNetScratch {
  backend::Tensor qkv, mixed, z, alpha, beta, delta_out;
};

/// Executes one Gated DeltaNet layer: linear projections -> causal conv+SiLU
/// -> recurrent scan -> gated RMSNorm -> optional FWHT -> residual output.
inline void RunGatedDeltaNet(backend::Backend& b, const DeltaNetParams& p,
                             float eps, const DeltaNetWeights& w,
                             const DeltaNetScratch& s,
                             backend::Norm attn_norm, backend::Tensor conv_state,
                             backend::Tensor state, backend::Tensor x,
                             int64_t n) {
  const backend::Weight weights[] = {w.qkv, w.z, w.alpha, w.beta};
  const backend::Rows outputs[] = {{s.qkv}, {s.z}, {s.alpha}, {s.beta}};
  b.LinearMany({weights, 4}, {x}, n, attn_norm, {outputs, 4});
  b.CausalConvSilu(s.qkv, n, w.conv, conv_state, s.mixed);
  const backend::DeltaNetShape shape{p.k_heads, p.v_heads, p.state, p.state,
                                     eps};
  b.GatedDeltaNet(s.mixed, s.alpha, s.beta, n, w.dt_bias, w.decay, shape, state,
                  s.delta_out);
  b.GatedRmsNorm(s.delta_out, n, backend::Norm::With(w.ssm_norm, eps), p.state,
                 s.z);
  if (p.hadamard_block_size > 0 &&
      s.delta_out.cols % p.hadamard_block_size == 0) {
    b.HadamardTransform(s.delta_out, n, p.hadamard_block_size, nullptr,
                        s.delta_out);
  }
  b.Linear(w.ssm_out, {s.delta_out}, n, backend::Norm::None(),
           backend::Output::kAdd, {x});
}

/// Executes one sigmoid-gated full-attention layer (q rows hold [q | gate]).
inline void RunGatedAttention(
    backend::Backend& b, int64_t heads, int64_t kv_heads, int64_t head_dim,
    int64_t rope_dims, int64_t hadamard_block_size, float eps,
    backend::Norm attn_norm, const backend::Weight& wq,
    const backend::Weight& wk, const backend::Weight& wv,
    const backend::Weight& wq_norm, const backend::Weight& wk_norm,
    const backend::Weight& wo, backend::Tensor q_gate, backend::Tensor q,
    backend::Tensor k, backend::Tensor v, backend::Tensor keys,
    backend::Tensor values, backend::Tensor attention, backend::Tensor x,
    int64_t n, int32_t first_position, backend::Tensor rope_table,
    int32_t table_first) {
  const backend::Weight weights[] = {wq, wk, wv};
  const backend::Rows outputs[] = {{q_gate}, {k}, {v}};
  b.LinearMany({weights, 3}, {x}, n, attn_norm, {outputs, 3});
  b.HeadNormRopeQKV({q_gate, 0, 2 * head_dim},
                    backend::Norm::With(wq_norm, eps), {q}, {k, 0, head_dim},
                    backend::Norm::With(wk_norm, eps), {keys, first_position},
                    v, {values, first_position}, n, head_dim, rope_dims,
                    rope_table, table_first);
  const backend::AttentionShape shape{heads, kv_heads, head_dim,
                                      float(1.0 / Sqrt(double(head_dim)))};
  b.Attention(q, n, keys, values, shape, first_position, attention);
  b.SigmoidGate(attention, n, {q_gate, head_dim, 2 * head_dim}, head_dim);
  if (hadamard_block_size > 0 && attention.cols % hadamard_block_size == 0) {
    b.HadamardTransform(attention, n, hadamard_block_size, nullptr, attention);
  }
  b.Linear(wo, {attention}, n, backend::Norm::None(), backend::Output::kAdd,
           {x});
}

/// Fills interleaved 3-axis M-RoPE table (cos, sin) for `n` rows.
inline void FillInterleavedMRope(double base, int64_t dims,
                                 const int64_t sections[3],
                                 Span<const int32_t> positions, int64_t n,
                                 int64_t start, Span<float> out) {
  const int64_t half = dims / 2;
  for (int64_t r = 0; r < n; ++r) {
    const int32_t* p = positions.data + 3 * r;
    for (int64_t i = 0; i < half; ++i) {
      int64_t axis = 0;
      if (i % 3 == 1 && i < 3 * sections[1]) axis = 1;
      if (i % 3 == 2 && i < 3 * sections[2]) axis = 2;
      const double freq = Pow(base, -2.0 * double(i) / double(dims));
      const double angle = double(start + p[axis]) * freq;
      out[uint64_t(r * dims + i)] = float(Cos(angle));
      out[uint64_t(r * dims + half + i)] = float(Sin(angle));
    }
  }
}

struct MtpWeights {
  backend::Weight eh_proj, enorm, hnorm, shared_head_norm;
};

struct MtpScratch {
  backend::Tensor e, h, normed, eh;
  Span<float> host;
};

}  // namespace odana::models::blocks
