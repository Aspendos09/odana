// Method-oriented Per-Layer Embedding (PLE) blocks (ARCHITECTURE 18.4):
//   - Dense projection PLE (per-layer token table + projected hidden residual).
//   - N-gram hash PLE (multi-token XOR-hash table lookup on CPU).
// Zero model names, zero libc/STL headers (wasm32-freestanding safe).

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "base/math.h"

namespace odana::models::blocks {

inline constexpr float kPleInvSqrt2 = 0.70710678118654752440f;
inline constexpr int64_t kMaxPleNgram = 8;
inline constexpr int64_t kMaxPleHeads = 64;

struct DensePleWeights {
  int64_t ple_dim = 0;
  backend::Weight tok_embd{}, model_proj{}, proj_norm{};
};

struct DensePleLayerWeights {
  backend::Weight inp_gate, proj, post_norm;
};

struct DensePleScratch {
  backend::Tensor all{}, proj{}, g{}, p{};
};

/// Computes per-layer embedding inputs for `n` rows before the layer loop.
inline void ComputeDensePle(backend::Backend& b, const DensePleWeights& w,
                            const DensePleScratch& s, int64_t nlayers,
                            float embed_scale, float eps,
                            Span<const int32_t> tokens, bool has_tokens,
                            backend::Tensor x, int64_t n) {
  if (w.ple_dim <= 0) return;
  const int64_t ple_total = nlayers * w.ple_dim;
  b.Linear(w.model_proj, {x}, n, backend::Norm::None(),
           backend::Output::kOverwrite, {s.proj});
  b.Scale(s.proj, 0, n * ple_total, 1.0f / embed_scale);
  const backend::Tensor proj_view =
      backend::Reshape(s.proj, n * nlayers, w.ple_dim);
  b.RmsNormRows(proj_view, n * nlayers, backend::Norm::With(w.proj_norm, eps),
                {proj_view, 0});
  if (has_tokens) {
    b.Embed(w.tok_embd, tokens, s.all);
    const float tok_scale = float(Sqrt(double(w.ple_dim)));
    b.Axpby(s.all, 0, s.proj, 0, n * ple_total, tok_scale * kPleInvSqrt2,
            kPleInvSqrt2);
  } else {
    b.Axpby(s.all, 0, s.proj, 0, n * ple_total, 0.0f, kPleInvSqrt2);
  }
}

/// Applies one layer's dense PLE residual gate to `x`.
inline void ApplyDensePle(backend::Backend& b, int64_t ple_dim,
                          const DensePleLayerWeights& lw,
                          const DensePleScratch& s, int64_t layer,
                          int64_t nlayers, int64_t dim, float eps,
                          backend::Tensor x, int64_t n) {
  if (ple_dim <= 0) return;
  b.Linear(lw.inp_gate, {x}, n, backend::Norm::None(),
           backend::Output::kOverwrite, {s.g});
  b.Gelu(s.g, n, backend::GeluKind::kTanh);
  const int64_t ple_total = nlayers * ple_dim;
  for (int64_t r = 0; r < n; ++r) {
    b.ElemBinary(s.g, r * ple_dim, s.all, r * ple_total + layer * ple_dim,
                 ple_dim, 0u, 1.0f, 1.0f);
  }
  b.Linear(lw.proj, {s.g}, n, backend::Norm::None(),
           backend::Output::kOverwrite, {s.p});
  b.RmsNormRows(s.p, n, backend::Norm::With(lw.post_norm, eps), {s.p});
  b.Axpby(x, 0, s.p, 0, n * dim, 1.0f, 1.0f);
}

struct NgramPleConfig {
  int64_t ngram = 0;
  int64_t heads_per_ngram = 0;
  int64_t eos = 0;
  uint64_t multipliers[kMaxPleNgram] = {};
  uint64_t offsets[kMaxPleHeads] = {};
  uint64_t vocab_sizes[kMaxPleHeads] = {};
};

/// Computes N-gram hash PLE table row indices for the last token of `history`.
inline void ComputeNgramPleRows(const NgramPleConfig& c,
                                Span<const int32_t> history,
                                Span<int64_t> rows) {
  int64_t ctx[kMaxPleNgram] = {};
  const int64_t last = int64_t(history.size) - 1;
  ctx[0] = history[uint64_t(last)];
  bool cut = false;
  for (int64_t s = 1; s < c.ngram; ++s) {
    const int64_t t = (cut || last - s < 0) ? -1 : history[uint64_t(last - s)];
    cut = cut || t < 0 || t == c.eos;
    ctx[s] = cut ? c.eos : t;
  }
  for (int64_t n = 2; n <= c.ngram; ++n) {
    uint64_t mixed = uint64_t(ctx[0]) * c.multipliers[0];
    for (int64_t j = 1; j < n; ++j) mixed ^= uint64_t(ctx[j]) * c.multipliers[j];
    for (int64_t g = 0; g < c.heads_per_ngram; ++g) {
      const int64_t h = (n - 2) * c.heads_per_ngram + g;
      rows[uint64_t(h)] = int64_t(mixed % c.vocab_sizes[h] + c.offsets[h]);
    }
  }
}

}  // namespace odana::models::blocks
