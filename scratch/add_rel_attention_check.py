"""One-off edit: odana_kernel_check --rel-attention (ClipQKV + RelAttention,
one token per position, as decode runs them)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "native/kernel_check.cpp"
text = path.read_text()
pairs = [
    (
        """//                           [--embed | --moe]
""",
        """//                           [--embed | --moe | --rel-attention]
""",
    ),
    (
        """//              kSituBeta, kSituLinearBeta (Inkling 2 Mini's values).
""",
        """//              kSituBeta, kSituLinearBeta (Inkling 2 Mini's values).
//     --rel-attention  ClipQKV then RelAttention for one token at each
//              position 0 .. N - 1 (the decode path), on caches of
//              "rel.ring" rows (u32 key; sliding window "rel.window", 0 =
//              full attention with log-scaled positions). Tensors "q_clip"
//              (F32 [128, heads]), "r_clip" (F32 [16, heads]), "rel_bias"
//              (F32 [16, extent]); u32 key "rel.kv_heads". X row t:
//              q (heads x 128) | r (heads x 16) | k (kv x 128) | v (kv x
//              128) | sinks (heads), before clipping. Y: N x heads x 128.
//              Constants: kRel* below (Inkling 2 Mini's values, except the
//              log-scale floor, small so short tests reach tau > 1).
""",
    ),
    (
        """enum class Op { kLinear, kEmbed, kMoe };
""",
        """// --rel-attention: Inkling 2 Mini's head size, relative dims and clips;
// the log-scale floor is 64 (the model's is 8192) so tests see tau > 1.
constexpr int64_t kRelHeadDim = 128;
constexpr int64_t kRelDims = 16;
constexpr float kRelQkClip = 22.627417f;
constexpr float kRelRClip = 8.0f;
constexpr float kRelEps = 1e-6f;
constexpr float kRelLogAlpha = 0.1f;
constexpr float kRelLogFloor = 64.0f;

enum class Op { kLinear, kEmbed, kMoe, kRelAttention };
""",
    ),
    (
        """/// Runs the chosen operation on a backend.
""",
        """/// u32 metadata value of key, or 0 when absent.
int64_t KeyInt(const gguf::File& file, Str key) {
  double value = 0;
  return odana::models::Number(file, key, &value) ? int64_t(value) : 0;
}

/// Floats [first, first + count) of row t of x (row width cols) uploaded
/// into t_out (1 row).
void UploadPart(backend::Backend& be, const std::vector<float>& x, int64_t cols,
                int64_t t, int64_t first, int64_t count, backend::Tensor out) {
  be.Upload(out, {const_cast<float*>(x.data() + t * cols + first),
                  uint64_t(count)});
}

/// ClipQKV + RelAttention per position (see the usage comment).
std::vector<float> RunRelAttention(backend::Backend& be, const gguf::File& file,
                                   const std::vector<float>& x, int64_t n) {
  const backend::Weight q_clip = Optional(file, "q_clip"_str);
  const backend::Weight r_clip = Optional(file, "r_clip"_str);
  const backend::Weight rel_bias = Optional(file, "rel_bias"_str);
  const int64_t heads = q_clip.rows;
  const int64_t kv_heads = KeyInt(file, "rel.kv_heads"_str);
  const int64_t window = KeyInt(file, "rel.window"_str);
  const int64_t ring = KeyInt(file, "rel.ring"_str);
  const int64_t q_cols = heads * kRelHeadDim, kv_cols = kv_heads * kRelHeadDim;
  const int64_t cols = q_cols + heads * kRelDims + 2 * kv_cols + heads;
  const backend::Tensor q = be.Allocate(1, q_cols);
  const backend::Tensor r = be.Allocate(1, heads * kRelDims);
  const backend::Tensor k = be.Allocate(1, kv_cols);
  const backend::Tensor v = be.Allocate(1, kv_cols);
  const backend::Tensor sinks = be.Allocate(1, heads);
  const backend::Tensor keys = be.AllocateKv(ring, kv_cols);
  const backend::Tensor values = be.AllocateKv(ring, kv_cols);
  const backend::Tensor out = be.Allocate(1, q_cols);
  const backend::ClipShape clip{heads,   kv_heads,     kRelDims,
                                kRelQkClip, kRelRClip, kRelEps,
                                window == 0, kRelLogAlpha, kRelLogFloor};
  const backend::RelAttentionShape shape{
      heads,          kv_heads, kRelDims, rel_bias.rows, window,
      float(1.0 / 11.313708498984761)};  // 1 / sqrt(128)
  std::vector<float> y(size_t(n * q_cols));
  for (int64_t t = 0; t < n; ++t) {
    int64_t at = 0;
    UploadPart(be, x, cols, t, at, q_cols, q);
    UploadPart(be, x, cols, t, at += q_cols, heads * kRelDims, r);
    UploadPart(be, x, cols, t, at += heads * kRelDims, kv_cols, k);
    UploadPart(be, x, cols, t, at += kv_cols, kv_cols, v);
    UploadPart(be, x, cols, t, at += kv_cols, heads, sinks);
    be.ClipQKV(q, r, k, v, 1, q_clip, r_clip, clip, int32_t(t), keys, values);
    be.RelAttention(q, r, sinks, 1, keys, values, rel_bias, shape, int32_t(t),
                    out);
    be.Read(out, 0, {y.data() + t * q_cols, uint64_t(q_cols)});
  }
  return y;
}

/// Runs the chosen operation on a backend.
""",
    ),
    (
        """    case Op::kMoe:
      return RunMoe(be, file, x, n);
""",
        """    case Op::kMoe:
      return RunMoe(be, file, x, n);
    case Op::kRelAttention:
      return RunRelAttention(be, file, x, n);
""",
    ),
    (
        """int64_t InputCols(Op op, const gguf::File& file) {
""",
        """int64_t InputCols(Op op, const gguf::File& file) {
  if (op == Op::kRelAttention) {
    const int64_t heads = Optional(file, "q_clip"_str).rows;
    const int64_t kv_heads = KeyInt(file, "rel.kv_heads"_str);
    return heads * (kRelHeadDim + kRelDims + 1) + 2 * kv_heads * kRelHeadDim;
  }
""",
    ),
    (
        """        "[--embed | --moe]");""",
        """        "[--embed | --moe | --rel-attention]");""",
    ),
    (
        """    if (std::strcmp(argv[i], "--moe") == 0) op = Op::kMoe;
""",
        """    if (std::strcmp(argv[i], "--moe") == 0) op = Op::kMoe;
    if (std::strcmp(argv[i], "--rel-attention") == 0) op = Op::kRelAttention;
""",
    ),
]
for old, new in pairs:
    assert text.count(old) == 1, old
    text = text.replace(old, new)
path.write_text(text)
print("ok")
