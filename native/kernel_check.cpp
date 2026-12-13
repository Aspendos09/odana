// odana_kernel_check: runs one backend operation on weights from a GGUF file,
// so tests can check a kernel on the real GPU without a model (ARCHITECTURE
// 5.3.8).
//
// Usage: odana_kernel_check W.gguf X.bin N Y.bin [--vulkan] [--fast]
//                           [--embed | --gate-up | --zeros
//                            | --moe [--decode-loop R] [--profile]
//                            | --rel-attention | --depth-mix | --loop-control
//                            | --full-attention [--repeat R] [--profile]]
//                           [--batch B] [--two-backends]
//   W.gguf  weights by name (cols = ne[0], rows = the other dims multiplied)
//   X.bin   N x cols float32 input rows, row-major (little-endian)
//   Y.bin   written, float32:
//     default  Linear of tensor "w": N x rows, Y[t] = W . X[t]
//     --embed  Embed of tensor "w": rows 0 .. N - 1 of W (N x cols; X unused)
//     --gate-up  GateUp (no input norm) of tensors "gate" and "up" (same
//              shape, any type): N x rows, Y[t] = silu(Wg . X[t]) * (Wu . X[t])
//     --zeros  a fresh Allocate of N x cols (the cols of "w"), read back
//              unwritten: the backend contract says it is zero-filled (X
//              unused)
//     --moe    MoeFfn (no input norm) of "router" (F32, experts rows),
//              optional "probs_b" (F32 [experts]), "gate_up" (experts x 2 ff
//              rows), optional "gate_up_s" (F32 [experts]), "down" (experts x
//              dim rows, ff cols), optional "down_s"; N x dim. Fixed shape
//              constants: kMoeUsed experts per token, kMoeWeightsScale,
//              kSituBeta, kSituLinearBeta (Inkling 2 Mini's values).
//              With --decode-loop R (profiling harness, ARCHITECTURE 5.3.9)
//              each row is its own one-token MoeFfn, as decode runs it, and
//              the N calls repeat R times, each followed by a row read
//              (a submit and wait, as decode); Y holds the last repetition and
//              "decode-loop: R*N calls" is printed. --profile (Vulkan) then
//              prints the per-kernel GPU times per call.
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
//     --depth-mix  DepthMix (Inkling 2 Mini attention over depth) of tensor
//              "query" (F32, queries rows of dim) over u32 key "depth.blocks"
//              stacked states plus the current one, eps kDepthEps. X row t:
//              the blocks stacked states then the current state (dim each).
//              Y: N x queries x dim. Runs B tokens per call (--batch).
//     --loop-control  LoopControlMany (Inkling 2 Mini loop controllers)
//              of u32 key "ctrl.jobs" J jobs (0 counts as 1); job j has F32
//              tensors "down<j>" (rank rows, 2 dim cols), "gain<j>" and
//              "forget<j>" (dim rows, rank cols), eps kCtrlEps. X row t:
//              x_0, m_0, x_1, m_1, ... (dim each). Y: N x J x dim. B tokens
//              per call; job j's x, m and out sit at rows (kCtrlXFirst + j),
//              (kCtrlMFirst + j) and (kCtrlOutFirst + j) times B of one x,
//              one m and one out tensor, or out is x when u32 key
//              "ctrl.in_place" is 1 (one job only).
//     --full-attention  FullAttention (vision encoders, non-causal) among
//              the N rows, u32 keys "attn.heads", "attn.kv_heads",
//              "attn.head_dim", scale 1 / sqrt(head_dim). X row t: q (heads
//              x head_dim) | k (kv_heads x head_dim) | v (kv_heads x
//              head_dim), read as strided heads of one tensor at their
//              offsets. Y: N x heads x head_dim. --repeat R runs the call R
//              times (timing; --profile prints the per-call GPU times).
// --device-profile (Vulkan): after Init, prints "profile: <family, subgroup
// sizes, features, tuning>" (VkBackend::device_profile, ARCHITECTURE
// 5.3.11) and exits; X.bin, N and Y.bin are not used. ODANA_VK_TUNE applies.
// --two-backends (Vulkan): a second VkBackend on the same file is opened
// after the first, runs the operation, and is destroyed; then the first runs
// it again and that result is written (the language model and the vision
// encoder share a process this way; each backend owns its Vulkan function
// table, ARCHITECTURE 5.3).
// Without --vulkan the CPU backend runs; with it the Vulkan device that
// ODANA_VK_DEVICE selects (the real GPU by default). Prints "ok on DEVICE", or
// an error and exits 1 (e.g. "Vulkan: unsupported ggml tensor type ..." for a
// type the backend does not have yet).
// Leaves to others: the expected values (the Python tests compute them).
//
// Extending: a new checked operation is a Run<Op> function and a flag here.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "backend/cpu_backend.h"
#include "base/heap.h"
#include "gguf/gguf.h"
#include "models/gguf_lookup.h"
#ifdef ODANA_WITH_VULKAN
#include "vulkan/vk_backend.h"
#endif

namespace {

using odana::Bytes;
using odana::Str;
using odana::operator""_str;
namespace backend = odana::backend;
namespace gguf = odana::gguf;

// Inkling 2 Mini's MoE constants (RESEARCH 13): 8 of the experts, weights
// normalized then x8, situ softcaps 4 (gate) and 25 (up).
constexpr int64_t kMoeUsed = 8;
constexpr float kMoeWeightsScale = 8.0f;
constexpr float kSituBeta = 4.0f;
constexpr float kSituLinearBeta = 25.0f;

// --rel-attention: Inkling 2 Mini's head size, relative dims and clips;
// the log-scale floor is 64 (the model's is 8192) so tests see tau > 1.
constexpr int64_t kRelHeadDim = 128;
constexpr int64_t kRelDims = 16;
constexpr float kRelQkClip = 22.627417f;
constexpr float kRelRClip = 8.0f;
constexpr float kRelEps = 1e-6f;
constexpr float kRelLogAlpha = 0.1f;
constexpr float kRelLogFloor = 64.0f;

// --depth-mix: Inkling 2 Mini's RMS norm epsilon for the depth states.
constexpr float kDepthEps = 1e-6f;

// --loop-control: Inkling 2 Mini's controller epsilon, and nonzero row
// offsets (in batches) so the kernels' first-row arguments are exercised.
constexpr float kCtrlEps = 1e-6f;
constexpr int64_t kCtrlXFirst = 1;
constexpr int64_t kCtrlMFirst = 2;
constexpr int64_t kCtrlOutFirst = 1;

enum class Op {
  kLinear,
  kEmbed,
  kGateUp,
  kZeros,
  kMoe,
  kRelAttention,
  kDepthMix,
  kLoopControl,
  kFullAttention
};

/// The whole file; empty when it cannot be read.
std::vector<uint8_t> ReadFile(const char* path) {
  std::vector<uint8_t> data;
  FILE* f = std::fopen(path, "rb");
  if (f == nullptr) return data;
  std::fseek(f, 0, SEEK_END);
  const long size = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (size > 0) {
    data.resize(size_t(size));
    if (std::fread(data.data(), 1, data.size(), f) != data.size()) data.clear();
  }
  std::fclose(f);
  return data;
}

int Fail(const std::string& message) {
  std::fprintf(stderr, "%s\n", message.c_str());
  return 1;
}

/// The weight called name, or an empty Weight (rows 0) when absent.
backend::Weight Optional(const gguf::File& file, Str name) {
  bool found = true;
  const backend::Weight w = odana::models::FindWeight(file, name, found);
  return found ? w : backend::Weight{};
}

/// Rows 0 .. n - 1 of `t` (cols floats each) read back from the backend.
std::vector<float> ReadRows(backend::Backend& be, backend::Tensor t,
                            int64_t n) {
  std::vector<float> y(size_t(n * t.cols));
  for (int64_t r = 0; r < n; ++r) {
    be.Read(t, r, {y.data() + r * t.cols, uint64_t(t.cols)});
  }
  return y;
}

/// x (n rows of cols floats) uploaded to a new backend tensor.
backend::Tensor UploadRows(backend::Backend& be, const std::vector<float>& x,
                           int64_t n, int64_t cols) {
  const backend::Tensor t = be.Allocate(n, cols);
  be.Upload(t, {const_cast<float*>(x.data()), uint64_t(n * cols)});
  return t;
}

/// Rows 0 .. n - 1 of w through the backend's Embed.
std::vector<float> RunEmbed(backend::Backend& be, const backend::Weight& w,
                            int64_t n) {
  std::vector<int32_t> tokens(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) tokens[size_t(i)] = int32_t(i);
  const backend::Tensor out = be.Allocate(n, w.cols);
  be.Embed(w, {tokens.data(), uint64_t(n)}, out);
  return ReadRows(be, out, n);
}

/// y = W x for n rows.
std::vector<float> RunLinear(backend::Backend& be, const backend::Weight& w,
                             const std::vector<float>& x, int64_t n) {
  const backend::Tensor xt = UploadRows(be, x, n, w.cols);
  const backend::Tensor yt = be.Allocate(n, w.rows);
  be.Linear(w, {xt, 0}, n, backend::Norm::None(), backend::Output::kOverwrite,
            {yt, 0});
  return ReadRows(be, yt, n);
}

/// out = silu(Wg x) * (Wu x) for n rows, through the backend's GateUp.
std::vector<float> RunGateUp(backend::Backend& be, const gguf::File& file,
                             const std::vector<float>& x, int64_t n) {
  const backend::Weight gate = Optional(file, "gate"_str);
  const backend::Weight up = Optional(file, "up"_str);
  const backend::Tensor xt = UploadRows(be, x, n, gate.cols);
  const backend::Tensor yt = be.Allocate(n, gate.rows);
  be.GateUp(gate, up, xt, n, backend::Norm::None(), yt);
  return ReadRows(be, yt, n);
}

/// A fresh n x cols tensor read back without writing it (must be zeros).
std::vector<float> RunZeros(backend::Backend& be, int64_t n, int64_t cols) {
  return ReadRows(be, be.Allocate(n, cols), n);
}

/// MoeFfn of the named MoE tensors (see the usage comment) for n rows.
std::vector<float> RunMoe(backend::Backend& be, const gguf::File& file,
                          const std::vector<float>& x, int64_t n) {
  const backend::Weight router = Optional(file, "router"_str);
  const backend::Weight down = Optional(file, "down"_str);
  const backend::MoeShape shape{router.rows, kMoeUsed,         down.cols,
                                kMoeWeightsScale, kSituBeta, kSituLinearBeta};
  const int64_t dim = router.cols;
  const backend::Tensor xt = UploadRows(be, x, n, dim);
  const backend::Tensor yt = be.Allocate(n, dim);
  be.MoeFfn(xt, n, backend::Norm::None(), router, Optional(file, "probs_b"_str),
            Optional(file, "gate_up"_str), Optional(file, "gate_up_s"_str), down,
            Optional(file, "down_s"_str), shape, backend::Output::kOverwrite,
            {yt, 0});
  return ReadRows(be, yt, n);
}

/// MoeFfn of each row on its own (the decode path), the n calls repeated
/// `repeats` times; the rows of the last repetition. Inputs are uploaded
/// once, so the loop holds only MoE dispatches (for timers and RGP).
std::vector<float> RunMoeDecodeLoop(backend::Backend& be,
                                    const gguf::File& file,
                                    const std::vector<float>& x, int64_t n,
                                    int64_t repeats) {
  const backend::Weight router = Optional(file, "router"_str);
  const backend::Weight down = Optional(file, "down"_str);
  const backend::MoeShape shape{router.rows, kMoeUsed,         down.cols,
                                kMoeWeightsScale, kSituBeta, kSituLinearBeta};
  const int64_t dim = router.cols;
  std::vector<backend::Tensor> rows;
  for (int64_t r = 0; r < n; ++r) {
    const std::vector<float> row(x.begin() + r * dim, x.begin() + (r + 1) * dim);
    rows.push_back(UploadRows(be, row, 1, dim));
  }
  const backend::Tensor yt = be.Allocate(n, dim);
  std::vector<float> readback(static_cast<size_t>(dim));
  for (int64_t rep = 0; rep < repeats; ++rep) {
    for (int64_t r = 0; r < n; ++r) {
      be.MoeFfn(rows[size_t(r)], 1, backend::Norm::None(), router,
                Optional(file, "probs_b"_str), Optional(file, "gate_up"_str),
                Optional(file, "gate_up_s"_str), down,
                Optional(file, "down_s"_str), shape,
                backend::Output::kOverwrite, {yt, r});
      // One submit and wait per call, as decode reads its logits back: keeps
      // command buffers small (an RGP capture of one huge buffer hung).
      be.Read(yt, r, {readback.data(), uint64_t(dim)});
    }
  }
  std::printf("decode-loop: %lld calls\n", static_cast<long long>(repeats * n));
  return ReadRows(be, yt, n);
}

/// u32 metadata value of key, or 0 when absent.
int64_t KeyInt(const gguf::File& file, Str key) {
  double value = 0;
  return odana::models::Number(file, key, &value) ? int64_t(value) : 0;
}

/// Upload slice [first, first + count) across rows [pos, pos + m) of x.
void UploadBatchPart(backend::Backend& be, const std::vector<float>& x,
                     int64_t cols, int64_t pos, int64_t m, int64_t first,
                     int64_t count, backend::Tensor out) {
  std::vector<float> buf(size_t(m * count));
  for (int64_t r = 0; r < m; ++r) {
    std::memcpy(buf.data() + r * count, x.data() + (pos + r) * cols + first,
                size_t(count) * sizeof(float));
  }
  be.Upload(out, {buf.data(), uint64_t(buf.size())});
}

/// ClipQKV + RelAttention in chunks of `batch` positions.
std::vector<float> RunRelAttention(backend::Backend& be, const gguf::File& file,
                                   const std::vector<float>& x, int64_t n,
                                   int64_t batch) {
  const backend::Weight q_clip = Optional(file, "q_clip"_str);
  const backend::Weight r_clip = Optional(file, "r_clip"_str);
  const backend::Weight rel_bias = Optional(file, "rel_bias"_str);
  const int64_t heads = q_clip.rows;
  const int64_t kv_heads = KeyInt(file, "rel.kv_heads"_str);
  const int64_t window = KeyInt(file, "rel.window"_str);
  const int64_t ring = KeyInt(file, "rel.ring"_str);
  const int64_t q_cols = heads * kRelHeadDim, kv_cols = kv_heads * kRelHeadDim;
  const int64_t cols = q_cols + heads * kRelDims + 2 * kv_cols + heads;
  const backend::Tensor q = be.Allocate(batch, q_cols);
  const backend::Tensor r = be.Allocate(batch, heads * kRelDims);
  const backend::Tensor k = be.Allocate(batch, kv_cols);
  const backend::Tensor v = be.Allocate(batch, kv_cols);
  const backend::Tensor sinks = be.Allocate(batch, heads);
  const backend::Tensor keys = be.AllocateKv(ring, kv_cols);
  const backend::Tensor values = be.AllocateKv(ring, kv_cols);
  const backend::Tensor out = be.Allocate(batch, q_cols);
  const backend::ClipShape clip{heads,   kv_heads,     kRelDims,
                                kRelQkClip, kRelRClip, kRelEps,
                                window == 0, kRelLogAlpha, kRelLogFloor};
  const backend::RelAttentionShape shape{
      heads,          kv_heads, kRelDims, rel_bias.rows, window,
      float(1.0 / 11.313708498984761)};  // 1 / sqrt(128)
  std::vector<float> y(size_t(n * q_cols));
  for (int64_t pos = 0; pos < n; pos += batch) {
    const int64_t m = std::min(batch, n - pos);
    int64_t at = 0;
    UploadBatchPart(be, x, cols, pos, m, at, q_cols, q);
    UploadBatchPart(be, x, cols, pos, m, at += q_cols, heads * kRelDims, r);
    UploadBatchPart(be, x, cols, pos, m, at += heads * kRelDims, kv_cols, k);
    UploadBatchPart(be, x, cols, pos, m, at += kv_cols, kv_cols, v);
    UploadBatchPart(be, x, cols, pos, m, at += kv_cols, heads, sinks);
    be.ClipQKV(q, r, k, v, m, q_clip, r_clip, clip, int32_t(pos), keys,
               values);
    be.RelAttention(q, r, sinks, m, keys, values, rel_bias, shape, int32_t(pos),
                    out);
    for (int64_t t = 0; t < m; ++t) {
      be.Read(out, t, {y.data() + (pos + t) * q_cols, uint64_t(q_cols)});
    }
  }
  return y;
}

/// DepthMix in chunks of `batch` tokens, as the model calls it: stacked
/// state b of token t in stack row b * batch + t, the output of query j in
/// out row j * batch + t. Returns N x queries x dim floats.
std::vector<float> RunDepthMix(backend::Backend& be, const gguf::File& file,
                               const std::vector<float>& x, int64_t n,
                               int64_t batch) {
  const backend::Weight query = Optional(file, "query"_str);
  const int64_t blocks = KeyInt(file, "depth.blocks"_str);
  const int64_t dim = query.cols, queries = query.rows;
  const int64_t cols = (blocks + 1) * dim;
  // At least one stack block: the kernel reads (and ignores) it at blocks 0.
  const backend::Tensor stack =
      be.Allocate(std::max<int64_t>(blocks, 1) * batch, dim);
  const backend::Tensor cur = be.Allocate(batch, dim);
  const backend::Tensor out = be.Allocate(queries * batch, dim);
  std::vector<float> y(size_t(n * queries * dim));
  std::vector<float> stacked(size_t(stack.size()));
  for (int64_t pos = 0; pos < n; pos += batch) {
    const int64_t m = std::min(batch, n - pos);
    for (int64_t b = 0; b < blocks; ++b) {
      for (int64_t t = 0; t < m; ++t) {
        std::memcpy(stacked.data() + (b * batch + t) * dim,
                    x.data() + (pos + t) * cols + b * dim,
                    size_t(dim) * sizeof(float));
      }
    }
    be.Upload(stack, {stacked.data(), uint64_t(stacked.size())});
    UploadBatchPart(be, x, cols, pos, m, blocks * dim, dim, cur);
    be.DepthMix(stack, blocks, batch, cur, m, query, kDepthEps, out, batch);
    for (int64_t t = 0; t < m; ++t) {
      for (int64_t j = 0; j < queries; ++j) {
        be.Read(out, j * batch + t,
                {y.data() + ((pos + t) * queries + j) * dim, uint64_t(dim)});
      }
    }
  }
  return y;
}

/// Controller jobs of a --loop-control file (ctrl.jobs, at least 1).
int64_t CtrlJobs(const gguf::File& file) {
  return std::max<int64_t>(1, KeyInt(file, "ctrl.jobs"_str));
}

/// Weight `<base><j>` (e.g. "down0") of controller job j.
backend::Weight CtrlWeight(const gguf::File& file, const char* base,
                           int64_t j) {
  const std::string name = base + std::to_string(j);
  return Optional(file, Str{name.data(), uint64_t(name.size())});
}

/// LoopControlMany in chunks of `batch` tokens at the kCtrl* row offsets.
/// Returns N x jobs x dim floats.
std::vector<float> RunLoopControl(backend::Backend& be, const gguf::File& file,
                                  const std::vector<float>& x, int64_t n,
                                  int64_t batch) {
  const int64_t jobs = CtrlJobs(file);
  std::vector<backend::Weight> w;  // down, gain, forget per job
  for (int64_t j = 0; j < jobs; ++j) {
    for (const char* base : {"down", "gain", "forget"}) {
      w.push_back(CtrlWeight(file, base, j));
    }
  }
  const bool in_place = KeyInt(file, "ctrl.in_place"_str) == 1;
  const int64_t dim = w[1].rows, cols = 2 * dim * jobs;
  const backend::Tensor xs = be.Allocate((kCtrlXFirst + jobs) * batch, dim);
  const backend::Tensor ms = be.Allocate((kCtrlMFirst + jobs) * batch, dim);
  const backend::Tensor outs = be.Allocate((kCtrlOutFirst + jobs) * batch, dim);
  std::vector<backend::Backend::ControlJob> list(static_cast<size_t>(jobs));
  for (int64_t j = 0; j < jobs; ++j) {
    auto& job = list[size_t(j)];
    job.x = {xs, (kCtrlXFirst + j) * batch};
    job.m = {ms, (kCtrlMFirst + j) * batch};
    job.down = &w[size_t(3 * j)];
    job.gain = &w[size_t(3 * j + 1)];
    job.forget = &w[size_t(3 * j + 2)];
    job.out = in_place ? job.x : backend::Rows{outs, (kCtrlOutFirst + j) * batch};
  }
  std::vector<float> y(size_t(n * jobs * dim));
  for (int64_t pos = 0; pos < n; pos += batch) {
    const int64_t m = std::min(batch, n - pos);
    // Rows outside the jobs' chunks stay zero.
    std::vector<float> xb(size_t(xs.size())), mb(size_t(ms.size()));
    for (int64_t j = 0; j < jobs; ++j) {
      for (int64_t t = 0; t < m; ++t) {
        const float* row = x.data() + (pos + t) * cols + 2 * j * dim;
        std::memcpy(xb.data() + (list[size_t(j)].x.first + t) * dim, row,
                    size_t(dim) * sizeof(float));
        std::memcpy(mb.data() + (list[size_t(j)].m.first + t) * dim, row + dim,
                    size_t(dim) * sizeof(float));
      }
    }
    be.Upload(xs, {xb.data(), uint64_t(xb.size())});
    be.Upload(ms, {mb.data(), uint64_t(mb.size())});
    be.LoopControlMany({list.data(), uint64_t(list.size())}, m, kCtrlEps);
    for (int64_t j = 0; j < jobs; ++j) {
      for (int64_t t = 0; t < m; ++t) {
        const backend::Rows& out = list[size_t(j)].out;
        be.Read(out.tensor, out.first + t,
                {y.data() + ((pos + t) * jobs + j) * dim, uint64_t(dim)});
      }
    }
  }
  return y;
}

/// AttentionShape of a --full-attention file (attn.* keys).
backend::AttentionShape FullAttentionShape(const gguf::File& file) {
  backend::AttentionShape shape{};
  shape.heads = KeyInt(file, "attn.heads"_str);
  shape.kv_heads = KeyInt(file, "attn.kv_heads"_str);
  shape.head_dim = KeyInt(file, "attn.head_dim"_str);
  shape.scale = shape.head_dim > 0
                    ? 1.0f / std::sqrt(static_cast<float>(shape.head_dim))
                    : 0.0f;
  return shape;
}

/// FullAttention among the n rows of x (q | k | v heads per row), run
/// `repeats` times (at least once). Returns N x heads x head_dim floats.
std::vector<float> RunFullAttention(backend::Backend& be,
                                    const gguf::File& file,
                                    const std::vector<float>& x, int64_t n,
                                    int64_t repeats) {
  const backend::AttentionShape shape = FullAttentionShape(file);
  const int64_t d = shape.head_dim;
  const int64_t cols = (shape.heads + 2 * shape.kv_heads) * d;
  const backend::Tensor xt = UploadRows(be, x, n, cols);
  const backend::Tensor out = be.Allocate(n, shape.heads * d);
  const backend::Heads q{xt, 0, d};
  const backend::Heads k{xt, shape.heads * d, d};
  const backend::Heads v{xt, (shape.heads + shape.kv_heads) * d, d};
  for (int64_t i = 0; i < std::max<int64_t>(1, repeats); ++i) {
    be.FullAttention(q, k, v, n, shape, out);
  }
  return ReadRows(be, out, n);
}

/// Runs the chosen operation on a backend.
std::vector<float> Run(backend::Backend& be, Op op, const gguf::File& file,
                       const std::vector<float>& x, int64_t n, int64_t batch,
                       int64_t loop) {
  bool found = true;
  const backend::Weight w = odana::models::FindWeight(file, "w"_str, found);
  switch (op) {
    case Op::kEmbed:
      return RunEmbed(be, w, n);
    case Op::kGateUp:
      return RunGateUp(be, file, x, n);
    case Op::kZeros:
      return RunZeros(be, n, w.cols);
    case Op::kMoe:
      return loop > 0 ? RunMoeDecodeLoop(be, file, x, n, loop)
                      : RunMoe(be, file, x, n);
    case Op::kRelAttention:
      return RunRelAttention(be, file, x, n, batch);
    case Op::kDepthMix:
      return RunDepthMix(be, file, x, n, batch);
    case Op::kLoopControl:
      return RunLoopControl(be, file, x, n, batch);
    case Op::kFullAttention:
      return RunFullAttention(be, file, x, n, loop);
    case Op::kLinear:
      break;
  }
  return RunLinear(be, w, x, n);
}

/// Input columns of the chosen operation.
int64_t InputCols(Op op, const gguf::File& file) {
  if (op == Op::kRelAttention) {
    const int64_t heads = Optional(file, "q_clip"_str).rows;
    const int64_t kv_heads = KeyInt(file, "rel.kv_heads"_str);
    return heads * (kRelHeadDim + kRelDims + 1) + 2 * kv_heads * kRelHeadDim;
  }
  if (op == Op::kDepthMix) {
    return (KeyInt(file, "depth.blocks"_str) + 1) *
           Optional(file, "query"_str).cols;
  }
  if (op == Op::kLoopControl) {
    return CtrlJobs(file) * CtrlWeight(file, "down", 0).cols;
  }
  if (op == Op::kGateUp) return Optional(file, "gate"_str).cols;
  if (op == Op::kFullAttention) {
    const backend::AttentionShape shape = FullAttentionShape(file);
    if (shape.kv_heads <= 0 || shape.heads % shape.kv_heads != 0) return 0;
    return (shape.heads + 2 * shape.kv_heads) * shape.head_dim;
  }
  return Optional(file, op == Op::kMoe ? "router"_str : "w"_str).cols;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    return Fail(
        "usage: odana_kernel_check W.gguf X.bin N Y.bin [--vulkan] [--fast] "
        "[--embed | --gate-up | --zeros | --moe [--decode-loop R] [--profile] | --rel-attention | "
        "--depth-mix | --loop-control | --full-attention [--repeat R]] "
        "[--batch B]");
  }
  bool use_vulkan = false, fast = false, profile = false, two = false;
  bool device_profile = false;
  int64_t batch = 1, loop = 0;
  Op op = Op::kLinear;
  for (int i = 5; i < argc; ++i) {
    if (std::strcmp(argv[i], "--embed") == 0) op = Op::kEmbed;
    if (std::strcmp(argv[i], "--moe") == 0) op = Op::kMoe;
    if (std::strcmp(argv[i], "--gate-up") == 0) op = Op::kGateUp;
    if (std::strcmp(argv[i], "--zeros") == 0) op = Op::kZeros;
    if (std::strcmp(argv[i], "--rel-attention") == 0) op = Op::kRelAttention;
    if (std::strcmp(argv[i], "--depth-mix") == 0) op = Op::kDepthMix;
    if (std::strcmp(argv[i], "--loop-control") == 0) op = Op::kLoopControl;
    if (std::strcmp(argv[i], "--full-attention") == 0) {
      op = Op::kFullAttention;
    }
    if (std::strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) {
      loop = std::max<int64_t>(1, std::atoll(argv[++i]));
    }
    if (std::strcmp(argv[i], "--decode-loop") == 0 && i + 1 < argc) {
      loop = std::max<int64_t>(1, std::atoll(argv[++i]));
    }
    profile = profile || std::strcmp(argv[i], "--profile") == 0;
    if (std::strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
      batch = std::max<int64_t>(1, std::atoll(argv[++i]));
    }
    if (std::strcmp(argv[i], "--kv-q8") == 0) {
#ifdef _WIN32
      _putenv_s("ODANA_KV_Q8", "1");
#else
      setenv("ODANA_KV_Q8", "1", 1);
#endif
    }
    if (std::strcmp(argv[i], "--kv-turbo") == 0) {
#ifdef _WIN32
      _putenv_s("ODANA_KV_TURBO", "1");
#else
      setenv("ODANA_KV_TURBO", "1", 1);
#endif
    }
    use_vulkan = use_vulkan || std::strcmp(argv[i], "--vulkan") == 0;
    fast = fast || std::strcmp(argv[i], "--fast") == 0;
    two = two || std::strcmp(argv[i], "--two-backends") == 0;
    device_profile =
        device_profile || std::strcmp(argv[i], "--device-profile") == 0;
  }
  const std::vector<uint8_t> file_bytes = ReadFile(argv[1]);
  if (file_bytes.empty()) return Fail("cannot read weight file");
  gguf::File file;
  const Bytes bytes{file_bytes.data(), uint64_t(file_bytes.size())};
  if (gguf::Parse(bytes, bytes.size, odana::Heap(), &file) !=
      gguf::Status::kOk) {
    return Fail("GGUF parse failed");
  }
  const Bytes tensor_data{bytes.data + file.data_offset,
                          bytes.size - file.data_offset};
  if (device_profile) {
#ifdef ODANA_WITH_VULKAN
    static odana::vulkan::VkBackend vk;  // large: keep it off the stack
    if (std::string err = vk.Init(file, tensor_data, fast); !err.empty()) {
      return Fail("Vulkan: " + err);
    }
    std::printf("profile: %s\nok on %s\n", vk.device_profile().c_str(),
                vk.device_name().c_str());
    return 0;
#else
    return Fail("built without Vulkan");
#endif
  }
  const int64_t cols = InputCols(op, file);
  if (cols == 0) return Fail("missing weight tensor");

  const int64_t n = std::atoll(argv[3]);
  const std::vector<uint8_t> x_bytes = ReadFile(argv[2]);
  const bool reads_x = op != Op::kEmbed && op != Op::kZeros;
  if (n <= 0 || (reads_x && int64_t(x_bytes.size()) != n * cols * 4)) {
    return Fail("X.bin must hold N x cols float32");
  }
  std::vector<float> x(size_t(n * cols));
  if (reads_x) std::memcpy(x.data(), x_bytes.data(), x_bytes.size());

  std::vector<float> y;
  std::string device = "cpu";
  if (use_vulkan) {
#ifdef ODANA_WITH_VULKAN
    static odana::vulkan::VkBackend vk;  // large: keep it off the stack
    if (std::string err = vk.Init(file, tensor_data, fast); !err.empty()) {
      return Fail("Vulkan: " + err);
    }
    if (profile) vk.EnableProfiling(true);
    y = Run(vk, op, file, x, n, batch, loop);
    if (two) {
      auto second = std::make_unique<odana::vulkan::VkBackend>();
      if (std::string err = second->Init(file, tensor_data, fast);
          !err.empty()) {
        return Fail("Vulkan (second backend): " + err);
      }
      if (Run(*second, op, file, x, n, batch, loop) != y) {
        return Fail("second backend differs from the first");
      }
      second.reset();
      y = Run(vk, op, file, x, n, batch, loop);
    }
    if (profile) {
      // --decode-loop counts one call per row; --repeat one call per repeat.
      const int64_t calls =
          loop <= 0 ? 1 : (op == Op::kFullAttention ? loop : loop * n);
      vk.PrintProfile(int(calls));
    }
    device = vk.device_name();
#else
    return Fail("built without Vulkan");
#endif
  } else {
    static backend::CpuBackend cpu;
    cpu.Attach(file, tensor_data, odana::Heap());
    y = Run(cpu, op, file, x, n, batch, loop);
  }
  FILE* out = std::fopen(argv[4], "wb");
  if (out == nullptr) return Fail("cannot write Y.bin");
  std::fwrite(y.data(), sizeof(float), y.size(), out);
  std::fclose(out);
  std::printf("ok on %s\n", device.c_str());
  return 0;
}
