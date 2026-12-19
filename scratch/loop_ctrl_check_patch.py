"""One-off edit: odana_kernel_check --loop-control (ARCHITECTURE 5.3.8)."""


def rep(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


p = "native/kernel_check.cpp"
s = open(p).read()
s = rep(s, "//                            | --rel-attention | --depth-mix] [--batch B]",
        "//                            | --rel-attention | --depth-mix | --loop-control]\n"
        "//                           [--batch B]")
s = rep(s, """//              Y: N x queries x dim. Runs B tokens per call (--batch).
""", """//              Y: N x queries x dim. Runs B tokens per call (--batch).
//     --loop-control  LoopControl (Inkling 2 Mini loop controller) of F32
//              tensors "down" (rank rows, 2 dim cols), "gain" and "forget"
//              (dim rows, rank cols), eps kCtrlEps. X row t: x then m (dim
//              each). Y: N x dim. B tokens per call; x, m and out sit at
//              row offsets (kCtrlXFirst, kCtrlMFirst, kCtrlOutFirst) x B, or
//              out is x when u32 key "ctrl.in_place" is 1.
""")
s = rep(s, """constexpr float kDepthEps = 1e-6f;

enum class Op { kLinear, kEmbed, kMoe, kRelAttention, kDepthMix };""",
        """constexpr float kDepthEps = 1e-6f;

// --loop-control: Inkling 2 Mini's controller epsilon, and nonzero row
// offsets (in batches) so the kernels' first-row arguments are exercised.
constexpr float kCtrlEps = 1e-6f;
constexpr int64_t kCtrlXFirst = 1;
constexpr int64_t kCtrlMFirst = 2;
constexpr int64_t kCtrlOutFirst = 1;

enum class Op { kLinear, kEmbed, kMoe, kRelAttention, kDepthMix, kLoopControl };""")
s = rep(s, """/// Runs the chosen operation on a backend.""", """/// LoopControl in chunks of `batch` tokens at the kCtrl* row offsets.
/// Returns N x dim floats.
std::vector<float> RunLoopControl(backend::Backend& be, const gguf::File& file,
                                  const std::vector<float>& x, int64_t n,
                                  int64_t batch) {
  const backend::Weight down = Optional(file, "down"_str);
  const backend::Weight gain = Optional(file, "gain"_str);
  const backend::Weight forget = Optional(file, "forget"_str);
  const bool in_place = KeyInt(file, "ctrl.in_place"_str) == 1;
  const int64_t dim = gain.rows, cols = 2 * dim;
  const backend::Tensor xs = be.Allocate((kCtrlXFirst + 1) * batch, dim);
  const backend::Tensor ms = be.Allocate((kCtrlMFirst + 1) * batch, dim);
  const backend::Tensor outs = be.Allocate((kCtrlOutFirst + 1) * batch, dim);
  const backend::Rows xr{xs, kCtrlXFirst * batch};
  const backend::Rows out = in_place ? xr : backend::Rows{outs, kCtrlOutFirst * batch};
  std::vector<float> y(size_t(n * dim));
  for (int64_t pos = 0; pos < n; pos += batch) {
    const int64_t m = std::min(batch, n - pos);
    // Rows before the offset stay zero; the chunk's rows follow them.
    std::vector<float> xb(size_t(xs.size())), mb(size_t(ms.size()));
    for (int64_t t = 0; t < m; ++t) {
      std::memcpy(xb.data() + (xr.first + t) * dim, x.data() + (pos + t) * cols,
                  size_t(dim) * sizeof(float));
      std::memcpy(mb.data() + (kCtrlMFirst * batch + t) * dim,
                  x.data() + (pos + t) * cols + dim, size_t(dim) * sizeof(float));
    }
    be.Upload(xs, {xb.data(), uint64_t(xb.size())});
    be.Upload(ms, {mb.data(), uint64_t(mb.size())});
    be.LoopControl(xr, {ms, kCtrlMFirst * batch}, m, down, gain, forget,
                   kCtrlEps, out);
    for (int64_t t = 0; t < m; ++t) {
      be.Read(out.tensor, out.first + t,
              {y.data() + (pos + t) * dim, uint64_t(dim)});
    }
  }
  return y;
}

/// Runs the chosen operation on a backend.""")
s = rep(s, """    case Op::kDepthMix:
      return RunDepthMix(be, file, x, n, batch);
""", """    case Op::kDepthMix:
      return RunDepthMix(be, file, x, n, batch);
    case Op::kLoopControl:
      return RunLoopControl(be, file, x, n, batch);
""")
s = rep(s, """  return Optional(file, op == Op::kMoe ? "router"_str : "w"_str).cols;""",
        """  if (op == Op::kLoopControl) return Optional(file, "down"_str).cols;
  return Optional(file, op == Op::kMoe ? "router"_str : "w"_str).cols;""")
s = rep(s, """        "--depth-mix] [--batch B]");""", """        "--depth-mix | --loop-control] [--batch B]");""")
s = rep(s, """    if (std::strcmp(argv[i], "--depth-mix") == 0) op = Op::kDepthMix;
""", """    if (std::strcmp(argv[i], "--depth-mix") == 0) op = Op::kDepthMix;
    if (std::strcmp(argv[i], "--loop-control") == 0) op = Op::kLoopControl;
""")
open(p, "w").write(s)
print("ok")
