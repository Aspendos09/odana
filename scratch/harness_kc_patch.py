"""One-off edit: odana_kernel_check gains --decode-loop R and --profile."""

p = "native/kernel_check.cpp"
s = open(p).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


rep(
    """//              kSituBeta, kSituLinearBeta (Inkling 2 Mini's values).
""",
    """//              kSituBeta, kSituLinearBeta (Inkling 2 Mini's values).
//              With --decode-loop R (profiling harness, ARCHITECTURE 5.3.9)
//              each row is its own one-token MoeFfn, as decode runs it, and
//              the N calls repeat R times; Y holds the last repetition and
//              "decode-loop: R*N calls" is printed. --profile (Vulkan) then
//              prints the per-kernel GPU times per call.
""",
)
rep(
    """/// u32 metadata value of key, or 0 when absent.""",
    """/// MoeFfn of each row on its own (the decode path), the n calls repeated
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
  for (int64_t rep = 0; rep < repeats; ++rep) {
    for (int64_t r = 0; r < n; ++r) {
      be.MoeFfn(rows[size_t(r)], 1, backend::Norm::None(), router,
                Optional(file, "probs_b"_str), Optional(file, "gate_up"_str),
                Optional(file, "gate_up_s"_str), down,
                Optional(file, "down_s"_str), shape,
                backend::Output::kOverwrite, {yt, r});
    }
  }
  std::printf("decode-loop: %lld calls\\n", static_cast<long long>(repeats * n));
  return ReadRows(be, yt, n);
}

/// u32 metadata value of key, or 0 when absent.""",
)
rep(
    """std::vector<float> Run(backend::Backend& be, Op op, const gguf::File& file,
                       const std::vector<float>& x, int64_t n, int64_t batch) {""",
    """std::vector<float> Run(backend::Backend& be, Op op, const gguf::File& file,
                       const std::vector<float>& x, int64_t n, int64_t batch,
                       int64_t loop) {""",
)
rep(
    """    case Op::kMoe:
      return RunMoe(be, file, x, n);""",
    """    case Op::kMoe:
      return loop > 0 ? RunMoeDecodeLoop(be, file, x, n, loop)
                      : RunMoe(be, file, x, n);""",
)
rep(
    """  bool use_vulkan = false, fast = false;
  int64_t batch = 1;""",
    """  bool use_vulkan = false, fast = false, profile = false;
  int64_t batch = 1, loop = 0;""",
)
rep(
    """    if (std::strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {""",
    """    if (std::strcmp(argv[i], "--decode-loop") == 0 && i + 1 < argc) {
      loop = std::max<int64_t>(1, std::atoll(argv[++i]));
    }
    profile = profile || std::strcmp(argv[i], "--profile") == 0;
    if (std::strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {""",
)
rep(
    """    y = Run(vk, op, file, x, n, batch);
    device = vk.device_name();""",
    """    if (profile) vk.EnableProfiling(true);
    y = Run(vk, op, file, x, n, batch, loop);
    if (profile) vk.PrintProfile(int(loop > 0 ? loop * n : 1));
    device = vk.device_name();""",
)
rep(
    """    y = Run(cpu, op, file, x, n, batch);""",
    """    y = Run(cpu, op, file, x, n, batch, loop);""",
)
rep(
    """        "[--embed | --moe | --rel-attention]");""",
    """        "[--embed | --moe [--decode-loop R] [--profile] | --rel-attention]");""",
)
rep(
    """//                           [--embed | --moe | --rel-attention]""",
    """//                           [--embed | --moe [--decode-loop R] [--profile]
//                            | --rel-attention]""",
)
open(p, "w").write(s)
print("ok")
