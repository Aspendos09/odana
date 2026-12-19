"""One-off edit: Backend::LoopControlMany and odana_kernel_check jobs
(ARCHITECTURE 5.3.8)."""


def rep(path, a, b):
    s = open(path).read()
    assert s.count(a) == 1, (path, a)
    open(path, "w").write(s.replace(a, b))


B = "core/backend/backend.h"
rep(B, """  /// In place: x = cap * tanh(x / cap) for the first `count` floats of x.""",
    """  /// One loop controller of a LoopControlMany call: LoopControl's
  /// arguments; the weights are not owned.
  struct ControlJob {
    Rows x;
    Rows m;
    const Weight* down = nullptr;
    const Weight* gain = nullptr;
    const Weight* forget = nullptr;
    Rows out;
  };
  /// LoopControl for every job, n rows each (jobs are independent: no job
  /// reads another's out). Backends may run them together.
  virtual void LoopControlMany(Span<const ControlJob> jobs, int64_t n,
                               float eps) {
    for (const ControlJob& j : jobs) {
      LoopControl(j.x, j.m, n, *j.down, *j.gain, *j.forget, eps, j.out);
    }
  }
  /// In place: x = cap * tanh(x / cap) for the first `count` floats of x.""")

K = "native/kernel_check.cpp"
rep(K, """//     --loop-control  LoopControl (Inkling 2 Mini loop controller) of F32
//              tensors "down" (rank rows, 2 dim cols), "gain" and "forget"
//              (dim rows, rank cols), eps kCtrlEps. X row t: x then m (dim
//              each). Y: N x dim. B tokens per call; x, m and out sit at
//              row offsets (kCtrlXFirst, kCtrlMFirst, kCtrlOutFirst) x B, or
//              out is x when u32 key "ctrl.in_place" is 1.
""", """//     --loop-control  LoopControlMany (Inkling 2 Mini loop controllers)
//              of u32 key "ctrl.jobs" J jobs (0 counts as 1); job j has F32
//              tensors "down<j>" (rank rows, 2 dim cols), "gain<j>" and
//              "forget<j>" (dim rows, rank cols), eps kCtrlEps. X row t:
//              x_0, m_0, x_1, m_1, ... (dim each). Y: N x J x dim. B tokens
//              per call; job j's x, m and out sit at rows (kCtrlXFirst + j),
//              (kCtrlMFirst + j) and (kCtrlOutFirst + j) times B of one x,
//              one m and one out tensor, or out is x when u32 key
//              "ctrl.in_place" is 1 (one job only).
""")
s = open(K).read()
a = s.index("/// LoopControl in chunks of `batch` tokens at the kCtrl* row offsets.")
b = s.index("/// Runs the chosen operation on a backend.")
s = s[:a] + """/// Controller jobs of a --loop-control file (ctrl.jobs, at least 1).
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
  std::vector<backend::Backend::ControlJob> list(size_t(jobs));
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

""" + s[b:]
open(K, "w").write(s)
rep(K, """  if (op == Op::kLoopControl) return Optional(file, "down"_str).cols;""",
    """  if (op == Op::kLoopControl) {
    return CtrlJobs(file) * CtrlWeight(file, "down", 0).cols;
  }""")
print("ok")
