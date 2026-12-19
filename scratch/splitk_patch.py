s = ""


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


p = "native/vulkan/shaders/linear_q4k_dp4a.comp"
s = open(p).read()
rep(
    """  uint add;
} pc;""",
    """  uint add;
  uint split;  // 1: 4 rows per workgroup; kSplit: one row, kSplit waves
} pc;

// Split-K: the 4 waves of a workgroup share one row, wave ry taking
// super-blocks ry, ry + 4, ... For matrices with few, long rows (down,
// ssm_out: 2560 rows) this quadruples the waves in flight.
const uint kSplit = 4u;
shared float s_part[kSplit];""",
)
rep(
    """  uint row = (gl_WorkGroupID.x + gl_WorkGroupID.y * 65535u) * 4u + ry;""",
    """  uint group = gl_WorkGroupID.x + gl_WorkGroupID.y * 65535u;
  bool split = pc.split == kSplit;  // uniform over the dispatch
  uint row = split ? group : group * 4u + ry;
  uint s_first = split ? ry : 0u;
  uint s_step = split ? kSplit : 1u;""",
)
rep(
    """    for (uint s = 0u; s < sb; ++s) {""",
    """    for (uint s = s_first; s < sb; s += s_step) {""",
)
rep(
    """  if (tid == 0u && row < pc.rows) {
    uint yi = (pc.y_first + t) * pc.rows + row;""",
    """  if (split) {
    if (tid == 0u) s_part[ry] = total;
    barrier();
    if (tid == 0u && ry == 0u) {
      total = (s_part[0] + s_part[1]) + (s_part[2] + s_part[3]);
    }
  }
  if (tid == 0u && row < pc.rows && (!split || ry == 0u)) {
    uint yi = (pc.y_first + t) * pc.rows + row;""",
)
open(p, "w").write(s)

p = "native/vulkan/vk_backend.cpp"
s = open(p).read()
rep(
    """  uint32_t y_first;
  uint32_t add;
};

struct MulMmPC {""",
    """  uint32_t y_first;
  uint32_t add;
  uint32_t split;  // linear_q4k_dp4a: 1, or kSplitK waves per row
};

struct MulMmPC {""",
)
rep(
    """  const LinearPC pc{uint32_t(w.rows), uint32_t(w.cols), x_first,
                    uint32_t(y.first), mode == backend::Output::kAdd ? 1u : 0u};""",
    """  // Split-K (linear_q4k_dp4a): one row per workgroup for matrices with few
  // rows (experiment knob ODANA_VK_SPLITK_ROWS: largest row count to split).
  static const int64_t split_rows = [] {
    const char* v = std::getenv("ODANA_VK_SPLITK_ROWS");
    return v ? int64_t(std::atoll(v)) : int64_t(0);
  }();
  const bool split = use_dp4a && w.type == kGgmlQ4K && w.rows <= split_rows;
  const LinearPC pc{uint32_t(w.rows),
                    uint32_t(w.cols),
                    x_first,
                    uint32_t(y.first),
                    mode == backend::Output::kAdd ? 1u : 0u,
                    split ? kSplitK : 1u};""",
)
rep(
    """  const int64_t row_groups = (w.rows + 3) / 4;
  const uint32_t gx =""",
    """  const int64_t row_groups = split ? w.rows : (w.rows + 3) / 4;
  const uint32_t gx =""",
)
rep(
    """constexpr int64_t kDeltaNetColumns = 32;  // gated_delta_net columns per group""",
    """constexpr int64_t kDeltaNetColumns = 32;  // gated_delta_net columns per group
constexpr uint32_t kSplitK = 4;  // waves per row in split linear_q4k_dp4a""",
)
open(p, "w").write(s)
print("ok")
