"""One-off edit: mul_mmq_q8_0 (int8 GEMM for Q8_0 prompts in --fast)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def edit(rel: str, pairs: list[tuple[str, str]]) -> None:
    path = ROOT / rel
    text = path.read_text()
    for old, new in pairs:
        assert text.count(old) == 1, (rel, old)
        text = text.replace(old, new)
    path.write_text(text)


edit(
    "build.zig",
    [
        (
            '    .{ .file = "native/vulkan/shaders/mul_mmq_q6k.comp", .header = "spv_mul_mmq_q6k.h", .symbol = "kSpvMulMmqQ6k" },\n',
            '    .{ .file = "native/vulkan/shaders/mul_mmq_q6k.comp", .header = "spv_mul_mmq_q6k.h", .symbol = "kSpvMulMmqQ6k" },\n'
            '    .{ .file = "native/vulkan/shaders/mul_mmq_q8_0.comp", .header = "spv_mul_mmq_q8_0.h", .symbol = "kSpvMulMmqQ8_0" },\n',
        )
    ],
)
edit(
    "native/vulkan/vk_backend.h",
    [
        (
            "  VkPipelineObj p_mul_mmq_q6k_{};\n",
            "  VkPipelineObj p_mul_mmq_q6k_{};\n  VkPipelineObj p_mul_mmq_q8_0_{};  // Inkling's Q8_0 projections\n",
        ),
        (
            "  [[nodiscard]] bool UsesQ8Input(const backend::Weight& w) const;\n",
            "  [[nodiscard]] bool UsesQ8Input(const backend::Weight& w, int64_t n) const;\n",
        ),
    ],
)
edit(
    "native/vulkan/vk_backend.cpp",
    [
        ("    p_mul_mmq_q6k_.Reset();\n", "    p_mul_mmq_q6k_.Reset();\n    p_mul_mmq_q8_0_.Reset();\n"),
        ("    const std::array<Spec, 8> dp4a_specs = {{\n", "    const std::array<Spec, 9> dp4a_specs = {{\n"),
        (
            """        {"mul_mmq_q6k", &p_mul_mmq_q6k_, kSpvMulMmqQ6k, 3, sizeof(MulMmPC),
         MmqSubgroupSize()},
""",
            """        {"mul_mmq_q6k", &p_mul_mmq_q6k_, kSpvMulMmqQ6k, 3, sizeof(MulMmPC),
         MmqSubgroupSize()},
        {"mul_mmq_q8_0", &p_mul_mmq_q8_0_, kSpvMulMmqQ8_0, 3, sizeof(MulMmPC),
         MmqSubgroupSize()},
""",
        ),
        (
            """bool VkBackend::UseMmq(const backend::Weight& w, int64_t n) const {
  return has_int_dot_ && n >= kGemmMinTokens &&
         (w.cols % kSuperBlockValues == 0) &&
         (w.type == kGgmlQ4K || w.type == kGgmlQ5K || w.type == kGgmlQ6K);
}
""",
            """bool VkBackend::UseMmq(const backend::Weight& w, int64_t n) const {
  if (!has_int_dot_ || n < kGemmMinTokens) return false;
  if (w.type == kGgmlQ8_0) return w.cols % kMmqQ8_0ColStep == 0;
  return (w.cols % kSuperBlockValues == 0) &&
         (w.type == kGgmlQ4K || w.type == kGgmlQ5K || w.type == kGgmlQ6K);
}
""",
        ),
        (
            """  const bool mmq = (q8_buf != VK_NULL_HANDLE) && UseMmq(w, n);
  const bool q6 = (w.type == kGgmlQ6K);
  const bool q5 = (w.type == kGgmlQ5K);  // no FP16 tiles (5.3.6)
  const VkPipelineObj& p = q5    ? (mmq ? p_mul_mmq_q5k_ : p_mul_mm_q5k_)
""",
            """  const bool mmq = (q8_buf != VK_NULL_HANDLE) && UseMmq(w, n);
  const bool q6 = (w.type == kGgmlQ6K);
  const bool q5 = (w.type == kGgmlQ5K);  // no FP16 tiles (5.3.6)
  const bool q8 = (w.type == kGgmlQ8_0);  // MMQ only (DispatchLinear routes)
  const VkPipelineObj& p = q8    ? p_mul_mmq_q8_0_
                           : q5  ? (mmq ? p_mul_mmq_q5k_ : p_mul_mm_q5k_)
""",
        ),
        (
            """  const char* name = q5          ? (mmq ? "mul_mmq_q5k" : "mul_mm_q5k")
""",
            """  const char* name = q8          ? "mul_mmq_q8_0"
                     : q5        ? (mmq ? "mul_mmq_q5k" : "mul_mm_q5k")
""",
        ),
        (
            """  // Q8_0 has no GEMM tiles (only the small alpha/beta projections use it,
  // ARCHITECTURE 5.3.6): its prompts run as matvecs, one token per workgroup z.
  const bool k_quant = (w.type == kGgmlQ4K || w.type == kGgmlQ6K);
""",
            """  // Q8_0 prompts: the int8 MMQ GEMM when the input is Q8_1 (--fast with
  // DP4A, UsesQ8Input); otherwise matvecs, one token per workgroup z.
  if (w.type == kGgmlQ8_0 && q8_buf != VK_NULL_HANDLE && UseMmq(w, n)) {
    DispatchMulMm(w, in, n, mode, dst_buf, uint32_t(y.first), with_barrier,
                  q8_buf);
    if (dst_override == VK_NULL_HANDLE) ++tensors_[y.tensor.id].version;
    return;
  }
  const bool k_quant = (w.type == kGgmlQ4K || w.type == kGgmlQ6K);
""",
        ),
        (
            """  if (UsesQ8Input(w)) {
    // DP4A matvec (n < 4) and int8 MMQ GEMM (n >= 4) both read Q8_1.
""",
            """  if (UsesQ8Input(w, n)) {
    // DP4A matvec (n < 4) and int8 MMQ GEMM (n >= 4) both read Q8_1.
""",
        ),
        (
            """bool VkBackend::UsesQ8Input(const backend::Weight& w) const {
  return has_int_dot_ && (w.cols % 256 == 0) &&
         (w.type == kGgmlQ4K || w.type == kGgmlQ5K || w.type == kGgmlQ6K);
}
""",
            """bool VkBackend::UsesQ8Input(const backend::Weight& w, int64_t n) const {
  // Q8_0 reads Q8_1 only in its prompt GEMM: its matvec takes floats.
  if (w.type == kGgmlQ8_0) return UseMmq(w, n);
  return has_int_dot_ && (w.cols % 256 == 0) &&
         (w.type == kGgmlQ4K || w.type == kGgmlQ5K || w.type == kGgmlQ6K);
}
""",
        ),
        (
            """    (UsesQ8Input(weights[i]) ? any_q8 : any_float) = true;
""",
            """    (UsesQ8Input(weights[i], n) ? any_q8 : any_float) = true;
""",
        ),
        (
            """    if (UsesQ8Input(w)) {
      DispatchLinear(w, {q8_buf, 0u}, n, backend::Output::kOverwrite,
""",
            """    if (UsesQ8Input(w, n)) {
      DispatchLinear(w, {q8_buf, 0u}, n, backend::Output::kOverwrite,
""",
        ),
        (
            "constexpr int64_t kGemmMinTokens = 4;\n",
            "constexpr int64_t kGemmMinTokens = 4;\n"
            "// mul_mmq_q8_0 reads 4 blocks of 32 values per barrier.\n"
            "constexpr int64_t kMmqQ8_0ColStep = 128;\n",
        ),
    ],
)
print("ok")
