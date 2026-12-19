"""One-off edit: moe_dec.comp reads activations from LDS (ARCHITECTURE 5.3.9)."""

p = "native/vulkan/shaders/moe_dec.comp"
s = open(p).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


rep(
    """  uint row_bytes = (pc.cols / kBlockValues) * kBlockBytes;

#if defined(MOE_GATE_UP)""",
    """  uint row_bytes = (pc.cols / kBlockValues) * kBlockBytes;
  uint subs = pc.cols / kSubValues;

#if defined(MOE_GATE_UP)
  FillAct(t * subs * kQ8Words, subs * kQ8Words);""",
)
rep(
    """  if (valid) {
    uint subs = pc.cols / kSubValues;
    for (uint sb = lane; sb < subs; sb += kLanes) {
      uint off = (sb / kSubsPerBlock) * kBlockBytes;
      Act x = LoadAct(t * subs + sb);""",
    """  if (valid) {
    for (uint sb = lane; sb < subs; sb += kLanes) {
      uint off = (sb / kSubsPerBlock) * kBlockBytes;
      Act x = LoadAct(sb);""",
)
rep(
    """#elif defined(MOE_DOWN)
  uint local = tid / kLanes;""",
    """#elif defined(MOE_DOWN)
  FillAct(t * pc.used * subs * kQ8Words, pc.used * subs * kQ8Words);
  uint local = tid / kLanes;""",
)
rep(
    """                                    t * pc.used + slot, lane)""",
    """                                    slot, lane)""",
)
rep(
    """/// Partial dot of row `row_byte` (cols values) with activation row `act_row`
/// over the sub-blocks lane, lane + kLanes, ...""",
    """/// Partial dot of row `row_byte` (cols values) with activation row `act_row`
/// of the LDS copy over the sub-blocks lane, lane + kLanes, ...""",
)
open(p, "w").write(s)

c = "native/vulkan/vk_backend.cpp"
s = open(c).read()
rep(
    """bool VkBackend::UseMoeDec(int gate_slot, int down_slot, int64_t cols,
                          int64_t ff) const {
  return fast_math_ && has_int_dot_ && cols % 32 == 0 && ff % 32 == 0 &&""",
    """bool VkBackend::UseMoeDec(int gate_slot, int down_slot, int64_t cols,
                          int64_t ff, int64_t used) const {
  // moe_dec.comp's LDS activation copies (kActWords): 9 words per 32 values.
  constexpr int64_t kGateActWords = 2304, kDownActWords = 4608;
  return fast_math_ && has_int_dot_ && cols % 32 == 0 && ff % 32 == 0 &&
         cols / 32 * 9 <= kGateActWords && used * ff / 32 * 9 <= kDownActWords &&""",
)
rep(
    """  if (UseMoeDec(gate_slot, down_slot, gate_up.cols, shape.ff)) {""",
    """  if (UseMoeDec(gate_slot, down_slot, gate_up.cols, shape.ff, used)) {""",
)
open(c, "w").write(s)

h = "native/vulkan/vk_backend.h"
s = open(h).read()
rep(
    """  [[nodiscard]] bool UseMoeDec(int gate_slot, int down_slot, int64_t cols,
                               int64_t ff) const;""",
    """  [[nodiscard]] bool UseMoeDec(int gate_slot, int down_slot, int64_t cols,
                               int64_t ff, int64_t used) const;""",
)
open(h, "w").write(s)
print("ok")
