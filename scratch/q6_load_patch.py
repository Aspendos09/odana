p = "native/vulkan/shaders/mul_mmq_q6k.comp"
s = open(p).read()
old = """  uint ql[16];
  uint qh[8];
  [[unroll]] for (uint g = 0u; g < 16u; ++g) {
    ql[g] = LoadU32HalfAligned(base + n_half * 64u + g * 4u);
  }
  [[unroll]] for (uint g = 0u; g < 8u; ++g) {
    qh[g] = LoadU32HalfAligned(base + kQhOffset + n_half * 32u + g * 4u);
  }
"""
new = """  uint ql[16];
  uint qh[8];
  LoadWords16(base + n_half * 64u, ql);
  LoadWords8(base + kQhOffset + n_half * 32u, qh);
"""
assert s.count(old) == 1
s = s.replace(old, new)
anchor = "// Reads the half at a 2-byte aligned byte offset as float."
assert s.count(anchor) == 1
s = s.replace(
    anchor,
    """// Reads 16 (8) consecutive words starting at a 2-byte aligned byte offset:
// 17 (9) aligned loads and a select-shift, without a branch per word (half of
// the rows start 2 bytes into a word: 210-byte super-blocks).
uint Funnel(uint lo, uint hi, bool odd) {
  return odd ? ((lo >> 16u) | (hi << 16u)) : lo;
}

void LoadWords16(uint off, out uint words[16]) {
  uint idx = off >> 2u;
  bool odd = (off & 2u) != 0u;
  uint raw[17];
  [[unroll]] for (uint g = 0u; g < 17u; ++g) raw[g] = W[idx + g];
  [[unroll]] for (uint g = 0u; g < 16u; ++g) {
    words[g] = Funnel(raw[g], raw[g + 1u], odd);
  }
}

void LoadWords8(uint off, out uint words[8]) {
  uint idx = off >> 2u;
  bool odd = (off & 2u) != 0u;
  uint raw[9];
  [[unroll]] for (uint g = 0u; g < 9u; ++g) raw[g] = W[idx + g];
  [[unroll]] for (uint g = 0u; g < 8u; ++g) {
    words[g] = Funnel(raw[g], raw[g + 1u], odd);
  }
}

"""
    + anchor,
)
open(p, "w").write(s)
print("ok")
