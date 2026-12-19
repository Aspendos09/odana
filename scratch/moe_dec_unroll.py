"""One-off edit: moe_dec.comp takes kUnroll sub-blocks per loop step, so a
lane has several weight loads in flight (ARCHITECTURE 5.3.9)."""

p = "native/vulkan/shaders/moe_dec.comp"
s = open(p).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


rep(
    """const uint kRowsPerWave = 32u / kLanes;
""",
    """const uint kRowsPerWave = 32u / kLanes;
// Sub-blocks per loop step: their independent loads are issued together, so
// each lane keeps ~3x more bytes in flight (latency * bandwidth needs
// ~0.5 MB in flight GPU-wide; one sub-block per step left ~0.3 MB).
const uint kUnroll = 3u;
""",
)
rep(
    """float RowPartial(uint row_byte, uint act_row, uint lane) {
  uint subs = pc.cols / kSubValues;
  float acc = 0.0;
  for (uint sb = lane; sb < subs; sb += kLanes) {
    uint base = row_byte + (sb / kSubsPerBlock) * kBlockBytes;
    acc += SubDot(base, sb % kSubsPerBlock, LoadAct(act_row * subs + sb));
  }
  return acc;
}""",
    """float RowPartial(uint row_byte, uint act_row, uint lane) {
  uint subs = pc.cols / kSubValues;
  float acc = 0.0;
  uint sb = lane;
  for (; sb + (kUnroll - 1u) * kLanes < subs; sb += kUnroll * kLanes) {
    [[unroll]] for (uint k = 0u; k < kUnroll; ++k) {
      uint b = sb + k * kLanes;
      acc += SubDot(row_byte + (b / kSubsPerBlock) * kBlockBytes, b % kSubsPerBlock,
                    LoadAct(act_row * subs + b));
    }
  }
  for (; sb < subs; sb += kLanes) {
    acc += SubDot(row_byte + (sb / kSubsPerBlock) * kBlockBytes, sb % kSubsPerBlock,
                  LoadAct(act_row * subs + sb));
  }
  return acc;
}""",
)
rep(
    """  if (valid) {
    for (uint sb = lane; sb < subs; sb += kLanes) {
      uint off = (sb / kSubsPerBlock) * kBlockBytes;
      Act x = LoadAct(sb);
      g += SubDot(expert_base + row * row_bytes + off, sb % kSubsPerBlock, x);
      u += SubDot(expert_base + (row + pc.rows) * row_bytes + off, sb % kSubsPerBlock, x);
    }
  }""",
    """  if (valid) {
    uint gate_row = expert_base + row * row_bytes;
    uint up_row = expert_base + (row + pc.rows) * row_bytes;
    uint sb = lane;
    for (; sb + (kUnroll - 1u) * kLanes < subs; sb += kUnroll * kLanes) {
      [[unroll]] for (uint k = 0u; k < kUnroll; ++k) {
        uint b = sb + k * kLanes;
        uint off = (b / kSubsPerBlock) * kBlockBytes;
        Act x = LoadAct(b);
        g += SubDot(gate_row + off, b % kSubsPerBlock, x);
        u += SubDot(up_row + off, b % kSubsPerBlock, x);
      }
    }
    for (; sb < subs; sb += kLanes) {
      uint off = (sb / kSubsPerBlock) * kBlockBytes;
      Act x = LoadAct(sb);
      g += SubDot(gate_row + off, sb % kSubsPerBlock, x);
      u += SubDot(up_row + off, sb % kSubsPerBlock, x);
    }
  }""",
)
open(p, "w").write(s)
print("ok")
