p = "native/vulkan/shaders/mul_mmq_q4k.comp"
s = open(p).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


# Split LoadA / LoadB into a global fetch (into registers) and an LDS store, so
# the next step's fetch is in flight while the current step computes.
rep(
    """// Loads this thread's weight row (row r_loc = thread id) for the 4 blocks
// starting at k-block kb0 (a multiple of 4: all in one super-block) into LDS.
void LoadA(uint r_base, uint kb0) {
  uint r_loc = gl_LocalInvocationID.x;
  uint r_glob = r_base + r_loc;
  if (r_glob >= pc.rows) {
    [[unroll]] for (uint i = 0u; i < kBkStep; ++i) {
      shAq[i][r_loc] = uvec4(0u);
      shAdm[i][r_loc] = vec2(0.0);
    }
    return;
  }
  uint sb = pc.cols >> 8u;
  uint s = kb0 >> 3u;
  uint base4 = (r_glob * sb + s) * kSuperWords4;
  uvec4 head = W4[base4];
  vec2 d_dmin = unpackHalf2x16(head.x);  // (d, dmin)
  uint j0 = kb0 & 7u;  // 0 or 4
  // Blocks j0, j0+1 share quant chunk c = j0/2 (low/high nibbles); j0+2, j0+3
  // share chunk c+1. Each chunk is 32 bytes = 2 uvec4 at uvec4 offset 1 + 2c.
  [[unroll]] for (uint pair = 0u; pair < 2u; ++pair) {
    uint c = (j0 >> 1u) + pair;
    uvec4 q0 = W4[base4 + 1u + 2u * c];
    uvec4 q1 = W4[base4 + 2u + 2u * c];
""",
    """// One step's global data of this thread, fetched a step ahead (double
// buffering in registers: the fetch overlaps the previous step's math).
uvec4 fa_head;
uvec4 fa_q[4];  // chunk words: pair 0 (q0, q1), pair 1 (q0, q1)
uint fb[(kBN * kBWords) / kThreads];

// Fetches this thread's weight row (row r_loc = thread id) for the 4 blocks
// starting at k-block kb0 (a multiple of 4: all in one super-block).
void FetchA(uint r_base, uint kb0) {
  uint r_glob = r_base + gl_LocalInvocationID.x;
  if (r_glob >= pc.rows) return;
  uint sb = pc.cols >> 8u;
  uint base4 = (r_glob * sb + (kb0 >> 3u)) * kSuperWords4;
  uint j0 = kb0 & 7u;  // 0 or 4
  fa_head = W4[base4];
  [[unroll]] for (uint pair = 0u; pair < 2u; ++pair) {
    uint c = (j0 >> 1u) + pair;
    fa_q[2u * pair] = W4[base4 + 1u + 2u * c];
    fa_q[2u * pair + 1u] = W4[base4 + 2u + 2u * c];
  }
}

// Stores the fetched weight row into LDS as packed quants and scales.
void LoadA(uint r_base, uint kb0) {
  uint r_loc = gl_LocalInvocationID.x;
  uint r_glob = r_base + r_loc;
  if (r_glob >= pc.rows) {
    [[unroll]] for (uint i = 0u; i < kBkStep; ++i) {
      shAq[i][r_loc] = uvec4(0u);
      shAdm[i][r_loc] = vec2(0.0);
    }
    return;
  }
  uvec4 head = fa_head;
  vec2 d_dmin = unpackHalf2x16(head.x);  // (d, dmin)
  uint j0 = kb0 & 7u;  // 0 or 4
  // Blocks j0, j0+1 share quant chunk c = j0/2 (low/high nibbles); j0+2, j0+3
  // share chunk c+1. Each chunk is 32 bytes = 2 uvec4 at uvec4 offset 1 + 2c.
  [[unroll]] for (uint pair = 0u; pair < 2u; ++pair) {
    uvec4 q0 = fa_q[2u * pair];
    uvec4 q1 = fa_q[2u * pair + 1u];
""",
)
rep(
    """// Copies the Q8_1 blocks kb0..kb0+3 of the workgroup's kBN tokens into LDS;
// tokens past n get zeros (d = 0 makes them contribute nothing).
void LoadB(uint t_base, uint kb0) {
  uint nb = pc.cols >> 5u;
  [[unroll]] for (uint j = 0u; j < (kBN * kBWords) / kThreads; ++j) {
    uint slot = j * kThreads + gl_LocalInvocationID.x;
    uint t_loc = slot / kBWords;
    uint w = slot - t_loc * kBWords;
    uint t_glob = t_base + t_loc;
    shB[slot] = (t_glob < pc.n) ? Xq[(t_glob * nb + kb0) * kQ8Words + w] : 0u;
  }
}""",
    """// Fetches the Q8_1 blocks kb0..kb0+3 of the workgroup's kBN tokens; tokens
// past n get zeros (d = 0 makes them contribute nothing).
void FetchB(uint t_base, uint kb0) {
  uint nb = pc.cols >> 5u;
  [[unroll]] for (uint j = 0u; j < (kBN * kBWords) / kThreads; ++j) {
    uint slot = j * kThreads + gl_LocalInvocationID.x;
    uint t_loc = slot / kBWords;
    uint w = slot - t_loc * kBWords;
    uint t_glob = t_base + t_loc;
    fb[j] = (t_glob < pc.n) ? Xq[(t_glob * nb + kb0) * kQ8Words + w] : 0u;
  }
}

// Stores the fetched activations into LDS, as stored in memory.
void LoadB() {
  [[unroll]] for (uint j = 0u; j < (kBN * kBWords) / kThreads; ++j) {
    shB[j * kThreads + gl_LocalInvocationID.x] = fb[j];
  }
}""",
)
rep(
    """  uint nb = pc.cols >> 5u;
  for (uint kb0 = 0u; kb0 < nb; kb0 += kBkStep) {
    LoadA(r_base, kb0);
    LoadB(t_base, kb0);
    barrier();
""",
    """  uint nb = pc.cols >> 5u;
  FetchA(r_base, 0u);
  FetchB(t_base, 0u);
  for (uint kb0 = 0u; kb0 < nb; kb0 += kBkStep) {
    LoadA(r_base, kb0);
    LoadB();
    barrier();
    if (kb0 + kBkStep < nb) {  // next step's loads fly during this math
      FetchA(r_base, kb0 + kBkStep);
      FetchB(t_base, kb0 + kBkStep);
    }
""",
)
open(p, "w").write(s)
print("ok")
