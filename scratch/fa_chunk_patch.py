"""One-off edit: stage K and V^T of attention_fa_f16.comp in 128-dim chunks.

head_dim 256 needs ~57 KB of LDS when K and V^T are staged whole; Vulkan on
RDNA2 exposes 32 KB. The head_dim 128 build keeps its old flow.
"""

P = "native/vulkan/shaders/attention_fa_f16.comp"


def replace_once(text, old, new):
    assert text.count(old) == 1, old[:80]
    return text.replace(old, new)


s = open(P).read()

old_consts = s[s.index("const uint kThreads = 128u;") : s.index("// acc + a.x * b.x")]
new_consts = """const uint kThreads = 128u;
const uint kD = HEAD_DIM;       // head_dim
const uint kDP = kD / 2u;       // dim pairs (uints) per row
const uint kRows = 32u;         // query rows per workgroup
const uint kBk = 32u;           // keys per tile
const uint kKeyPairs = kBk / 2u;
const uint kRowGroups = 16u;    // rg = tid / 8
const uint kLanesPerRow = 8u;   // kg = tid % 8
const uint kRowsPerThread = kRows / kRowGroups;  // 2
const uint kKeysPerThread = 4u;
const uint kDimsPerThread = kD / kLanesPerRow;  // 16 (128) or 32 (256)
// K and V tiles are staged 128 dims (one chunk) at a time: Vulkan exposes
// only 32 KB of LDS per workgroup on RDNA2, and a whole 256-dim K tile plus
// V^T tile (37 KB) would not fit next to Q.
const uint kDc = 128u;                            // dims per chunk
const uint kDcP = kDc / 2u;                       // dim pairs per chunk
const uint kChunks = kD / kDc;                    // 1 (128) or 2 (256)
const uint kDimsPerChunk = kDc / kLanesPerRow;    // 16 output dims per thread
// LDS row strides in uints, padded by 4 so the 8 lanes of a row cluster
// (reading uvec4) hit distinct banks.
const uint kQStride = kDP + 4u;          // 68 (128) or 132 (256)
const uint kKStride = kDcP + 4u;         // 68
const uint kVtStride = kKeyPairs + 4u;   // 20
const uint kPStride = kKeyPairs + 4u;    // 20
const float kLog2E = 1.4426950408889634;
const float kNegInf = -1.0 / 0.0;

shared uint shQ[kRows * kQStride];   // FP16 pairs, scale * log2 e folded in
shared uint shP[kRows * kPStride];   // per row: FP16 pairs of paired keys
#if HEAD_DIM > 128
// One chunk of K, then (after the S pass) one chunk of V^T, in the same LDS:
// Q 16.9 KB + K/V^T 10.2 KB + P 2.5 KB = 29.7 KB.
#define KV_SHARED 1
const uint kKVWords = max(kBk * kKStride, kDc * kVtStride);
shared uint shKV[kKVWords];
#define SH_K shKV
#define SH_VT shKV
#else
// head_dim 128: K and V^T side by side, loaded together (one barrier).
shared uint shK[kBk * kKStride];     // FP16 pairs per key
shared uint shVt[kDc * kVtStride];   // per dim: FP16 pairs of paired keys
#define SH_K shK
#define SH_VT shVt
#endif

"""
s = s.replace(old_consts, new_consts)

old_load = s[s.index("// Loads keys k0..k0+31") : s.index("void main()")]
new_load = """// Loads dims chunk * 128 .. + 127 of keys k0..k0+31 of KV head kvh into
// SH_K. Positions past `last` read row `last` instead (no branch, never
// uninitialized cache memory): those keys are masked in the softmax, so their
// p is 0. All global reads are uvec4 (4 dim pairs).
void LoadK(uint kvh, uint k0, uint last, uint chunk) {
  uint tid = gl_LocalInvocationID.x;
  uint row4 = pc.kv_cols / 8u;      // uvec4s per KV row
  const uint vecs = kDcP / 4u;      // uvec4s per key and chunk (16)
  uint head4 = kvh * (kDP / 4u) + chunk * vecs;  // uvec4 offset of the chunk
  [[unroll]] for (uint it = 0u; it < (kBk * vecs) / kThreads; ++it) {
    uint idx = it * kThreads + tid;
    uint j = idx / vecs;
    uint c = idx % vecs;
    uint pos = min(k0 + j, last);
    uvec4 w = K128[pos * row4 + head4 + c];
    uint b = j * kKStride + 4u * c;
    SH_K[b] = w.x;
    SH_K[b + 1u] = w.y;
    SH_K[b + 2u] = w.z;
    SH_K[b + 3u] = w.w;
  }
}

// Loads the same dims chunk of the values, transposed into key pairs, into
// SH_VT (row = dim within the chunk). Same clamping as LoadK.
void LoadV(uint kvh, uint k0, uint last, uint chunk) {
  uint tid = gl_LocalInvocationID.x;
  uint row4 = pc.kv_cols / 8u;
  const uint vecs = kDcP / 4u;
  uint head4 = kvh * (kDP / 4u) + chunk * vecs;
  [[unroll]] for (uint it = 0u; it < (kKeyPairs * vecs) / kThreads; ++it) {
    uint idx = it * kThreads + tid;
    uint jp = idx / vecs;
    uint c = idx % vecs;
    uvec4 wa = V128[min(k0 + PairFirst(jp), last) * row4 + head4 + c];
    uvec4 wb = V128[min(k0 + PairSecond(jp), last) * row4 + head4 + c];
    uint d0 = 8u * c;  // first of the 8 dims in this uvec4
    // dims 2e (low halves) and 2e + 1 (high halves) of both keys
    [[unroll]] for (uint e = 0u; e < 4u; ++e) {
      uint a = wa[e];
      uint b2 = wb[e];
      SH_VT[(d0 + 2u * e) * kVtStride + jp] = (a & 0xffffu) | (b2 << 16u);
      SH_VT[(d0 + 2u * e + 1u) * kVtStride + jp] = (a >> 16u) | (b2 & 0xffff0000u);
    }
  }
}

"""
s = s.replace(old_load, new_load)

s = replace_once(
    s,
    """    LoadKV(kvh, k0, last);
    barrier();

    // S = Q.K^T for 4 rows x 4 keys.
    float s[kRowsPerThread][kKeysPerThread];
    [[unroll]] for (uint i = 0u; i < kRowsPerThread; ++i) {
      [[unroll]] for (uint jj = 0u; jj < kKeysPerThread; ++jj) s[i][jj] = 0.0;
    }
    for (uint dp = 0u; dp < kDP; dp += 4u) {
      uvec4 q[kRowsPerThread];
      uvec4 k[kKeysPerThread];
      [[unroll]] for (uint i = 0u; i < kRowsPerThread; ++i) {
        uint b = (i * kRowGroups + rg) * kQStride + dp;
        q[i] = uvec4(shQ[b], shQ[b + 1u], shQ[b + 2u], shQ[b + 3u]);
      }
      [[unroll]] for (uint jj = 0u; jj < kKeysPerThread; ++jj) {
        uint b = (kg + 8u * jj) * kKStride + dp;
        k[jj] = uvec4(shK[b], shK[b + 1u], shK[b + 2u], shK[b + 3u]);
      }""",
    """#ifndef KV_SHARED
    LoadK(kvh, k0, last, 0u);
    LoadV(kvh, k0, last, 0u);
    barrier();
#endif

    // S = Q.K^T for 2 rows x 4 keys, one 128-dim chunk at a time.
    float s[kRowsPerThread][kKeysPerThread];
    [[unroll]] for (uint i = 0u; i < kRowsPerThread; ++i) {
      [[unroll]] for (uint jj = 0u; jj < kKeysPerThread; ++jj) s[i][jj] = 0.0;
    }
    [[unroll]] for (uint ch = 0u; ch < kChunks; ++ch) {
#ifdef KV_SHARED
    LoadK(kvh, k0, last, ch);
    barrier();
#endif
    for (uint dp = 0u; dp < kDcP; dp += 4u) {
      uvec4 q[kRowsPerThread];
      uvec4 k[kKeysPerThread];
      [[unroll]] for (uint i = 0u; i < kRowsPerThread; ++i) {
        uint b = (i * kRowGroups + rg) * kQStride + ch * kDcP + dp;
        q[i] = uvec4(shQ[b], shQ[b + 1u], shQ[b + 2u], shQ[b + 3u]);
      }
      [[unroll]] for (uint jj = 0u; jj < kKeysPerThread; ++jj) {
        uint b = (kg + 8u * jj) * kKStride + dp;
        k[jj] = uvec4(SH_K[b], SH_K[b + 1u], SH_K[b + 2u], SH_K[b + 3u]);
      }""",
)
s = replace_once(
    s,
    """          s[i][jj] = acc;
        }
      }
    }
""",
    """          s[i][jj] = acc;
        }
      }
    }
#ifdef KV_SHARED
    barrier();  // SH_K is overwritten by the next chunk (or by V)
#endif
    }
""",
)
s = replace_once(
    s,
    """      shP[r * kPStride + kg + 8u] = packHalf2x16(vec2(p[2], p[3]));
    }
    barrier();

    // O += P.V for 4 rows x 16 dims (dims dd * 8 + kg).
    for (uint jp = 0u; jp < kKeyPairs; jp += 4u) {""",
    """      shP[r * kPStride + kg + 8u] = packHalf2x16(vec2(p[2], p[3]));
    }
#ifndef KV_SHARED
    barrier();
#endif

    // O += P.V for 2 rows x 16 dims per chunk (dims dd * 8 + kg); the
    // barrier after each chunk also guards the next tile's loads.
    [[unroll]] for (uint ch = 0u; ch < kChunks; ++ch) {
#ifdef KV_SHARED
    LoadV(kvh, k0, last, ch);
    barrier();  // also publishes shP on the first chunk
#endif
    for (uint jp = 0u; jp < kKeyPairs; jp += 4u) {""",
)
s = replace_once(
    s,
    """      [[unroll]] for (uint dd = 0u; dd < kDimsPerThread; ++dd) {
        uint b = (dd * kLanesPerRow + kg) * kVtStride + jp;
        uvec4 v = uvec4(shVt[b], shVt[b + 1u], shVt[b + 2u], shVt[b + 3u]);""",
    """      [[unroll]] for (uint dl = 0u; dl < kDimsPerChunk; ++dl) {
        uint dd = ch * kDimsPerChunk + dl;
        uint b = (dl * kLanesPerRow + kg) * kVtStride + jp;
        uvec4 v = uvec4(SH_VT[b], SH_VT[b + 1u], SH_VT[b + 2u], SH_VT[b + 3u]);""",
)
s = replace_once(
    s,
    """          o[i][dd] = acc;
        }
      }
    }
    barrier();
  }
""",
    """          o[i][dd] = acc;
        }
      }
    }
    barrier();
    }
  }
""",
)
s = replace_once(
    s,
    """// Qwen3.5 (attention_fa_f16_d256). Everything below scales with it: each
// thread keeps kD / 8 output dims per row, LDS rows are kD / 2 + 4 uints.""",
    """// Qwen3.5 (attention_fa_f16_d256). Q is staged whole (kD / 2 + 4 uints per
// row) and each thread keeps kD / 8 output dims per row; K and V^T go through
// LDS in 128-dim chunks (see kDc).""",
)
open(P, "w").write(s)
print("patched")
