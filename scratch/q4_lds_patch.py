import sys

p = sys.argv[1] if len(sys.argv) > 1 else "native/vulkan/shaders/mul_mmq_q4k.comp"
s = open(p).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


rep(
    """shared uint shB[kBN * kBWords];    // 4 Q8_1 blocks per token, as stored
""",
    """// Q8_1 blocks of the step, split so the quants are 16-byte aligned (two
// 128-bit LDS reads per block instead of eight 32-bit ones; the 9-word blocks
// as stored are only 4-byte aligned): shBd = half2 (d, d * sum q), shBq = the
// 8 quant words of block (token, i) at uvec4 2 * (token * kBkStep + i).
shared uint shBd[kBN * kBkStep];
shared uvec4 shBq[kBN * kBkStep * 2u];
""",
)
rep(
    """    uint t_glob = t_base + t_loc;
    shB[slot] = (t_glob < pc.n) ? Xq[(t_glob * nb + kb0) * kQ8Words + w] : 0u;
  }""",
    """    uint t_glob = t_base + t_loc;
    uint v = (t_glob < pc.n) ? Xq[(t_glob * nb + kb0) * kQ8Words + w] : 0u;
    uint i = w / kQ8Words;  // block within the step
    uint k = w - i * kQ8Words;
    uint blk = t_loc * kBkStep + i;
    if (k == 0u) {
      shBd[blk] = v;
    } else {
      shBq[2u * blk + ((k - 1u) >> 2u)][(k - 1u) & 3u] = v;
    }
  }""",
)
rep(
    """        uint b = (tok0 + c) * kBWords + i * kQ8Words;
        vec2 ds = unpackHalf2x16(shB[b]);
        int bq[8];
        [[unroll]] for (uint g = 0u; g < 8u; ++g) bq[g] = int(shB[b + 1u + g]);""",
    """        uint blk = (tok0 + c) * kBkStep + i;
        vec2 ds = unpackHalf2x16(shBd[blk]);
        uvec4 b0 = shBq[2u * blk];
        uvec4 b1 = shBq[2u * blk + 1u];
        int bq[8] = int[8](int(b0.x), int(b0.y), int(b0.z), int(b0.w),
                           int(b1.x), int(b1.y), int(b1.z), int(b1.w));""",
)
open(p, "w").write(s)
print("ok")
