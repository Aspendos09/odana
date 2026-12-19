"""One-off edit: one-wave attention kernels cover head_dim up to 256.

attention, attention_f16, attention_split, attention_split_f16 gave each of the
32 lanes one vec4 (4 dims): head_dim <= 128. Each lane now owns 4-dim groups
lane and lane + 32 (kSlots = 2). attention_reduce gets the same.
"""

import re

DIR = "native/vulkan/shaders/"
SLOT_DOC = (
    "// Each lane owns the 4-dim groups lane + 32 * c (c < kSlots), so one wave\n"
    "// covers head_dim up to 32 * 4 * kSlots = 256 (Qwen3.5); smaller heads leave\n"
    "// the upper slots idle (a wave-uniform branch).\n"
    "const uint kSlots = 2u;\n"
    "const uint kWave = 32u;\n"
)


def sub_once(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def patch_main(name):
    path = DIR + name
    s = open(path).read()
    s = sub_once(
        s,
        "const float kLog2E = 1.4426950408889634;\n",
        "const float kLog2E = 1.4426950408889634;\n" + SLOT_DOC,
    )
    s = re.sub(
        r"  bool in_head = tid < head4;\n  vec4 q_reg = in_head \? Q4\[qbase \+ tid\] : vec4\(0\.0\);\n  vec4 acc = vec4\(0\.0\);\n",
        "  bool in_head[kSlots];\n"
        "  vec4 q_reg[kSlots];\n"
        "  vec4 acc[kSlots];\n"
        "  for (uint c = 0u; c < kSlots; ++c) {\n"
        "    uint d4 = tid + kWave * c;\n"
        "    in_head[c] = d4 < head4;\n"
        "    q_reg[c] = in_head[c] ? Q4[qbase + d4] : vec4(0.0);\n"
        "    acc[c] = vec4(0.0);\n"
        "  }\n",
        s,
    )
    assert "bool in_head[kSlots];" in s, name
    # Score: K load is K4[kbase + tid] or Unpack4(K16[kbase + tid]).
    pat = re.compile(
        r"( *)float dot_part = in_head \? dot\(q_reg, (Unpack4\(K16|K4)\[kbase \+ tid\]\)?\) : 0\.0;\n"
    )
    def dot_repl(m):
        ind, src = m.group(1), m.group(2)
        load = (
            "Unpack4(K16[kbase + tid + kWave * c])"
            if src.startswith("Unpack4")
            else "K4[kbase + tid + kWave * c]"
        )
        return (
            f"{ind}float dot_part = 0.0;\n"
            f"{ind}for (uint c = 0u; c < kSlots; ++c) {{\n"
            f"{ind}  if (in_head[c]) dot_part += dot(q_reg[c], {load});\n"
            f"{ind}}}\n"
        )
    s, n = pat.subn(dot_repl, s)
    assert n == 2, (name, "dot", n)
    pat = re.compile(
        r"( *)if \(in_head\) acc = acc \* alpha \+ w \* (Unpack4\(V16|V4)\[kbase \+ tid\]\)?;\n"
    )
    def acc_repl(m):
        ind, src = m.group(1), m.group(2)
        load = (
            "Unpack4(V16[kbase + tid + kWave * c])"
            if src.startswith("Unpack4")
            else "V4[kbase + tid + kWave * c]"
        )
        return (
            f"{ind}for (uint c = 0u; c < kSlots; ++c) {{\n"
            f"{ind}  if (in_head[c]) acc[c] = acc[c] * alpha + w * {load};\n"
            f"{ind}}}\n"
        )
    s, n = pat.subn(acc_repl, s)
    assert n == 2, (name, "acc", n)
    if "Out4[qbase + tid] = acc / denom;" in s:
        s = sub_once(
            s,
            "  if (in_head) Out4[qbase + tid] = acc / denom;\n",
            "  for (uint c = 0u; c < kSlots; ++c) {\n"
            "    if (in_head[c]) Out4[qbase + tid + kWave * c] = acc[c] / denom;\n"
            "  }\n",
        )
    else:
        s = sub_once(
            s,
            "  if (in_head) Part4[out_base + tid] = acc;\n",
            "  for (uint c = 0u; c < kSlots; ++c) {\n"
            "    if (in_head[c]) Part4[out_base + tid + kWave * c] = acc[c];\n"
            "  }\n",
        )
    assert "in_head ?" not in s and "if (in_head)" not in s, name
    open(path, "w").write(s)


def patch_reduce():
    path = DIR + "attention_reduce.comp"
    s = open(path).read()
    s = sub_once(
        s,
        "layout(local_size_x = 32) in;\n",
        "layout(local_size_x = 32) in;\n\n" + SLOT_DOC,
    )
    s = sub_once(
        s,
        """  if (tid >= head4) return;
""",
        "",
    )
    s = sub_once(
        s,
        """  vec4 acc = vec4(0.0);
""",
        """  vec4 acc[kSlots];
  for (uint c = 0u; c < kSlots; ++c) acc[c] = vec4(0.0);
""",
    )
    s = sub_once(
        s,
        """      acc = acc * a + Part4[slot + tid] * b;
""",
        """      for (uint c = 0u; c < kSlots; ++c) {
        uint d4 = tid + kWave * c;
        if (d4 < head4) acc[c] = acc[c] * a + Part4[slot + d4] * b;
      }
""",
    )
    s = sub_once(
        s,
        """  Out4[qbase + tid] = acc / denom;
""",
        """  for (uint c = 0u; c < kSlots; ++c) {
    uint d4 = tid + kWave * c;
    if (d4 < head4) Out4[qbase + d4] = acc[c] / denom;
  }
""",
    )
    open(path, "w").write(s)


for f in ("attention.comp", "attention_f16.comp", "attention_split.comp",
          "attention_split_f16.comp"):
    patch_main(f)
patch_reduce()
print("patched")
