"""IQ4_NL fix: low nibbles are values 0-15, high 16-31 (gguf-py), not interleaved.

Every replacement must match exactly once; nothing is written otherwise.
"""

from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/odana")
EDITS = {
    "native/vulkan/shaders/quant_decode.glsl": [
        (
            "  // fp16 d, then 16 bytes: byte i holds values 2i (low nibble) and 2i + 1\n"
            "  // (high nibble); level = kvalues_iq4nl (dequantize_row_iq4_nl).\n",
            "  // fp16 d, then 16 bytes: low nibbles are values 0-15, high nibbles\n"
            "  // 16-31; level = kvalues_iq4nl (dequantize_row_iq4_nl).\n",
        ),
        (
            "  uint bits = U32At(base + 2u + 4u * j);\n"
            "  for (uint k = 0u; k < 8u; ++k) v[k] = d * kLevels[(bits >> (4u * k)) & 15u];\n",
            "  uint at = base + 2u + 8u * (j & 1u);\n"
            "  uint shift = 4u * (j >> 1u);\n"
            "  for (uint k = 0u; k < 8u; ++k) v[k] = d * kLevels[(ByteAt(at + k) >> shift) & 15u];\n",
        ),
    ],
    "native/vulkan/shaders/moe_dec.comp": [
        (
            "/// The 8 levels of the 4 bytes of w (byte j: values 2j, 2j + 1) as two\n"
            "/// packed int8 words in value order.\n"
            "uvec2 NlBytes(uint w) {\n"
            "  return uvec2(s_nl[w & 0xffu] | (s_nl[(w >> 8u) & 0xffu] << 16u),\n"
            "               s_nl[(w >> 16u) & 0xffu] | (s_nl[w >> 24u] << 16u));\n"
            "}\n",
            "/// Low and high nibble levels of the 4 bytes of w as two packed int8 words.\n"
            "uvec2 NlBytes(uint w) {\n"
            "  uint lo = 0u, hi = 0u;\n"
            "  for (uint i = 0u; i < 4u; ++i) {\n"
            "    uint e = s_nl[(w >> (8u * i)) & 0xffu];\n"
            "    lo |= (e & 0xffu) << (8u * i);\n"
            "    hi |= ((e >> 8u) & 0xffu) << (8u * i);\n"
            "  }\n"
            "  return uvec2(lo, hi);\n"
            "}\n",
        ),
        (
            "  // 32-value blocks (sub is 0): fp16 d, then 4 bits per value in order.\n",
            "  // 32-value blocks (sub is 0): fp16 d, then 16 bytes, low nibbles values\n"
            "  // 0-15, high 16-31 (kvalues_iq4nl levels).\n",
        ),
        (
            "    dot += Dot4(b.x, x.q[2u * i]) + Dot4(b.y, x.q[2u * i + 1u]);\n",
            "    dot += Dot4(b.x, x.q[i]) + Dot4(b.y, x.q[4u + i]);\n",
        ),
    ],
    "docs/ARCHITECTURE.md": [
        (
            "bayt `j`'nin alt nibble'ı değer `2j`, üst nibble'ı `2j + 1` (MXFP4'ün\n  aksine iç içe).",
            "alt nibble'lar değer 0-15, üst nibble'lar 16-31 (MXFP4 ile\n  aynı düzen).",
        ),
        ("`test_vk_moe` (`22-20-*`)", "`test_vk_moe` (`16-20-*`)"),
    ],
    # The seed depends on the type pair; with IQ2_S two experts' router scores
    # land closer than the test's required selection margin.
    "tests/test_vk_moe.py": [("    (IQ2_S, IQ4_NL, True),", "    (IQ2_XXS, IQ4_NL, True),")],
}
out = {}
for name, pairs in EDITS.items():
    text = (ROOT / name).read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:60]!r}")
        text = text.replace(old, new)
    out[name] = text
for name, text in out.items():
    (ROOT / name).write_text(text, encoding="utf-8")
print("patched", list(out))
