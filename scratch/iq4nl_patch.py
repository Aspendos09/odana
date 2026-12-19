"""IQ4_NL (ggml type 20) for the Vulkan backend, in two steps (TDD).

Usage: iq4nl_patch.py tests | code
Every replacement must match exactly once; nothing is written otherwise.
"""

import re
import sys
from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/odana")

TESTS = {
    "docs/ARCHITECTURE.md": [
        (
            "  (`mxfp4`), `test_vk_moe` (`16-39-*`), referans gguf-py.\n",
            "  (`mxfp4`), `test_vk_moe` (`16-39-*`), referans gguf-py.\n"
            "- **IQ4_NL (20, 2026-12-12):** unsloth UD-IQ3_XXS'te 4 katmanın `ffn_down_exps`'i (ISTA-DASLab dosyalarında 9-18).\n"
            "  Blok 32 değer, 18 bayt: fp16 `d` + 16 bayt; bayt `j`'nin alt nibble'ı değer `2j`, üst nibble'ı `2j + 1` (MXFP4'ün\n"
            "  aksine iç içe). Değer tablosu IQ4_XS'inki (`kvalues_iq4nl`, int8 −127..113). Slot 12, MXFP4 ile aynı çekirdekler;\n"
            "  `moe_dec` bayt başına iki int8'lik LDS tablosu (`s_nl`) kullanır. Test: `test_vk_quant_types` (`iq4_nl`),\n"
            "  `test_vk_moe` (`18-20-*`), referans gguf-py.\n",
        ),
    ],
    "tests/test_vk_quant_types.py": [
        ("F32, Q8_0, MXFP4, BF16,", "IQ4_NL = 20\nF32, Q8_0, MXFP4, BF16,"),
        ('    MXFP4: "mxfp4",\n', '    MXFP4: "mxfp4",\n    IQ4_NL: "iq4_nl",\n'),
        (
            "    MXFP4: (32, 17, _mxfp4),  # E8M0 scale + 16 bytes of FP4 pairs\n",
            "    MXFP4: (32, 17, _mxfp4),  # E8M0 scale + 16 bytes of FP4 pairs\n"
            "    IQ4_NL: (32, 18, _blocks_with_d(18)),  # fp16 d + 16 bytes of level pairs\n",
        ),
        ("MXFP4, in unsloth's UD-Q2_K_XL;", "MXFP4, in unsloth's UD-Q2_K_XL; IQ4_NL, in its UD-IQ3_XXS;"),
    ],
    "tests/test_vk_moe.py": [
        ("    IQ2_S,\n    IQ2_XS,\n    IQ2_XXS,\n    MXFP4,\n", "    IQ2_S,\n    IQ2_XS,\n    IQ2_XXS,\n    IQ4_NL,\n    MXFP4,\n"),
        (
            "    (IQ2_XXS, MXFP4, True),  # unsloth UD-Q2_K_XL: one layer's ffn_down_exps\n",
            "    (IQ2_XXS, MXFP4, True),  # unsloth UD-Q2_K_XL: one layer's ffn_down_exps\n"
            "    (IQ2_S, IQ4_NL, True),  # unsloth UD-IQ3_XXS: four layers' ffn_down_exps\n",
        ),
    ],
}

NL_TABLE = """#if defined(QTYPE_IQ4_NL)
// byte -> (int8 level of the low nibble) | (int8 level of the high nibble)
// << 8 (kvalues_iq4nl).
shared uint s_nl[256];
const int kNl[16] = int[16](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

void FillNlTable() {
  uint index = gl_LocalInvocationID.y * 32u + gl_LocalInvocationID.x;
  for (uint i = index; i < 256u; i += 32u * kWaves) {
    s_nl[i] = (uint(kNl[i & 15u]) & 0xffu) | ((uint(kNl[i >> 4u]) & 0xffu) << 8u);
  }
  barrier();
}

/// The 8 levels of the 4 bytes of w (byte j: values 2j, 2j + 1) as two
/// packed int8 words in value order.
uvec2 NlBytes(uint w) {
  return uvec2(s_nl[w & 0xffu] | (s_nl[(w >> 8u) & 0xffu] << 16u),
               s_nl[(w >> 16u) & 0xffu] | (s_nl[w >> 24u] << 16u));
}
#endif

"""

CODE = {
    "native/vulkan/shaders/quant_decode.glsl": [
        (
            "#elif defined(QTYPE_Q2_0)\nconst uint kBlockValues = 64u;\n",
            "#elif defined(QTYPE_IQ4_NL)\nconst uint kBlockValues = 32u;\nconst uint kBlockBytes = 18u;\n"
            "#elif defined(QTYPE_Q2_0)\nconst uint kBlockValues = 64u;\n",
        ),
        (
            "#elif defined(QTYPE_Q2_0)\n  // fp16 d, then 2 bits",
            "#elif defined(QTYPE_IQ4_NL)\n"
            "  // fp16 d, then 16 bytes: byte i holds values 2i (low nibble) and 2i + 1\n"
            "  // (high nibble); level = kvalues_iq4nl (dequantize_row_iq4_nl).\n"
            "  const float kLevels[16] = float[16](-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,\n"
            "                                      1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);\n"
            "  float d = HalfAt(base);\n"
            "  uint bits = U32At(base + 2u + 4u * j);\n"
            "  for (uint k = 0u; k < 8u; ++k) v[k] = d * kLevels[(bits >> (4u * k)) & 15u];\n"
            "#elif defined(QTYPE_Q2_0)\n  // fp16 d, then 2 bits",
        ),
    ],
    "native/vulkan/shaders/moe_dec.comp": [
        ("#if defined(QTYPE_Q2_0)\n/// The four 2-bit", NL_TABLE + "#if defined(QTYPE_Q2_0)\n/// The four 2-bit"),
        (
            "#elif defined(QTYPE_Q2_0)\n  // 64-value blocks: fp16 d,",
            "#elif defined(QTYPE_IQ4_NL)\n"
            "  // 32-value blocks (sub is 0): fp16 d, then 4 bits per value in order.\n"
            "  int dot = 0;\n"
            "  for (uint i = 0u; i < 4u; ++i) {\n"
            "    uvec2 b = NlBytes(U32At(base + 2u + 4u * i));\n"
            "    dot += Dot4(b.x, x.q[2u * i]) + Dot4(b.y, x.q[2u * i + 1u]);\n"
            "  }\n"
            "  return x.d * HalfAt(base) * float(dot);\n"
            "#elif defined(QTYPE_Q2_0)\n  // 64-value blocks: fp16 d,",
        ),
        ("  FillFp4Table();\n#endif\n", "  FillFp4Table();\n#endif\n#if defined(QTYPE_IQ4_NL)\n  FillNlTable();\n#endif\n"),
    ],
    "native/vulkan/vk_internal.h": [
        ("constexpr uint32_t kGgmlIq2S = 22;\n", "constexpr uint32_t kGgmlIq4Nl = 20;\nconstexpr uint32_t kGgmlIq2S = 22;\n"),
        ("std::array<uint32_t, 12> kIqGgmlTypes", "std::array<uint32_t, 13> kIqGgmlTypes"),
        (
            "    39,  // MXFP4 (unsloth UD-Q2_K_XL: one ffn_down_exps)\n",
            "    39,  // MXFP4 (unsloth UD-Q2_K_XL: one ffn_down_exps)\n"
            "    20,  // IQ4_NL (unsloth UD-IQ3_XXS: four ffn_down_exps)\n",
        ),
        ("std::array<const char*, 12> kIqNames", "std::array<const char*, 13> kIqNames"),
        ('"linear_f32",   "linear_mxfp4"};', '"linear_f32",   "linear_mxfp4",\n    "linear_iq4_nl"};'),
    ],
    "native/vulkan/vk_backend.h": [("kIqTypes = 12;", "kIqTypes = 13;")],
    "native/vulkan/vk_pipelines.cpp": [
        ("kSpvLinearMxfp4};", "kSpvLinearMxfp4,\n      kSpvLinearIq4Nl};"),
        ("kSpvMoeGateUpMxfp4};", "kSpvMoeGateUpMxfp4,\n      kSpvMoeGateUpIq4Nl};"),
        ("kSpvMoeDownMxfp4};", "kSpvMoeDownMxfp4,\n      kSpvMoeDownIq4Nl};"),
        ("kSpvMoeMmGateUpMxfp4};", "kSpvMoeMmGateUpMxfp4,\n      kSpvMoeMmGateUpIq4Nl};"),
        ("kSpvMoeMmDownMxfp4};", "kSpvMoeMmDownMxfp4,\n      kSpvMoeMmDownIq4Nl};"),
        ("kSpvMoeMmGateUpMxfp4F16};", "kSpvMoeMmGateUpMxfp4F16,\n         kSpvMoeMmGateUpIq4NlF16};"),
        ("kSpvMoeMmDownMxfp4F16};", "kSpvMoeMmDownMxfp4F16,\n         kSpvMoeMmDownIq4NlF16};"),
        ("std::array<DecSpv, 7> specs", "std::array<DecSpv, 8> specs"),
        (
            "      {IqSlot(kGgmlMxfp4), kSpvMoeDecGateUpMxfp4, kSpvMoeDecDownMxfp4},\n",
            "      {IqSlot(kGgmlMxfp4), kSpvMoeDecGateUpMxfp4, kSpvMoeDecDownMxfp4},\n"
            "      {IqSlot(kGgmlIq4Nl), kSpvMoeDecGateUpIq4Nl, kSpvMoeDecDownIq4Nl},\n",
        ),
    ],
}

edits = {"tests": TESTS, "code": CODE}[sys.argv[1]]
out = {}
for name, pairs in edits.items():
    text = (ROOT / name).read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:70]!r}")
        text = text.replace(old, new)
    out[name] = text
if sys.argv[1] == "code":  # build.zig: an IQ4_NL twin after each MXFP4 line
    text = (ROOT / "build.zig").read_text(encoding="utf-8")
    twin = lambda m: m[0] + m[0].replace("mxfp4", "iq4_nl").replace("Mxfp4", "Iq4Nl").replace("MXFP4", "IQ4_NL")
    text, n = re.subn(r"^.*QTYPE_MXFP4.*\n", twin, text, flags=re.M)
    if n != 9:
        raise SystemExit(f"build.zig: {n} MXFP4 lines, expected 9")
    out["build.zig"] = text
for name, text in out.items():
    (ROOT / name).write_text(text, encoding="utf-8")
print("patched", list(out))
