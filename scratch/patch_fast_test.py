"""One-off edit of tests/test_vulkan_qwen35.py: --fast is checked against the
Q8_1-emulating oracle with VK_TOLERANCE."""
from pathlib import Path

p = Path("tests/test_vulkan_qwen35.py")
s = p.read_text()
s = s.replace(
    "  - --fast runs the Q4_K/Q6_K prompt matrices through int8 MMQ and stays within\n"
    "    MMQ_TOLERANCE of the oracle (qwen35 keeps FP32 KV in --fast).\n",
    "  - --fast runs the Q4_K/Q6_K prompt matrices through int8 MMQ and equals the\n"
    "    oracle in its q8_activations mode (the same Q8_1 rounding, fp16 block\n"
    "    sums included) within VK_TOLERANCE; qwen35 keeps FP32 KV in --fast.\n",
)
s = s.replace(
    "# --fast: Q8_1 activations and int8 products; the same gate as Qwen3's --fast\n"
    "# tests (tests/test_vulkan_inference.py MMQ_TOLERANCE).\n"
    "MMQ_TOLERANCE = 2e-2\n",
    "# --fast vs the plain oracle differs by 2-4% on this model: Q8_1 rounding, and\n"
    "# mostly the fp16 block sum s of the Q4_K min term (large, cancelling mins in\n"
    "# the zero-mean blocks; llama.cpp's Q8_1 rounds s the same way). The oracle's\n"
    "# q8_activations mode reproduces that arithmetic (measured ~2e-7), so --fast\n"
    "# gets the exact gate.\n",
)
s = s.replace(
    "def oracle_logits(tiny_model) -> np.ndarray:\n"
    "    oracle = Qwen35Reference(tiny_model)\n",
    "def oracle_logits(tiny_model) -> np.ndarray:\n"
    "    return oracle_run(Qwen35Reference(tiny_model))\n\n\n"
    "@pytest.fixture(scope=\"module\")\n"
    "def oracle_logits_q8(tiny_model) -> np.ndarray:\n"
    "    return oracle_run(Qwen35Reference(tiny_model, q8_activations=True))\n\n\n"
    "def oracle_run(oracle: Qwen35Reference) -> np.ndarray:\n"
    "    \"\"\"Logits after the prompt and after each of DECODE_STEPS greedy tokens.\"\"\"\n",
)
fast = s.index("def test_vulkan_fast_runs_mmq_and_stays_close_to_oracle")
head, tail = s[:fast], s[fast:]
tail = tail.replace("oracle_logits", "oracle_logits_q8")
tail = tail.replace(
    "def test_vulkan_fast_runs_mmq_and_stays_close_to_oracle(",
    "def test_vulkan_fast_runs_mmq_and_matches_q8_oracle(",
)
tail = tail.replace(
    "    MMQ_TOLERANCE of the oracle.",
    "    VK_TOLERANCE of the Q8_1-emulating oracle.",
)
tail = tail.replace("MMQ_TOLERANCE", "VK_TOLERANCE")
p.write_text(head + tail)
