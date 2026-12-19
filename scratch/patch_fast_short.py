"""One-off edit: the --fast test runs a short horizon (Q8_1 rounding is chaotic
over long ones) and checks the Q5_K DP4A kernel ran."""
from pathlib import Path

p = Path("tests/test_vulkan_qwen35.py")
s = p.read_text()

def swap(old, new):
    global s
    assert old in s, old
    s = s.replace(old, new)

swap(
    "# q8_activations mode reproduces that arithmetic (measured ~2e-7), so --fast\n"
    "# gets the exact gate.\n",
    "# q8_activations mode reproduces that arithmetic (measured ~2e-7), so --fast\n"
    "# gets the exact gate, on a short horizon: Q8_1 rounding is discontinuous, so\n"
    "# over many tokens a 1e-7 float difference flips one rounded value and the\n"
    "# logits jump by ~1e-2 (scratch/q8_chaos.py shows the oracle doing this to\n"
    "# itself). 12 prompt tokens (MMQ) + DECODE_STEPS steps (DP4A) stay ~2e-7.\n"
    "FAST_PROMPT = PROMPT[:12]\n",
)
swap(
    "def oracle_logits_q8(tiny_model) -> np.ndarray:\n"
    "    return oracle_run(Qwen35Reference(tiny_model, q8_activations=True))\n",
    "def oracle_logits_q8(tiny_model) -> np.ndarray:\n"
    "    return oracle_run(Qwen35Reference(tiny_model, q8_activations=True), FAST_PROMPT)\n",
)
swap(
    "def oracle_run(oracle: Qwen35Reference) -> np.ndarray:\n",
    "def oracle_run(oracle: Qwen35Reference, prompt: list[int] = PROMPT) -> np.ndarray:\n",
)
swap("    logits = list(oracle.run(PROMPT))\n", "    logits = list(oracle.run(prompt))\n")
start = s.index("def test_vulkan_fast_runs_mmq_and_matches_q8_oracle")
head, tail = s[:start], s[start:]
tail = tail.replace("len(PROMPT)", "len(FAST_PROMPT)").replace("(*PROMPT)", "(*FAST_PROMPT)")
tail = tail.replace(
    '{"mul_mmq_q4k", "mul_mmq_q5k", "mul_mmq_q6k"} <= profiled_kernels(lib)',
    '{"mul_mmq_q4k", "mul_mmq_q5k", "mul_mmq_q6k", "linear_q5k_dp4a"} <= kernels',
)
tail = tail.replace(
    "        errors.append(relative_error(logits(lib), oracle_logits_q8[len(FAST_PROMPT) + step]))\n\n",
    "        errors.append(relative_error(logits(lib), oracle_logits_q8[len(FAST_PROMPT) + step]))\n\n"
    "    kernels = profiled_kernels(lib)\n",
)
s = head + tail
swap(
    "    oracle in its q8_activations mode (the same Q8_1 rounding, fp16 block\n"
    "    sums included) within VK_TOLERANCE; qwen35 keeps FP32 KV in --fast.\n",
    "    oracle in its q8_activations mode (the same Q8_1 rounding, fp16 block\n"
    "    sums included) within VK_TOLERANCE over a short horizon (12 prompt tokens\n"
    "    + decode steps); qwen35 keeps FP32 KV in --fast.\n",
)
p.write_text(s)
