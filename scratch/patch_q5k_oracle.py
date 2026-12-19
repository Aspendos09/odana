"""One-off edit: Q5_K joins the oracle's Q8_1 types; the --fast test requires
mul_mmq_q5k."""
from pathlib import Path

p = Path("tests/qwen35_reference.py")
s = p.read_text()
s = s.replace(
    'def q4k_block_mins(raw: np.ndarray, rows: int) -> np.ndarray:\n'
    '    """dmin * m of every 32-value sub-block of a Q4_K matrix, (rows, cols / 32)\n'
    '    (ggml get_scale_min_k4)."""\n'
    "    blocks = raw.reshape(-1, 144)\n",
    "K_QUANT_BLOCK_BYTES = {GGMLQuantizationType.Q4_K: 144, GGMLQuantizationType.Q5_K: 176}\n\n\n"
    "def k_block_mins(raw: np.ndarray, rows: int, block_bytes: int) -> np.ndarray:\n"
    '    """dmin * m of every 32-value sub-block of a Q4_K or Q5_K matrix (same\n'
    "    header: fp16 d, fp16 dmin, 12 scale bytes), (rows, cols / 32) (ggml\n"
    '    get_scale_min_k4)."""\n'
    "    blocks = raw.reshape(-1, block_bytes)\n",
)
s = s.replace(
    "                if t.tensor_type == GGMLQuantizationType.Q4_K:\n"
    "                    mins = q4k_block_mins(np.asarray(t.data), matrix.shape[0])\n",
    "                if t.tensor_type in K_QUANT_BLOCK_BYTES:\n"
    "                    mins = k_block_mins(\n"
    "                        np.asarray(t.data),\n"
    "                        matrix.shape[0],\n"
    "                        K_QUANT_BLOCK_BYTES[t.tensor_type],\n"
    "                    )\n",
)
s = s.replace(
    "    Q4_K the min term uses the stored fp16 block sum s",
    "    Q4_K / Q5_K the min term uses the stored fp16 block sum s",
)
s = s.replace(
    '        """q8_activations: round the inputs of Q4_K/Q6_K matrix products to Q8_1,\n'
    "        as --fast does (its other products stay FP32, ARCHITECTURE 5.3.6).",
    '        """q8_activations: round the inputs of Q4_K/Q5_K/Q6_K matrix products to\n'
    "        Q8_1, as --fast does (Q8_0 and the recurrent operations stay FP32,\n"
    "        ARCHITECTURE 5.3.6).",
)
s = s.replace(
    "        q8 = {GGMLQuantizationType.Q4_K, GGMLQuantizationType.Q6_K}\n",
    "        q8 = {\n"
    "            GGMLQuantizationType.Q4_K,\n"
    "            GGMLQuantizationType.Q5_K,\n"
    "            GGMLQuantizationType.Q6_K,\n"
    "        }\n",
)
s = s.replace("rounds Q4_K/Q6_K product inputs", "rounds Q4_K/Q5_K/Q6_K product inputs")
p.write_text(s)
assert "k_block_mins(" in s and "Q5_K,\n" in s, "oracle patch did not apply"

t = Path("tests/test_vulkan_qwen35.py")
s = t.read_text()
old = '{"mul_mmq_q4k", "mul_mmq_q6k"} <= profiled_kernels(lib)'
assert old in s
s = s.replace(old, '{"mul_mmq_q4k", "mul_mmq_q5k", "mul_mmq_q6k"} <= profiled_kernels(lib)')
s = s.replace("runs the Q4_K/Q6_K prompt matrices", "runs the Q4_K/Q5_K/Q6_K prompt matrices")
t.write_text(s)
