p = "tests/test_vulkan_qwen35.py"
s = open(p).read()
anchor = "def test_vulkan_fast_runs_mmq_and_matches_q8_oracle("
assert s.count(anchor) == 1
s = s.replace(
    anchor,
    '''def test_vulkan_fast_prompt_fuses_gate_up_gemm(vk_build, tiny_model, monkeypatch):
    """A --fast prompt computes silu(Wg x) * (Wu x) in one int8 GEMM (gate and up rows in one
    tile): no separate gate GEMM output, silu_mul pass or barrier. Accuracy is covered by
    test_vulkan_fast_runs_mmq_and_matches_q8_oracle."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    monkeypatch.delenv("ODANA_VK_NO_INT_DOT", raising=False)
    lib, error = load(vk_build["lib"], tiny_model)
    assert not error, error
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_profile_enable(1)
    ids = (ctypes.c_int32 * len(FAST_PROMPT))(*FAST_PROMPT)
    lib.odana_model_forward(ids, len(FAST_PROMPT), 0)
    kernels = profiled_kernels(lib)
    assert "mul_mmq_gate_up_q4k" in kernels, kernels
    assert "silu_mul" not in kernels, kernels


'''
    + anchor,
)
open(p, "w").write(s)
print("ok")
