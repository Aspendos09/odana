p = "tests/test_vulkan_qwen35.py"
s = open(p).read()
anchor = "def test_vulkan_fast_runs_mmq_and_matches_q8_oracle("
assert s.count(anchor) == 1
s = s.replace(
    anchor,
    '''def test_vulkan_prompt_runs_chunked_delta_net(vk_build, tiny_model, monkeypatch):
    """A prompt (n > 1) runs the gated delta rule in chunks (gated_delta_net_chunk: a few
    barriers per 16 tokens instead of three per token); a decode step keeps the sequential,
    bandwidth-oriented gated_delta_net. Accuracy: test_vulkan_exact_matches_oracle (70-token
    prompt, so several chunks and a partial last one)."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.delenv("ODANA_VK_FAST", raising=False)
    lib, error = load(vk_build["lib"], tiny_model)
    assert not error, error
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_profile_enable(1)
    ids = (ctypes.c_int32 * len(FAST_PROMPT))(*FAST_PROMPT)
    lib.odana_model_forward(ids, len(FAST_PROMPT), 0)
    prompt_kernels = profiled_kernels(lib)
    assert "gated_delta_net_chunk" in prompt_kernels, prompt_kernels
    assert "gated_delta_net" not in prompt_kernels, prompt_kernels
    lib.odana_profile_enable(1)
    lib.odana_model_step(FAST_PROMPT[0], len(FAST_PROMPT))
    assert "gated_delta_net" in profiled_kernels(lib)


'''
    + anchor,
)
open(p, "w").write(s)
print("ok")
