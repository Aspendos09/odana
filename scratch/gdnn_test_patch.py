p = "tests/test_vulkan_qwen35.py"
s = open(p).read()
anchor = "def test_vulkan_fast_runs_mmq_and_matches_q8_oracle("
assert s.count(anchor) == 1
s = s.replace(
    anchor,
    '''def test_vulkan_decode_norms_inside_delta_net(vk_build, tiny_model, monkeypatch):
    """A decode step applies the gated RMSNorm in the last gated_delta_net workgroup of each
    head (no separate gated_rms_norm pass and barrier); a prompt keeps the separate pass.
    Accuracy: the exact and --fast oracle tests, which decode several steps."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.delenv("ODANA_VK_FAST", raising=False)
    lib, error = load(vk_build["lib"], tiny_model)
    assert not error, error
    ids = (ctypes.c_int32 * len(FAST_PROMPT))(*FAST_PROMPT)
    lib.odana_model_forward(ids, len(FAST_PROMPT), 0)
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_profile_enable(1)
    lib.odana_model_step(FAST_PROMPT[0], len(FAST_PROMPT))
    kernels = profiled_kernels(lib)
    assert "gated_delta_net_norm" in kernels, kernels
    assert "gated_rms_norm" not in kernels, kernels


'''
    + anchor,
)
open(p, "w").write(s)
print("ok")
