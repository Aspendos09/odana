p = "tests/test_vulkan_qwen35.py"
s = open(p).read()
anchor = "def test_vulkan_fast_runs_mmq_and_matches_q8_oracle("
assert s.count(anchor) == 1
s = s.replace(
    anchor,
    '''def test_vulkan_fast_decode_norms_inside_residual_matvecs(vk_build, tiny_model, monkeypatch):
    """A --fast decode step computes each RMSNorm (Q8_1 and float forms) in the last workgroup of
    the matvec that wrote the residual (attn_out, ssm_out, down), so the only separate norm pass
    is the first layer's, after the embedding."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    monkeypatch.delenv("ODANA_VK_NO_INT_DOT", raising=False)
    lib, error = load(vk_build["lib"], tiny_model)
    assert not error, error
    ids = (ctypes.c_int32 * len(FAST_PROMPT))(*FAST_PROMPT)
    lib.odana_model_forward(ids, len(FAST_PROMPT), 0)
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_profile_enable(1)
    lib.odana_model_step(FAST_PROMPT[0], len(FAST_PROMPT))
    lib.odana_profile_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_profile_report.restype = ctypes.c_double
    need = int(lib.odana_profile_report(None, 0))
    report = ctypes.create_string_buffer(need)
    lib.odana_profile_report(report, need)
    calls: dict[str, float] = {}
    for line in report.raw[:need].decode().strip().splitlines()[1:]:
        f = line.split(",")
        calls[f[0]] = calls.get(f[0], 0.0) + float(f[5])
    assert any(k.endswith("_norm_dp4a") for k in calls), calls
    assert calls.get("rms_norm_q8_1", 0.0) == 1.0, calls
    assert "rms_norm" not in calls, calls


'''
    + anchor,
)
open(p, "w").write(s)
print("ok")
