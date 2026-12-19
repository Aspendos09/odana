"""One-off edit: tests/test_vk_moe.py gains the --decode-loop case."""

p = "tests/test_vk_moe.py"
s = open(p).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


rep(
    """Extending: a new path threshold gets a token count on each side of it.
""",
    """decode-loop: the profiling harness mode (`--decode-loop R`, ARCHITECTURE
5.3.9) runs each token as its own one-token MoeFfn, R times; its output must
equal the same reference and the tool must report the calls it made.

Extending: a new path threshold gets a token count on each side of it.
""",
)
rep(
    """    [(TOKENS, False), (TOKENS, True), (PROMPT_TOKENS, False), (PROMPT_TOKENS, True)],
    ids=["decode", "decode-fast", "prompt", "prompt-fast"],""",
    """    [
        (TOKENS, False, 0),
        (TOKENS, True, 0),
        (TOKENS, True, LOOP_REPEATS),
        (PROMPT_TOKENS, False, 0),
        (PROMPT_TOKENS, True, 0),
    ],
    ids=["decode", "decode-fast", "decode-loop", "prompt", "prompt-fast"],""",
)
rep(
    """    "tokens,fast",""",
    """    "tokens,fast,loop",""",
)
rep(
    """def test_vulkan_moe_matches_reference(checker, tmp_path, gate_type, down_type, extras, tokens, fast):""",
    """def test_vulkan_moe_matches_reference(
    checker, tmp_path, gate_type, down_type, extras, tokens, fast, loop
):""",
)
rep(
    """    flags = ["--vulkan", "--moe"] + (["--fast"] if fast else [])""",
    """    flags = ["--vulkan", "--moe"] + (["--fast"] if fast else [])
    if loop:
        flags += ["--decode-loop", str(LOOP_REPEATS)]""",
)
rep(
    """    assert result.returncode == 0, log
    if _device() == "gpu":""",
    """    assert result.returncode == 0, log
    if loop:
        assert f"decode-loop: {LOOP_REPEATS * tokens} calls" in log, log
    if _device() == "gpu":""",
)
rep(
    """SEED = 11
""",
    """SEED = 11
LOOP_REPEATS = 2  # --decode-loop repetitions in the harness case
""",
)
open(p, "w").write(s)
print("ok")
