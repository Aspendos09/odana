"""TDD tests for runtime Vulkan ShaderJit and declarative tools/gen_shaders.py.

Checks (docs/ARCHITECTURE.md 18.2):
  - odana_vk_jit_compile_test compiles fused_pointwise.comp in RAM (/dev/shm)
    with sorted define hashing (order-independent), in-memory cache hit on
    repeat call, and opt-in disk cache reload via ODANA_SHADER_CACHE_DIR.
  - odana_vk_jit_run_pointwise compiles 3 distinct fused epilogue variants on
    demand inside VkBackend (never precompiled in vk_shaders.h) and matches
    NumPy FP32 references on Lavapipe within 1e-5.
  - tools/gen_shaders.py emits deterministic Zig ShaderSpec entries from a
    compact variant matrix and --check verifies quant_decode.glsl <->
    build.zig <-> vk_select.h consistency (failing loudly on a dropped quant).
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent

SPIRV_MAGIC = 0x07230203

# Bitmask flags matching native/vulkan/vk_shader_jit.h FusedPointwiseFlags.
FP_WITH_BIAS = 1 << 0
FP_ACT_SILU = 1 << 1
FP_ACT_GELU_TANH = 1 << 2
FP_ACT_RELU2 = 1 << 3
FP_WITH_SCALE = 1 << 4
FP_WITH_SOFTCAP = 1 << 5
FP_WITH_RESIDUAL = 1 << 6


@pytest.fixture(scope="module")
def native_build(tmp_path_factory) -> dict:
    from tools import build

    out = tmp_path_factory.mktemp("native_jit")
    try:
        return build.build_native(out)
    except build.ZigNotFoundError as error:
        pytest.skip(f"toolchain missing: {error}")


@pytest.fixture(scope="module")
def vk_build(tmp_path_factory) -> dict:
    from tools import build

    out = tmp_path_factory.mktemp("vk_jit")
    try:
        return build.build_vulkan(out)
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"toolchain missing: {error}")


def test_shader_jit_compile_and_cache_in_ram(native_build, tmp_path):
    lib = ctypes.CDLL(str(native_build["lib"]))
    lib.odana_vk_jit_compile_test.argtypes = [
        ctypes.c_char_p,  # defines CSV, e.g. "ACT_SILU=1,WITH_SCALE=1"
        ctypes.c_char_p,  # optional disk cache dir ("" = RAM only)
        ctypes.POINTER(ctypes.c_uint64),  # out_hash
        ctypes.POINTER(ctypes.c_uint32),  # out_magic
        ctypes.POINTER(ctypes.c_uint32),  # out_words
        ctypes.POINTER(ctypes.c_uint64),  # out_compiles
        ctypes.POINTER(ctypes.c_uint64),  # out_mem_hits
        ctypes.POINTER(ctypes.c_uint64),  # out_disk_hits
    ]
    lib.odana_vk_jit_compile_test.restype = ctypes.c_int32

    def call(defs: str, cache_dir: str):
        h = ctypes.c_uint64(0)
        magic = ctypes.c_uint32(0)
        words = ctypes.c_uint32(0)
        comp = ctypes.c_uint64(0)
        mem = ctypes.c_uint64(0)
        disk = ctypes.c_uint64(0)
        rc = lib.odana_vk_jit_compile_test(
            defs.encode(),
            cache_dir.encode(),
            ctypes.byref(h),
            ctypes.byref(magic),
            ctypes.byref(words),
            ctypes.byref(comp),
            ctypes.byref(mem),
            ctypes.byref(disk),
        )
        assert rc == 0, f"odana_vk_jit_compile_test failed with rc={rc}"
        return h.value, magic.value, words.value, comp.value, mem.value, disk.value

    # Order-independent hashing + in-memory cache hit.
    h1, m1, w1, c1, mem1, d1 = call("WITH_SOFTCAP=1,ACT_SILU=1,WITH_SCALE=1", "")
    assert m1 == SPIRV_MAGIC
    assert w1 > 100
    assert c1 == 1 and mem1 == 0 and d1 == 0

    # Same defines in a different order must produce the exact same hash and
    # hit the in-memory cache (0 compiles).
    h2, m2, w2, c2, mem2, d2 = call("ACT_SILU=1,WITH_SCALE=1,WITH_SOFTCAP=1", "")
    assert h2 == h1 and m2 == SPIRV_MAGIC and w2 == w1
    assert c2 == 0 and mem2 == 1 and d2 == 0

    # Opt-in disk cache: first call compiles & saves one .spv, second call on a
    # fresh ShaderJit instance reloads from disk with 0 compiles.
    cache_dir = tmp_path / "spv_cache"
    h3, m3, w3, c3, mem3, d3 = call(
        "ACT_RELU2=1,WITH_BIAS=1", str(cache_dir)
    )
    assert h3 != h1 and m3 == SPIRV_MAGIC and w3 > 100
    assert c3 == 1 and d3 == 0
    assert len(list(cache_dir.glob("*.spv"))) == 1

    h4, m4, w4, c4, mem4, d4 = call(
        "WITH_BIAS=1,ACT_RELU2=1", str(cache_dir)
    )
    assert h4 == h3 and m4 == SPIRV_MAGIC and w4 == w3
    assert c4 == 0 and d4 == 1


def test_vk_backend_jit_fused_pointwise_matches_numpy(vk_build):
    lib = ctypes.CDLL(str(vk_build["lib"]))
    lib.odana_vk_jit_run_pointwise.argtypes = [
        ctypes.c_uint32,  # flags
        ctypes.POINTER(ctypes.c_float),  # inout
        ctypes.POINTER(ctypes.c_float),  # bias
        ctypes.POINTER(ctypes.c_float),  # residual
        ctypes.c_uint32,  # count
        ctypes.c_float,  # scale
        ctypes.c_float,  # softcap
        ctypes.POINTER(ctypes.c_uint64),  # out_compiles
    ]
    lib.odana_vk_jit_run_pointwise.restype = ctypes.c_int32

    rng = np.random.default_rng(20261227)
    n = 1027  # intentionally not a multiple of 256
    x0 = rng.normal(0.0, 1.5, size=n).astype(np.float32)
    bias = rng.normal(0.0, 0.5, size=n).astype(np.float32)
    res = rng.normal(0.0, 0.7, size=n).astype(np.float32)

    def run_case(flags: int, scale: float, softcap: float) -> tuple[np.ndarray, int]:
        y = x0.copy()
        comp = ctypes.c_uint64(0)
        rc = lib.odana_vk_jit_run_pointwise(
            flags,
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            bias.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            res.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            ctypes.c_float(scale),
            ctypes.c_float(softcap),
            ctypes.byref(comp),
        )
        assert rc == 0, f"odana_vk_jit_run_pointwise failed with rc={rc}"
        return y, int(comp.value)

    # 1. ACT_SILU + WITH_SCALE + WITH_SOFTCAP
    y1, c1 = run_case(FP_ACT_SILU | FP_WITH_SCALE | FP_WITH_SOFTCAP, 1.75, 3.0)
    x64 = x0.astype(np.float64)
    silu = x64 / (1.0 + np.exp(-x64))
    ref1 = (3.0 * np.tanh((silu * 1.75) / 3.0)).astype(np.float32)
    assert c1 >= 1
    assert float(np.max(np.abs(y1 - ref1))) < 1e-5

    # 2. ACT_RELU2 + WITH_BIAS
    y2, c2 = run_case(FP_ACT_RELU2 | FP_WITH_BIAS, 1.0, 0.0)
    r2 = np.maximum(x64 + bias.astype(np.float64), 0.0)
    ref2 = (r2 * r2).astype(np.float32)
    assert c2 >= 1
    assert float(np.max(np.abs(y2 - ref2))) < 1e-5

    # 3. ACT_GELU_TANH + WITH_RESIDUAL_ADD
    y3, c3 = run_case(FP_ACT_GELU_TANH | FP_WITH_RESIDUAL, 1.0, 0.0)
    k = np.sqrt(2.0 / np.pi)
    gelu = 0.5 * x64 * (1.0 + np.tanh(k * (x64 + 0.044715 * x64**3)))
    ref3 = (gelu + res.astype(np.float64)).astype(np.float32)
    assert c3 >= 1
    assert float(np.max(np.abs(y3 - ref3))) < 1e-5


def test_gen_shaders_matrix_and_consistency_check(tmp_path):
    # Real repo must pass --check with exit code 0.
    chk = subprocess.run(
        [sys.executable, str(REPO / "tools" / "gen_shaders.py"), "--check"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert chk.returncode == 0, chk.stdout + chk.stderr

    # --emit-zig must be deterministic and emit valid ShaderSpec rows.
    e1 = subprocess.run(
        [sys.executable, str(REPO / "tools" / "gen_shaders.py"), "--emit-zig"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    e2 = subprocess.run(
        [sys.executable, str(REPO / "tools" / "gen_shaders.py"), "--emit-zig"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert e1.returncode == 0, e1.stderr
    assert e1.stdout == e2.stdout
    assert "ShaderSpec" in e1.stdout or ".file =" in e1.stdout
    assert "kSpvLinearIq4Xs" in e1.stdout

    # Synthetic broken fixture: a QTYPE_MYSTERY_Q added to quant_decode.glsl
    # with no matching build.zig entry must fail loudly with exit code 1.
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "native" / "vulkan" / "shaders").mkdir(parents=True)
    (fake_repo / "native" / "vulkan" / "shaders" / "quant_decode.glsl").write_text(
        "#if defined(QTYPE_MYSTERY_Q)\n#endif\n", encoding="utf-8"
    )
    (fake_repo / "build.zig").write_text("const vk_shaders = &.{};\n", encoding="utf-8")
    (fake_repo / "native" / "vulkan" / "vk_select.h").write_text("", encoding="utf-8")

    bad = subprocess.run(
        [
            sys.executable,
            str(REPO / "tools" / "gen_shaders.py"),
            "--check",
            "--repo",
            str(fake_repo),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad.returncode == 1
    assert "MYSTERY_Q" in (bad.stdout + bad.stderr)
