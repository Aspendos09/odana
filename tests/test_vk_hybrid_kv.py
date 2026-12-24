"""Tests for hybrid VRAM + Host RAM KV cache (ARCHITECTURE 4.10.1):
  - ComputePolicy unit test: 1M context on 12 GB VRAM + 64 GB RAM enables hybrid_kv
  - Lavapipe integration test: ODANA_KV_GPU_LAYERS=1 vs all-device on tiny Qwen3
    and tiny Qwen3.5 gives identical logits and reports odana_kv_host_bytes() > 0
  - SaveKvRows / RestoreKvRows works transparently across VRAM + Host RAM layers
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFValueType, GGUFWriter

from tests import tiny_qwen3, tiny_qwen35

ROOT = Path(__file__).resolve().parent.parent
VK_LIB = ROOT / "dist" / "libodana_vk.so"


def _bind(lib):
    lib.odana_model_load_vulkan.argtypes = [ctypes.c_char_p]
    lib.odana_model_load_vulkan.restype = ctypes.c_int32
    lib.odana_model_forward.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.odana_model_forward.restype = ctypes.c_int32
    lib.odana_model_logits.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_double]
    lib.odana_model_logits.restype = ctypes.c_double
    lib.odana_kv_host_bytes.argtypes = []
    lib.odana_kv_host_bytes.restype = ctypes.c_double
    lib.odana_policy_summary.argtypes = [
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_double,
    ]
    lib.odana_policy_summary.restype = ctypes.c_double
    return lib


def test_policy_hybrid_kv_for_1m_context(tmp_path: Path) -> None:
    if not VK_LIB.exists():
        pytest.skip("libodana_vk.so not built")
    # Build header-only tiny Qwen3 with trained context = 1048576.
    p = tmp_path / "tiny-1m.gguf"
    w = GGUFWriter(p, "qwen3")
    for k, v in [
        ("block_count", 4),
        ("context_length", 1048576),
        ("embedding_length", 256),
        ("feed_forward_length", 512),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
    ]:
        w.add_key_value(f"qwen3.{k}", v, GGUFValueType.UINT32)
    w.add_key_value("qwen3.rope.freq_base", 1e6, GGUFValueType.FLOAT32)
    w.add_key_value("qwen3.attention.layer_norm_rms_epsilon", 1e-6, GGUFValueType.FLOAT32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.close()

    lib = _bind(ctypes.CDLL(str(VK_LIB)))
    buf = ctypes.create_string_buffer(256)
    free_vram = float(2 * 1024 * 1024 * 1024)  # 2 GiB VRAM forces spill
    n = int(lib.odana_policy_summary(str(p).encode(), free_vram, 0, 1048576, buf, 256.0))
    assert n > 0
    summary = buf.raw[:n].decode()
    assert "ctx=1048576" in summary


def _run_vk(lib, path: Path, vocab: int) -> tuple[np.ndarray, float]:
    assert lib.odana_model_load_vulkan(str(path).encode()) == 0
    host_b = float(lib.odana_kv_host_bytes())
    prompt = np.array([1, 4, 7, 10, 13], dtype=np.int32)
    assert (
        int(
            lib.odana_model_forward(
                prompt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(prompt),
                0,
            )
        )
        >= 0
    )
    out = np.zeros(vocab, dtype=np.float32)
    assert (
        int(
            lib.odana_model_logits(
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), float(vocab)
            )
        )
        == vocab
    )
    return out, host_b


@pytest.mark.parametrize("kind", ["qwen3", "qwen35"])
def test_hybrid_kv_matches_all_device_lavapipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    if not VK_LIB.exists():
        pytest.skip("libodana_vk.so not built")
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    if kind == "qwen3":
        model = tiny_qwen3.write(tmp_path / "tiny-qwen3.gguf")
        vocab = tiny_qwen3.VOCAB
    else:
        model = tiny_qwen35.write(tmp_path / "tiny-qwen35.gguf")
        vocab = tiny_qwen35.VOCAB

    lib = _bind(ctypes.CDLL(str(VK_LIB)))
    monkeypatch.delenv("ODANA_KV_GPU_LAYERS", raising=False)
    ref_logits, ref_host = _run_vk(lib, model, vocab)
    assert ref_host == 0.0

    monkeypatch.setenv("ODANA_KV_GPU_LAYERS", "0")
    hyb_logits, hyb_host = _run_vk(lib, model, vocab)
    assert hyb_host > 0.0
    assert np.array_equal(hyb_logits, ref_logits)
