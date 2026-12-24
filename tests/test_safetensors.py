"""Tests for container-independent safetensors + HF config/tokenizer loading.

Compares a tiny F32 Qwen3 model loaded from:
  1. GGUF oracle
  2. Single-shard safetensors directory (config.json + model.safetensors +
     tokenizer.json + tokenizer_config.json)
  3. Multi-shard safetensors directory (model.safetensors.index.json)
Checks exact token encoding parity, greedy token parity, logits parity within
1e-5, and clean rejection of malformed safetensors headers.
"""

from __future__ import annotations

import ctypes
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from gguf import GGMLQuantizationType as Q
from gguf import GGUFValueType, GGUFWriter

ROOT = Path(__file__).resolve().parent.parent
LIB_PATH = ROOT / "dist" / "libodana.so"

HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM, FFN, VOCAB = 16, 2, 2, 1, 8, 32, 32


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    cursor = 0
    for name, arr in tensors.items():
        arr_c = np.ascontiguousarray(arr, dtype=np.float32)
        raw = arr_c.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr_c.shape),
            "data_offsets": [cursor, cursor + len(raw)],
        }
        chunks.append(raw)
        cursor += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)


def _make_tiny_qwen3_weights(seed: int = 12345) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def mat(r: int, c: int) -> np.ndarray:
        return (rng.standard_normal((r, c)) * 0.05).astype(np.float32)

    def nrm(n: int) -> np.ndarray:
        return rng.uniform(0.8, 1.2, size=n).astype(np.float32)

    hf: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": mat(VOCAB, HIDDEN),
        "model.norm.weight": nrm(HIDDEN),
    }
    for i in range(LAYERS):
        p = f"model.layers.{i}"
        hf[f"{p}.input_layernorm.weight"] = nrm(HIDDEN)
        hf[f"{p}.post_attention_layernorm.weight"] = nrm(HIDDEN)
        hf[f"{p}.self_attn.q_proj.weight"] = mat(HEADS * HEAD_DIM, HIDDEN)
        hf[f"{p}.self_attn.k_proj.weight"] = mat(KV_HEADS * HEAD_DIM, HIDDEN)
        hf[f"{p}.self_attn.v_proj.weight"] = mat(KV_HEADS * HEAD_DIM, HIDDEN)
        hf[f"{p}.self_attn.o_proj.weight"] = mat(HIDDEN, HEADS * HEAD_DIM)
        hf[f"{p}.self_attn.q_norm.weight"] = nrm(HEAD_DIM)
        hf[f"{p}.self_attn.k_norm.weight"] = nrm(HEAD_DIM)
        hf[f"{p}.mlp.gate_proj.weight"] = mat(FFN, HIDDEN)
        hf[f"{p}.mlp.up_proj.weight"] = mat(FFN, HIDDEN)
        hf[f"{p}.mlp.down_proj.weight"] = mat(HIDDEN, FFN)
    return hf


def _hf_to_gguf_name(name: str) -> str:
    gmap = {
        "model.embed_tokens.weight": "token_embd.weight",
        "model.norm.weight": "output_norm.weight",
    }
    if name in gmap:
        return gmap[name]
    parts = name.split(".")
    idx = parts[2]
    rest = ".".join(parts[3:])
    lmap = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.q_norm.weight": "attn_q_norm.weight",
        "self_attn.k_norm.weight": "attn_k_norm.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
    }
    return f"blk.{idx}.{lmap[rest]}"


def _write_gguf_oracle(path: Path, hf: dict[str, np.ndarray]) -> None:
    w = GGUFWriter(path, "qwen3")
    for k, v in [
        ("block_count", LAYERS),
        ("context_length", 128),
        ("embedding_length", HIDDEN),
        ("feed_forward_length", FFN),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", HEAD_DIM),
        ("attention.value_length", HEAD_DIM),
    ]:
        w.add_key_value(f"qwen3.{k}", v, GGUFValueType.UINT32)
    w.add_key_value("qwen3.rope.freq_base", 10000.0, GGUFValueType.FLOAT32)
    w.add_key_value(
        "qwen3.attention.layer_norm_rms_epsilon", 1e-6, GGUFValueType.FLOAT32
    )
    tokens = [f"t{i}" for i in range(VOCAB)]
    w.add_key_value("tokenizer.ggml.model", "gpt2", GGUFValueType.STRING)
    w.add_key_value(
        "tokenizer.ggml.tokens",
        tokens,
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.STRING,
    )
    w.add_key_value(
        "tokenizer.ggml.token_type",
        [1] * VOCAB,
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.INT32,
    )
    w.add_key_value(
        "tokenizer.ggml.merges",
        ["t 1"],
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.STRING,
    )
    w.add_key_value("tokenizer.ggml.eos_token_id", 3, GGUFValueType.UINT32)
    for name, arr in hf.items():
        w.add_tensor(_hf_to_gguf_name(name), arr, raw_dtype=Q.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _write_hf_configs(model_dir: Path) -> None:
    cfg = {
        "model_type": "qwen3",
        "num_hidden_layers": LAYERS,
        "hidden_size": HIDDEN,
        "intermediate_size": FFN,
        "max_position_embeddings": 128,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg))
    vocab = {f"t{i}": i for i in range(VOCAB)}
    tok = {
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": ["t 1"],
        },
        "added_tokens": [],
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tok))
    (model_dir / "tokenizer_config.json").write_text(json.dumps({"eos_token": "t3"}))


def _load_lib():
    if not LIB_PATH.exists():
        pytest.skip(f"{LIB_PATH} not built")
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_model_load.restype = ctypes.c_int32
    lib.odana_model_eos.argtypes = []
    lib.odana_model_eos.restype = ctypes.c_int32
    lib.odana_model_forward.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.odana_model_forward.restype = ctypes.c_int32
    lib.odana_model_logits.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_double]
    lib.odana_model_logits.restype = ctypes.c_double
    lib.odana_tokenize.argtypes = [
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_double,
    ]
    lib.odana_tokenize.restype = ctypes.c_double
    return lib


def _run_model(lib, path: Path) -> tuple[int, int, np.ndarray, list[int]]:
    assert lib.odana_model_load(str(path).encode("utf-8")) == 0
    eos = int(lib.odana_model_eos())
    prompt = np.array([1, 4, 7, 2], dtype=np.int32)
    nxt = int(
        lib.odana_model_forward(
            prompt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(prompt),
            0,
        )
    )
    logits = np.zeros(VOCAB, dtype=np.float32)
    n = int(
        lib.odana_model_logits(
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), float(VOCAB)
        )
    )
    assert n == VOCAB
    ids = (ctypes.c_int32 * 16)()
    text = b"t1t2"
    n_ids = int(lib.odana_tokenize(text, float(len(text)), ids, 16.0))
    return eos, nxt, logits, [ids[i] for i in range(n_ids)]


def test_safetensors_single_shard_matches_gguf_oracle(tmp_path: Path) -> None:
    lib = _load_lib()
    hf = _make_tiny_qwen3_weights()
    gguf_path = tmp_path / "oracle.gguf"
    _write_gguf_oracle(gguf_path, hf)

    st_dir = tmp_path / "st_single"
    st_dir.mkdir()
    _write_hf_configs(st_dir)
    _write_safetensors(st_dir / "model.safetensors", hf)

    g_eos, g_tok, g_logits, g_ids = _run_model(lib, gguf_path)
    s_eos, s_tok, s_logits, s_ids = _run_model(lib, st_dir)

    assert s_eos == g_eos == 3
    assert s_ids == g_ids
    assert s_tok == g_tok
    assert np.allclose(s_logits, g_logits, atol=1e-5, rtol=1e-5)


def test_safetensors_multi_shard_matches_gguf_oracle(tmp_path: Path) -> None:
    lib = _load_lib()
    hf = _make_tiny_qwen3_weights()
    gguf_path = tmp_path / "oracle.gguf"
    _write_gguf_oracle(gguf_path, hf)

    st_dir = tmp_path / "st_multi"
    st_dir.mkdir()
    _write_hf_configs(st_dir)
    names = list(hf.keys())
    mid = len(names) // 2
    s1 = {k: hf[k] for k in names[:mid]}
    s2 = {k: hf[k] for k in names[mid:]}
    _write_safetensors(st_dir / "model-00001-of-00002.safetensors", s1)
    _write_safetensors(st_dir / "model-00002-of-00002.safetensors", s2)
    weight_map = {k: "model-00001-of-00002.safetensors" for k in s1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in s2})
    (st_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )

    g_eos, g_tok, g_logits, _ = _run_model(lib, gguf_path)
    s_eos, s_tok, s_logits, _ = _run_model(lib, st_dir)
    assert s_eos == g_eos
    assert s_tok == g_tok
    assert np.allclose(s_logits, g_logits, atol=1e-5, rtol=1e-5)


def test_safetensors_rejects_malformed_header(tmp_path: Path) -> None:
    lib = _load_lib()
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(struct.pack("<Q", 9999999) + b"{}")
    assert lib.odana_model_load(str(bad).encode("utf-8")) != 0
