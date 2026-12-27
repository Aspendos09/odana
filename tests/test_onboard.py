"""TDD tests for --recipe CLI and tools/onboard.py single-command pipeline.

Checks (docs/ARCHITECTURE.md 18.3):
  - `odana MODEL --recipe [--json]` exits 0 for supported models (qwen3,
    unseen llama) and 2 for unsupported models (alien_arch).
  - tools/onboard.py produces READY on qwen3 and unseen llama (with in-process
    KL(exact || fast) < 0.01 and zero temp logit files).
  - tools/onboard.py produces NEEDS_NEW_OP naming the missing/unknown tensor on
    alien_arch.
  - tools/onboard.py produces NEEDS_TUNING on constrained v3d profile.
  - Pure unit tests for compute_kl_from_logits.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests import test_graph_model, tiny_qwen3


@pytest.fixture(scope="module")
def native_build(tmp_path_factory) -> dict:
    from tools import build

    out = tmp_path_factory.mktemp("native_onboard")
    try:
        return build.build_native(out)
    except build.ZigNotFoundError as error:
        pytest.skip(f"toolchain missing: {error}")


def test_kl_computation_exactness():
    from tools import onboard

    a = np.array([1.0, 2.0, -0.5, 3.2], dtype=np.float32)
    assert onboard.compute_kl_from_logits(a, a) == pytest.approx(0.0, abs=1e-7)

    # Shift invariance of softmax/KL (large offset must stay finite and 0).
    assert onboard.compute_kl_from_logits(a + 1000.0, a - 500.0) == pytest.approx(
        0.0, abs=1e-6
    )

    b = np.array([1.0, 2.5, -0.5, 2.7], dtype=np.float32)
    kl = onboard.compute_kl_from_logits(a, b)
    assert np.isfinite(kl) and kl > 0.0


def test_cli_recipe_flag_text_and_json(native_build, tmp_path):
    q3 = tiny_qwen3.write(tmp_path / "q3_rec.gguf")
    llama_path, _ = test_graph_model._write_unseen_llama(tmp_path / "llama_rec.gguf")
    alien_path = test_graph_model._write_alien_arch(tmp_path / "alien_rec.gguf")

    p_q3 = subprocess.run(
        [str(native_build["cli"]), str(q3), "--recipe", "--json"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_q3.returncode == 0, p_q3.stderr
    d_q3 = json.loads(p_q3.stdout)
    assert d_q3["arch"] == "qwen3"
    assert d_q3["dispatch"] == "graph_model"
    assert d_q3["supported"] is True

    p_ll = subprocess.run(
        [str(native_build["cli"]), str(llama_path), "--recipe"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_ll.returncode == 0, p_ll.stderr
    assert "graph_model" in p_ll.stdout and "llama" in p_ll.stdout

    p_al = subprocess.run(
        [str(native_build["cli"]), str(alien_path), "--recipe", "--json"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_al.returncode == 2, p_al.stderr
    d_al = json.loads(p_al.stdout)
    assert d_al["supported"] is False
    assert any("hyper_warp.weight" in t for t in d_al["unrecognized_tensors"])


def test_onboard_ready_on_qwen3_and_unseen_llama(native_build, tmp_path):
    from tools import onboard

    q3 = tiny_qwen3.write(tmp_path / "q3_onb.gguf")
    llama_path, _ = test_graph_model._write_unseen_llama(tmp_path / "llama_onb.gguf")

    for model_path, expected_dispatch in (
        (q3, "graph_model"),
        (llama_path, "graph_model"),
    ):
        json_out = tmp_path / f"{model_path.stem}.json"
        md_out = tmp_path / f"{model_path.stem}.md"
        result = onboard.run_onboard(
            model=model_path,
            exe=native_build["cli"],
            lib=native_build["lib"],
            device_profile="rdna2",
            ctx=2048,
            verify=True,
            vulkan=False,
            json_out=json_out,
            md_out=md_out,
        )
        assert result["verdict"] == "READY", result
        assert result["recipe"]["dispatch"] == expected_dispatch
        assert result["plan"]["fallbacks"] == 0
        assert result["plan"]["unsupported"] == 0
        assert result["verify"]["max_kl"] < 0.01
        assert json_out.is_file() and md_out.is_file()
        assert json.loads(json_out.read_text(encoding="utf-8"))["verdict"] == "READY"
        assert "READY" in md_out.read_text(encoding="utf-8")


def test_onboard_reports_needs_new_op_on_alien_arch(native_build, tmp_path):
    alien_path = test_graph_model._write_alien_arch(tmp_path / "alien_onb.gguf")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.onboard",
            str(alien_path),
            "--exe",
            str(native_build["cli"]),
            "--device-profile",
            "rdna2",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert "NEEDS_NEW_OP" in combined
    assert "hyper_warp.weight" in combined


def test_onboard_reports_fallbacks_on_constrained_profile(native_build, tmp_path):
    from tools import onboard

    q3 = tiny_qwen3.write(tmp_path / "q3_v3d.gguf")
    result = onboard.run_onboard(
        model=q3,
        exe=native_build["cli"],
        lib=native_build["lib"],
        device_profile="v3d",
        ctx=2048,
        verify=False,
    )
    assert result["verdict"] == "NEEDS_TUNING", result
    assert result["plan"]["fallbacks"] > 0


def test_parse_llama_probe_extracts_overrides_and_ops():
    from tools import onboard

    sample_log = """
llama_model_loader: - kv   1: general.architecture str = mystery_lm
llama_model_load: n_embd = 2048
llama_model_load: n_layer = 24
llama_model_load: rope_type = 0 (NORM)
llama_model_load: f_attn_logit_softcapping = 50.0
llama_model_load: f_final_logit_softcapping = 30.0
ggml_op: MUL_MAT
ggml_op: RMS_NORM
ggml_op: GELU
ggml_op: SSM_SCAN
ggml_op: MUL_MAT_ID
"""
    probe = onboard.parse_llama_probe(sample_log, arch="mystery_lm")
    assert probe["rope_normal_pairs"] is True
    assert probe["attn_softcap"] == pytest.approx(50.0)
    assert probe["final_softcap"] == pytest.approx(30.0)
    assert probe["n_embd"] == 2048
    assert probe["n_layer"] == 24
    assert "SSM_SCAN" in probe["ops"]
    assert "MUL_MAT_ID" in probe["ops"]
    assert "SSM_SCAN" in probe["unsupported_ops"]
    assert "mystery_lm.rope.normal_pairs=bool:true" in probe["suggested_overrides"]
    assert "mystery_lm.attn_logit_softcapping=float:50.0" in probe["suggested_overrides"]
    assert "mystery_lm.final_logit_softcapping=float:30.0" in probe["suggested_overrides"]


def test_recipe_deduplicates_unrecognized_block_suffixes(native_build, tmp_path):
    import gguf
    from gguf import GGUFValueType

    path = tmp_path / "many_layers_unknown.gguf"
    arch = "hybrid_x"
    dim, ffn, heads, kv_heads, hd, layers, vocab = 64, 128, 2, 1, 32, 6, 16
    w = gguf.GGUFWriter(path, arch)
    w.add_key_value(f"{arch}.block_count", layers, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.context_length", 128, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.embedding_length", dim, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.feed_forward_length", ffn, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.head_count", heads, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.head_count_kv", kv_heads, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.key_length", hd, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.value_length", hd, GGUFValueType.UINT32)
    w.add_key_value(
        f"{arch}.attention.layer_norm_rms_epsilon", 1e-5, GGUFValueType.FLOAT32
    )
    test_graph_model._add_dummy_vocab(w, vocab)
    w.add_tensor("token_embd.weight", np.zeros((vocab, dim), dtype=np.float32))
    w.add_tensor("output_norm.weight", np.ones((dim,), dtype=np.float32))
    for i in range(layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", np.ones((dim,), dtype=np.float32))
        w.add_tensor(p + "foo.weight", np.zeros((dim,), dtype=np.float32))
        w.add_tensor(p + "bar.bias", np.zeros((dim,), dtype=np.float32))
    w.add_tensor("blk.5.late_op.weight", np.zeros((dim,), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    proc = subprocess.run(
        [str(native_build["cli"]), str(path), "--recipe", "--json"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 2
    data = json.loads(proc.stdout)
    unrec = data["unrecognized_tensors"]
    suffixes = [t.split(".", 2)[2] if t.startswith("blk.") else t for t in unrec]
    assert len(suffixes) == len(set(suffixes)), unrec
    assert set(suffixes) == {"foo.weight", "bar.bias", "late_op.weight"}, unrec


def test_render_markdown_filters_fast_reasons_and_shows_unsupported():
    from tools import onboard

    ready_result = {
        "model": "halos.gguf",
        "verdict": "READY",
        "recipe": {"arch": "qwen35", "dispatch": "graph_model", "supported": True},
        "plan": {
            "profile": "amd-rdna",
            "fallbacks": 0,
            "unsupported": 0,
            "ceiling_tps": 72.9,
            "raw": (
                "plan: arch=qwen35 profile=amd-rdna fast=1 ctx=4096 fallbacks=0 unsupported=0\n"
                "[decode n=1]\n"
                "op             type    rows    cols     n calls variant            tier               MB reason\n"
                "gate_up          12   12288    4096     1    32 linear_dp4a        fast          1500.00 reason=two-linear + silu_mul (rejected: fused gate_up requires Q4_K gate and up)\n"
                "gate_up          12   12288    4096   512    32 mul_mmq            fast          1500.00 reason=two-GEMM + silu_mul (rejected: input not Q8_1)\n"
            ),
        },
    }
    md_ready = onboard._render_markdown(ready_result)
    assert "reasons:" not in md_ready, md_ready
    assert "fused gate_up requires Q4_K" not in md_ready, md_ready

    unsup_result = {
        "model": "gemma4.gguf",
        "verdict": "NEEDS_NEW_OP",
        "recipe": {"arch": "gemma4", "dispatch": "graph_model", "supported": True},
        "plan": {
            "profile": "amd-rdna",
            "fallbacks": 96,
            "unsupported": 656,
            "ceiling_tps": 52.8,
            "raw": (
                "plan: arch=gemma4 profile=amd-rdna fast=1 ctx=4096 fallbacks=96 unsupported=656\n"
                "[decode n=1]\n"
                "op             type    rows    cols     n calls variant            tier               MB reason\n"
                "linear            2     512    3840     1     8 unsupported        unsupported      8.44 reason=no Vulkan linear kernel for weight type\n"
                "linear            2    2048    3840     1    80 unsupported        unsupported    337.50 reason=no Vulkan linear kernel for weight type\n"
                "attention         0      16       1     1    40 attention_split    generic          0.62 reason=split-KV attention (rejected: requires compressed KV)\n"
            ),
        },
    }
    md_unsup = onboard._render_markdown(unsup_result)
    assert "linear type=2: no Vulkan linear kernel for weight type" in md_unsup, md_unsup
    assert md_unsup.count("linear type=2:") == 1, md_unsup
    assert "split-KV attention (rejected: requires compressed KV)" in md_unsup, md_unsup

