"""TDD tests for model-free primitive benchmarks (--bench-ops) and GPU autotuner.

Checks (docs/ARCHITECTURE.md 18.5):
  - `odana_vk --bench-ops --fast --quick --ops ... --json` runs with NO model
    file, exercises linear/attention/deltanet/norm kernels on Lavapipe, and
    returns valid roofline-scored metrics (best_us, roof_us, lost_us, eff).
  - `--csv` output carries the documented header and parses cleanly.
  - `odana_vk --tune-ops --fast --quick --ops ... --perfdb <path>` runs real
    GPU accuracy-gated candidate timing, persists measured records to the user
    Perf DB with driver header, and `--emit-system-db` prints valid records.
  - `odana_vk MODEL.gguf --tune --vulkan --fast --ctx 256 --perfdb <path>`
    writes measured records (not dry-run) that `--plan --fast --perfdb` reads.
"""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
from pathlib import Path

import pytest

from tests import tiny_qwen3


@pytest.fixture(scope="module")
def vk_build(tmp_path_factory) -> dict:
    from tools import build

    out = tmp_path_factory.mktemp("vk_bench_ops")
    try:
        return build.build_vulkan(out)
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"toolchain missing: {error}")


def _vk_env() -> dict[str, str]:
    env = os.environ.copy()
    env["ODANA_VK_DEVICE"] = "cpu"
    return env


def test_bench_ops_cli_csv_and_json_without_model(vk_build):
    cli = str(vk_build["cli"])
    ops = "linear:q4_k,linear:q4_0,attention,deltanet,norm"

    p_json = subprocess.run(
        [cli, "--bench-ops", "--fast", "--quick", "--ops", ops, "--json"],
        capture_output=True,
        text=True,
        timeout=120,
        env=_vk_env(),
    )
    assert p_json.returncode == 0, p_json.stderr + p_json.stdout
    data = json.loads(p_json.stdout)
    assert data["device"]
    assert data["family"]
    assert data["results"], data
    ops_seen = {r["op"] for r in data["results"]}
    assert {"linear", "attention", "deltanet", "norm"}.issubset(ops_seen), ops_seen
    for r in data["results"]:
        assert r["best_us"] > 0.0
        assert r["roof_us"] > 0.0
        assert r["efficiency"] > 0.0
        assert r["lost_us"] >= 0.0
        assert r["cold_slots"] >= 1
        assert r["variant"] and r["tier"]

    p_csv = subprocess.run(
        [cli, "--bench-ops", "--fast", "--quick", "--ops", "linear:q4_k,norm", "--csv"],
        capture_output=True,
        text=True,
        timeout=120,
        env=_vk_env(),
    )
    assert p_csv.returncode == 0, p_csv.stderr + p_csv.stdout
    rows = list(csv.DictReader(io.StringIO(p_csv.stdout)))
    assert rows, p_csv.stdout
    expected_cols = {
        "name", "op", "type", "rows", "cols", "n",
        "variant", "tier", "best_us", "roof_us", "lost_us",
        "efficiency", "gbps", "tflops", "cold_slots",
    }
    assert expected_cols.issubset(set(rows[0].keys())), rows[0].keys()


def test_tune_ops_gpu_accuracy_gate_and_perfdb_persistence(vk_build, tmp_path):
    cli = str(vk_build["cli"])
    db_path = tmp_path / "user_perfdb.txt"

    proc = subprocess.run(
        [
            cli, "--tune-ops", "--fast", "--quick",
            "--ops", "linear:q4_k,linear:q4_0,attention",
            "--perfdb", str(db_path),
            "--emit-system-db",
        ],
        capture_output=True,
        text=True,
        timeout=180,
        env=_vk_env(),
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "best_us" in proc.stdout, proc.stdout
    assert "dry-run" not in proc.stdout.lower(), proc.stdout
    assert db_path.is_file()
    text = db_path.read_text(encoding="utf-8")
    assert "# odana-perfdb v1" in text, text
    assert "driver=" in text, text
    assert "op=linear" in text, text
    assert "# odana-perfdb v1" in proc.stdout, proc.stdout
    assert "family=" in proc.stdout and "->" in proc.stdout, proc.stdout


def test_tune_model_vulkan_writes_measured_perfdb(vk_build, tmp_path):
    cli = str(vk_build["cli"])
    model_path = tiny_qwen3.write(tmp_path / "q3_tune.gguf")
    db_path = tmp_path / "model_perfdb.txt"

    proc = subprocess.run(
        [
            cli, str(model_path), "--tune", "--vulkan", "--fast",
            "--ctx", "256", "--perfdb", str(db_path),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        env=_vk_env(),
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "dry-run" not in proc.stdout.lower(), proc.stdout
    assert db_path.is_file()
    text = db_path.read_text(encoding="utf-8")
    assert "# odana-perfdb v1" in text and "op=linear" in text, text
    assert "driver=" in text, text

    # Lavapipe's real device exposes int_dot=true while SyntheticProfile("software")
    # keeps int_dot=false; map family -> amd-rdna to verify --plan consumes the
    # emitted Perf DB records cleanly.
    rdna2_db = tmp_path / "rdna2_perfdb.txt"
    rdna2_db.write_text(
        text.replace("family=software", "family=amd-rdna"), encoding="utf-8"
    )
    plan_proc = subprocess.run(
        [
            cli, str(model_path), "--plan", "--fast",
            "--device-profile", "rdna2",
            "--ctx", "256", "--perfdb", str(rdna2_db),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        env=_vk_env(),
    )
    assert plan_proc.returncode == 0, plan_proc.stderr + plan_proc.stdout
    assert "reason=perfdb" in plan_proc.stdout, plan_proc.stdout
