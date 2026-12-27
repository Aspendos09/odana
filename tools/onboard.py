"""Single-command model onboarding pipeline (docs/ARCHITECTURE.md 18.3).

Orchestrates:
  1. --recipe --json (header-only GraphModel / specialized dispatch check)
  2. --plan --fast   (dry-run variant selection, fallback check, ceiling)
  3. optional --tune (per-OpKey Perf DB auto-tuning)
  4. optional --verify (in-process ctypes KL(exact || fast) < 0.01 gate;
     zero temp logit files)
  5. optional --bench (reuses tools/perf_matrix.py run_bench vs plan ceiling)
  6. optional --llama-probe EXE / --llama-trace FILE (strictly optional helper
     that parses llama.cpp load logs / op traces to suggest --override-kv hints
     and flag ops not yet in GraphModel; odana itself has zero llama.cpp dep).

Verdicts: READY | NEEDS_TUNING | QUALITY_FAIL | NEEDS_NEW_OP.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
KL_THRESHOLD = 0.01

PLAN_SUMMARY_RE = re.compile(
    r"^plan: arch=(\S+) profile=(\S+) fast=(\d+) ctx=(\d+) "
    r"fallbacks=(\d+) unsupported=(\d+)$",
    re.MULTILINE,
)
PLAN_CEILING_RE = re.compile(
    r"^decode ceiling \([0-9.]+ GB/s\): ([0-9.]+) MB/tok, "
    r"([0-9.]+) GFLOP/tok -> ([0-9.]+) tok/s$",
    re.MULTILINE,
)
ROPE_TYPE_RE = re.compile(r"rope_type\s*=\s*(\d+)(?:\s*\(([^)]+)\))?")
N_EMBD_RE = re.compile(r"\bn_embd\s*=\s*(\d+)\b")
N_LAYER_RE = re.compile(r"\bn_layer\s*=\s*(\d+)\b")
ATTN_SOFTCAP_RE = re.compile(r"\bf_attn_logit_softcapping\s*=\s*([0-9.eE+-]+)")
FINAL_SOFTCAP_RE = re.compile(r"\bf_final_logit_softcapping\s*=\s*([0-9.eE+-]+)")
EMBED_SCALE_RE = re.compile(r"\bf_embedding_scale\s*=\s*([0-9.eE+-]+)")
GGML_OP_RE = re.compile(r"\bggml_op:\s*([A-Z0-9_]+)\b")

# Ops directly handled by GraphModel (ARCHITECTURE 18.1).
GRAPH_MODEL_OPS = {
    "MUL_MAT",
    "RMS_NORM",
    "ADD",
    "MUL",
    "ROPE",
    "SOFT_MAX",
    "SILU",
    "GELU",
    "RELU",
    "RELU2",
    "SCALE",
    "GET_ROWS",
    "CONT",
    "CPY",
    "RESHAPE",
    "VIEW",
    "PERMUTE",
    "TRANSPOSE",
    "SOFTCAP",
}


def compute_kl_from_logits(
    exact_logits: np.ndarray, fast_logits: np.ndarray
) -> float:
    """Computes KL(P_exact || P_fast) stably in float64."""
    p = np.asarray(exact_logits, dtype=np.float64)
    q = np.asarray(fast_logits, dtype=np.float64)
    if p.shape != q.shape or p.size == 0:
        raise ValueError(f"logit shape mismatch: {p.shape} vs {q.shape}")
    p = p - np.max(p)
    q = q - np.max(q)
    log_p = p - np.log(np.sum(np.exp(p)))
    log_q = q - np.log(np.sum(np.exp(q)))
    probs_p = np.exp(log_p)
    kl = float(np.sum(probs_p * (log_p - log_q)))
    return max(0.0, kl)


def parse_llama_probe(text: str, arch: str = "") -> dict[str, object]:
    """Parses optional llama.cpp verbose load / eval-callback trace text.

    Extracts GGUF-omitted math flags as --override-kv suggestions and flags
    observed ggml ops that GraphModel does not yet execute directly.
    """
    prefix = f"{arch}." if arch else ""
    overrides: list[str] = []
    rope_normal_pairs = False
    attn_softcap: float | None = None
    final_softcap: float | None = None
    embed_scale: float | None = None
    n_embd: int | None = None
    n_layer: int | None = None

    m = ROPE_TYPE_RE.search(text)
    if m:
        rtype = int(m.group(1))
        label = (m.group(2) or "").upper()
        if rtype == 0 or "NORM" in label:
            rope_normal_pairs = True
            overrides.append(f"{prefix}rope.normal_pairs=bool:true")

    m = N_EMBD_RE.search(text)
    if m:
        n_embd = int(m.group(1))
    m = N_LAYER_RE.search(text)
    if m:
        n_layer = int(m.group(1))

    m = ATTN_SOFTCAP_RE.search(text)
    if m:
        val = float(m.group(1))
        if val > 0.0:
            attn_softcap = val
            overrides.append(f"{prefix}attn_logit_softcapping=float:{m.group(1)}")

    m = FINAL_SOFTCAP_RE.search(text)
    if m:
        val = float(m.group(1))
        if val > 0.0:
            final_softcap = val
            overrides.append(f"{prefix}final_logit_softcapping=float:{m.group(1)}")

    m = EMBED_SCALE_RE.search(text)
    if m:
        val = float(m.group(1))
        if val > 0.0 and val != 1.0:
            embed_scale = val
            overrides.append(f"{prefix}embedding_scale=float:{m.group(1)}")

    ops = sorted(set(GGML_OP_RE.findall(text)))
    unsupported_ops = [op for op in ops if op not in GRAPH_MODEL_OPS]
    return {
        "rope_normal_pairs": rope_normal_pairs,
        "attn_softcap": attn_softcap,
        "final_softcap": final_softcap,
        "embed_scale": embed_scale,
        "n_embd": n_embd,
        "n_layer": n_layer,
        "ops": ops,
        "unsupported_ops": unsupported_ops,
        "suggested_overrides": overrides,
    }


def run_llama_probe(
    llama_exe: Path, model: Path, timeout_s: int = 30
) -> dict[str, object]:
    """Optional subprocess probe against a user-supplied llama.cpp binary."""
    proc = subprocess.run(
        [str(llama_exe), "-m", str(model), "-n", "1", "-p", "x", "--verbose"],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    return parse_llama_probe(proc.stdout + "\n" + proc.stderr)


def _auto_find_exe() -> Path:
    for rel in (
        "zig-out/odana_vk",
        "dist/odana_vk",
        "zig-out/odana",
        "dist/odana",
    ):
        cand = REPO_ROOT / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError("no odana/odana_vk executable found; pass --exe")


def _auto_find_lib(exe: Path | None = None) -> Path:
    cands: list[Path] = []
    if exe is not None:
        cands.extend([exe.parent / "libodana_vk.so", exe.parent / "libodana.so"])
    for rel in (
        "zig-out/libodana_vk.so",
        "dist/libodana_vk.so",
        "zig-out/libodana.so",
        "dist/libodana.so",
    ):
        cands.append(REPO_ROOT / rel)
    for cand in cands:
        if cand.is_file():
            return cand
    raise FileNotFoundError("no libodana/libodana_vk.so found; pass --lib")


def _parse_plan(text: str) -> dict[str, object]:
    m = PLAN_SUMMARY_RE.search(text)
    if not m:
        raise RuntimeError(f"failed to parse --plan summary:\n{text}")
    result: dict[str, object] = {
        "arch": m.group(1),
        "profile": m.group(2),
        "fast": int(m.group(3)),
        "ctx": int(m.group(4)),
        "fallbacks": int(m.group(5)),
        "unsupported": int(m.group(6)),
        "ceiling_tps": 0.0,
        "raw": text,
    }
    mc = PLAN_CEILING_RE.search(text)
    if mc:
        result["mb_per_tok"] = float(mc.group(1))
        result["gflop_per_tok"] = float(mc.group(2))
        result["ceiling_tps"] = float(mc.group(3))
    return result


def _load_capi_lib(lib_path: Path):
    lib = ctypes.CDLL(str(lib_path))
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_model_load.restype = ctypes.c_int32
    lib.odana_model_load_fast.argtypes = [ctypes.c_char_p]
    lib.odana_model_load_fast.restype = ctypes.c_int32
    lib.odana_model_load_vulkan.argtypes = [ctypes.c_char_p]
    lib.odana_model_load_vulkan.restype = ctypes.c_int32
    lib.odana_model_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_error.restype = ctypes.c_double
    lib.odana_model_forward.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.odana_model_forward.restype = ctypes.c_int32
    lib.odana_model_logits.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_double,
    ]
    lib.odana_model_logits.restype = ctypes.c_double
    return lib


def _read_model_error(lib) -> str:
    need = int(lib.odana_model_error(None, 0))
    if need <= 0:
        return ""
    buf = ctypes.create_string_buffer(need)
    lib.odana_model_error(buf, need)
    return buf.raw[:need].decode("utf-8", errors="replace")


def _forward_logits(lib, tokens: list[int]) -> tuple[int, np.ndarray]:
    arr = (ctypes.c_int32 * len(tokens))(*tokens)
    tok = int(lib.odana_model_forward(arr, len(tokens), 0))
    if tok < 0:
        raise RuntimeError(f"forward failed: {_read_model_error(lib)}")
    vocab = int(lib.odana_model_logits(None, 0))
    out = np.zeros(vocab, dtype=np.float32)
    lib.odana_model_logits(
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), float(vocab)
    )
    return tok, out


def verify_kl_in_process(
    lib_path: Path,
    model: Path,
    tokens: list[int] | None = None,
    vulkan: bool = False,
) -> dict[str, object]:
    """Runs exact vs fast in-process via ctypes and computes KL(exact || fast)."""
    seq = tokens if tokens else [1, 2, 3, 4]
    lib = _load_capi_lib(lib_path)
    old_fast = os.environ.get("ODANA_VK_FAST")
    try:
        if vulkan:
            os.environ["ODANA_VK_FAST"] = "0"
            if lib.odana_model_load_vulkan(str(model).encode()) != 0:
                raise RuntimeError(f"vulkan exact load failed: {_read_model_error(lib)}")
            tok_e, logits_e = _forward_logits(lib, seq)
            os.environ["ODANA_VK_FAST"] = "1"
            if lib.odana_model_load_vulkan(str(model).encode()) != 0:
                raise RuntimeError(f"vulkan fast load failed: {_read_model_error(lib)}")
            tok_f, logits_f = _forward_logits(lib, seq)
        else:
            if lib.odana_model_load(str(model).encode()) != 0:
                raise RuntimeError(f"cpu exact load failed: {_read_model_error(lib)}")
            tok_e, logits_e = _forward_logits(lib, seq)
            if lib.odana_model_load_fast(str(model).encode()) != 0:
                raise RuntimeError(f"cpu fast load failed: {_read_model_error(lib)}")
            tok_f, logits_f = _forward_logits(lib, seq)
    finally:
        if old_fast is None:
            os.environ.pop("ODANA_VK_FAST", None)
        else:
            os.environ["ODANA_VK_FAST"] = old_fast

    kl = compute_kl_from_logits(logits_e, logits_f)
    return {
        "max_kl": kl,
        "exact_token": tok_e,
        "fast_token": tok_f,
        "greedy_match": tok_e == tok_f,
        "max_abs_diff": float(np.max(np.abs(logits_e - logits_f))),
        "passed": kl < KL_THRESHOLD,
    }


def _render_markdown(result: dict[str, object]) -> str:
    recipe = result.get("recipe", {})
    plan = result.get("plan")
    verify = result.get("verify")
    bench = result.get("bench")
    probe = result.get("llama_probe")

    lines = [
        f"# Onboarding Report: `{result['model']}`",
        "",
        f"- **Verdict:** `{result['verdict']}`",
        f"- **Architecture:** `{recipe.get('arch', '')}`",
        f"- **Dispatch:** `{recipe.get('dispatch', '')}`",
        f"- **Supported:** `{recipe.get('supported', False)}`",
    ]
    if recipe.get("missing_key"):
        lines.append(f"- **Missing key:** `{recipe['missing_key']}`")
    unrec = recipe.get("unrecognized_tensors") or []
    if unrec:
        lines.append(
            "- **Unrecognized tensors:** " + ", ".join(f"`{t}`" for t in unrec)
        )
    if isinstance(plan, dict):
        lines.extend([
            "",
            "## Plan",
            f"- profile: `{plan.get('profile')}`",
            f"- fallbacks: `{plan.get('fallbacks')}`",
            f"- unsupported: `{plan.get('unsupported')}`",
            f"- decode ceiling: `{plan.get('ceiling_tps', 0.0):.1f}` tok/s",
        ])
        raw_plan = str(plan.get("raw", ""))
        row_re = re.compile(
            r"^(?P<op>\S+)\s+(?P<type>\d+)\s+\d+\s+\d+\s+\d+\s+\d+\s+"
            r"(?P<variant>\S+)\s+(?P<tier>\S+)\s+\S+\s+reason=(?P<reason>.+)$"
        )
        reasons: list[str] = []
        for row in raw_plan.splitlines():
            s = row.strip()
            if s.startswith("error:"):
                if s not in reasons:
                    reasons.append(s)
                continue
            mr = row_re.match(s)
            if not mr:
                continue
            tier = mr.group("tier")
            if tier == "fast":
                continue
            reason = mr.group("reason").strip()
            entry = (
                f"{mr.group('op')} type={mr.group('type')}: {reason}"
                if tier == "unsupported"
                else reason
            )
            if entry not in reasons:
                reasons.append(entry)
        if reasons:
            lines.append("- reasons:")
            for r in reasons[:8]:
                lines.append(f"  - `{r}`")
    if isinstance(verify, dict):
        lines.extend([
            "",
            "## Quality Gate (exact vs fast)",
            f"- max KL: `{verify.get('max_kl', 0.0):.6f}` (threshold `< {KL_THRESHOLD}`)",
            f"- greedy match: `{verify.get('greedy_match')}`",
            f"- max abs diff: `{verify.get('max_abs_diff', 0.0):.6f}`",
        ])
    if isinstance(bench, dict):
        lines.extend(["", "## Bench", f"- rows: `{bench.get('rows', [])}`"])
    if isinstance(probe, dict):
        lines.extend([
            "",
            "## Optional llama.cpp Probe Hints",
            f"- suggested overrides: `{probe.get('suggested_overrides', [])}`",
            f"- unsupported ops: `{probe.get('unsupported_ops', [])}`",
        ])
    return "\n".join(lines) + "\n"


def run_onboard(
    model: Path,
    exe: Path | None = None,
    lib: Path | None = None,
    device_profile: str = "rdna2",
    ctx: int = 4096,
    do_tune: bool = False,
    verify: bool = False,
    vulkan: bool = False,
    do_bench: bool = False,
    llama_probe_exe: Path | None = None,
    llama_trace_file: Path | None = None,
    json_out: Path | None = None,
    md_out: Path | None = None,
) -> dict[str, object]:
    """Runs the end-to-end onboarding pipeline and returns a structured result."""
    exe_path = exe if exe is not None else _auto_find_exe()
    result: dict[str, object] = {"model": str(model), "verdict": "NEEDS_NEW_OP"}

    # 1. Header-only recipe inspection.
    rec_proc = subprocess.run(
        [str(exe_path), str(model), "--recipe", "--json"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if rec_proc.returncode not in (0, 2):
        raise RuntimeError(f"--recipe failed ({rec_proc.returncode}): {rec_proc.stderr}")
    recipe = json.loads(rec_proc.stdout)
    result["recipe"] = recipe

    # Optional llama.cpp probe / trace hints (never required).
    if llama_trace_file is not None:
        trace_text = llama_trace_file.read_text(encoding="utf-8", errors="replace")
        result["llama_probe"] = parse_llama_probe(
            trace_text, arch=str(recipe.get("arch", ""))
        )
    elif llama_probe_exe is not None:
        result["llama_probe"] = run_llama_probe(llama_probe_exe, model)

    if not recipe.get("supported", False):
        result["verdict"] = "NEEDS_NEW_OP"
    else:
        # 2. Dry-run --plan.
        plan_proc = subprocess.run(
            [
                str(exe_path),
                str(model),
                "--plan",
                "--fast",
                "--ctx",
                str(ctx),
                "--device-profile",
                device_profile,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if plan_proc.returncode not in (0, 2):
            raise RuntimeError(
                f"--plan failed ({plan_proc.returncode}): {plan_proc.stderr}"
            )
        plan = _parse_plan(plan_proc.stdout)
        result["plan"] = plan

        if int(plan["unsupported"]) > 0:
            result["verdict"] = "NEEDS_NEW_OP"
        elif int(plan["fallbacks"]) > 0:
            result["verdict"] = "NEEDS_TUNING"
        else:
            verdict = "READY"

            # 3. Optional --tune.
            if do_tune:
                tune_proc = subprocess.run(
                    [
                        str(exe_path),
                        str(model),
                        "--tune",
                        "--fast",
                        "--ctx",
                        str(ctx),
                        "--device-profile",
                        device_profile,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                if tune_proc.returncode != 0:
                    raise RuntimeError(f"--tune failed: {tune_proc.stderr}")
                result["tune_summary"] = tune_proc.stdout

            # 4. Optional in-process KL gate.
            if verify:
                lib_path = lib if lib is not None else _auto_find_lib(exe_path)
                v = verify_kl_in_process(lib_path, model, vulkan=vulkan)
                result["verify"] = v
                if not v["passed"]:
                    verdict = "QUALITY_FAIL"

            # 5. Optional --bench vs plan ceiling.
            if do_bench and verdict == "READY":
                from tools import perf_matrix

                rows = perf_matrix.run_bench(exe_path, model, 0, vulkan)
                ceiling = float(plan.get("ceiling_tps", 0.0))
                result["bench"] = {
                    "rows": rows,
                    "ceiling_tps": ceiling,
                }

            result["verdict"] = verdict

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(_render_markdown(result), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Single-command model onboarding pipeline."
    )
    parser.add_argument("model", type=Path, help="Model GGUF path.")
    parser.add_argument("--exe", type=Path, default=None)
    parser.add_argument("--lib", type=Path, default=None)
    parser.add_argument("--device-profile", default="rdna2")
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--vulkan", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--llama-probe", type=Path, default=None)
    parser.add_argument("--llama-trace", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args(argv)

    res = run_onboard(
        model=args.model,
        exe=args.exe,
        lib=args.lib,
        device_profile=args.device_profile,
        ctx=args.ctx,
        do_tune=args.tune,
        verify=args.verify,
        vulkan=args.vulkan,
        do_bench=args.bench,
        llama_probe_exe=args.llama_probe,
        llama_trace_file=args.llama_trace,
        json_out=args.json_out,
        md_out=args.md_out,
    )
    sys.stdout.write(_render_markdown(res))
    return 0 if res["verdict"] == "READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
