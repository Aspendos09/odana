"""Unit tests for tools/perf_matrix.py (ARCHITECTURE 16.7)."""

import json

from tools import perf_matrix


def test_parse_bench_output_and_regression_detection(tmp_path):
    sample = """
| test | tok/s (mean +/- sd) |
|---|---:|
| pp512 | 1824.5 +/- 12.1 |
| tg128 | 101.5 +/- 0.8 |
| pp512 @ d4096 | 1382.0 +/- 9.4 |
| tg128 @ d4096 | 94.4 +/- 0.5 |
"""
    rows = perf_matrix.parse_bench_output(sample)
    assert [r["metric"] for r in rows] == ["pp512", "tg128", "pp512@d4096", "tg128@d4096"]
    assert rows[0]["tok_s"] == 1824.5
    assert rows[3]["depth"] == 4096

    base = {("q35.gguf", "pp512"): 1000.0, ("q35.gguf", "tg128"): 100.0}
    cand_ok = {("q35.gguf", "pp512"): 995.0, ("q35.gguf", "tg128"): 101.0}
    assert perf_matrix.detect_regressions(base, cand_ok, threshold=0.01) == []

    cand_bad = {("q35.gguf", "pp512"): 985.0, ("q35.gguf", "tg128"): 101.0}
    regs = perf_matrix.detect_regressions(base, cand_bad, threshold=0.01)
    assert len(regs) == 1
    assert regs[0]["metric"] == "pp512"

    hist = tmp_path / "history.jsonl"
    perf_matrix.append_jsonl(hist, rows)
    loaded = [json.loads(line) for line in hist.read_text().splitlines()]
    assert len(loaded) == 4
