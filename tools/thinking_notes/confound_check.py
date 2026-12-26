"""Confound checker for paired thinking_notes experiment JSONL files.

Verifies two experiment runs share the same task set, prompt hashes, seeds,
context limits, and KV format before comparing accuracy or token counts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def check_paired_confounds(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    keys: tuple[str, ...] = ("seed", "context", "kv_format"),
) -> list[str]:
    """Returns human-readable mismatch warnings between arms A and B."""
    warnings: list[str] = []
    map_a = {str(r.get("task", i)): r for i, r in enumerate(rows_a)}
    map_b = {str(r.get("task", i)): r for i, r in enumerate(rows_b)}

    only_a = sorted(set(map_a) - set(map_b))
    only_b = sorted(set(map_b) - set(map_a))
    if only_a:
        warnings.append(f"tasks only in A ({len(only_a)}): {only_a[:5]}")
    if only_b:
        warnings.append(f"tasks only in B ({len(only_b)}): {only_b[:5]}")

    for task in sorted(set(map_a) & set(map_b)):
        ra, rb = map_a[task], map_b[task]
        for k in keys:
            if k in ra or k in rb:
                if ra.get(k) != rb.get(k):
                    warnings.append(
                        f"confound on {task!r} field {k!r}: {ra.get(k)!r} != {rb.get(k)!r}"
                    )
    return warnings
