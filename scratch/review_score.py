"""Scores review_probe.py results: only the first 5 reported lines count (the
task asked for at most 5); a longer list hits something by chance.

usage: review_score.py FILE.jsonl [FILE.jsonl ...]
"""

import collections
import json
import sys

MAX_CLAIMS, LINE_SLACK = 5, 3
runs = collections.OrderedDict()
for name in sys.argv[1:]:
    for row in map(json.loads, open(name, encoding="utf-8")):
        runs.setdefault((name.rsplit("/", 1)[-1], row["spec"]), []).append(row)
for (name, spec), rows in runs.items():
    hits = [any(abs(n - r["line"]) <= LINE_SLACK for n in r["named"][:MAX_CLAIMS]) for r in rows]
    claims = sum(min(len(r["named"]), MAX_CLAIMS) for r in rows)
    cut = sum(r["finish"] == "length" for r in rows)
    print(f"{name:14s} {spec:24s} found {sum(hits)}/{len(rows)} other lines {claims - sum(hits):2d} cut off {cut} "
          f"tokens {sum(r['usage'].get('completion_tokens', 0) for r in rows):6d} {sum(r['seconds'] - r['ttft'] for r in rows):5.0f}s generating"
          f" | missed: {', '.join(r['file'] for r, h in zip(rows, hits) if not h)}")
