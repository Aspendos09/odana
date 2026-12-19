"""Cache behaviour in an odana server log: one short line per request.

Usage: server_log_cache.py LOG [LAST]. Prints prompt, cached, where prefill
started, whether a parked chat came back, prefill and park times, and the
park / save / disk / drop events between; then totals.
"""

import re
import sys

lines = open(sys.argv[1], encoding="utf-8", errors="replace").read().splitlines()
last = int(sys.argv[2]) if len(sys.argv) > 2 else 60
out, prompt, cached, misses = [], 0, 0, 0
events: list[str] = []
for line in lines:
    if line.startswith("request ") and "prompt=" in line:
        f = dict(p.split("=", 1) for p in line.split() if "=" in p)
        prompt += int(f["prompt"])
        cached += int(f["cached"])
        miss = int(f["prompt"]) - int(f["cached"]) > 8000
        misses += miss
        out.append(
            f"{int(f['prompt']):6d} cached={int(f['cached']):6d} {f['cache']:6s} resumed={f['resumed']}"
            f" prefill={int(f['prefill_ms']) / 1000:6.1f}s restore={float(f['restore_ms']) / 1000:4.1f}s"
            f" park={float(f['park_ms']) / 1000:4.1f}s gen={f['gen']:>5s} {f['finish']:10s}"
            f"{' <-- MISS' if miss else ''} {' | '.join(events)}"
        )
        events = []
    elif re.match(r"(park|save|disk|start) ", line):
        events.append(re.sub(r"\b(kv_row_bytes|state_bytes|device_mb|arch|ctx)=\S+ ?", "", line)[:60])
print("\n".join(out[-last:]))
print(f"requests={len(out)} prompt={prompt} cached={cached / max(prompt, 1):.1%} misses(>8000 new tokens)={misses}")
