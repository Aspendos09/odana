"""The reported line that matched each seeded bug, to judge whether the reason is
right and not only the line. usage: review_texts.py FILE.jsonl [SPEC_PART]"""

import json
import re
import sys

for r in map(json.loads, open(sys.argv[1], encoding="utf-8")):
    if len(sys.argv) > 2 and sys.argv[2] not in r["spec"]:
        continue
    lines = [x for x in r["text"].splitlines() if x.strip()][:5]
    near = [x for x in lines if any(abs(int(n) - r["line"]) <= 3 for n in re.findall(r"LINES?\D{0,4}(\d+)", x))]
    if near:
        print(f"{r['spec']:22s} {r['file']}:{r['line']} -> {near[0][:260]}")
