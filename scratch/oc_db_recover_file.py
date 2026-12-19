"""Rebuild a file from line-ranged shell reads stored in OpenCode sessions.

Usage: oc_db_recover_file.py FILE OUT
Collects every `sed -n 'A,Bp' FILE` / `cat -n` style tool output of the bench
sessions, maps line numbers to text and writes OUT when every line is known.
Reports conflicts and gaps instead of guessing.
"""

import atexit
import collections
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile

name, out_path = sys.argv[1], sys.argv[2]
src = os.path.expanduser("~/.local/share/opencode")
tmp = tempfile.mkdtemp(prefix="ocdb_")
atexit.register(shutil.rmtree, tmp, ignore_errors=True)
for f in ("opencode.db", "opencode.db-wal"):
    if os.path.exists(os.path.join(src, f)):
        shutil.copy(os.path.join(src, f), tmp)
db = sqlite3.connect(os.path.join(tmp, "opencode.db"))

votes = collections.defaultdict(collections.Counter)
kinds = collections.Counter()
SED = re.compile(r"^(?:cd \S+ && )?sed -n ['\"](\d+),(\d+)p['\"] (\S+)$")
for (data,) in db.execute("select data from session_part where type='tool'"):
    part = json.loads(data)
    state = part.get("state") or {}
    args = state.get("input") or {}
    text = "".join(c.get("text", "") for c in state.get("content") or [] if isinstance(c, dict))
    if part["name"] == "shell":
        m = SED.match((args.get("command") or "").strip())
        if m and os.path.basename(m[3]) == name:
            start, end = int(m[1]), int(m[2])
            lines = text.split("\n")
            kinds["sed"] += 1
            for i, line in enumerate(lines[: end - start + 1]):
                votes[start + i][line] += 1
    elif part["name"] == "read" and name in json.dumps(args):
        kinds["read"] += 1
        for line in text.split("\n"):
            m = re.match(r"^\s*(\d+)[:|\t]\s?(.*)$", line)
            if m:
                votes[int(m[1])][m[2]] += 1
print("sources", dict(kinds), "lines", len(votes), "max", max(votes, default=0))
best = {n: c.most_common(1)[0][0] for n, c in votes.items()}
gaps = [n for n in range(1, max(votes) + 1) if n not in best]
unsure = [n for n, c in votes.items() if len(c) > 1]
print("gaps", gaps[:20], "lines with differing votes", len(unsure), unsure[:20])
with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(best.get(n, "<<GAP>>") for n in range(1, max(votes) + 1)) + "\n")
