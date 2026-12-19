"""For a running oc_stress.sh run: which seeded lines were really shown to a
session (tool output), and what it said about two of them.

usage: HOME=RUN/home python3 peek_coverage.py big_key.json
"""

import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile

src = os.path.expanduser("~/.local/share/opencode")
bugs = json.load(open(sys.argv[1], encoding="utf-8"))
with tempfile.TemporaryDirectory() as tmp:
    for name in ("opencode.db", "opencode.db-wal"):
        if os.path.exists(os.path.join(src, name)):
            shutil.copy(os.path.join(src, name), tmp)
    db = sqlite3.connect(os.path.join(tmp, "opencode.db"))
    rows = db.execute(
        "select m.session_id, p.type, p.data from session_part p join session_message m on p.message_id = m.id order by m.seq, p.ordinal"
    ).fetchall()
    db.close()

for bug in bugs:
    code = bug["code"].split("  #")[0]
    seen = {s[-10:] for s, kind, data in rows if kind not in ("text", "reasoning") and code in json.dumps(json.loads(data), ensure_ascii=False).replace('\\"', '"')}
    print(f"{bug['file']}:{bug['line']} shown to: {sorted(seen) or 'nobody yet'}")

for sid, pattern in (("gw4S5bzKfT", r"/ ?1e3|milliseconds|seconds, not"), ("wn3h7mBYKm", r"np\.radians|millim|\bmm\b|1e-2|[Bb]ug\b"), ("osA0wW6U95", r"np\.diff\(t_us|[Rr]estart")):
    said = "\n".join(json.loads(d).get("text") or "" for s, kind, d in rows if s.endswith(sid) and kind in ("text", "reasoning"))
    hits = [m.start() for m in re.finditer(pattern, said)]
    print(f"\n== {sid}: {len(hits)} hits for {pattern}")
    for at in hits[:6]:
        print("  >", said[max(0, at - 160) : at + 200].replace("\n", " / "))
