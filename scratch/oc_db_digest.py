"""Where did a long OpenCode session spend its time? (read-only db copy)

Usage: oc_db_digest.py SESSION_SUFFIX [summaries]
Prints: wall time per category (steps that waited behind a background
compaction are those whose cached count fell and that took > 60 s), tool calls
per file between compactions (re-reads), and with "summaries" the compaction
texts. Extending: add a category to classify().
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

SLOW_STEP_S = 60  # normal steps with few output tokens take < 30 s

src = os.path.expanduser("~/.local/share/opencode")
tmp = tempfile.mkdtemp(prefix="ocdb_")
atexit.register(shutil.rmtree, tmp, ignore_errors=True)
for name in ("opencode.db", "opencode.db-wal"):
    if os.path.exists(os.path.join(src, name)):
        shutil.copy(os.path.join(src, name), tmp)
db = sqlite3.connect(os.path.join(tmp, "opencode.db"))
db.row_factory = sqlite3.Row

session = db.execute("select * from session_v2 where id like ?", ("%" + sys.argv[1],)).fetchone()
messages = db.execute(
    "select * from session_message where session_id=? order by seq", (session["id"],)
).fetchall()
FILE_RE = re.compile(r"[\w./-]+\.(?:py|sh|ps1|yaml|env|html|md)\b")

spent = collections.Counter()
epoch = 0
files = collections.defaultdict(collections.Counter)
prev_cached = 0
for m in messages:
    data = json.loads(m["data"])
    if m["type"] == "compaction":
        epoch += 1
        if len(sys.argv) > 2:
            print(f"\n===== compaction {epoch} #{m['seq']}\n" + json.dumps(data, ensure_ascii=False, indent=1).replace("\\n", "\n")[:6000])
        continue
    if m["type"] != "assistant":
        continue
    tokens = data.get("tokens") or {}
    cached = (tokens.get("cache") or {}).get("read") or 0
    out = tokens.get("output") or 0
    took = (m["time_updated"] - m["time_created"]) / 1000
    waited = took > SLOW_STEP_S and cached < prev_cached
    spent["behind compaction" if waited else "normal steps"] += took
    spent["output tokens"] += out
    prev_cached = cached
    for p in db.execute("select * from session_part where message_id=?", (m["id"],)):
        part = json.loads(p["data"])
        if p["type"] == "reasoning":
            spent["reasoning chars"] += len(part.get("text", ""))
        if p["type"] == "tool":
            args = json.dumps((part.get("state") or {}).get("input") or {})
            for name in set(FILE_RE.findall(args)):
                files[os.path.basename(name)][epoch] += 1

print("session", session["id"], dict(spent))
print("tool calls naming a file, per epoch between compactions:")
for name, counts in sorted(files.items(), key=lambda kv: -sum(kv[1].values()))[:15]:
    print(f"  {name:28s}", " ".join(f"{counts.get(e, 0):3d}" for e in range(epoch + 1)))
