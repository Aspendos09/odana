"""Summarise OpenCode sessions from its SQLite store (read-only copy).

Usage:
  oc_db_sessions.py                 one line per session + message type counts
  oc_db_sessions.py SESSION_PREFIX  one line per message (time, type, sizes)
  oc_db_sessions.py SESSION_PREFIX raw SEQ   full data of one message + parts
Times are seconds since the session was created.
"""

import atexit
import collections
import json
import os
import shutil
import sqlite3
import sys
import tempfile

PREVIEW_CHARS = 110

src = os.path.expanduser("~/.local/share/opencode")
tmp = tempfile.mkdtemp(prefix="ocdb_")
for name in ("opencode.db", "opencode.db-wal"):
    if os.path.exists(os.path.join(src, name)):
        shutil.copy(os.path.join(src, name), tmp)
db = sqlite3.connect(os.path.join(tmp, "opencode.db"))
db.row_factory = sqlite3.Row
atexit.register(shutil.rmtree, tmp, ignore_errors=True)  # sqlite still reads the copy


def clip(value):
    """One-line preview of any JSON value."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text.replace("\n", "\\n")[:PREVIEW_CHARS]


def list_sessions():
    for s in db.execute("select * from session_v2 order by time_created"):
        types = collections.Counter(
            r[0] for r in db.execute("select type from session_message where session_id=?", (s["id"],))
        )
        mins = (s["time_updated"] - s["time_created"]) / 60000
        print(
            s["id"][-10:], s["directory"].replace("/tmp/oc_bench/", ""), f"{mins:.0f}min",
            f"in={s['tokens_input']} cached={s['tokens_cache_read']} out={s['tokens_output']}",
            s["idle_outcome"], dict(types),
        )


def show_session(suffix):
    s = db.execute("select * from session_v2 where id like ?", ("%" + suffix,)).fetchone()
    t0 = s["time_created"]
    for m in db.execute("select * from session_message where session_id=? order by seq", (s["id"],)):
        data = json.loads(m["data"])
        tokens = data.get("tokens") or {}
        cache = (tokens.get("cache") or {}).get("read")
        took = (m["time_updated"] - m["time_created"]) / 1000
        print(f"#{m['seq']} t={(m['time_created'] - t0) / 1000:.0f} took={took:.0f}s {m['type']} "
              f"in={tokens.get('input')} cached={cache} out={tokens.get('output')} "
              f"finish={data.get('finish')} err={clip(data.get('error') or '')}")
        for p in db.execute("select * from session_part where message_id=? order by ordinal", (m["id"],)):
            print(f"    {p['type']} len={len(p['data'])} {clip(json.loads(p['data']))}")


def show_raw(suffix, seq):
    s = db.execute("select * from session_v2 where id like ?", ("%" + suffix,)).fetchone()
    m = db.execute("select * from session_message where session_id=? and seq=?", (s["id"], seq)).fetchone()
    print(m["data"])
    for p in db.execute("select * from session_part where message_id=? order by ordinal", (m["id"],)):
        print("--", p["type"], p["data"])


if len(sys.argv) == 1:
    list_sessions()
elif len(sys.argv) == 2:
    show_session(sys.argv[1])
else:
    show_raw(sys.argv[1], int(sys.argv[3]))
