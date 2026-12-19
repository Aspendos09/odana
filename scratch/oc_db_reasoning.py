"""Last steps of an OpenCode session: what it thought and which tools it ran.

Usage (HOME = the run's home): oc_db_reasoning.py SESSION_SUFFIX [STEPS] [CHARS]
Prints the last CHARS characters of each step's text and reasoning, and the
first 300 of each tool input.
"""

import glob
import json
import os
import sqlite3
import sys

suffix = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 6
chars = int(sys.argv[3]) if len(sys.argv) > 3 else 900
path = glob.glob(os.path.expanduser("~/.local/share/opencode/opencode.db"))[0]
db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
db.row_factory = sqlite3.Row
sid = db.execute("select id from session_v2 where id like ?", ("%" + suffix,)).fetchone()["id"]
rows = db.execute(
    "select * from session_message where session_id=? and type='assistant' order by seq desc limit ?", (sid, steps)
).fetchall()
for m in reversed(rows):
    print(f"=== #{m['seq']}")
    for p in db.execute("select * from session_part where message_id=? order by ordinal", (m["id"],)):
        data = json.loads(p["data"])
        if p["type"] in ("reasoning", "text"):
            print(f"[{p['type']} {len(data['text'])}] ...{data['text'][-chars:]}")
        else:
            print(f"[{data.get('name')}] {json.dumps(data.get('state', {}).get('input'), ensure_ascii=False)[:300]}")
