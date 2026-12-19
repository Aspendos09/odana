"""What the generated text of a multi-agent run consists of (characters).

usage: agent_gen_split.py OPENCODE_DB
"""

import collections
import json
import sqlite3
import sys

db = sqlite3.connect(sys.argv[1])
chars, titles = collections.defaultdict(collections.Counter), {}
for sid, title, kind, data in db.execute(
    "select s.id, s.title, p.type, p.data from session_part p join session_message m on p.message_id=m.id"
    " join session_v2 s on s.id=m.session_id where m.type='assistant'"
):
    d = json.loads(data)
    titles[sid] = title
    text = d.get("text")
    chars[sid][kind] += len(text if text is not None else json.dumps((d.get("state") or {}).get("input") or {}, ensure_ascii=False))
total = collections.Counter()
for sid, c in chars.items():
    total += c
    print(f"{titles[sid][:26]:26s}", dict(c))
print("total", {k: f"{v} ({v / sum(total.values()):.0%})" for k, v in total.items()})
