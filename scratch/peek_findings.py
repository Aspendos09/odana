"""What the agents of a running oc_stress.sh run have opened and written so far.

Reads a copy of OpenCode's SQLite store; changes nothing.
usage: HOME=RUN/home python3 peek_findings.py big_key.json
For every session: step times, files named in tool calls, the last texts it
wrote. Then, for every seeded bug: which session has named the file in a tool
call, and the model's own sentences around the file's suspicious expression.
"""

import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile

TEXT_CHARS, CONTEXT_CHARS = 1500, 260
# words of the seeded line that the model would repeat when it talks about it
CLUES = {
    "analysis/gnss.py": r"1e-2|millimet|raw_alt",
    "detectors/sensor_health.py": r"GYRO_BIAS_LIMIT",
    "detectors/rtl_margin.py": r"argmax|argmin",
    "detectors/battery.py": r"v_empty|V_EMPTY",
    "recover/timebase.py": r"RESTART_BACKSTEP",
    "analysis/bench.py": r"np\.radians|radians\(",
    "compare/gate.py": r"MIN_REFERENCES",
    "flight.py": r"_data_end_us|1e3",
}

src = os.path.expanduser("~/.local/share/opencode")
with tempfile.TemporaryDirectory() as tmp:
    for name in ("opencode.db", "opencode.db-wal"):
        if os.path.exists(os.path.join(src, name)):
            shutil.copy(os.path.join(src, name), tmp)
    db = sqlite3.connect(os.path.join(tmp, "opencode.db"))
    db.row_factory = sqlite3.Row
    sessions = []
    for s in db.execute("select * from session_v2 order by time_created"):
        said, calls, last = [], [], 0
        for m in db.execute("select * from session_message where session_id=? order by seq", (s["id"],)):
            last = max(last, m["time_updated"])
            if m["type"] != "assistant":
                continue
            for p in db.execute("select * from session_part where message_id=? order by ordinal", (m["id"],)):
                d = json.loads(p["data"])
                if p["type"] in ("text", "reasoning"):
                    said.append(d.get("text") or "")
                else:
                    state = d.get("state") or {}
                    calls.append(json.dumps(state.get("input") or d.get("input") or {}, ensure_ascii=False))
        sessions.append((s["id"][-10:], s["title"], said, calls, last))
    db.close()

for sid, title, said, calls, last in sessions:
    print(f"\n##### {sid} {title} | calls {len(calls)} | last write {last}")
    for c in calls[-4:]:
        print("   call:", c[:230])
    print("   SAID:", "\n".join(t for t in said if t.strip())[-TEXT_CHARS:])

print("\n\n===== seeded bugs")
for bug in json.load(open(sys.argv[1], encoding="utf-8")):
    name = bug["file"]
    print(f"\n## {name}:{bug['line']} {bug['bug']}")
    for sid, _title, said, calls, _last in sessions[1:]:
        opened = sum(name.rsplit("/", 1)[-1] in c for c in calls)
        text = "\n".join(said)
        hits = [m.start() for m in re.finditer(CLUES[name], text)]
        if opened or hits:
            print(f"  {sid}: named in {opened} calls, {len(hits)} mentions")
        for at in hits[:2] + hits[-1:]:
            print("     >", text[max(0, at - CONTEXT_CHARS) : at + CONTEXT_CHARS].replace("\n", " / "))
