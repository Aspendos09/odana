#!/bin/bash
# Read-only: full source texts of the latest answered chat on the Pi, and what
# the search proxy logged for it. usage: pi_last_sources.sh USER@HOST
ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" 'bash -s' <<'EOF'
date
journalctl -u safe-search-proxy -n 8 --no-pager -o short | cut -c1-230
python3 - ~/.open-webui/webui.db <<'PY'
import json, sqlite3, sys, time
con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
row = con.execute("SELECT model_id, content, sources, created_at FROM chat_message WHERE role='assistant' ORDER BY created_at DESC LIMIT 1").fetchone()
print("\n====", row[0], time.ctime(row[3])); print(row[1])
seen = set()
for s in json.loads(row[2] or "[]"):
    for doc, meta in zip(s.get("document") or [], s.get("metadata") or []):
        url = (meta or {}).get("source")
        if (url, doc) in seen:
            continue
        seen.add((url, doc))
        print("\n---", url, len(doc), "chars\n", doc)
PY
EOF
