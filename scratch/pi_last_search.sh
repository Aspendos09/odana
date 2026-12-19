#!/bin/bash
# Read-only: the owner's latest weather chat on the Pi: queries sent, what the
# proxy logged, and the sources and answer stored with the reply.
# usage: pi_last_search.sh USER@HOST
ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" 'bash -s' <<'EOF'
tail -n 5 ~/.ocak_search_audit.jsonl | cut -c1-220
journalctl -u safe-search-proxy -n 14 --no-pager -o short | cut -c1-260
python3 - ~/.open-webui/webui.db <<'PY'
import json, sqlite3, sys
con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
for mid, content, sources, hist, created in con.execute(
    "SELECT model_id, content, sources, status_history, created_at FROM chat_message WHERE role='assistant' ORDER BY created_at DESC LIMIT 2"):
    print("\n====", mid, created); print(str(content)[:500])
    for h in json.loads(hist or "[]"):
        print("  status:", json.dumps(h, ensure_ascii=False)[:700])
    for s in json.loads(sources or "[]"):
        for doc, meta in zip(s.get("document") or [], s.get("metadata") or []):
            print("  ---", (meta or {}).get("source"), len(doc), "chars:", doc[:260].replace("\n", " / "))
PY
EOF
