#!/bin/bash
# Read-only: what the "Ankarada hava nasıl" chat gave its model, the web search
# settings behind it, and what the page itself would have held.
# usage: pi_weather_sources.sh USER@HOST
ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" 'bash -s' <<'EOF'
python3 - "$HOME/.open-webui/webui.db" <<'PY'
import json, sqlite3, sys
con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
for k, v in con.execute("SELECT key, value FROM config WHERE key LIKE 'web.%' OR key LIKE 'rag.%context%' OR key LIKE '%playwright%' ORDER BY key"):
    if any(s in k.lower() for s in ("key", "token", "password", "secret")):
        continue
    print(f"{k} = {str(v)[:110]}")
row = con.execute("SELECT id, chat FROM chat WHERE title LIKE 'Ankarada hava nas%' ORDER BY updated_at DESC LIMIT 1").fetchone()
chat = json.loads(row[1]) if row else {}
messages = (chat.get("history") or {}).get("messages") or {}
print("messages in chat row:", len(messages))
if not messages:
    cols = [r[1] for r in con.execute("PRAGMA table_info(chat_message)")]
    print("chat_message columns:", cols)
    for r in con.execute("SELECT * FROM chat_message WHERE chat_id = ?", (row[0],)):
        d = dict(zip(cols, r)); messages[d["id"]] = {k: (json.loads(v) if isinstance(v, str) and v[:1] in "[{" else v) for k, v in d.items()}
for m in messages.values():
    if m.get("role") != "assistant":
        continue
    for s in m.get("sources") or []:
        for doc, meta in zip(s.get("document") or [], s.get("metadata") or []):
            print("---", (meta or {}).get("source"), f"{len(doc)} chars"); print(doc[:420])
PY
EOF
