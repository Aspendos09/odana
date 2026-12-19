#!/bin/bash
# Open WebUI on the Pi: Inkling's chats are summarized at 46000 tokens (its
# context is 64K now, was 80K / 60000). Same value as setup_rpi.sh. Keeps a
# copy of the database. usage: pi_inkling_threshold.sh USER@HOST
ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" 'bash -s' <<'EOF'
cd ~/.open-webui && python3 - <<'PY'
import json, sqlite3, time
con = sqlite3.connect("webui.db", timeout=20)
copy = sqlite3.connect("webui.db.bak-ctx64-2026-12-12")
con.backup(copy); copy.close()
row = con.execute("SELECT params FROM model WHERE id='inkling-2-mini'").fetchone()
params = json.loads(row[0] or "{}") if row else None
print("before:", params)
if params is not None:
    params["compact_token_threshold"] = 46000
    con.execute("UPDATE model SET params=?, updated_at=? WHERE id='inkling-2-mini'", (json.dumps(params), int(time.time())))
    con.commit()
    print("after:", con.execute("SELECT params FROM model WHERE id='inkling-2-mini'").fetchone()[0])
PY
EOF
