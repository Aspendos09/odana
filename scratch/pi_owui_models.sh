#!/bin/bash
# Read-only: what Open WebUI's model menu is made of: the connections, what each
# server lists, the model rows (name, shown/hidden, base, description) and the
# default model. usage: pi_owui_models.sh USER@HOST
ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" 'bash -s' <<'EOF'
python3 - ~/.open-webui/webui.db <<'PY'
import json, sqlite3, sys, urllib.request
con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
cfg = dict(con.execute("SELECT key, value FROM config"))
for k in sorted(cfg):
    if any(w in k for w in ("default_models", "model_order", "default_pinned", "openai.enable", "arena", "ollama.enable", "base_models", "models.")):
        print(k, "=", str(cfg[k])[:300])
urls = json.loads(cfg.get("openai.api_base_urls", "[]"))
conf = json.loads(cfg.get("openai.api_configs", "{}"))
for i, u in enumerate(urls):
    c = {k: v for k, v in (conf.get(str(i)) or conf.get(u) or {}).items() if "key" not in k.lower() and "header" not in k.lower()}
    try:
        ids = [m["id"] for m in json.loads(urllib.request.urlopen(u + "/models", timeout=5).read())["data"]]
    except Exception as e:
        ids = repr(e)
    print("\nconnection", i, u, json.dumps(c, ensure_ascii=False)[:500], "\n   lists:", ids)
print("\nmodel rows:")
cols = [r[1] for r in con.execute("PRAGMA table_info(model)")]
print(cols)
for r in con.execute("SELECT * FROM model ORDER BY is_active DESC, id"):
    d = dict(zip(cols, r)); meta = json.loads(d["meta"] or "{}"); par = json.loads(d["params"] or "{}")
    print(f"{'ON ' if d['is_active'] else 'off'} {d['id']:28s} name={d['name']!r} base={d.get('base_model_id')} hidden={meta.get('hidden')} tags={[t.get('name') for t in meta.get('tags') or []]} params={list(par)}\n       {str(meta.get('description'))[:150]}")
print("\nused in chats (last 30 days):")
for r in con.execute("SELECT model_id, count(*), max(created_at) FROM chat_message WHERE role='assistant' GROUP BY model_id ORDER BY 2 DESC"):
    print("  ", r)
PY
EOF
