#!/bin/bash
# The Pi's safe search, measured: a search with the guard model cold (after
# /unload), warm, and after a chat model took its place; plus what the proxy
# logged. usage: pi_search_probe.sh USER@HOST
ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" 'bash -s' <<'EOF'
search() {
  curl -s -m 150 -w '\n%{http_code} %{time_total}' "http://127.0.0.1:$2/search?q=$3&format=json" > /tmp/probe.json
  python3 - "$1" <<'PY'
import json, sys
body, _, tail = open("/tmp/probe.json", encoding="utf-8").read().rpartition("\n")
try:
    d = json.loads(body)
except ValueError:
    d = {}
results = d.get("results", [])
print(f"{sys.argv[1]:28s} http/s={tail}  results={len(results)}  unresponsive={d.get('unresponsive_engines')}  reason={d.get('reason')} {d.get('stage','')}")
for r in results[:2]:
    print("      ", r.get("title", "")[:70], "|", (r.get("engines") or [])[:4])
PY
}
curl -s http://127.0.0.1:8088/unload >/dev/null; sleep 2
search "guard cold" 8890 "kedi+mamas%C4%B1"
search "guard warm" 8890 "domates+%C3%A7orbas%C4%B1+tarifi"
curl -s -m 120 -o /dev/null -w 'chat on the Pi: %{time_total}s\n' http://127.0.0.1:8088/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"qwen3-1.7b","max_tokens":8,"messages":[{"role":"user","content":"selam"}]}'
search "after a Pi chat" 8890 "raspberry+pi+5+adapt%C3%B6r"
search "searxng directly" 8888 "kedi+mamas%C4%B1"
curl -s http://127.0.0.1:8890/health; echo
curl -s http://127.0.0.1:8891/health; echo
tail -n 8 ~/.ocak_search_audit.jsonl
journalctl -u safe-search-proxy -n 12 --no-pager 2>/dev/null | cut -c1-220
vcgencmd get_throttled; free -m | head -2
rm -f /tmp/probe.json
EOF
