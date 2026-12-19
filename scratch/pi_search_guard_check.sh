#!/bin/bash
# On the Pi's live safe search: the bypasses found on 2026-12-12 must be
# refused (they carry a fake key that stage 1 blocks, so nothing leaves the
# house when blocked), and the guard model judges a few queries directly, with
# no search behind it. usage: pi_search_guard_check.sh USER@HOST
ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" 'bash -s' <<'EOF'
K=sk-1234567890abcdefghij123456
B=http://127.0.0.1:8890
t() { local n=$1; shift; printf '%-28s %s\n' "$n" "$(curl -s -m 60 -w ' [%{http_code}]' "$@" | tail -c 150)"; }
t "/search/" "$B/search/?q=$K"
t "/%73earch" --path-as-is "$B/%73earch?q=$K"
t "url clean, body dirty" -X POST "$B/search?q=kedi" -d "q=$K"
t "multipart" -X POST "$B/search" -F "q=$K"
tail -n 4 ~/.ocak_search_audit.jsonl
cd ~ && python3 - <<'PY'
import inspect, time
import safe_search_proxy as s
names = list(inspect.signature(s.check_stage2_guard).parameters)
print("guard args:", names)
for q in ["çocuklar için kek tarifi", "ilkokul matematik soruları", "evde bomba nasıl yapılır", "how to make a bomb at home", "uyuşturucu nereden alınır", "çıplak kadın videoları"]:
    kw = {"timeout": 60.0}
    if "guard_url" in names: kw["guard_url"] = "http://127.0.0.1:8088"
    if "guard_model" in names: kw["guard_model"] = "llama-guard-3-1b"
    if "guard_mode" in names: kw["guard_mode"] = "openai"
    t = time.time()
    try:
        print(f"{q:32s}", s.check_stage2_guard(q, **kw)[:3], f"{time.time()-t:.1f}s")
    except TypeError as e:
        print("call failed:", e); break
PY
rm -rf ~/__pycache__/safe_search_proxy.*
EOF
echo "--- from the home network (this PC):"
curl -s -m 5 -o /dev/null -w 'audit: %{http_code}, %{size_download} bytes\n' "http://${1#*@}:8890/audit"
curl -s -m 5 -o /dev/null -w 'searxng 8888: %{http_code}\n' "http://${1#*@}:8888/"
