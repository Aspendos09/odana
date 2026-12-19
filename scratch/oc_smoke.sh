#!/bin/bash
# Smoke test: OpenCode V2 -> llama-swap -> odana (Inkling). Prints the JSON
# event stream of one tiny run in a scratch directory.
set -u
export PATH=$HOME/.opencode/bin:$PATH OPENCODE_DISABLE_FREE_MODELS=1
grep -c . ~/.config/opencode/opencode.jsonc
opencode models 2>&1 | head -20
mkdir -p /tmp/oc_smoke && cd /tmp/oc_smoke && printf 'x = 1\n' > a.py
timeout 600 opencode run --standalone --archived --auto --format json \
  -m local/inkling-2-mini "Read a.py with the read tool and tell me the value of x. Be brief." \
  > /tmp/oc_smoke/out.jsonl 2> /tmp/oc_smoke/err.txt
echo "exit=$?"
wc -l /tmp/oc_smoke/out.jsonl; head -c 3000 /tmp/oc_smoke/out.jsonl; echo; tail -20 /tmp/oc_smoke/err.txt
