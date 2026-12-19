#!/bin/bash
# Read-only: how the Pi's Open WebUI turns search results into model context
# (which switches exist, per-model or global), and its RAG settings.
# usage: pi_owui_web_code.sh USER@HOST
ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" 'bash -s' <<'EOF'
R=$(ls -d ~/open-webui-venv/lib/python*/site-packages/open_webui); cd "$R"
~/open-webui-venv/bin/python -c "import importlib.metadata as m; print('open-webui', m.version('open-webui')); [print(p, m.version(p)) for p in ('trafilatura','rank-bm25','playwright','beautifulsoup4') if __import__('importlib.util',fromlist=['x']).find_spec({'rank-bm25':'rank_bm25','beautifulsoup4':'bs4'}.get(p,p))]"
echo "== uses of the bypass switches"; grep -rnEi "bypass_web_loader|web_search_bypass|bypass_embedding_and_retrieval" --include=*.py . | cut -c1-170 | head -40
echo "== web search handler"; L=$(grep -n "async def process_web_search" routers/retrieval.py | cut -d: -f1); sed -n "${L},$((L+190))p" routers/retrieval.py
python3 - ~/.open-webui/webui.db <<'PY'
import sqlite3, sys
con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
print("== rag settings")
for k, v in con.execute("SELECT key, value FROM config WHERE key LIKE 'rag.%' OR key LIKE 'task.query%' ORDER BY key"):
    if not any(s in k.lower() for s in ("key", "token", "password", "secret")):
        print(f"{k} = {str(v)[:120]!r}")
PY
EOF
