#!/bin/bash
# Copies the two safe-search files to the Pi (the running service keeps the old
# code until it is restarted) and checks that they load with the Pi's Python.
# usage: pi_put_search.sh USER@HOST
set -euo pipefail
cd /home/aspendos/claude_zone/ocak
for f in page_reader.py safe_search_proxy.py; do ssh -o BatchMode=yes "$1" "cat > ~/$f.new && mv ~/$f.new ~/$f && chmod +x ~/$f" < $f; done
ssh -o BatchMode=yes "$1" 'cd ~ && open-webui-venv/bin/python safe_search_proxy.py --help | grep -c read-pages; sha256sum page_reader.py safe_search_proxy.py'
sha256sum page_reader.py safe_search_proxy.py
git status --short; git add page_reader.py safe_search_proxy.py test_page_reader.py
N=$(git -C ../odana config user.name); E=$(git -C ../odana config user.email)
git -c user.name="$N" -c user.email="$E" commit -q -F - <<'EOF'
Safe search: Turkish by default, open the results that cover the question

Bing ignored "hava durumu" in a search without a language and returned pages
about Ankara only; the reader then opened Wikipedia.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
git log --oneline -2
