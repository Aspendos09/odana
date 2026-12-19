#!/bin/bash
# Copies page_reader.py to the Pi (active after the owner restarts the service),
# checks it loads there and commits ocak. usage: pi_put_reader.sh USER@HOST
set -euo pipefail
cd /home/aspendos/claude_zone/ocak
ssh -o BatchMode=yes "$1" "cat > ~/page_reader.py.new && mv ~/page_reader.py.new ~/page_reader.py" < page_reader.py
ssh -o BatchMode=yes "$1" 'cd ~ && open-webui-venv/bin/python -c "import page_reader; print(list(page_reader.TRUSTED_HOSTS))"; sha256sum page_reader.py'
sha256sum page_reader.py
git add page_reader.py test_page_reader.py README.md
git -c user.name="$(git -C ../odana config user.name)" -c user.email="$(git -C ../odana config user.email)" commit -q -F - <<'EOF'
Page reader: the year in the weather text

MGM's page has no year; the model wrote 2023.


Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
git log --oneline -1; git status --short
