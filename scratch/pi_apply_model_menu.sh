#!/bin/bash
# Applies only the model-menu part of setup_rpi.sh to the Pi's Open WebUI: first
# on a copy of its database, then (after a dated backup) on the real one.
# usage: pi_apply_model_menu.sh USER@HOST
set -euo pipefail
S=/home/aspendos/claude_zone/odana/scratch/ocak_model_menu.py
bash -n /home/aspendos/claude_zone/ocak/setup_rpi.sh
python3 "$S" block | ssh -o BatchMode=yes "$1" 'set -e
d=$(mktemp -d); trap "rm -rf $d" EXIT; cat > $d/menu.py; DB=$HOME/.open-webui/webui.db
python3 - "$DB" "$d/copy.db" "$HOME/.open-webui/webui.db.bak-menu-2026-12-12" <<PY
import sqlite3, sys
src = sqlite3.connect(sys.argv[1], timeout=20)
for target in sys.argv[2:]:
    dst = sqlite3.connect(target); src.backup(dst); dst.close()
PY
echo "copy:"; python3 $d/menu.py $d/copy.db
echo "real:"; python3 $d/menu.py "$DB"
ls -la $HOME/.open-webui/*.bak*'
