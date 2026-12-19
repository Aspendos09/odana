#!/bin/bash
# Puts the new generated config and rules into the owner's OpenCode (backups
# kept) and commits ocak. Says when the last session of the owner was active.
set -euo pipefail
O=/home/aspendos/claude_zone/ocak; C=$HOME/.config/opencode
( source $O/setup_opencode.sh; build_config ) > /tmp/oc_new.jsonc
for f in opencode.jsonc AGENTS.md; do cp "$C/$f" "$C/$f.bak-effort-2026-12-12"; done
cp /tmp/oc_new.jsonc "$C/opencode.jsonc"; cp $O/opencode_AGENTS.md "$C/AGENTS.md"
grep -m2 -E '"inkling-2-mini"' "$C/opencode.jsonc"
python3 /home/aspendos/claude_zone/odana/scratch/oc_db_sessions.py
date
cd $O
git add ocak.env setup_opencode.sh opencode_AGENTS.md llama-swap-pc-odana.yaml setup_rpi.sh deploy_odana.sh README.md ODANA_ENTEGRASYON.md
git -c user.name="$(git -C ../odana config user.name)" -c user.email="$(git -C ../odana config user.email)" commit -q -F - <<'EOF'
Agent: little thinking, 64K context, small subagent tasks; sturdier deploy

On 8 seeded files Inkling found 15 of 16 with low effort (two runs) and 5 of 8
with medium. At 80K the GPU spilled into shared memory: 39.5 t/s, 67 at 64K.
deploy_odana.sh no longer stops when a process is already gone and waits for
Windows to release the program file.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
git log --oneline -1; git status --short
