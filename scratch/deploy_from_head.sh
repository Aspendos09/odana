#!/bin/bash
# Deploys odana_server.exe built from a clean worktree of HEAD (uncommitted
# work of other sessions in the main checkout stays out of the PC build).
set -euo pipefail
REPO=/home/aspendos/claude_zone/odana
WT=/tmp/odana_deploy_head
git -C "$REPO" worktree remove --force "$WT" 2>/dev/null || true
git -C "$REPO" worktree add --detach "$WT" HEAD
ln -s "$REPO/.venv" "$WT/.venv"
echo "building $(git -C "$WT" log --oneline -1)"
ODANA_DIR="$WT" /home/aspendos/claude_zone/ocak/deploy_odana.sh
git -C "$REPO" worktree remove --force "$WT"
