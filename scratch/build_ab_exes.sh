#!/usr/bin/env bash
# Builds the Windows Vulkan CLI for an A/B pair into /mnt/e/odana_tmp/spec:
#   base.exe from commit $1 (default 4247696: macro era, default SPIR-V equal
#            to main's), extracted with git archive (the repo is not touched)
#   new.exe  from the portable-tuning worktree as it is.
# usage: bash scratch/build_ab_exes.sh [BASE_COMMIT]
set -e
base=${1:-4247696}
dest=/mnt/e/odana_tmp/spec
mkdir -p "$dest"
py=~/claude_zone/odana/.venv/bin/python
build() {  # build SRC_DIR NAME
  local out
  out=$(mktemp -d)
  (cd "$1" && PYTHONPATH=. $py -c "from pathlib import Path; from tools import build; build.build_vulkan_win(Path('$out'))" >/dev/null)
  cp "$out/odana_vk.exe" "$dest/$2.exe"
  rm -rf "$out"
  echo "built $dest/$2.exe from $1"
}
src=$(mktemp -d)
git -C ~/claude_zone/odana-portable archive "$base" | tar -x -C "$src"
build "$src" base
rm -rf "$src"
build ~/claude_zone/odana-portable new
ls -la "$dest"
