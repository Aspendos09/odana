#!/bin/bash
# Builds odana_vk.exe for BASE and for BASE + each experiments/negative/*.patch
# into /mnt/e/odana_tmp/neg/<name>.exe (docs/NEGATIVE_RESULTS.md).
# usage (repo root): bash scratch/build_negative_patches.sh [name ...]
set -u
REPO=$(pwd)
BASE=71fee10
WT=/tmp/odana_neg_build
DST=/mnt/e/odana_tmp/neg
mkdir -p "$DST"
names=("$@")
if [ ${#names[@]} -eq 0 ]; then
  names=(base)
  for p in experiments/negative/*.patch; do names+=("$(basename "$p" .patch)"); done
fi
for name in "${names[@]}"; do
  git worktree remove --force "$WT" 2>/dev/null
  git worktree add -q --detach "$WT" "$BASE"
  if [ "$name" != base ]; then
    (cd "$WT" && git apply "$REPO/experiments/negative/$name.patch") || { echo "FAIL apply $name"; continue; }
  fi
  out=$(mktemp -d)
  if (cd "$WT" && PYTHONPATH=. "$REPO/.venv/bin/python" -c "from pathlib import Path; from tools import build; build.build_vulkan_win(Path('$out'))" > "$out/log" 2>&1); then
    cp "$out/odana_vk.exe" "$DST/$name.exe" && echo "ok   $name"
  else
    echo "FAIL build $name: $(grep -m2 -i error "$out/log")"
  fi
  rm -rf "$out"
done
git worktree remove --force "$WT" 2>/dev/null
