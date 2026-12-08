#!/usr/bin/env bash
# Builds the Linux Vulkan target of two git refs into separate worktrees and
# compares every generated SPIR-V header (spv_*.h, zig-cache) byte for byte.
# Same SPIR-V means the GPU runs the same code: no speed change on any device
# for those kernels. usage: bash scratch/spirv_compare.sh REF_A REF_B
# REF_B = WORKTREE builds the uncommitted working tree of odana-portable.
set -euo pipefail
A=${1:-main}
B=${2:-portable-tuning}
ROOT=~/claude_zone/odana-portable
WORK=$(mktemp -d)
PY=~/claude_zone/odana/.venv/bin/python
for ref in "$A" "$B"; do
  if [ "$ref" = WORKTREE ]; then
    dir="$ROOT"
  else
    dir="$WORK/src-$ref"
    git -C "$ROOT" worktree add -q --detach "$dir" "$ref"
  fi
  out="$WORK/out-$ref"
  (cd "$dir" && $PY -c "from pathlib import Path; from tools import build; build.build_vulkan(Path('$out'))" >/dev/null)
  mkdir -p "$WORK/spv-$ref"
  # Newest copy of each header (the cache can hold older builds too).
  find "$dir/.zig-cache" -name 'spv_*.h' -printf '%T@ %p\n' | sort -n | cut -d' ' -f2- |
    while read -r f; do cp "$f" "$WORK/spv-$ref/"; done
done
echo "headers: $A $(ls $WORK/spv-$A | wc -l), $B $(ls $WORK/spv-$B | wc -l)"
same=0; diff_list=""
for f in $(ls "$WORK/spv-$A"); do
  if [ -f "$WORK/spv-$B/$f" ] && cmp -s "$WORK/spv-$A/$f" "$WORK/spv-$B/$f"; then
    same=$((same+1))
  else
    diff_list="$diff_list $f"
  fi
done
only_b=$(cd "$WORK/spv-$B" && for f in *; do [ -f "$WORK/spv-$A/$f" ] || echo -n " $f"; done)
echo "identical: $same"
echo "differ or missing in $B:${diff_list:- none}"
echo "only in $B:${only_b:- none}"
for ref in "$A" "$B"; do
  [ "$ref" = WORKTREE ] || git -C "$ROOT" worktree remove --force "$WORK/src-$ref"
done
rm -rf "$WORK"
