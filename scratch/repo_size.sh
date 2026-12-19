#!/bin/bash
# Source files of a git repo by size, with a rough token total (4 bytes/token).
# Usage: repo_size.sh REPO
cd "$1" || exit 1
git ls-files | grep -E '\.(py|js|sh|html|ps1|cpp|h|css)$' | while read -r f; do
  [ -f "$f" ] && printf '%s %s %s\n' "$(wc -c < "$f")" "$(wc -l < "$f")" "$f"
done | sort -n | awk '{b+=$1; l+=$2; n++; print} END {printf "files %d lines %d tokens ~%d\n", n, l, b/4}'
