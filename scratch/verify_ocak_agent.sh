#!/bin/bash
# Real end-to-end check of ocak/setup_opencode.sh + ocak/agent_review.sh in an
# isolated HOME (the owner's own ~/.config/opencode is not touched).
# The Pi is off, so the review uses the "pc" provider (direct llama-swap).
set -u
export HOME=/tmp/ocak_verify_home
rm -rf "$HOME" /tmp/ocak_verify_repo; mkdir -p "$HOME"
echo "== setup_opencode.sh"
bash /home/aspendos/claude_zone/ocak/setup_opencode.sh || { echo "SETUP FAILED"; exit 1; }
"$HOME/.opencode/bin/opencode" models --standalone 2>&1 | head -10

# Tiny repo with one planted bug (off-by-one drops the last item).
R=/tmp/ocak_verify_repo; mkdir -p $R
cat > $R/stats.py <<'EOF'
"""Small statistics helpers."""


def mean(values):
    """Return the arithmetic mean of a non-empty list."""
    total = 0
    for i in range(len(values) - 1):
        total += values[i]
    return total / len(values)


def clamp(x, lo, hi):
    """Clamp x into [lo, hi]."""
    return max(lo, min(x, hi))
EOF
git -C $R init -q && git -C $R add -A && git -C $R -c user.name=v -c user.email=v@v commit -qm base
echo "== agent_review.sh"
time MODEL=pc/inkling-2-mini MIN_FILE_S=900 MERGE_S=900 bash /home/aspendos/claude_zone/ocak/agent_review.sh $R
echo "== progress"; cat $R/.review/progress.txt
echo "== NOTES"; cat $R/.review/NOTES.md
echo "== ANSWER"; cat $R/.review/ANSWER.md 2>/dev/null || echo "(no ANSWER.md)"
git -C $R status --short
echo VERIFY_DONE
