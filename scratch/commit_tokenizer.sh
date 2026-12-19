#!/bin/bash
# Commits the other session's tokenizer fix by itself (owner's yes, 2026-12-12).
set -e
cd /home/aspendos/claude_zone/odana
[ -z "$(git diff --cached --name-only)" ] || { echo "something is staged"; exit 1; }
git add native/engine/tokenizer.cpp native/engine/tokenizer.h native/engine/unicode_cat.h native/engine/c_api.cpp \
  tests/test_tokenizer.py docs/ARCHITECTURE.md docs/RESEARCH.md docs/PENDING_CHECKS.md
git diff --cached --stat
git commit -q -F - <<'EOF'
Tokenizer: pre-tokenizer from the GGUF (o200k for Inkling 2), ignore_merges

Every model was split with Qwen2's one-digit rule, so Inkling 2 Mini saw and
wrote numbers such as 100 or 200 as single digits. tokenizer.ggml.pre now picks
the rule; letters, marks and symbols come from a Unicode 15.1 category table.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
git log --oneline -2; git status --short --untracked-files=no
