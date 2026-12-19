#!/bin/bash
# Read-only look before committing: ocak's files, remotes and anything that
# looks like a secret; odana's leftover changes.
cd /home/aspendos/claude_zone/ocak
echo "== ocak"; git status --short | head -40; git branch --show-current; git remote -v; git log --oneline 2>&1 | head -3; cat .gitignore; git config user.name; git config user.email
echo "-- possible secrets"
grep -nIE "(sk-[A-Za-z0-9]{16,}|ghp_|hf_[A-Za-z0-9]{10,}|AKIA|BEGIN [A-Z ]*PRIVATE KEY|password *[:=] *['\"][^'\"]|secret_key: *\"?[0-9a-f]{16,}|token *[:=] *['\"][A-Za-z0-9]{12,})" -r . --exclude-dir=.git --exclude-dir=.pytest_cache --exclude-dir=__pycache__ | cut -c1-170
echo "-- personal data"; grep -nIoE "[A-Za-z0-9._%+-]+@(gmail|hotmail|outlook)[A-Za-z0-9.]+|\+?90 ?5[0-9]{2}[ 0-9]{7,}" -r . --exclude-dir=.git | head
echo "-- svg files mentioned?"; grep -n "gemini-svg" *.md *.html *.sh | head -3; head -c 200 gemini-svg.svg; echo; cmp gemini-svg.svg gemini-svg-2.svg && echo same
cd /home/aspendos/claude_zone/odana
echo "== odana"; git status --short --untracked-files=no; git log --oneline -4; git status -sb | head -1
echo "scratch tracked: $(git ls-files scratch | wc -l), untracked: $(git ls-files --others --exclude-standard scratch | wc -l)"
echo "-- untracked scripts that committed docs mention"
git ls-files --others --exclude-standard scratch | while read -r f; do b=$(basename "$f"); grep -rlF "$b" docs >/dev/null && echo "$f"; done
