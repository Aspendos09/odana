#!/bin/bash
# Fetches OpenCode 2's installer for reading (not run here) and shows what it
# downloads and changes.
set -u
mkdir -p /tmp/opencode_dl
curl -fsSL -m 30 https://opencode.ai/v2/install -o /tmp/opencode_dl/install_v2.sh
echo "== v2 installer: $(wc -l < /tmp/opencode_dl/install_v2.sh) lines"
grep -n -E "https?://|INSTALL_DIR=|sudo|\.bashrc|eval |rm -rf|chmod|mv " /tmp/opencode_dl/install_v2.sh | head -40
