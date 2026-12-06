#!/bin/bash
# Injects one bug at a time into the CPU DeltaNet and checks that
# tests/test_qwen35.py fails; always restores the file.
set -u
cd ~/claude_zone/odana
f=core/backend/cpu_backend.cpp
cp "$f" /tmp/cpu_backup.cpp
trap 'cp /tmp/cpu_backup.cpp "$f"' EXIT
run() {
  echo "== $1"
  timeout 600 .venv/bin/python -m pytest tests/test_qwen35.py -q -p no:cacheprovider -k "oracle or steps" 2>&1 | grep -E "passed|failed|relative error" | head -4
  cp /tmp/cpu_backup.cpp "$f"
}
sed -i 's|const uint64_t kh = uint64_t(h % shape.k_heads) \* k_dim;|const uint64_t kh = uint64_t(h / (shape.v_heads / shape.k_heads)) * k_dim;|' "$f"; run "grouped head mapping"
sed -i 's|out\[j\] = sum \* scale;|out[j] = sum * scale * 2.0f;|' "$f"; grep -c "scale \* 2.0f" "$f"; run "doubled output scale (RMSNorm follows: expected invisible)"
sed -i 's|window\[uint64_t((r + j) \* channels + c)\]|window[uint64_t((r + taps - 1 - j) * channels + c)]|' "$f"; run "reversed conv taps"
sed -i 's|dst\[uint64_t(c)\] = window\[uint64_t((n + t) \* channels + c)\];|dst[uint64_t(c)] = 0;|' "$f"; run "conv state not kept"
