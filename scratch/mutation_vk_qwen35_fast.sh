#!/bin/bash
# Injects one bug at a time into the --fast Q5_K kernels and checks that the
# --fast test of tests/test_vulkan_qwen35.py fails; always restores the files.
set -u
cd ~/claude_zone/odana
S=native/vulkan/shaders
for f in linear_q5k_dp4a mul_mmq_q5k; do cp $S/$f.comp /tmp/$f.comp.bak; done
restore() { for f in linear_q5k_dp4a mul_mmq_q5k; do cp /tmp/$f.comp.bak $S/$f.comp; done; }
trap restore EXIT
run() {
  echo "== $1"
  timeout 600 .venv/bin/python -m pytest tests/test_vulkan_qwen35.py -q -p no:cacheprovider -k fast 2>&1 | grep -E "passed|failed" | head -2
  restore
}
sed -i 's#(((qhw >> j_lo) \& 0x01010101u) << 4u)#0u#' $S/linear_q5k_dp4a.comp; grep -c "| 0u;" $S/linear_q5k_dp4a.comp; run "dp4a: fifth bit of low quants dropped"
sed -i 's#(((h >> j) \& 0x01010101u) << 4u)#0u#' $S/mul_mmq_q5k.comp; grep -c "| 0u;" $S/mul_mmq_q5k.comp; run "mmq: fifth bit dropped"
