#!/bin/bash
# Injects one bug at a time into the Vulkan Qwen3.5 shaders and checks that
# tests/test_vulkan_qwen35.py fails; always restores the files.
set -u
cd ~/claude_zone/odana
S=native/vulkan/shaders
for f in gated_delta_net causal_conv_silu head_norm_rope linear_q5k; do cp $S/$f.comp /tmp/$f.comp.bak; done
restore() { for f in gated_delta_net causal_conv_silu head_norm_rope linear_q5k; do cp /tmp/$f.comp.bak $S/$f.comp; done; }
trap restore EXIT
run() {
  echo "== $1"
  ODANA_VK_DEVICE=cpu timeout 600 .venv/bin/python -m pytest tests/test_vulkan_qwen35.py -q -p no:cacheprovider -k oracle 2>&1 | grep -E "passed|failed|relative errors" | head -3
  restore
}
sed -i 's|uint kh = h % pc.k_heads;|uint kh = h / (pc.v_heads / pc.k_heads);|' $S/gated_delta_net.comp; run "grouped head mapping"
sed -i 's|sum += K\[c \* pc.taps + j\] \* window\[j\];|sum += K[c * pc.taps + j] * window[pc.taps - 1u - j];|' $S/causal_conv_silu.comp; run "reversed conv taps"
sed -i 's|uint half_rot = pc.rope_dims >> 1u;|uint half_rot = pc.head_dim >> 1u;|' $S/head_norm_rope.comp; run "full instead of partial rope"
sed -i 's|(((qhw >> bit) \& 1u) << 4u)|0u|' $S/linear_q5k.comp; run "q5k: first high bit dropped"
