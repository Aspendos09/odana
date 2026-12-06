#!/bin/bash
# Ablation builds of rel_attention_dec.comp for the attention harness
# (RESEARCH 21): each variant removes one part of the kernel so its time
# shows in the per-call profile. Timing only: the outputs are wrong.
# Writes /mnt/e/odana_tmp/harness/kc_abl_<name>.exe; restores the shader.
set -e
cd ~/claude_zone/odana
f=native/vulkan/shaders/rel_attention_dec.comp
cp $f /tmp/rel_dec.bak
trap 'cp /tmp/rel_dec.bak $f' EXIT
build() {
  out=$(mktemp -d)
  PYTHONPATH=. .venv/bin/python -c "from pathlib import Path; from tools import build; build.build_vulkan_win(Path('$out'))" >/dev/null
  cp $out/odana_kernel_check.exe /mnt/e/odana_tmp/harness/kc_abl_$1.exe
  rm -rf $out
  echo "built $1"
}
apply() {  # $1 name, $2 python edit expression on s
  cp /tmp/rel_dec.bak $f
  python3 - "$2" <<'EOF'
import sys
p = "native/vulkan/shaders/rel_attention_dec.comp"
s = open(p).read()
exec(sys.argv[1])
open(p, "w").write(s)
EOF
  cmp -s $f /tmp/rel_dec.bak && { echo "NOT APPLIED $1"; exit 1; }
  build $1
}
# No relative-bias load in pass 1 (the first match is the KV8 branch).
apply nobias 's = s.replace("bias[rr] = d < pc.extent ? RelBias4[d * (kNRel / 4u) + lane] : vec4(0.0);", "bias[rr] = vec4(float(d));", 1)'
# No K loads in pass 1 (KV8): values from the block index.
apply nokload 's = s.replace("sc[rr] = uintBitsToFloat(K128[b_base][lane]);", "sc[rr] = float(b_base);", 1).replace("k0[rr] = K128[b_base + 1u + 2u * lane];", "k0[rr] = uvec4(b_base);", 1).replace("k1[rr] = K128[b_base + 2u + 2u * lane];", "k1[rr] = uvec4(b_base + 1u);", 1)'
