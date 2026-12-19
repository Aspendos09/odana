# Experiment: Q4_K MMQ with rolled inner loop and TN tokens per thread.
# usage: exp_tn.py TN ROLLED(0/1)
import sys, subprocess
tn, rolled = int(sys.argv[1]), sys.argv[2] == '1'
p = 'native/vulkan/shaders/mul_mmq_q4k.comp'
s = subprocess.run(['git', 'show', 'HEAD:' + p], capture_output=True, text=True).stdout
cur = open(p).read()
s = cur
s = s.replace('const uint kTN = 8u; ', f'const uint kTN = {tn}u; ')
if rolled:
    s = s.replace('    [[dont_unroll]] for (uint i = 0u; i < kBkStep; ++i) {',
                  '    uint steps = min(kBkStep, nb - kb0);\n    [[dont_unroll]] for (uint i = 0u; i < steps; ++i) {')
open('/tmp/mmq_q4k_exp.comp', 'w').write(s)
h = 'native/vulkan/vk_backend.cpp'
c = open(h).read()
c = c.replace('  const uint32_t token_tile = mmq ? kMmqTokenTile : kMulMmTile;',
              f'  const uint32_t token_tile = mmq ? (w.type == kGgmlQ4K ? {tn * 4}u : kMmqTokenTile) : kMulMmTile;')
open('/tmp/vk_backend_exp.cpp', 'w').write(c)
