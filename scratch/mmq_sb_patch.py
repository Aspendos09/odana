p = 'native/vulkan/shaders/mul_mmq_q4k.comp'
s = open(p).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
rep('#extension GL_EXT_control_flow_attributes : require\n',
    '#extension GL_EXT_control_flow_attributes : require\n#extension GL_KHR_shader_subgroup_basic : require\n')
rep('readonly buffer BufXq { uint Xq[]; };', 'readonly restrict buffer BufXq { uint Xq[]; };')
rep('    LoadB(t_base, kb0);\n', '')
rep('  uint tok0 = (tid / (kBM / kTM)) * kTN;  // first of its 32 tokens\n',
    '  // Wave32 (host asks for it): one wave = one group of kTN tokens, so the\n'
    '  // token index is wave-uniform and B is read with scalar loads.\n'
    '  uint tok0 = gl_SubgroupID * kTN;\n')
rep('''        uint b = (tok0 + c) * kBWords + i * kQ8Words;
        vec2 ds = unpackHalf2x16(shB[b]);
        int bq[8];
        [[unroll]] for (uint g = 0u; g < 8u; ++g) bq[g] = int(shB[b + 1u + g]);''',
'''        uint t = min(t_base + tok0 + c, pc.n - 1u);  // past n: not written
        uint b = (t * nb + kb0 + i) * kQ8Words;
        vec2 ds = unpackHalf2x16(Xq[b]);
        int bq[8];
        [[unroll]] for (uint g = 0u; g < 8u; ++g) bq[g] = int(Xq[b + 1u + g]);''')
open(p, 'w').write(s)
print('ok')
