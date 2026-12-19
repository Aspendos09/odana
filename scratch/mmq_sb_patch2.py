import re
for f in ['q4k', 'q5k', 'q6k']:
    p = f'native/vulkan/shaders/mul_mmq_{f}.comp'
    s = open(p).read()
    if 'GL_KHR_shader_subgroup_basic' not in s:
        s = s.replace('#extension GL_EXT_control_flow_attributes : require\n',
                      '#extension GL_EXT_control_flow_attributes : require\n#extension GL_KHR_shader_subgroup_basic : require\n')
    s = s.replace('readonly buffer BufXq { uint Xq[]; };', 'readonly restrict buffer BufXq { uint Xq[]; };')
    s = s.replace('    LoadB(t_base, kb0);\n', '')
    s = re.sub(r'  uint tok0 = \(tid / \(kBM / kTM\)\) \* kTN;[^\n]*\n',
               '  // Wave32 (the host asks for it): a wave is one group of kTN tokens, so\n'
               '  // each B word is the same for the whole wave (a broadcast load).\n'
               '  uint tok0 = gl_SubgroupID * kTN;\n', s)
    s = s.replace('''        uint b = (tok0 + c) * kBWords + i * kQ8Words;
''', '''        uint t = min(t_base + tok0 + c, pc.n - 1u);  // past n: not written
        uint b = (t * nb + kb0 + i) * kQ8Words;
''')
    s = re.sub(r'shB\[b\]', 'Xq[b]', s)
    s = s.replace('int(shB[b + 1u + g])', 'int(Xq[b + 1u + g])')
    # drop LoadB and shB
    s = re.sub(r'// Copies the Q8_1 blocks kb0\.\.kb0\+3.*?\n}\n\n', '', s, flags=re.S)
    s = re.sub(r'shared uint shB\[[^\n]*\n', '', s)
    assert 'shB' not in s and 'LoadB' not in s, f
    open(p, 'w').write(s)
print('ok')
