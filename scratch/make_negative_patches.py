# Regenerates experiments/negative/*.patch: each abandoned experiment applied
# to a clean worktree of BASE and saved as a git diff (docs/NEGATIVE_RESULTS.md).
# usage (repo root): python3 scratch/make_negative_patches.py
import os, re, shutil, subprocess, sys

REPO = os.getcwd()
BASE = '71fee10'
WT = '/tmp/odana_neg_wt'
OUT = os.path.join(REPO, 'experiments/negative')
S = os.path.join(REPO, 'scratch')


def sh(*a, **k):
    return subprocess.run(a, cwd=WT, check=True, capture_output=True, text=True, **k)


def script(name, may_fail=False):
    # may_fail: the script stopped half-way in its own session too (it writes
    # each file as it goes); the next script of the chain finished the job.
    def run():
        r = subprocess.run([sys.executable, os.path.join(S, name + '.py')], cwd=WT,
                           capture_output=True, text=True)
        if r.returncode and not may_fail:
            raise RuntimeError(name + ': ' + r.stderr.strip().splitlines()[-1])
    return run


def copy(src, dst):
    def run():
        shutil.copy(os.path.join(S, src), os.path.join(WT, dst))
    return run


def edit(path, old, new, count=1):
    def run():
        p = os.path.join(WT, path)
        s = open(p).read()
        assert s.count(old) == count, (path, old)
        open(p, 'w').write(s.replace(old, new))
    return run


def q6k_global_b():
    p = os.path.join(WT, 'native/vulkan/shaders/mul_mmq_q6k.comp')
    s = open(p).read()
    s = s.replace('readonly buffer BufXq { uint Xq[]; };', 'readonly restrict buffer BufXq { uint Xq[]; };')
    s = s.replace('    LoadB(t_base, kb0);\n', '')
    s = s.replace('        uint b = (tok0 + c) * kBWords + i * kQ8Words;\n',
                  '        uint t = min(t_base + tok0 + c, pc.n - 1u);  // past n: not written\n'
                  '        uint b = (t * nb + kb0 + i) * kQ8Words;\n')
    s = s.replace('shB[b]', 'Xq[b]').replace('int(shB[b + 1u + g])', 'int(Xq[b + 1u + g])')
    s = re.sub(r'// Copies the Q8_1 blocks kb0\.\.kb0\+3.*?\n}\n\n', '', s, flags=re.S)
    s = re.sub(r'shared uint shB\[[^\n]*\n', '', s)
    assert 'shB' not in s
    open(p, 'w').write(s)


def fix_spec_arrays():
    # The original sessions bumped std::array<Spec, N> sizes by hand after the
    # scripts; recount the entries of every such table.
    p = os.path.join(WT, 'native/vulkan/vk_backend.cpp')
    s = open(p).read()

    def recount(m):
        n = len(re.findall(r'^\s*\{"[a-z0-9_]+", &p_', m.group(3), flags=re.M))
        return m.group(1) + str(n) + m.group(2) + m.group(3)
    s = re.sub(r'(std::array<Spec, )\d+(> \w+ = \{\{)(.*?\n\s*\}\};)', recount, s,
               flags=re.S)
    open(p, 'w').write(s)


def wave_extension():
    # Added by hand in the original session (sed "1a ...").
    p = os.path.join(WT, 'native/vulkan/shaders/gated_delta_net_wave.comp')
    lines = open(p).read().split('\n')
    lines.insert(1, '#extension GL_EXT_control_flow_attributes : require')
    open(p, 'w').write('\n'.join(lines))


def gdnn_rename():
    # Renamed by hand in the original session: the epilogue's s_q/s_y clash
    # with the kernel's own shared arrays.
    p = os.path.join(WT, 'native/vulkan/shaders/gated_delta_net.comp')
    lines = open(p).read().split('\n')
    a = [i for i, l in enumerate(lines) if l == '#ifdef NORM_EPILOGUE'][2]
    b = [i for i, l in enumerate(lines) if l.startswith('void NormEpilogue')][0]
    for i in range(a, b + 1):
        lines[i] = lines[i].replace('s_q[', 's_q8[').replace('s_y[', 's_y8[')
    open(p, 'w').write('\n'.join(lines))


ROLLED = edit('native/vulkan/shaders/mul_mmq_q6k.comp',
              '    [[dont_unroll]] for (uint i = 0u; i < kBkStep; ++i) {',
              '    uint steps = min(kBkStep, nb - kb0);  // not a constant: no unroll\n'
              '    [[dont_unroll]] for (uint i = 0u; i < steps; ++i) {')

EXPERIMENTS = {
    'conv_epilogue': [script('conv_patch'), script('conv_patch2', may_fail=True), script('conv_patch3'), script('conv_patch4')],
    'gate_up_fused_mmq': [script('gateup_mmq_patch'), script('gateup_test_patch')],
    'delta_net_chunked': [copy('gated_delta_net_chunk.comp.experiment', 'native/vulkan/shaders/gated_delta_net_chunk.comp'),
                          script('gdn_chunk_patch'), script('gdn_chunk_test_patch')],
    'delta_net_prefetch': [script('gdn_prefetch_patch')],
    'delta_net_one_wave': [copy('gated_delta_net_wave.comp.experiment', 'native/vulkan/shaders/gated_delta_net_wave.comp'),
                           wave_extension, script('gdn_wave_patch'), script('gdn_wave_test_patch')],
    'delta_net_norm_fused': [script('gdnn_patch'), script('gdnn_patch2'), script('gdnn_test_patch'), gdnn_rename,
                             edit('native/vulkan/vk_backend.cpp', 'kMaxBindings = 8', 'kMaxBindings = 12')],
    'residual_rms_norm_fused': [copy('norm_q8_epilogue.glsl.experiment', 'native/vulkan/shaders/norm_q8_epilogue.glsl'),
                                script('norm_test_patch'), script('norm_patch'), script('norm_patch2')],
    'mmq_b_lds_aligned': [script('q4_lds_patch')],
    'mmq_register_prefetch': [script('q4_prefetch_patch')],
    'matvec_split_k': [script('splitk_patch')],
    'mmq_q6k_global_b': [q6k_global_b],
    'mmq_q6k_rolled_loop': [ROLLED],
    'mmq_q6k_rolled_global_b': [ROLLED, q6k_global_b],
}

subprocess.run(['git', 'worktree', 'remove', '--force', WT], cwd=REPO, capture_output=True)
subprocess.run(['git', 'worktree', 'add', '--detach', WT, BASE], cwd=REPO, check=True, capture_output=True)
os.makedirs(OUT, exist_ok=True)
for name, steps in EXPERIMENTS.items():
    sh('git', 'checkout', '-q', '.')
    sh('git', 'clean', '-qfd')
    try:
        for st in steps:
            st()
        fix_spec_arrays()
    except Exception as e:
        print(f'FAIL {name}: {e}'[:200])
        continue
    sh('git', 'add', '-A')
    diff = sh('git', 'diff', '--cached', '--binary').stdout
    sh('git', 'reset', '-q')
    open(os.path.join(OUT, name + '.patch'), 'w').write(diff)
    print(f'ok   {name}: {diff.count(chr(10))} lines')
subprocess.run(['git', 'worktree', 'remove', '--force', WT], cwd=REPO, capture_output=True)
