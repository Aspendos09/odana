"""Second part of fa_spec_patch.py: KV8 FA entries, per-kernel skip in the
optional groups, the host grid from Tuning::fa_rows (one-off patch)."""


def sub(path, old, new, count=1):
    s = open(path, encoding="utf-8").read()
    assert s.count(old) == count, (path, old[:70], s.count(old))
    open(path, "w", encoding="utf-8").write(s.replace(old, new))


P = "native/vulkan/vk_pipelines.cpp"
sub(P, """        {"attention_fa_kv8", &p_attention_fa_kv8_, kSpvAttentionFaKv8, 4,
         sizeof(AttentionFaPC), wave, kClusterSubgroup},
        {"attention_fa_kv8_d256", &p_attention_fa_kv8_d256_,
         kSpvAttentionFaKv8D256, 4, sizeof(AttentionFaPC), wave, kClusterSubgroup},""",
    """        {"attention_fa_kv8", &p_attention_fa_kv8_, kSpvAttentionFaKv8, 4,
         sizeof(AttentionFaPC), wave, kClusterSubgroup, fa, fa_d128},
        {"attention_fa_kv8_d256", &p_attention_fa_kv8_d256_,
         kSpvAttentionFaKv8D256, 4, sizeof(AttentionFaPC), wave, kClusterSubgroup,
         fa, fa_d256},""")
for group, flag in (("dp4a_specs", "has_int_dot_"), ("f16_specs", "has_fp16_")):
    sub(P, f"""    for (const Spec& s : {group}) {{
      auto pipe = CreateComputePipeline(s.name, s.spv, s.bindings, s.push_bytes,
                                        s.subgroup_size, s.min_subgroup,
                                      s.spec);
      if (!pipe) {{
        {flag} = false;""", f"""    for (const Spec& s : {group}) {{
      if (!fits(s)) continue;  // too large for the device: its fallback runs
      auto pipe = CreateComputePipeline(s.name, s.spv, s.bindings, s.push_bytes,
                                        s.subgroup_size, s.min_subgroup,
                                        s.spec);
      if (!pipe) {{
        {flag} = false;""")

O = "native/vulkan/vk_ops.cpp"
sub(O, "group <= kFaRows && !force_serial", "group <= tuning_.fa_rows && !force_serial")
sub(O, "  const uint32_t bq = kFaRows / group;",
    "  static_assert(kDefaultFaRows == kFaRows);\n  const uint32_t bq = tuning_.fa_rows / group;")
sub(O, "         group > 0 && kFaRows % uint32_t(group) == 0;",
    """         group > 0 && tuning_.fa_rows % uint32_t(group) == 0 &&
         // Left out when its shared memory does not fit the device.
         (shape.head_dim == kFaHeadDim ? p_attention_fa_f16_
                                       : p_attention_fa_f16_d256_)
                 .handle() != VK_NULL_HANDLE;""")
sub(O, "  const uint32_t tokens_per_group = kFaRows / group;",
    "  const uint32_t tokens_per_group = tuning_.fa_rows / group;")
print("ok")
