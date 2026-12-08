#!/usr/bin/env bash
# Mutation checks: (1) FlashAttention host grid forced back to kFaRows (32)
# must fail the fa_rows=16 test; (2) the per-kernel shared-memory fit forced
# to "always fits" must fail the 16 KB fallback test (Lavapipe's real 32 KB
# then builds attention_fa_f16, and the test sees it run). Restores the files.
cd ~/claude_zone/odana-portable
O=native/vulkan/vk_ops.cpp
P=native/vulkan/vk_pipelines.cpp
cp $O /tmp/vk_ops.cpp.keep
cp $P /tmp/vk_pipelines.cpp.keep
sed -i 's|  const uint32_t tokens_per_group = tuning_.fa_rows / group;|  const uint32_t tokens_per_group = kFaRows / group;|' $O
grep -c 'tokens_per_group = kFaRows / group' $O
ODANA_TEST_DEVICE=lavapipe timeout 1500 ~/claude_zone/odana/.venv/bin/python -m pytest -q -p no:cacheprovider 'tests/test_vulkan_inference.py::test_vulkan_flash_attention_rows16_matches_serial' 2>&1 | grep -E 'passed|failed' | tail -1
cp /tmp/vk_ops.cpp.keep $O
sed -i 's|    return s.shared_bytes == 0 \|\| facts_.max_shared_bytes == 0 \|\||    return true \|\| s.shared_bytes == 0 \|\| facts_.max_shared_bytes == 0 \|\||' $P
grep -c 'return true || s.shared_bytes' $P
ODANA_TEST_DEVICE=lavapipe timeout 1500 ~/claude_zone/odana/.venv/bin/python -m pytest -q -p no:cacheprovider 'tests/test_vulkan_inference.py::test_vulkan_small_shared_memory_falls_back_per_kernel' 2>&1 | grep -E 'passed|failed|assert .* not in' | tail -2
cp /tmp/vk_pipelines.cpp.keep $P
git diff --stat $O $P | tail -1
