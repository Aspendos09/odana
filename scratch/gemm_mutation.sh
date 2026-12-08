#!/usr/bin/env bash
# Mutation check for the FP16 GEMM tile variants: with the host grid forced
# back to a 64 tile, the tile32 case must FAIL (proves the variant runs on
# Lavapipe). Restores vk_ops.cpp afterwards.
cd ~/claude_zone/odana-portable
cp native/vulkan/vk_ops.cpp /tmp/vk_ops.cpp.keep
sed -i 's/const int64_t tile = (f32_gemm || f16) ? int64_t(tuning_.gemm_tile)/const int64_t tile = (f32_gemm || f16) ? kBf16GemmTile/' native/vulkan/vk_ops.cpp
grep -c 'f16) ? kBf16GemmTile' native/vulkan/vk_ops.cpp
ODANA_TEST_DEVICE=lavapipe ODANA_VK_FORCE_FP16=1 timeout 900 ~/claude_zone/odana/.venv/bin/python -m pytest -q -p no:cacheprovider 'tests/test_vk_f16_gemm.py::test_fast_gemm_tile_variants[bf16-tile32]' 2>&1 | grep -E 'passed|failed' | tail -1
cp /tmp/vk_ops.cpp.keep native/vulkan/vk_ops.cpp
git diff --stat native/vulkan/vk_ops.cpp
