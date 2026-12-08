#!/usr/bin/env bash
# Mutation check for the MMQ tile values: with the host grid forced back to
# the default 128 x 32 tile, the small and wide cases must FAIL (proves the
# specialization constants reach the shader on Lavapipe). Restores vk_ops.cpp.
cd ~/claude_zone/odana-portable
cp native/vulkan/vk_ops.cpp /tmp/vk_ops.cpp.keep
sed -i 's/const uint32_t row_tile = mmq ? mmq_tile.threads : kMulMmTile;/const uint32_t row_tile = mmq ? kMmqRowTile : kMulMmTile;/; s/const uint32_t token_tile = mmq ? MmqTokenTile(mmq_tile) : kMulMmTile;/const uint32_t token_tile = mmq ? kMmqTokenTile : kMulMmTile;/' native/vulkan/vk_ops.cpp
grep -c 'mmq ? kMmq' native/vulkan/vk_ops.cpp
sed -i 's/  const MmqSpec mmq_tile = MmqSpecOf(tuning_);/  [[maybe_unused]] const MmqSpec mmq_tile = MmqSpecOf(tuning_);/' native/vulkan/vk_ops.cpp
for c in small wide; do
  ODANA_TEST_DEVICE=lavapipe timeout 1500 ~/claude_zone/odana/.venv/bin/python -m pytest -q -p no:cacheprovider "tests/test_vk_q8_0_mmq.py::test_vulkan_q8_0_mmq_tile_values[$c]" 2>&1 | grep -E 'passed|failed' | tail -1
done
cp /tmp/vk_ops.cpp.keep native/vulkan/vk_ops.cpp
git diff --stat native/vulkan/vk_ops.cpp | tail -1
