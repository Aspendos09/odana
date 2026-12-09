#!/usr/bin/env bash
# Mutation check for Tuning::mulmm_tile: with the host grid forced back to
# kMulMmTile (64), the 16-tile cases must FAIL (proves the specialization
# constants reach mul_mm_q* on Lavapipe). Restores vk_ops.cpp afterwards.
cd ~/claude_zone/odana-portable
O=native/vulkan/vk_ops.cpp
cp $O /tmp/vk_ops.cpp.keep
sed -i 's/? mmq_tile.threads : tuning_.mulmm_tile;/? mmq_tile.threads : kMulMmTile;/; s/? MmqTokenTile(mmq_tile) : tuning_.mulmm_tile;/? MmqTokenTile(mmq_tile) : kMulMmTile;/' $O
grep -c ': kMulMmTile;' $O
for c in q4k-exact q6k-fp16; do
  ODANA_TEST_DEVICE=lavapipe timeout 1500 ~/claude_zone/odana/.venv/bin/python -m pytest -q -p no:cacheprovider "tests/test_vk_mul_mm_tiles.py::test_vulkan_mul_mm_small_tile[$c]" 2>&1 | grep -E 'passed|failed' | tail -1
done
cp /tmp/vk_ops.cpp.keep $O
grep -c ': tuning_.mulmm_tile;' $O
