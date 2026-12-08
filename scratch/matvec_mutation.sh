#!/usr/bin/env bash
# Mutation check for Tuning::matvec_rows: with MatvecGroups forced back to
# the old 4-row grid, the rows1 case must FAIL (proves the specialization
# constant reaches the shaders on Lavapipe). Restores the header afterwards,
# then runs the default fast-path test as a regression check.
cd ~/claude_zone/odana-portable
H=native/vulkan/vk_device_profile.h
cp $H /tmp/vk_device_profile.h.keep
sed -i 's|  return (rows + per_group - 1) / per_group;|  return (rows + 3) / 4 + 0 * per_group;|' $H
grep -c 'return (rows + 3) / 4 + 0 \* per_group;' $H
sed -i 's|static_assert(MatvecGroups(10, 4) == (10 + 3) / 4 \&\& MatvecGroups(10, 1) == 10);|// mutated|' native/vulkan/vk_device_profile.cpp
ODANA_TEST_DEVICE=lavapipe timeout 1500 ~/claude_zone/odana/.venv/bin/python -m pytest -q -p no:cacheprovider 'tests/test_vk_quant_types.py::test_vulkan_matvec_rows_per_workgroup[rows1]' 2>&1 | grep -E 'passed|failed' | tail -1
cp /tmp/vk_device_profile.h.keep $H
sed -i 's|^// mutated$|static_assert(MatvecGroups(10, 4) == (10 + 3) / 4 \&\& MatvecGroups(10, 1) == 10);|' native/vulkan/vk_device_profile.cpp
grep -c 'MatvecGroups(10, 4)' native/vulkan/vk_device_profile.cpp
ODANA_TEST_DEVICE=lavapipe timeout 1500 ~/claude_zone/odana/.venv/bin/python -m pytest -q -p no:cacheprovider 'tests/test_vulkan_qwen35.py::test_vulkan_fast_runs_mmq_and_matches_q8_oracle' 2>&1 | grep -E 'passed|failed' | tail -1
