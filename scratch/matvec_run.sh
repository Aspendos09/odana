#!/usr/bin/env bash
# Applies the last matvec patch part, then runs the minimal Lavapipe checks.
cd ~/claude_zone/odana-portable
python3 scratch/matvec_spec_patch3.py || exit 1
grep -c 'mv}' native/vulkan/vk_pipelines.cpp
grep -c MatvecGroups native/vulkan/vk_ops.cpp
bash scratch/mmq_min_run.sh 'tests/test_vk_quant_types.py::test_vulkan_matvec_rows_per_workgroup' 'tests/test_vulkan_qwen35.py::test_vulkan_fast_tuned_tiles'
