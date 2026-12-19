#!/usr/bin/env bash
# Applies the first FA patch part and shows the spots the second part edits.
cd ~/claude_zone/odana-portable
python3 scratch/fa_spec_patch.py || exit 1
grep -n -A2 '{"attention_fa_kv8' native/vulkan/vk_pipelines.cpp
grep -n -B1 -A8 'for (const Spec& s : dp4a_specs)' native/vulkan/vk_pipelines.cpp
grep -n -B1 -A8 'for (const Spec& s : f16_specs)' native/vulkan/vk_pipelines.cpp
grep -n 'kFaRows' native/vulkan/vk_ops.cpp
