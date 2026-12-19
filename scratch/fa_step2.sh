#!/usr/bin/env bash
# Applies the second FA patch part, compiles both FA shaders, runs the new
# attention tests plus the default FA and decode tests (d128) on Lavapipe.
cd ~/claude_zone/odana-portable
if [ "$1" != "--no-patch" ]; then python3 scratch/fa_spec_patch2.py || exit 1; fi
bash scratch/spv_try.sh native/vulkan/shaders/attention_fa_f16.comp >/dev/null || echo "fa shader failed"
bash scratch/spv_try.sh native/vulkan/shaders/rel_attention_fa.comp -DKV16 >/dev/null || echo "rel fa shader failed"
~/.local/opt/zig-x86_64-linux-0.17.1/zig build vulkan -Dglslang=/home/aspendos/.local/opt/glslang-16.7.0/bin/glslangValidator 2>&1 | grep -E '\.(cpp|h):[0-9]+:[0-9]+: error' | head -10
bash scratch/mmq_min_run.sh \
  'tests/test_vulkan_inference.py::test_vulkan_flash_attention_rows16_matches_serial' \
  'tests/test_vulkan_inference.py::test_vulkan_small_shared_memory_falls_back_per_kernel' \
  'tests/test_vulkan_inference.py::test_vulkan_flash_attention_matches_serial_kernel[128]' \
  'tests/test_vulkan_inference.py::test_vulkan_long_decode_matches_serial_kernel[128]'
