#!/usr/bin/env bash
# Applies the mul_mm_q* patch, shows compile errors if any, runs the minimal
# Lavapipe set (small tile on every kernel, plus the default FP16 model test).
cd ~/claude_zone/odana-portable
if [ "$1" != "--no-patch" ]; then python3 scratch/mulmm_spec_patch.py || exit 1; fi
for f in mul_mm_q4k mul_mm_q5k mul_mm_q6k mul_mm_q4k_f16 mul_mm_q6k_f16; do
  bash scratch/spv_try.sh native/vulkan/shaders/$f.comp >/dev/null || echo "shader $f failed"
done
~/.local/opt/zig-x86_64-linux-0.17.1/zig build vulkan -Dglslang=/home/aspendos/.local/opt/glslang-16.7.0/bin/glslangValidator 2>&1 | grep -E 'error:' | grep -v vulkan_core | head -10
bash scratch/mmq_min_run.sh 'tests/test_vk_mul_mm_tiles.py' 'tests/test_vulkan_inference.py::test_vulkan_fp16_gemm_prompt_stays_close_to_cpu'
