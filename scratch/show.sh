#!/usr/bin/env bash
# Small read-only helper for this session: switches the worktree to the
# portability branch and prints the element-wise shader setup.
cd ~/claude_zone/odana-portable
git switch -q portable-tuning
git log --oneline -1
sed -n 1,20p native/vulkan/shaders/bias_gelu.comp
grep -n 'kThreads' native/vulkan/shaders/bias_gelu.comp
grep -n 'bias_gelu' build.zig
sed -n 370,395p build.zig
