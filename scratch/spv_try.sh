#!/usr/bin/env bash
# Compiles one shader with glslang like build.zig does and prints errors.
# Usage: bash scratch/spv_try.sh SHADER [-DX ...]
cd ~/claude_zone/odana-portable
f=$1; shift
~/.local/opt/glslang-16.7.0/bin/glslangValidator -s -V --target-env vulkan1.1 "$@" -o /tmp/spv_try.spv "$f" && echo "compiled $f $*" && \
  { command -v spirv-dis >/dev/null && spirv-dis /tmp/spv_try.spv | grep -E 'SpecId|LocalSize|WorkgroupSize' | head; true; }
