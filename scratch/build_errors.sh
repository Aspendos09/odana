#!/usr/bin/env bash
# Builds the Vulkan targets and prints only compiler errors.
cd ~/claude_zone/odana-portable
~/.local/opt/zig-x86_64-linux-0.17.1/zig build vulkan -Dglslang=/home/aspendos/.local/opt/glslang-16.7.0/bin/glslangValidator 2>&1 | grep -E 'error|ERROR' -A3 | head -40
