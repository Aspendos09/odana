#!/usr/bin/env bash
# Lists, per shader, the lines that depend on the subgroup size: shared
# arrays, gl_SubgroupID / gl_NumSubgroups / gl_SubgroupSize, clustered ops.
cd "$(dirname "$0")/../native/vulkan/shaders"
for f in $(grep -l 'gl_SubgroupID\|gl_NumSubgroups\|gl_SubgroupSize\|subgroupClustered' *.comp); do
  echo "== $f"
  grep -n 'shared .*\[\|gl_SubgroupID\|gl_NumSubgroups\|gl_SubgroupSize\|kWaves\|kSubgroups\|subgroupClustered' "$f" | head -8
done
