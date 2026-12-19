#!/usr/bin/env bash
# Prints the tile constants of every MMQ shader and where the host uses the
# MMQ tile sizes (read-only).
cd ~/claude_zone/odana-portable
for f in native/vulkan/shaders/mul_mmq_*.comp; do
  echo "== $f"
  grep -n 'const uint kT[MN]\b\|const uint kBM\|const uint kBN\|const uint kThreads\|local_size\|kRowStride =' "$f"
done
grep -n 'kMmqRowTile\|kMmqTokenTile' native/vulkan/*.cpp native/vulkan/*.h
