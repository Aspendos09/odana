"""Counts tensors per block of a Qwen3.5 GGUF (header only) and prints the
blocks whose tensor set differs from block 0 / block 3, so a hidden MTP block
or missing tensors show up. usage: python qwen35_v3_blocks.py FILE.gguf"""

import re
import sys
from collections import defaultdict

from gguf import GGUFReader

r = GGUFReader(sys.argv[1])
blocks: dict[int, list[str]] = defaultdict(list)
other = []
for t in r.tensors:
    m = re.match(r"blk\.(\d+)\.(.+)", t.name)
    if m:
        blocks[int(m.group(1))].append(m.group(2))
    else:
        other.append(t.name)
print("non-block:", other)
print("blocks:", len(blocks), "max index:", max(blocks))
for b in sorted(blocks):
    names = sorted(blocks[b])
    if b >= 30 or len(names) not in (12, 14, 15):
        print(b, len(names), names)
print("ffn_gate count:", sum("ffn_gate.weight" in v for v in blocks.values()))
