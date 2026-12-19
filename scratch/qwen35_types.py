"""Counts ggml types per tensor role (name without the block number) in a GGUF."""
import re, sys
from collections import Counter
from gguf import GGUFReader
c = Counter()
for t in GGUFReader(sys.argv[1]).tensors:
    c[(re.sub(r"blk\.\d+\.", "", t.name), t.tensor_type.name)] += 1
for (role, ty), n in sorted(c.items()):
    print(f"{role:32s} {ty:6s} {n}")
