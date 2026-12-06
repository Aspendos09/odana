"""Lists the derived SPM counters an .rgp capture holds (index, name, mean,
total) so profiles can use more than the cache counters rgp_analyze.py
prints (RESEARCH 19).

Usage: .venv/bin/python -I scratch/rgp_counters.py FILE.rgp

Extending: per-kernel windows need dispatch timing (SQTT), not decoded here.
"""

import struct
import sys

sys.path.insert(0, "scratch")
from rgp_chunks import chunks  # noqa: E402


def main(path):
    n = None
    rows = []
    for name, _c, _v, hdr, body in chunks(path):
        if name == "SpmSession":
            n = len(body) // 8
        elif name == "DerivedSpmCtr":
            _, idx, dtype, unit, nlen, dlen = struct.unpack("<6I", hdr)
            label = body[len(body) - nlen - dlen : len(body) - dlen].decode(errors="replace")
            desc = body[len(body) - dlen :].decode(errors="replace").strip("\0")
            rows.append((idx, dtype, unit, label, desc, body))
    for idx, dtype, unit, label, desc, body in sorted(rows):
        vals = struct.unpack_from(f"<{n}d", body, 0)
        print(f"{idx:3d} unit={unit} {label:<32} mean={sum(vals) / n:12.4g}  {desc[:70]}")


if __name__ == "__main__":
    main(sys.argv[1])
