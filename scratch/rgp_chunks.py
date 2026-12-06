"""Reads the chunk directory of an .rgp file stored in AMD's RDF container.

Layout found in RGP 2.7 captures (GPUOpen RDF, version 3):
  file header: "AMD_RDF " (8 bytes), version u32, reserved u32,
               index_offset i64, index_size i64;
  index entry (64 bytes): name char[16], compression u32, version u32,
               header_offset i64, header_size i64, data_offset i64,
               data_size i64, uncompressed_size i64.
Usage: .venv/bin/python -I scratch/rgp_chunks.py FILE.rgp  (prints the
directory); import `chunks(path)` for (name, version, header, data) tuples.
"""

import struct
import sys
from collections import Counter

ENTRY = struct.Struct("<16sIIqqqqq")


def chunks(path):
    """Yields (name, compression, version, header bytes, data bytes)."""
    data = open(path, "rb").read()
    assert data[:8] == b"AMD_RDF ", data[:8]
    _ver, _res, index_offset, index_size = struct.unpack_from("<IIqq", data, 8)
    for pos in range(index_offset, index_offset + index_size, ENTRY.size):
        name, comp, ver, hoff, hsize, doff, dsize, _usize = ENTRY.unpack_from(data, pos)
        yield (
            name.rstrip(b"\0").decode(),
            comp,
            ver,
            data[hoff : hoff + hsize],
            data[doff : doff + dsize],
        )


if __name__ == "__main__":
    counts = Counter()
    sizes = Counter()
    for name, comp, ver, header, body in chunks(sys.argv[1]):
        counts[name, ver, comp] += 1
        sizes[name, ver, comp] += len(body)
    for (name, ver, comp), n in sorted(counts.items()):
        print(f"{name:<24} v{ver} comp{comp} x{n:<5} {sizes[name, ver, comp]:>10} bytes")
