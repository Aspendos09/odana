"""Decodes the SQTT (thread trace) streams of an .rgp capture on RDNA1/RDNA2
(gfx10 family) into tokens with a time axis (RESEARCH 23.1).

Format (our own implementation; the layouts were read from AMD's MIT-licensed
rocprof-trace-decoder, source/gfx10/gfx10token.{h,cpp}, rocm-systems develop):
- The stream is little-endian and LSB-first: a token's first bit is bit 0 of
  the next unread bit. The token type comes from the low 8 bits through a
  256-entry table built from (pattern, pattern bits); the type fixes the
  token's length in bits.
- Every token carries a time delta at bits [time_begin, time_end); time is
  the running sum of deltas (TIME adds 4 more). TIMESTAMP type 1 adds its
  48-bit field; type 2 is a real-time sample and does not advance time.
- WAVE_START (32 bits): sa bit 7, simd 8-9, wgp 10-12, wid 13-17, count
  25-31. WAVE_END (20 bits): sa 8, simd 9-10, wgp 11-13, wid 15-19.
- REG (64 bits): CS bit 15, regaddr 16-31, regdata 32-63 (userdata writes,
  i.e. the driver's RGP markers, arrive as REG with CS = 1 on gfx10).
- EVENT (24 bits): id 18-23.

Inputs: an .rgp file. Output (CLI): per SQTT chunk, token counts, the time
span in trace units and the most frequent REG addresses. Library: decode(data)
yields (type, time, bits) and waves(...) pairs wave starts and ends.
Usage: .venv/bin/python -I scratch/rgp_sqtt.py FILE.rgp

Extending: gfx11+ streams use other tables (the decoder's gfx11/gfx12
folders); per-dispatch attribution builds on the REG marker stream.
"""

import struct
import sys
from collections import Counter

sys.path.insert(0, "scratch")
from rgp_chunks import chunks  # noqa: E402

# (name, pattern, pattern bits, token bits, time_begin, time_end)
ENCODINGS = [
    ("INST", 0b010, 3, 20, 4, 7),
    ("VALU_INST", 0b011, 3, 12, 3, 6),
    ("IMM_ONE", 0b1101, 4, 12, 4, 7),
    ("IMMEDIATE", 0b00100, 5, 24, 5, 8),
    ("WAVE_READY", 0b10100, 5, 24, 5, 8),
    ("NEW_PC", 0b0100001, 7, 64, 8, 11),
    ("WAVE_START", 0b01100, 5, 32, 5, 7),
    ("WAVE_START_EXT", 0b11100, 5, 48, 5, 7),
    ("WAVE_ALLOC", 0b00101, 5, 20, 5, 8),
    ("WAVE_END", 0b10101, 5, 20, 5, 8),
    ("SHADER_DATA", 0b00110, 5, 52, 5, 8),
    ("SHADER_DATA_SHORT", 0b10110, 5, 28, 5, 8),
    ("UTIL_COUNTER", 0b0110001, 7, 64, 7, 9),
    ("TIME", 0b1000, 4, 8, 4, 8),
    ("NOP", 0b0000, 4, 4, 0, 0),
    ("MISC", 0b1010001, 7, 24, 7, 16),
    ("EVENT", 0b01100001, 8, 24, 8, 11),
    ("EVENT_SYNC", 0b11100001, 8, 32, 8, 11),
    ("REG", 0b1001, 4, 64, 4, 7),
    ("REG_INIT", 0b1110001, 7, 64, 7, 10),
    ("TIMESTAMP", 0b0000001, 7, 64, 16, 64),
    ("HEADER", 0b0010001, 7, 64, 0, 0),
]
UNKNOWN = ("UNKNOWN", 0, 0, 4, 0, 0)
TIME_EXTRA = 4  # TIME tokens add 4 to their delta
TIMESTAMP_RELATIVE, TIMESTAMP_REALTIME = 1, 2
MASK64 = (1 << 64) - 1


def lookup_table():
    """256 entries: low byte -> encoding tuple (longer patterns win)."""
    table = [UNKNOWN] * 256
    for enc in sorted(ENCODINGS, key=lambda e: e[2]):
        _, pattern, plen, *_ = enc
        for b in range(256):
            if b & ((1 << plen) - 1) == pattern:
                table[b] = enc
    return table


TABLE = lookup_table()


def decode(data):
    """Yields (name, time, token bits as int) for every token but NOP."""
    nbits = len(data) * 8
    pos = 0
    now = 0
    padded = data + b"\0" * 16
    while pos + 4 <= nbits:
        byte = pos >> 3
        word = int.from_bytes(padded[byte : byte + 9], "little") >> (pos & 7)
        name, _, _, length, tb, te = TABLE[word & 0xFF]
        bits = word & ((1 << length) - 1) if length < 64 else word & MASK64
        pos += length
        if name == "NOP":
            continue
        if name == "TIMESTAMP":
            kind = (bits >> 14) & 3
            if kind == TIMESTAMP_RELATIVE:
                now += bits >> 16
            yield name, now, bits
            continue
        delta = (bits >> tb) & ((1 << (te - tb)) - 1)
        if name == "TIME":
            delta += TIME_EXTRA
        now += delta
        yield name, now, bits


def field(bits, lo, width):
    return (bits >> lo) & ((1 << width) - 1)


def summary(path):
    for name, _comp, _ver, header, data in chunks(path):
        if name != "SqttData":
            continue
        se = struct.unpack_from("<I", header, 4)[0]
        counts = Counter()
        regs = Counter()
        first = last = None
        for tok, now, bits in decode(data):
            counts[tok] += 1
            if first is None:
                first = now
            last = now
            if tok == "REG":
                regs[(field(bits, 15, 1), field(bits, 16, 16))] += 1
        print(f"SE {se}: {len(data)} bytes, time {first} .. {last} (span {last - first})")
        for tok, n in counts.most_common():
            print(f"  {tok:<18} {n}")
        print("  REG (cs, addr) most common:", [(f"cs{c} 0x{a:04x}", n) for (c, a), n in regs.most_common(12)])


if __name__ == "__main__":
    summary(sys.argv[1])
