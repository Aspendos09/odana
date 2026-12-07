"""Groups an odana --profile table into kernel classes (RESEARCH 23): per
class the dispatches, MB per step (stamp bytes), the time those bytes take at
the read ceiling, and how many dispatches move under SMALL_KB each (pure
latency: their time is the fixed dispatch cost, not bandwidth).

Usage: python3 scratch/profile_classes.py PROFILE.txt
"""

import re
import sys
from collections import defaultdict

ROW = re.compile(
    r"^(\S+)\s+(\w+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)\s+([\d.]+)"
)
CEILING_GBS = 366.0  # measured roof_read
SMALL_KB = 512.0  # under this a dispatch is latency-bound (~1.4 us at 366 GB/s)
CLASSES = [
    ("moe experts", ("moe_gate_up", "moe_down")),
    ("dense matvec", ("linear_q8_0", "linear_q6k", "linear_q5k", "linear_q4k", "linear_iq")),
    ("lm_head", ("linear_iq4_xs",)),
    ("f32/bf16 matvec", ("linear_f32", "linear_bf16")),
    ("attention", ("rel_attention", "attention_reduce", "clip_qkv")),
    ("depth_mix", ("depth_mix",)),
    ("norms/quant", ("rms_norm", "norm_pair", "quantize_q8_1", "softcap", "gated")),
    ("routing/conv/other", ("",)),
]


def klass(name):
    for label, prefixes in CLASSES:
        if any(name.startswith(p) for p in prefixes):
            return label
    return CLASSES[-1][0]


def main(path):
    calls, mb, small, us = (defaultdict(float) for _ in range(4))
    for line in open(path, encoding="utf-8-sig", errors="replace"):
        m = ROW.match(line.strip())
        if not m:
            continue
        c = klass(m.group(1))
        n = float(m.group(6))
        bytes_mb = float(m.group(10)) * float(m.group(7)) / 1e3  # GB/s * us = KB; /1e3 MB
        calls[c] += n
        us[c] += float(m.group(7))
        mb[c] += bytes_mb
        if n > 0 and bytes_mb * 1e3 / n < SMALL_KB:
            small[c] += n
    total_mb = sum(mb.values())
    print(f"{'class':<20}{'dispatches':>11}{'small':>7}{'MB/step':>9}{'ms@ceil':>9}{'ms prof':>9}")
    for c in sorted(mb, key=mb.get, reverse=True):
        print(f"{c:<20}{calls[c]:11.0f}{small[c]:7.0f}{mb[c]:9.1f}{mb[c] / CEILING_GBS:9.2f}{us[c] / 1e3:9.2f}")
    print(f"{'total':<20}{sum(calls.values()):11.0f}{sum(small.values()):7.0f}"
          f"{total_mb:9.1f}{total_mb / CEILING_GBS:9.2f}{sum(us.values()) / 1e3:9.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
