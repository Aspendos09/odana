"""Sums an odana --profile table by kernel name: calls per step, us per step,
share, and the mean us per call (RESEARCH 20/21). Small per-call times point
at dispatch overhead, not at bandwidth.

Also the ideal time per kernel (its bytes at the measured read ceiling plus
the measured fixed cost per dispatch) and the excess over it, largest first.

Usage: python3 scratch/profile_summary.py PROFILE.txt
"""

import re
import sys
from collections import defaultdict

ROW = re.compile(
    r"^(\S+)\s+(\w+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)\s+([\d.]+)"
)
CEILING_GBS = 366.0  # measured roof_read (ARCHITECTURE 5.3.3)
DISPATCH_US = 1.02  # measured roof_dispatch: tiny dispatch + barrier


def main(path):
    calls, us, ideal = defaultdict(float), defaultdict(float), defaultdict(float)
    total_calls = 0.0
    for line in open(path, encoding="utf-8-sig", errors="replace"):
        m = ROW.match(line.strip())
        if not m:
            continue
        name = m.group(1)
        calls[name] += float(m.group(6))
        us[name] += float(m.group(7))
        # bytes = GB/s * us; time at the ceiling plus the fixed dispatch cost.
        ideal[name] += float(m.group(10)) * float(m.group(7)) / CEILING_GBS + DISPATCH_US * float(m.group(6))
        total_calls += float(m.group(6))
    total_us = sum(us.values())
    print(f"dispatches/step {total_calls:.0f}, us/step {total_us:.0f}, "
          f"mean {total_us / max(total_calls, 1):.2f} us/dispatch")
    print(f"ideal (bytes at {CEILING_GBS} GB/s + {DISPATCH_US} us/dispatch): {sum(ideal.values()):.0f} us")
    excess = {k: us[k] - ideal[k] for k in us}
    for name in sorted(excess, key=excess.get, reverse=True)[:20]:
        print(f"{name:<26} calls {calls[name]:7.1f}  us {us[name]:8.1f}  ideal {ideal[name]:8.1f}  "
              f"excess {excess[name]:8.1f}  {us[name] / calls[name]:7.2f} us/call")


if __name__ == "__main__":
    main(sys.argv[1])
