"""Sums an odana --profile table by kernel name: calls per step, us per step,
share, and the mean us per call (RESEARCH 20/21). Small per-call times point
at dispatch overhead, not at bandwidth.

Usage: python3 scratch/profile_summary.py PROFILE.txt
"""

import re
import sys
from collections import defaultdict

ROW = re.compile(r"^(\S+)\s+(\w+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%")


def main(path):
    calls, us = defaultdict(float), defaultdict(float)
    total_calls = 0.0
    for line in open(path, encoding="utf-8-sig", errors="replace"):
        m = ROW.match(line.strip())
        if not m:
            continue
        name = m.group(1)
        calls[name] += float(m.group(6))
        us[name] += float(m.group(7))
        total_calls += float(m.group(6))
    total_us = sum(us.values())
    print(f"dispatches/step {total_calls:.0f}, us/step {total_us:.0f}, "
          f"mean {total_us / max(total_calls, 1):.2f} us/dispatch")
    for name in sorted(us, key=us.get, reverse=True)[:25]:
        print(f"{name:<26} calls {calls[name]:7.1f}  us {us[name]:8.1f}  "
              f"{100 * us[name] / total_us:5.1f}%  {us[name] / calls[name]:7.2f} us/call")


if __name__ == "__main__":
    main(sys.argv[1])
