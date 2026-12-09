"""Temporary instrumentation of the server generation loop (not for commit):
prints per-token host time of logits read, sampling, streaming and Step.

usage: python3 scratch/server_timing_patch.py native/server/chat_api.cpp
"""

import sys
from pathlib import Path

p = Path(sys.argv[1])
s = p.read_text()
s = s.replace(
    """  while (generated < budget) {
    const int32_t token = sampler.Sample(logits(), opt.sampling);""",
    """  using Clk = std::chrono::steady_clock;
  double acc[4] = {0, 0, 0, 0};  // logits, sample, stream, step (ms)
  auto t0 = Clk::now();
  const auto lap = [&](int k) {
    const auto t = Clk::now();
    acc[k] += std::chrono::duration<double, std::milli>(t - t0).count();
    t0 = t;
  };
  struct Rep {
    double* a;
    int64_t* g;
    ~Rep() {
      const double n = *g > 0 ? double(*g) : 1.0;
      std::fprintf(stderr,
                   "TIMING n=%lld logits=%.3f sample=%.3f stream=%.3f step=%.3f ms/token\\n",
                   (long long)*g, a[0] / n, a[1] / n, a[2] / n, a[3] / n);
    }
  } rep{acc, &generated};
  while (generated < budget) {
    t0 = Clk::now();
    const auto lg = logits();
    lap(0);
    const int32_t token = sampler.Sample(lg, opt.sampling);
    lap(1);""",
)
s = s.replace(
    """    if (generated == budget) break;  // not fed: its logits are not needed
    if (engine_.Step(token, int32_t(consumed_.size())) < 0) {
      finish = "error";
      break;
    }""",
    """    lap(2);
    if (generated == budget) break;  // not fed: its logits are not needed
    if (engine_.Step(token, int32_t(consumed_.size())) < 0) {
      finish = "error";
      break;
    }
    lap(3);""",
)
s = s.replace("#include <chrono>", "#include <chrono>\n#include <cstdio>")
assert "lap(3)" in s and "lap(1)" in s
p.write_text(s)
print("patched")
