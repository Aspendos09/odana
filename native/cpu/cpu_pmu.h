// Unprivileged Linux hardware PMU sampler for native/cpu/ (ARCHITECTURE 5.1.1).
// Uses perf_event_open(2) with exclude_kernel=1, exclude_hv=1, which works on
// Raspberry Pi OS (perf_event_paranoid = 2) with zero sudo privileges.
//
// Inputs: enabled when ODANA_CPU_PMU=1 on Linux; no-op elsewhere.
// Outputs: cycles, instructions, backend stalls, L1D refills, LL read misses,
// and DTLB walks over a measured region (main thread; worker threads inherit
// counters via inherit=1 where supported).
// Leaves to others: printing and interpreting the counters (cpu_roofline.cpp).
//
// Extending: add more raw ARMv8 Cortex-A76 event codes to kEvents[] if needed.

#pragma once

#include <cstdint>
#include <string>

namespace odana::cpu {

struct PmuSample {
  uint64_t cycles = 0;
  uint64_t instructions = 0;
  uint64_t stall_backend = 0;
  uint64_t l1d_refill = 0;
  uint64_t ll_miss_rd = 0;
  uint64_t dtlb_walk = 0;
  bool valid = false;

  [[nodiscard]] double ipc() const {
    return cycles > 0 ? double(instructions) / double(cycles) : 0.0;
  }
  [[nodiscard]] double backend_stall_pct() const {
    return cycles > 0 ? 100.0 * double(stall_backend) / double(cycles) : 0.0;
  }
};

class CpuPmu {
 public:
  CpuPmu() = default;
  CpuPmu(const CpuPmu&) = delete;
  CpuPmu& operator=(const CpuPmu&) = delete;
  ~CpuPmu();

  /// Opens perf_event fds for the calling process (no-op unless enabled).
  bool Open();
  void Close();

  [[nodiscard]] bool available() const { return open_; }

  /// Snapshots counters before a measured region.
  void Start();
  /// Reads deltas since Start().
  [[nodiscard]] PmuSample Stop();

  /// Formats a human-readable one-line summary for stderr.
  [[nodiscard]] static std::string Format(const PmuSample& s);

 private:
#if defined(__linux__)
  static constexpr int kNumCounters = 6;
  int fds_[kNumCounters] = {-1, -1, -1, -1, -1, -1};
  uint64_t start_[kNumCounters] = {};
#endif
  bool open_ = false;
};

}  // namespace odana::cpu
