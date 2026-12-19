// Unprivileged Linux hardware PMU sampler (see cpu_pmu.h).

#include "cpu/cpu_pmu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace odana::cpu {
namespace {

#if defined(__linux__)
struct EventSpec {
  uint32_t type;
  uint64_t config;
};

// ARMv8 Cortex-A76 PMU event encodings (Arm ARM / sysfs events/).
#if defined(__aarch64__)
constexpr EventSpec kEvents[6] = {
    {PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES},
    {PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS},
    {PERF_TYPE_RAW, 0x24},  // stall_backend
    {PERF_TYPE_RAW, 0x03},  // l1d_cache_refill
    {PERF_TYPE_RAW, 0x37},  // ll_cache_miss_rd
    {PERF_TYPE_RAW, 0x34},  // dtlb_walk
};
#else
constexpr EventSpec kEvents[6] = {
    {PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES},
    {PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS},
    {PERF_TYPE_HARDWARE, PERF_COUNT_HW_STALLED_CYCLES_BACKEND},
    {PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_REFERENCES},
    {PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_MISSES},
    {PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_MISSES},
};
#endif

int PerfEventOpen(perf_event_attr* attr, pid_t pid, int cpu, int group_fd,
                  unsigned long flags) {
  return int(syscall(SYS_perf_event_open, attr, pid, cpu, group_fd, flags));
}

uint64_t ReadCounter(int fd) {
  if (fd < 0) return 0;
  uint64_t val = 0;
  const ssize_t n = read(fd, &val, sizeof(val));
  return n == sizeof(val) ? val : 0;
}
#endif

}  // namespace

CpuPmu::~CpuPmu() { Close(); }

bool CpuPmu::Open() {
  Close();
#if defined(__linux__)
  const char* env = std::getenv("ODANA_CPU_PMU");
  if (env == nullptr || std::strcmp(env, "1") != 0) return false;
  int opened = 0;
  for (int i = 0; i < kNumCounters; ++i) {
    perf_event_attr attr{};
    attr.type = kEvents[i].type;
    attr.size = sizeof(attr);
    attr.config = kEvents[i].config;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    attr.inherit = 1;  // aggregate worker threads spawned later
    fds_[i] = PerfEventOpen(&attr, 0, -1, -1, 0);
    if (fds_[i] >= 0) ++opened;
  }
  open_ = opened > 0;
  return open_;
#else
  return false;
#endif
}

void CpuPmu::Close() {
#if defined(__linux__)
  for (int& fd : fds_) {
    if (fd >= 0) {
      close(fd);
      fd = -1;
    }
  }
#endif
  open_ = false;
}

void CpuPmu::Start() {
#if defined(__linux__)
  if (!open_) return;
  for (int i = 0; i < kNumCounters; ++i) {
    start_[i] = ReadCounter(fds_[i]);
  }
#endif
}

PmuSample CpuPmu::Stop() {
  PmuSample s;
#if defined(__linux__)
  if (!open_) return s;
  uint64_t delta[kNumCounters] = {};
  for (int i = 0; i < kNumCounters; ++i) {
    const uint64_t end = ReadCounter(fds_[i]);
    delta[i] = end >= start_[i] ? end - start_[i] : 0;
  }
  s.cycles = delta[0];
  s.instructions = delta[1];
  s.stall_backend = delta[2];
  s.l1d_refill = delta[3];
  s.ll_miss_rd = delta[4];
  s.dtlb_walk = delta[5];
  s.valid = true;
#endif
  return s;
}

std::string CpuPmu::Format(const PmuSample& s) {
  if (!s.valid) return "";
  char buf[256];
#if defined(__aarch64__)
  std::snprintf(buf, sizeof(buf),
                "pmu: cycles=%llu inst=%llu ipc=%.2f stall_be=%.1f%% "
                "l1d_refill=%llu ll_miss_rd=%llu dtlb_walk=%llu",
                static_cast<unsigned long long>(s.cycles),
                static_cast<unsigned long long>(s.instructions), s.ipc(),
                s.backend_stall_pct(),
                static_cast<unsigned long long>(s.l1d_refill),
                static_cast<unsigned long long>(s.ll_miss_rd),
                static_cast<unsigned long long>(s.dtlb_walk));
#else
  std::snprintf(buf, sizeof(buf),
                "pmu: cycles=%llu inst=%llu ipc=%.2f stall_be=%.1f%% "
                "cache_ref=%llu cache_miss=%llu br_miss=%llu",
                static_cast<unsigned long long>(s.cycles),
                static_cast<unsigned long long>(s.instructions), s.ipc(),
                s.backend_stall_pct(),
                static_cast<unsigned long long>(s.l1d_refill),
                static_cast<unsigned long long>(s.ll_miss_rd),
                static_cast<unsigned long long>(s.dtlb_walk));
#endif
  return buf;
}

}  // namespace odana::cpu
