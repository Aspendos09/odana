// Device ceilings and lost-time report for CpuFastBackend (ARCHITECTURE
// 5.1.1, 16.4). Same CSV/table schema as VkBackend so scripts and humans read
// CPU and GPU reports identically:
//   - roof_read / roof_read_size: multi-threaded streaming read curve from
//     64 KiB up to 64 MiB (fresh region per timed run, monotone curve)
//   - roof_fp32: NEON/scalar FMA peak
//   - roof_fp16: ARM64 asimdhp FP16 FMA peak (when has_fp16)
//   - roof_int8: ARM64 SDOT peak (when has_dotprod)
//   - roof_barrier: thread-pool fork-join barrier cost per dispatch

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "cpu/cpu_fast_backend.h"

#if defined(__aarch64__)
#include <arm_neon.h>

#include "cpu/cpu_kernels_arm64.h"
#endif

namespace odana::cpu {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int kRoofRepeats = 5;
constexpr uint64_t kCurveFirstBytes = uint64_t(64) << 10;  // 64 KiB
constexpr uint64_t kCurveMaxBytes = uint64_t(64) << 20;    // 64 MiB
constexpr uint64_t kCurveFactor = 4;
constexpr uint64_t kReadBufferBytes = uint64_t(64) << 20;  // 64 MiB
constexpr int kComputeIters = 16384;
constexpr int kBarrierDispatches = 1000;

inline double ElapsedUs(Clock::time_point t0) {
  return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

const char* KindName(ProfileKind k) {
  switch (k) {
    case ProfileKind::kMatmul:
      return "matmul";
    case ProfileKind::kAttention:
      return "attention";
    case ProfileKind::kNorm:
      return "norm";
    case ProfileKind::kOther:
      return "other";
  }
  return "other";
}

#if defined(__aarch64__)
double RunSdotPeak(CpuPool& pool, int iters, int64_t* total_ops) {
  const int nt = pool.threads();
  std::vector<int32_t> sink(size_t(nt), 0);
  double best_us = std::numeric_limits<double>::infinity();
  for (int r = 0; r <= kRoofRepeats; ++r) {
    const auto t0 = Clock::now();
    pool.ParallelFor(nt, 1, [&](int tid, int64_t, int64_t) {
      sink[size_t(tid)] = arm64::SdotPeakKernel(iters);
    });
    const double us = ElapsedUs(t0);
    if (r > 0) best_us = std::min(best_us, us);
  }
  volatile int32_t keep = sink[0];
  (void)keep;
  // 8 vdotq_s32 x 4 lanes x 8 ops (4 mul + 4 add) = 256 ops/iter/thread.
  *total_ops = int64_t(nt) * int64_t(iters) * 256;
  return best_us;
}

double RunFp16Peak(CpuPool& pool, int iters, int64_t* total_ops) {
  const int nt = pool.threads();
  std::vector<float> sink(size_t(nt), 0.0f);
  double best_us = std::numeric_limits<double>::infinity();
  for (int r = 0; r <= kRoofRepeats; ++r) {
    const auto t0 = Clock::now();
    pool.ParallelFor(nt, 1, [&](int tid, int64_t, int64_t) {
      sink[size_t(tid)] = arm64::Fp16PeakKernel(iters);
    });
    const double us = ElapsedUs(t0);
    if (r > 0) best_us = std::min(best_us, us);
  }
  volatile float keep = sink[0];
  (void)keep;
  // 8 vfmaq_f16 x 8 lanes x 2 flops = 128 flops/iter/thread.
  *total_ops = int64_t(nt) * int64_t(iters) * 128;
  return best_us;
}
#endif

double RunFp32Peak(CpuPool& pool, int iters, int64_t* total_flops) {
  const int nt = pool.threads();
  std::vector<float> sink(size_t(nt), 0.0f);
  double best_us = std::numeric_limits<double>::infinity();
  for (int r = 0; r <= kRoofRepeats; ++r) {
    const auto t0 = Clock::now();
    pool.ParallelFor(nt, 1, [&](int tid, int64_t, int64_t) {
#if defined(__aarch64__)
      float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
      float32x4_t c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
      float32x4_t c4 = vdupq_n_f32(0.0f), c5 = vdupq_n_f32(0.0f);
      float32x4_t c6 = vdupq_n_f32(0.0f), c7 = vdupq_n_f32(0.0f);
      const float32x4_t a = vdupq_n_f32(1.0f);
      const float32x4_t b = vdupq_n_f32(1.0f);
      for (int i = 0; i < iters; ++i) {
        c0 = vfmaq_f32(c0, a, b);
        c1 = vfmaq_f32(c1, a, b);
        c2 = vfmaq_f32(c2, a, b);
        c3 = vfmaq_f32(c3, a, b);
        c4 = vfmaq_f32(c4, a, b);
        c5 = vfmaq_f32(c5, a, b);
        c6 = vfmaq_f32(c6, a, b);
        c7 = vfmaq_f32(c7, a, b);
      }
      const float32x4_t s =
          vaddq_f32(vaddq_f32(vaddq_f32(c0, c1), vaddq_f32(c2, c3)),
                    vaddq_f32(vaddq_f32(c4, c5), vaddq_f32(c6, c7)));
      sink[size_t(tid)] = vaddvq_f32(s);
#else
      float c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
      const float a = 1.0f, b = 1.0f;
      for (int i = 0; i < iters; ++i) {
        c0 += a * b;
        c1 += a * b;
        c2 += a * b;
        c3 += a * b;
        c4 += a * b;
        c5 += a * b;
        c6 += a * b;
        c7 += a * b;
      }
      sink[size_t(tid)] = (c0 + c1 + c2 + c3) + (c4 + c5 + c6 + c7);
#endif
    });
    const double us = ElapsedUs(t0);
    if (r > 0) best_us = std::min(best_us, us);
  }
  volatile float keep = sink[0];
  (void)keep;
#if defined(__aarch64__)
  // 8 vfmaq_f32 x 4 lanes x 2 flops = 64 flops/iter/thread.
  *total_flops = int64_t(nt) * int64_t(iters) * 64;
#else
  *total_flops = int64_t(nt) * int64_t(iters) * 16;
#endif
  return best_us;
}

double TimeStreamRead(CpuPool& pool, const uint64_t* base, uint64_t nwords) {
  const int nt = pool.threads();
  std::vector<uint64_t> sums(size_t(nt), 0);
  const auto t0 = Clock::now();
  pool.ParallelFor(int64_t(nwords),
                   std::max<int64_t>(4096, int64_t(nwords) / (nt * 4)),
                   [&](int tid, int64_t b, int64_t e) {
                     uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                     int64_t i = b;
                     for (; i + 4 <= e; i += 4) {
                       s0 += base[i + 0];
                       s1 += base[i + 1];
                       s2 += base[i + 2];
                       s3 += base[i + 3];
                     }
                     for (; i < e; ++i) s0 += base[i];
                     sums[size_t(tid)] += (s0 + s1) + (s2 + s3);
                   });
  const double us = ElapsedUs(t0);
  volatile uint64_t keep = sums[0];
  (void)keep;
  return us;
}

}  // namespace

std::string CpuFastBackend::RooflineCsv() {
  if (!roofline_csv_.empty()) return roofline_csv_;
  std::string csv = "kernel,unit,work,us,rate,ok\n";
  roof_peak_ops_per_us_ = 0.0;
  roof_read_curve_.clear();

  const auto add_row = [&](const char* kernel, const char* unit, double work,
                           double us, bool ok) {
    const bool compute =
        std::string_view(unit) == "flop" || std::string_view(unit) == "op";
    if (compute && ok && us > 0.0) {
      roof_peak_ops_per_us_ = std::max(roof_peak_ops_per_us_, work / us);
    }
    char line[256];
    std::snprintf(line, sizeof(line), "%s,%s,%.0f,%.3f,%.6g,%d\n", kernel, unit,
                  work, us, us > 0.0 ? (work / us / 1e3) : 0.0, ok ? 1 : 0);
    csv += line;
  };

  // Allocate a 64 MiB buffer (filled with ones to back physical pages).
  const uint64_t total_words = kReadBufferBytes / sizeof(uint64_t);
  std::vector<uint64_t> buf(size_t(total_words), 1ull);

  // Size-aware read curve (fresh region per timed run when it fits).
  double full_us = 0.0;
  for (uint64_t size = kCurveFirstBytes; size <= kCurveMaxBytes;
       size *= kCurveFactor) {
    const uint64_t words = size / sizeof(uint64_t);
    double best_us = std::numeric_limits<double>::infinity();
    for (int r = 0; r <= kRoofRepeats; ++r) {
      const uint64_t max_regions =
          std::max<uint64_t>(1, kReadBufferBytes / size);
      const uint64_t region = uint64_t(r) % max_regions;
      const double us =
          TimeStreamRead(pool_, buf.data() + region * words, words);
      if (r > 0) best_us = std::min(best_us, us);
    }
    add_row("roof_read_size", "byte", double(size), best_us, true);
    roof_read_curve_.emplace_back(double(size), best_us);
    if (size == kCurveMaxBytes) full_us = best_us;
  }
  for (size_t i = 1; i < roof_read_curve_.size(); ++i) {
    roof_read_curve_[i].second =
        std::max(roof_read_curve_[i].second, roof_read_curve_[i - 1].second);
  }
  add_row("roof_read", "byte", double(kReadBufferBytes), full_us, true);

  // Barrier latency across the worker pool.
  double best_barrier = std::numeric_limits<double>::infinity();
  for (int r = 0; r <= 2; ++r) {
    const auto t0 = Clock::now();
    for (int i = 0; i < kBarrierDispatches; ++i) pool_.Barrier();
    const double us = ElapsedUs(t0);
    if (r > 0) best_barrier = std::min(best_barrier, us);
  }
  roof_barrier_us_ = best_barrier / double(kBarrierDispatches);
  add_row("roof_barrier", "dispatch", double(kBarrierDispatches), best_barrier,
          true);

  int64_t fp32_flops = 0;
  const double fp32_us = RunFp32Peak(pool_, kComputeIters, &fp32_flops);
  add_row("roof_fp32", "flop", double(fp32_flops), fp32_us, fp32_us > 0.0);

#if defined(__aarch64__)
  if (facts_.has_fp16) {
    int64_t fp16_flops = 0;
    const double fp16_us = RunFp16Peak(pool_, kComputeIters, &fp16_flops);
    add_row("roof_fp16", "flop", double(fp16_flops), fp16_us, fp16_us > 0.0);
  }
  if (facts_.has_dotprod) {
    int64_t sdot_ops = 0;
    const double sdot_us = RunSdotPeak(pool_, kComputeIters, &sdot_ops);
    add_row("roof_int8", "op", double(sdot_ops), sdot_us, sdot_us > 0.0);
  }
#endif

  roofline_csv_ = csv;
  return roofline_csv_;
}

double CpuFastBackend::RoofTimeUs(double bytes, double flops) const {
  double mem_us = 0.0;
  if (bytes > 0.0 && !roof_read_curve_.empty()) {
    if (bytes <= roof_read_curve_.front().first) {
      mem_us = roof_read_curve_.front().second;
    } else if (bytes >= roof_read_curve_.back().first) {
      const auto& back = roof_read_curve_.back();
      mem_us = back.second * (bytes / back.first);
    } else {
      for (size_t i = 1; i < roof_read_curve_.size(); ++i) {
        if (bytes <= roof_read_curve_[i].first) {
          const auto& a = roof_read_curve_[i - 1];
          const auto& b = roof_read_curve_[i];
          const double t = (bytes - a.first) / (b.first - a.first);
          mem_us = a.second + t * (b.second - a.second);
          break;
        }
      }
    }
  }
  const double cmp_us = (flops > 0.0 && roof_peak_ops_per_us_ > 0.0)
                            ? (flops / roof_peak_ops_per_us_)
                            : 0.0;
  return std::max(mem_us, cmp_us);
}

std::string CpuFastBackend::ProfileCsv() const {
  std::string csv = "kernel,type,rows,cols,n,kind,calls,us,flops,bytes\n";
  char line[512];
  for (const auto& [k, v] : profile_) {
    std::snprintf(line, sizeof(line),
                  "%s,%u,%lld,%lld,%lld,%s,%lld,%.3f,%.0f,%.0f\n",
                  k.kernel.c_str(), k.type, static_cast<long long>(k.rows),
                  static_cast<long long>(k.cols), static_cast<long long>(k.n),
                  KindName(v.kind), static_cast<long long>(v.calls), v.us,
                  v.flops, v.bytes);
    csv += line;
  }
  return csv;
}

std::string CpuFastBackend::LostCsv() {
  if (roof_read_curve_.empty()) {
    const bool was_prof = profiling_;
    profiling_ = false;
    (void)RooflineCsv();
    profiling_ = was_prof;
  }
  struct Row {
    ProfileKey key;
    ProfileTotals tot;
    double roof_us;
    double lost_us;
    double eff;
  };
  std::vector<Row> rows;
  rows.reserve(profile_.size());
  for (const auto& [k, v] : profile_) {
    const double call_bytes = v.calls > 0 ? v.bytes / double(v.calls) : 0.0;
    const double call_flops = v.calls > 0 ? v.flops / double(v.calls) : 0.0;
    const double roof =
        std::max(1e-6, double(v.calls) * RoofTimeUs(call_bytes, call_flops));
    const double lost = v.us - roof;
    const double eff = v.us > 0.0 ? (roof / v.us) : 0.0;
    rows.push_back({k, v, roof, lost, eff});
  }
  std::sort(rows.begin(), rows.end(),
            [](const Row& a, const Row& b) { return a.lost_us > b.lost_us; });

  std::string csv =
      "kernel,type,rows,cols,n,kind,calls,us,flops,bytes,roof_us,lost_us,"
      "efficiency\n";
  char line[512];
  for (const Row& r : rows) {
    std::snprintf(
        line, sizeof(line),
        "%s,%u,%lld,%lld,%lld,%s,%lld,%.3f,%.0f,%.0f,%.3f,%.3f,%.6g\n",
        r.key.kernel.c_str(), r.key.type, static_cast<long long>(r.key.rows),
        static_cast<long long>(r.key.cols), static_cast<long long>(r.key.n),
        KindName(r.tot.kind), static_cast<long long>(r.tot.calls), r.tot.us,
        r.tot.flops, r.tot.bytes, r.roof_us, r.lost_us, r.eff);
    csv += line;
  }
  return csv;
}

void CpuFastBackend::PrintProfile(int steps) {
  if (steps <= 0) steps = 1;
  if (profiling_ && pmu_.available()) {
    last_pmu_ = pmu_.Stop();
  }
  std::fprintf(stderr, "\nCPU profile (wall %.2f ms/step, %d threads):\n",
               profile_wall_us_ / 1000.0 / double(steps), facts_.threads);
  std::fprintf(stderr, "%-18s %4s %6s %6s %4s %6s %9s %8s %8s\n", "kernel",
               "type", "rows", "cols", "n", "calls", "ms/step", "GB/s", "GOPS");
  for (const auto& [k, v] : profile_) {
    const double ms = v.us / 1000.0 / double(steps);
    const double gbs = v.us > 0.0 ? (v.bytes / v.us / 1e3) : 0.0;
    const double gops = v.us > 0.0 ? (v.flops / v.us / 1e3) : 0.0;
    std::fprintf(stderr,
                 "%-18s %4u %6lld %6lld %4lld %6lld %9.3f %8.2f %8.2f\n",
                 k.kernel.c_str(), k.type, static_cast<long long>(k.rows),
                 static_cast<long long>(k.cols), static_cast<long long>(k.n),
                 static_cast<long long>(v.calls / steps), ms, gbs, gops);
  }
  if (last_pmu_.valid) {
    std::fprintf(stderr, "%s\n", CpuPmu::Format(last_pmu_).c_str());
  }
}

void CpuFastBackend::PrintLost(int steps) {
  if (steps <= 0) steps = 1;
  const std::string csv = LostCsv();
  std::fprintf(stderr, "\nCPU lost-time report (sorted by lost ms/step):\n");
  std::fprintf(stderr, "%-18s %4s %6s %6s %4s %9s %9s %9s %6s\n", "kernel",
               "type", "rows", "cols", "n", "ms/step", "roof_ms", "lost_ms",
               "eff%");
  size_t pos = csv.find('\n');
  if (pos == std::string::npos) return;
  pos += 1;
  while (pos < csv.size()) {
    const size_t end = csv.find('\n', pos);
    const std::string line = csv.substr(pos, end - pos);
    pos = end == std::string::npos ? csv.size() : end + 1;
    char kernel[64] = {}, kind[32] = {};
    unsigned type = 0;
    long long rows = 0, cols = 0, n = 0, calls = 0;
    double us = 0, flops = 0, bytes = 0, roof_us = 0, lost_us = 0, eff = 0;
    if (std::sscanf(
            line.c_str(),
            "%63[^,],%u,%lld,%lld,%lld,%31[^,],%lld,%lf,%lf,%lf,%lf,%lf,%lf",
            kernel, &type, &rows, &cols, &n, kind, &calls, &us, &flops, &bytes,
            &roof_us, &lost_us, &eff) != 13) {
      continue;
    }
    std::fprintf(
        stderr, "%-18s %4u %6lld %6lld %4lld %9.3f %9.3f %9.3f %5.1f%%\n",
        kernel, type, rows, cols, n, us / 1000.0 / steps,
        roof_us / 1000.0 / steps, lost_us / 1000.0 / steps, eff * 100.0);
  }
}

}  // namespace odana::cpu
