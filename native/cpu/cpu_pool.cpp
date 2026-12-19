// Reusable low-latency fork-join thread pool (see cpu_pool.h).

#include "cpu/cpu_pool.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#if defined(__linux__) && defined(__aarch64__)
#include <sched.h>
#endif

namespace odana::cpu {
namespace {

// Spin count before workers sleep on the condition variable. On Cortex-A76 at
// 2.4 GHz, ~100k pause/yield iterations keeps workers hot across layer gaps
// (~100-300 us) while dropping to 0% CPU when idle between requests.
constexpr int kSpinIterations = 100000;

inline void CpuRelax() {
#if defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
  __asm__ __volatile__("pause" ::: "memory");
#endif
}

inline void PinCurrentThreadToCore(int core, int num_threads) {
#if defined(__linux__) && defined(__aarch64__)
  if (const char* env = std::getenv("ODANA_CPU_PIN");
      env != nullptr && std::strcmp(env, "0") == 0) {
    return;
  }
  const unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0 || num_threads > int(hw) || core < 0 || core >= int(hw)) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(core, &set);
  (void)sched_setaffinity(0, sizeof(set), &set);
#else
  (void)core;
  (void)num_threads;
#endif
}

}  // namespace

int DefaultThreadCount() {
  if (const char* env = std::getenv("ODANA_THREADS")) {
    const int n = std::atoi(env);
    if (n > 0) return std::min(n, CpuPool::kMaxThreads);
  }
  const unsigned hw = std::thread::hardware_concurrency();
  return hw > 0 ? std::min(int(hw), CpuPool::kMaxThreads) : 1;
}

CpuPool::~CpuPool() { Shutdown(); }

void CpuPool::Init(int num_threads) {
  Shutdown();
  num_threads_ = std::clamp(num_threads, 1, kMaxThreads);
  stop_.store(false, std::memory_order_relaxed);
  sleeping_count_.store(0, std::memory_order_relaxed);
  generation_.store(0, std::memory_order_relaxed);
  remaining_.store(0, std::memory_order_relaxed);
  if (num_threads_ > 1) PinCurrentThreadToCore(0, num_threads_);
  workers_.reserve(size_t(num_threads_ - 1));
  for (int t = 1; t < num_threads_; ++t) {
    workers_.emplace_back(&CpuPool::WorkerLoop, this, t);
  }
}

void CpuPool::Shutdown() {
  if (workers_.empty()) return;
  {
    std::lock_guard<std::mutex> lock(wake_mu_);
    stop_.store(true, std::memory_order_release);
  }
  wake_cv_.notify_all();
  for (auto& w : workers_) {
    if (w.joinable()) w.join();
  }
  workers_.clear();
  num_threads_ = 1;
}

void CpuPool::RunSlice(int tid) {
  if (task_ == nullptr) return;
  const int64_t total = total_items_;
  const int64_t grain = grain_;
  while (true) {
    const int64_t begin =
        next_item_.fetch_add(grain, std::memory_order_relaxed);
    if (begin >= total) break;
    const int64_t end = std::min(total, begin + grain);
    (*task_)(tid, begin, end);
  }
}

void CpuPool::WorkerLoop(int tid) {
  PinCurrentThreadToCore(tid, num_threads_);
  uint64_t seen = 0;
  while (true) {
    uint64_t cur = generation_.load(std::memory_order_acquire);
    if (cur == seen) {
      int spins = 0;
      while (cur == seen && spins < kSpinIterations) {
        if (stop_.load(std::memory_order_acquire)) return;
        CpuRelax();
        cur = generation_.load(std::memory_order_acquire);
        ++spins;
      }
      if (cur == seen) {
        std::unique_lock<std::mutex> lock(wake_mu_);
        sleeping_count_.fetch_add(1, std::memory_order_seq_cst);
        wake_cv_.wait(lock, [&] {
          return stop_.load(std::memory_order_acquire) ||
                 generation_.load(std::memory_order_seq_cst) != seen;
        });
        sleeping_count_.fetch_sub(1, std::memory_order_seq_cst);
        if (stop_.load(std::memory_order_acquire)) return;
        cur = generation_.load(std::memory_order_acquire);
      }
    }
    seen = cur;
    RunSlice(tid);
    remaining_.fetch_sub(1, std::memory_order_acq_rel);
  }
}

void CpuPool::ParallelFor(
    int64_t items, int64_t grain,
    const std::function<void(int, int64_t, int64_t)>& fn) {
  if (items <= 0) return;
  if (num_threads_ <= 1 || items <= grain) {
    fn(0, 0, items);
    return;
  }
  const int64_t min_grain = std::max<int64_t>(1, grain);
  total_items_ = items;
  grain_ = min_grain;
  task_ = &fn;
  next_item_.store(0, std::memory_order_relaxed);
  remaining_.store(num_threads_ - 1, std::memory_order_release);
  const uint64_t gen = generation_.load(std::memory_order_relaxed) + 1;
  generation_.store(gen, std::memory_order_seq_cst);
  if (sleeping_count_.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard<std::mutex> lock(wake_mu_);
    wake_cv_.notify_all();
  }
  RunSlice(0);
  while (remaining_.load(std::memory_order_acquire) > 0) {
    CpuRelax();
  }
  task_ = nullptr;
}

void CpuPool::Barrier() {
  if (num_threads_ <= 1) return;
  total_items_ = 0;
  grain_ = 1;
  task_ = nullptr;
  remaining_.store(num_threads_ - 1, std::memory_order_release);
  const uint64_t gen = generation_.load(std::memory_order_relaxed) + 1;
  generation_.store(gen, std::memory_order_seq_cst);
  if (sleeping_count_.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard<std::mutex> lock(wake_mu_);
    wake_cv_.notify_all();
  }
  while (remaining_.load(std::memory_order_acquire) > 0) {
    CpuRelax();
  }
}

}  // namespace odana::cpu
