// Reusable low-latency fork-join thread pool for native/cpu/ (ARCHITECTURE
// 5.1.1). Workers spin briefly on an atomic generation counter before sleeping
// on a condition variable, so consecutive layer dispatches avoid kernel wake-up
// overhead on ARM64 Linux (Raspberry Pi 5) while staying idle-friendly between
// requests.
//
// Inputs: thread count (1..kMaxThreads), task count and range functor
// fn(thread_idx, begin, end). Outputs: executes all items before returning.
// Leaves to others: work partitioning strategy and SIMD kernels.
//
// Extending: add thread affinity pinning or NUMA partitioning behind Init() if
// profiling on multi-socket or big.LITTLE hosts shows migration overhead.

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace odana::cpu {

class CpuPool {
 public:
  static constexpr int kMaxThreads = 64;

  CpuPool() = default;
  CpuPool(const CpuPool&) = delete;
  CpuPool& operator=(const CpuPool&) = delete;
  ~CpuPool();

  /// Starts num_threads - 1 worker threads (calling thread is worker 0).
  /// Clamped to [1, kMaxThreads]. Safe to call once before work.
  void Init(int num_threads);

  /// Stops and joins all workers.
  void Shutdown();

  [[nodiscard]] int threads() const { return num_threads_; }

  /// Runs fn(tid, begin, end) over [0, items), partitioning evenly across
  /// active threads. Calls fn synchronously on the caller when items <= 1 or
  /// threads() == 1.
  void ParallelFor(int64_t items, int64_t grain,
                   const std::function<void(int, int64_t, int64_t)>& fn);

  /// Runs an empty barrier across all workers (used by roof_barrier).
  void Barrier();

 private:
  void WorkerLoop(int tid);
  void RunSlice(int tid);

  int num_threads_ = 1;
  std::vector<std::thread> workers_;

  // Active task description (valid while running_ > 0).
  int64_t total_items_ = 0;
  int64_t grain_ = 1;
  const std::function<void(int, int64_t, int64_t)>* task_ = nullptr;
  std::atomic<int64_t> next_item_{0};

  // Generation handshake: bumped by main thread to dispatch new work.
  std::atomic<uint64_t> generation_{0};
  std::atomic<int> remaining_{0};
  std::atomic<bool> stop_{false};
  // Number of workers currently entering/inside wake_cv_.wait (seq_cst Dekker
  // handshake with generation_ prevents lost wake-ups with zero lock on the
  // hot spinning path).
  std::atomic<int> sleeping_count_{0};

  std::mutex wake_mu_;
  std::condition_variable wake_cv_;
};

/// Returns the default thread count: ODANA_THREADS if valid, else hardware
/// concurrency (minimum 1).
[[nodiscard]] int DefaultThreadCount();

}  // namespace odana::cpu
