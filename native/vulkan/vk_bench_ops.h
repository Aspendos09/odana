// Model-free Vulkan primitive benchmark (--bench-ops) and real GPU
// accuracy-gated autotuner (--tune-ops / MODEL --tune --vulkan)
// (ARCHITECTURE 18.5).
//
// Inputs: BenchOpsOptions / TuneOpsOptions (no GGUF required for --bench-ops
// and --tune-ops; header-only gguf::File for MODEL --tune --vulkan).
// Outputs: formatted table / CSV / JSON scorecard scored against the measured
// size-aware roofline (VkBackend::CeilingUs), plus persisted Perf DB records.
// Zero NVMe wear: all synthetic weights and activations live strictly in VRAM
// and Host RAM.
//
// Extending: add a new BenchKind or shape bucket in DefaultBenchCases() and
// its dispatch helper in vk_bench_ops.cpp.

#ifndef ODANA_NATIVE_VULKAN_VK_BENCH_OPS_H_
#define ODANA_NATIVE_VULKAN_VK_BENCH_OPS_H_

#include <cstdint>
#include <string>
#include <vector>

#include "gguf/gguf.h"

namespace odana::vulkan {

enum class BenchOutputFormat : uint8_t {
  kTable,
  kCsv,
  kJson,
};

struct BenchOpsOptions {
  bool fast_math = true;
  bool quick = false;
  std::string ops_filter;  // comma-separated, e.g. "linear:q4_k,attention"
  BenchOutputFormat format = BenchOutputFormat::kTable;
};

struct TuneOpsOptions {
  bool fast_math = true;
  bool quick = false;
  std::string ops_filter;
  std::string perfdb_path;
  bool emit_system_db = false;
};

struct BenchOpResult {
  std::string name;
  std::string op;
  uint32_t ggml_type = 0;
  int64_t rows = 0;
  int64_t cols = 0;
  int64_t n = 1;
  std::string variant;
  std::string tier;
  double bytes = 0.0;
  double flops = 0.0;
  double best_us = 0.0;
  double roof_us = 0.0;
  double lost_us = 0.0;
  double efficiency = 0.0;
  double gbps = 0.0;
  double tflops = 0.0;
  int cold_slots = 1;
};

/// Computes cold-cache ring slot count (> 144 MiB working set on discrete GPUs
/// to defeat 96 MB Infinity Cache inflation; 1 on CPU/quick).
int ColdRingSlots(int64_t weight_bytes, bool is_cpu, bool quick,
                  int64_t free_vram_bytes);

/// Generates deterministic, finite synthetic quantized weight bytes for any
/// supported ggml type (zero disk I/O).
std::vector<std::byte> MakeSyntheticWeightBytes(uint32_t ggml_type,
                                                int64_t rows, int64_t cols,
                                                uint32_t seed);

/// Runs the model-free primitive benchmark suite on the active Vulkan device.
/// Returns empty string and sets `out_error` on failure.
std::string RunBenchOps(const BenchOpsOptions& opts, std::string* out_error);

/// Runs the model-free GPU accuracy-gated + timed autotuner and persists
/// winners to `opts.perfdb_path`. Returns summary text (and optional
/// `# odana-perfdb v1` block when `opts.emit_system_db` is true).
std::string RunTuneOpsGpu(const TuneOpsOptions& opts, std::string* out_error);

/// Runs the GPU accuracy-gated + timed autotuner over unique tunable OpKeys
/// extracted from `file`'s dry-run `--plan`.
std::string RunTuneModelGpu(const gguf::File& file, bool fast_math,
                            int32_t context, const TuneOpsOptions& opts,
                            std::string* out_error);

}  // namespace odana::vulkan

#endif  // ODANA_NATIVE_VULKAN_VK_BENCH_OPS_H_
