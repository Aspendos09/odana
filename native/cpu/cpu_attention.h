// Cache-blocked causal attention for every CPU (ARCHITECTURE 5.1.1).
//
// Computes, per query token r and head h: scores = scale * q . k[p] over the
// visible positions p, softmax, out = sum_p score[p] * v[p]. Keys and values
// come from an FP32 / FP16 / Q8_0 KV cache; q and out are FP32.
//
// Why blocks: K and V of a long context do not fit any cache. Reading them
// again for every query token makes a prompt memory bound, so a block of
// query rows shares each block of positions while that is still in L1:
//   prompt: work item = (KV head, block of query rows)
//   decode: one row; past kSplitPositions the positions are divided instead
//           of the heads, so every core reads whole cache rows in sequence.
//
// The loops are the same on all architectures; only the innermost kernels
// (dot, mix, softmax) are chosen by CpuFacts.
//
// Extending: a new ISA or cache format adds a branch in ScoreBlock / MixBlock.

#pragma once

#include <cstdint>
#include <vector>

#include "backend/backend.h"
#include "cpu/cpu_pool.h"
#include "cpu/cpu_select.h"
#if defined(__aarch64__)
#include "cpu/cpu_gemm_arm64.h"
#endif

namespace odana::cpu {

enum class KvFormat : uint8_t {
  kFp32 = 0,
  kFp16 = 1,
  kQ8_0 = 2,
};

/// Query rows per block: enough consumers to pay for loading a KV block.
inline constexpr int64_t kAttnRowBlock = 32;
/// Positions per block; 64 Q8_0 rows of a 256-wide head are 17 KB of L1.
inline constexpr int64_t kAttnPositionBlock = 64;
/// Score buffer limit per thread: bounds memory at 100K+ contexts.
inline constexpr int64_t kAttnScoreBytes = int64_t(8) << 20;
/// Decode length from which positions, not heads, are divided over threads.
inline constexpr int64_t kSplitPositions = 512;

/// Query rows that share one pass over the KV cache (>= 1).
[[nodiscard]] constexpr int64_t AttnRowsPerBlock(int64_t group, int64_t len) {
  const int64_t fit = kAttnScoreBytes / (int64_t(sizeof(float)) * group * len);
  return fit < 1 ? 1 : (fit < kAttnRowBlock ? fit : kAttnRowBlock);
}
static_assert(AttnRowsPerBlock(4, 4096) == kAttnRowBlock);
static_assert(AttnRowsPerBlock(4, 262144) == 2);

/// One side (K or V) of the cache: rows of kv_heads * head_dim values.
struct KvView {
  const uint8_t* ptr = nullptr;
  int64_t row_bytes = 0;
  int64_t head_bytes = 0;
  KvFormat format = KvFormat::kFp32;
};

/// Everything one attention call reads and writes.
struct AttentionJob {
  KvView keys, values;
  const float* q = nullptr;  // n x q_stride
  int64_t q_stride = 0;
  float* out = nullptr;  // n x out_stride
  int64_t out_stride = 0;
  int64_t n = 0;
  int64_t first_position = 0;
  backend::AttentionShape shape{};
};

/// Per-thread buffers, kept between calls to avoid heap work.
struct AttentionScratch {
  std::vector<float> scores;
  std::vector<float> block;
  std::vector<float> partial;
  std::vector<uint8_t> queries;
#if defined(__aarch64__)
  std::vector<arm64::PanelQ8_0> query_panels;
  std::vector<arm64::PanelQ8_0> key_panels;
#endif
  std::vector<AttentionScratch> split_own;  // per-KV-head sets for split decode
};

/// Runs the job; scratch has one entry per pool thread.
void RunAttention(const AttentionJob& job, const CpuFacts& facts, CpuPool& pool,
                  std::vector<AttentionScratch>& scratch);

}  // namespace odana::cpu
