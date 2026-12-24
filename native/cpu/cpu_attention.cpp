// Cache-blocked attention driver: see cpu_attention.h.

#include "cpu/cpu_attention.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "quants/dequant.h"
#if defined(__aarch64__)
#include "cpu/cpu_gemm_arm64.h"
#include "cpu/cpu_kernels_arm64.h"
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include "cpu/cpu_kernels_x86.h"
#endif

namespace odana::cpu {
namespace {

constexpr int64_t kQ8Values = 32;  // values per Q8_0 block
constexpr int64_t kQ8Bytes = 34;   // FP16 scale + 32 int8
constexpr int64_t kLanes = 4;      // queries / positions per SDOT panel

/// Half-open range of positions a query may read.
struct Visible {
  int64_t begin;
  int64_t end;
};

/// Causal range of position pos, with sliding window and bidirectional span.
Visible VisibleAt(const backend::AttentionShape& s, int64_t pos) {
  Visible v{0, pos + 1};
  if (s.window > 0) v.begin = std::max<int64_t>(0, pos - s.window + 1);
  if (s.bidir_end > s.bidir_start && pos >= s.bidir_start &&
      pos < s.bidir_end) {
    v.begin = std::min<int64_t>(v.begin, s.bidir_start);
    v.end = s.bidir_end;
  }
  return v;
}

/// Grows a buffer to at least `size` elements and returns its data.
template <class T>
T* Reserve(std::vector<T>& v, size_t size) {
  if (v.size() < size) v.resize(size);
  return v.data();
}

/// The job plus derived sizes and the chosen kernels.
struct Context {
  const AttentionJob& job;
  const CpuFacts& facts;
  int64_t d;
  int64_t group;        // query heads per KV head
  int64_t q8_blocks;    // Q8_0 blocks per head
  bool sdot_q8;         // ARM64 SDOT on Q8_0 keys
  bool sdot_q8_values;  // integer mixing of Q8_0 values
  bool x86_f16_keys;    // direct F16C dot without a float copy
  bool x86_f16_values;

  Context(const AttentionJob& j, const CpuFacts& f)
      : job(j),
        facts(f),
        d(j.shape.head_dim),
        group(j.shape.heads / j.shape.kv_heads),
        q8_blocks(d / kQ8Values) {
    sdot_q8 = f.is_arm64 && f.has_dotprod && j.keys.format == KvFormat::kQ8_0 &&
              d % kQ8Values == 0;
    sdot_q8_values = f.is_arm64 && f.has_dotprod &&
                     j.values.format == KvFormat::kQ8_0 && d % kQ8Values == 0;
    const bool avx2 = f.has_avx2 && f.has_fma;
    x86_f16_keys = avx2 && j.keys.format == KvFormat::kFp16;
    x86_f16_values = avx2 && j.values.format == KvFormat::kFp16;
  }
};

const uint8_t* HeadRow(const KvView& kv, int64_t pos, int64_t kv_head) {
  return kv.ptr + pos * kv.row_bytes + kv_head * kv.head_bytes;
}

/// Expands positions [p0, p0 + np) of one KV head to np x d floats.
void LoadBlock(const Context& c, const KvView& kv, int64_t kv_head, int64_t p0,
               int64_t np, float* dst) {
  for (int64_t p = 0; p < np; ++p) {
    const uint8_t* src = HeadRow(kv, p0 + p, kv_head);
    float* row = dst + p * c.d;
    if (kv.format == KvFormat::kFp32) {
      std::memcpy(row, src, size_t(c.d) * sizeof(float));
      continue;
    }
    if (kv.format == KvFormat::kFp16) {
      const auto* half = reinterpret_cast<const uint16_t*>(src);
#if defined(__aarch64__)
      arm64::HalfToFloatRow(half, row, c.d);
#else
      for (int64_t i = 0; i < c.d; ++i) row[i] = quants::HalfToFloat(half[i]);
#endif
      continue;
    }
#if defined(__aarch64__)
    arm64::DequantQ8_0(src, row, c.d);
#else
    for (int64_t b = 0; b < c.d / kQ8Values; ++b) {
      const uint8_t* in = src + b * kQ8Bytes;
      uint16_t half;
      std::memcpy(&half, in, sizeof(half));
      const float scale = quants::HalfToFloat(half);
      const auto* v = reinterpret_cast<const int8_t*>(in + 2);
      for (int64_t i = 0; i < kQ8Values; ++i) {
        row[b * kQ8Values + i] = scale * float(v[i]);
      }
    }
#endif
  }
}

/// out[p] = q . k[p] for np float rows.
void DotRows(const Context& c, const float* q, const float* k, int64_t np,
             float* out) {
#if defined(__aarch64__)
  arm64::DotRowsF32(q, k, np, c.d, out);
#else
#if defined(__x86_64__) || defined(_M_X64)
  if (c.facts.has_avx2 && c.facts.has_fma) {
    for (int64_t p = 0; p < np; ++p) {
      out[p] = x86::DotF32_Avx2(q, k + p * c.d, c.d);
    }
    return;
  }
#endif
  for (int64_t p = 0; p < np; ++p) {
    const float* kp = k + p * c.d;
    float s[4] = {};  // 4 sums so the compiler can vectorize
    int64_t i = 0;
    for (; i + 4 <= c.d; i += 4) {
      for (int64_t j = 0; j < 4; ++j) s[j] += q[i + j] * kp[i + j];
    }
    for (; i < c.d; ++i) s[0] += q[i] * kp[i];
    out[p] = (s[0] + s[1]) + (s[2] + s[3]);
  }
#endif
}

/// Queries of one work item: `slots` rows of d floats, plus SDOT forms.
struct Queries {
  std::vector<const float*> rows;
  const uint8_t* q8 = nullptr;      // slots x head_bytes (Q8_0)
  std::vector<float> scales;        // slots x q8_blocks (few slots only)
  const uint8_t* panels = nullptr;  // PanelQ8_0 [slots / 4][q8_blocks]
};

/// Prepares the quantized query forms once per work item.
void PrepareQueries(const Context& c, AttentionScratch& s, Queries* q) {
#if defined(__aarch64__)
  if (!c.sdot_q8) return;
  const int64_t slots = int64_t(q->rows.size());
  const int64_t bytes = c.q8_blocks * kQ8Bytes;
  uint8_t* q8 = Reserve(s.queries, size_t(slots * bytes));
  for (int64_t i = 0; i < slots; ++i) {
    arm64::QuantizeQ8_0(q->rows[size_t(i)], q8 + i * bytes, c.d);
  }
  q->q8 = q8;
  if (slots <= kLanes) {  // decode: ScoreBlockSdot reads the rows directly
    q->scales.resize(size_t(slots * c.q8_blocks));
    for (int64_t i = 0; i < slots * c.q8_blocks; ++i) {
      uint16_t half;
      std::memcpy(&half, q8 + i * kQ8Bytes, sizeof(half));
      q->scales[size_t(i)] = quants::HalfToFloat(half);
    }
    return;
  }
  // Query panels first, then room for one block of key panels.
  const int64_t query_panels = (slots + kLanes - 1) / kLanes;
  const int64_t key_panels = kAttnPositionBlock / kLanes;
  constexpr int64_t kPanel = int64_t(sizeof(arm64::PanelQ8_0));
  uint8_t* mem = Reserve(
      s.panels,
      size_t((query_panels + key_panels) * c.q8_blocks * kPanel + kPanel));
  mem += (16 - reinterpret_cast<uintptr_t>(mem) % 16) % 16;  // NEON alignment
  auto* panels = reinterpret_cast<arm64::PanelQ8_0*>(mem);
  for (int64_t p = 0; p < query_panels; ++p) {
    const uint8_t* ptrs[kLanes] = {};
    const int64_t rows = std::min(kLanes, slots - p * kLanes);
    for (int64_t i = 0; i < rows; ++i) ptrs[i] = q8 + (p * kLanes + i) * bytes;
    arm64::PackPanelQ8_0(ptrs, int(rows), c.q8_blocks,
                         panels + p * c.q8_blocks);
  }
  q->panels = mem;
#else
  (void)c;
  (void)s;
  (void)q;
#endif
}

#if defined(__aarch64__)
/// SDOT scores of all query slots against np positions of a Q8_0 cache.
void ScoreBlockSdot(const Context& c, const Queries& q, int64_t kv_head,
                    int64_t p0, int64_t np, float* scores, int64_t stride) {
  const int64_t slots = int64_t(q.rows.size());
  const int64_t bytes = c.q8_blocks * kQ8Bytes;
  if (slots <= kLanes) {  // too few queries to pay for interleaving the keys
    const uint8_t* ptrs[kLanes] = {};
    float dots[kLanes];
    for (int64_t i = 0; i < slots; ++i) ptrs[i] = q.q8 + i * bytes;
    int64_t p = 0;
    for (; p + kLanes <= np; p += kLanes) {
      const uint8_t* keys[kLanes];
      for (int64_t k = 0; k < kLanes; ++k) {
        keys[k] = HeadRow(c.job.keys, p0 + p + k, kv_head);
      }
      arm64::DotKeys4Q8_0(ptrs, q.scales.data(), int(slots), keys, c.q8_blocks,
                          scores + p, stride);
    }
    for (; p < np; ++p) {
      arm64::DotQ8_0_Q8_0_Group(ptrs, int(slots),
                                HeadRow(c.job.keys, p0 + p, kv_head),
                                c.q8_blocks, dots);
      for (int64_t i = 0; i < slots; ++i) scores[i * stride + p] = dots[i];
    }
    return;
  }
  const auto* queries = reinterpret_cast<const arm64::PanelQ8_0*>(q.panels);
  const int64_t query_panels = (slots + kLanes - 1) / kLanes;
  auto* keys =
      const_cast<arm64::PanelQ8_0*>(queries) + query_panels * c.q8_blocks;
  const int64_t key_panels = (np + kLanes - 1) / kLanes;
  for (int64_t k = 0; k < key_panels; ++k) {
    const uint8_t* ptrs[kLanes] = {};
    const int64_t rows = std::min(kLanes, np - k * kLanes);
    for (int64_t i = 0; i < rows; ++i) {
      ptrs[i] = HeadRow(c.job.keys, p0 + k * kLanes + i, kv_head);
    }
    arm64::PackPanelQ8_0(ptrs, int(rows), c.q8_blocks, keys + k * c.q8_blocks);
  }
  float dots[4][4];
  for (int64_t i = 0; i < query_panels; ++i) {
    const int64_t used = std::min(kLanes, slots - i * kLanes);
    for (int64_t k = 0; k < key_panels; ++k) {
      arm64::DotPanelQ8_0(queries + i * c.q8_blocks, keys + k * c.q8_blocks,
                          c.q8_blocks, dots);
      const int64_t rows = std::min(kLanes, np - k * kLanes);
      for (int64_t j = 0; j < used; ++j) {
        std::memcpy(scores + (i * kLanes + j) * stride + k * kLanes, dots[j],
                    size_t(rows) * sizeof(float));
      }
    }
  }
}
#endif

/// Raw dot products of every slot with positions [p0, p0 + np) of a KV head:
/// scores[slot * stride + p] for p in [0, np), np <= kAttnPositionBlock.
void ScoreBlock(const Context& c, const Queries& q, int64_t kv_head, int64_t p0,
                int64_t np, float* block, float* scores, int64_t stride) {
  const int64_t slots = int64_t(q.rows.size());
#if defined(__aarch64__)
  if (c.sdot_q8) {
    ScoreBlockSdot(c, q, kv_head, p0, np, scores, stride);
    return;
  }
#endif
#if defined(__x86_64__) || defined(_M_X64)
  if (c.x86_f16_keys) {
    for (int64_t i = 0; i < slots; ++i) {
      for (int64_t p = 0; p < np; ++p) {
        scores[i * stride + p] =
            x86::DotF16_F32_Avx2(reinterpret_cast<const uint16_t*>(
                                     HeadRow(c.job.keys, p0 + p, kv_head)),
                                 q.rows[size_t(i)], c.d);
      }
    }
    return;
  }
#endif
  LoadBlock(c, c.job.keys, kv_head, p0, np, block);
  for (int64_t i = 0; i < slots; ++i) {
    DotRows(c, q.rows[size_t(i)], block, np, scores + i * stride);
  }
}

/// Brings values [p0, p0 + np) of a KV head into the form MixBlock reads:
/// interleaved int8 (SDOT), nothing (x86 reads FP16 directly) or floats.
void LoadValues(const Context& c, int64_t kv_head, int64_t p0, int64_t np,
                float* block) {
  if (c.x86_f16_values) return;
#if defined(__aarch64__)
  if (c.sdot_q8_values) {
    auto* panels = reinterpret_cast<arm64::PanelQ8_0*>(block);
    for (int64_t p = 0; p < np; p += kLanes) {
      const uint8_t* ptrs[kLanes] = {};
      const int64_t rows = std::min(kLanes, np - p);
      for (int64_t i = 0; i < rows; ++i) {
        ptrs[i] = HeadRow(c.job.values, p0 + p + i, kv_head);
      }
      arm64::PackValuesQ8_0(ptrs, int(rows), c.q8_blocks,
                            panels + p / kLanes * c.q8_blocks);
    }
    return;
  }
#endif
  LoadBlock(c, c.job.values, kv_head, p0, np, block);
}

/// out += sum_p w[p] * v[p] over positions [begin, end) of the value block
/// [p0, p0 + np) prepared by LoadValues; w[0] belongs to begin.
void MixBlock(const Context& c, const float* w, int64_t kv_head, int64_t p0,
              int64_t np, int64_t begin, int64_t end, const float* block,
              float* out) {
#if defined(__x86_64__) || defined(_M_X64)
  if (c.x86_f16_values) {
    for (int64_t p = begin; p < end; ++p) {
      x86::AccumF16_F32_Avx2(
          w[p - begin],
          reinterpret_cast<const uint16_t*>(HeadRow(c.job.values, p, kv_head)),
          c.d, out);
    }
    return;
  }
#endif
  (void)kv_head;
  (void)np;
#if defined(__aarch64__)
  if (c.sdot_q8_values) {
    // Whole panels: positions the query does not see get weight zero.
    float weights[kAttnPositionBlock] = {};
    std::memcpy(weights + (begin - p0), w, size_t(end - begin) * sizeof(float));
    arm64::MixPanelsQ8_0(weights,
                         reinterpret_cast<const arm64::PanelQ8_0*>(block),
                         (np + kLanes - 1) / kLanes * kLanes, c.q8_blocks, out);
    return;
  }
#endif
  const float* v = block + (begin - p0) * c.d;
#if defined(__aarch64__)
  arm64::MixRowsF32(w, v, end - begin, c.d, out);
#else
  for (int64_t p = 0; p < end - begin; ++p) {
    for (int64_t i = 0; i < c.d; ++i) out[i] += w[p] * v[p * c.d + i];
  }
#endif
}

#if defined(__aarch64__)
static_assert(kAttnPositionBlock <= arm64::kMixMaxPositions);
#endif

/// Scale, optional soft cap and softmax over len raw dot products, in place.
void FinishScores(const Context& c, float* s, int64_t len) {
  const backend::AttentionShape& shape = c.job.shape;
  float max_s = -INFINITY;
  for (int64_t p = 0; p < len; ++p) {
    s[p] *= shape.scale;
    if (shape.logit_softcap > 0.0f) {
      s[p] = shape.logit_softcap * std::tanh(s[p] / shape.logit_softcap);
    }
    max_s = std::max(max_s, s[p]);
  }
#if defined(__aarch64__)
  arm64::SoftmaxRowF32(s, len, max_s);
#else
  float sum = 0.0f;
  for (int64_t p = 0; p < len; ++p) {
    s[p] = std::exp(s[p] - max_s);
    sum += s[p];
  }
  const float inv = 1.0f / sum;
  for (int64_t p = 0; p < len; ++p) s[p] *= inv;
#endif
}

/// Prompt work item: query rows [r0, r1) of one KV head.
void AttendRows(const Context& c, int64_t kv_head, int64_t r0, int64_t r1,
                AttentionScratch& s) {
  const AttentionJob& job = c.job;
  const int64_t slots = (r1 - r0) * c.group;
  Queries q;
  q.rows.resize(size_t(slots));
  std::vector<float*> outs(static_cast<size_t>(slots));
  Visible all = VisibleAt(job.shape, job.first_position + r0);
  for (int64_t r = r0; r < r1; ++r) {
    const Visible v = VisibleAt(job.shape, job.first_position + r);
    all = {std::min(all.begin, v.begin), std::max(all.end, v.end)};
    for (int64_t g = 0; g < c.group; ++g) {
      const int64_t column = (kv_head * c.group + g) * c.d;
      const size_t slot = size_t((r - r0) * c.group + g);
      q.rows[slot] = job.q + r * job.q_stride + column;
      outs[slot] = job.out + r * job.out_stride + column;
      std::memset(outs[slot], 0, size_t(c.d) * sizeof(float));
    }
  }
  PrepareQueries(c, s, &q);
  const int64_t len = all.end - all.begin;
  float* scores = Reserve(s.scores, size_t(slots * len));
  float* block = Reserve(s.block, size_t(kAttnPositionBlock * c.d));

  // Positions beyond a row's own range are scored too (whole SDOT panels) and
  // ignored below; the cache rows of the full batch are already written.
  for (int64_t p = 0; p < len; p += kAttnPositionBlock) {
    const int64_t np = std::min(kAttnPositionBlock, len - p);
    ScoreBlock(c, q, kv_head, all.begin + p, np, block, scores + p, len);
  }
  for (int64_t i = 0; i < slots; ++i) {
    const Visible v =
        VisibleAt(job.shape, job.first_position + r0 + i / c.group);
    FinishScores(c, scores + i * len + (v.begin - all.begin), v.end - v.begin);
  }
  // Float values are 4 times wider than Q8_0: shorter blocks stay in L1.
  const int64_t mix_positions =
      c.sdot_q8_values ? kAttnPositionBlock : kAttnPositionBlock / 4;
  for (int64_t p0 = all.begin; p0 < all.end; p0 += mix_positions) {
    const int64_t p1 = std::min(all.end, p0 + mix_positions);
    LoadValues(c, kv_head, p0, p1 - p0, block);
    for (int64_t i = 0; i < slots; ++i) {
      const Visible v =
          VisibleAt(job.shape, job.first_position + r0 + i / c.group);
      const int64_t begin = std::max(p0, v.begin);
      const int64_t end = std::min(p1, v.end);
      if (begin >= end) continue;
      MixBlock(c, scores + i * len + (begin - all.begin), kv_head, p0, p1 - p0,
               begin, end, block, outs[size_t(i)]);
    }
  }
}

/// Decode of one long row: threads divide the positions. The division is
/// fixed by the thread count (not by timing), so results repeat exactly.
void AttendSplitPositions(const Context& c, CpuPool& pool,
                          std::vector<AttentionScratch>& scratch) {
  constexpr int64_t kStep = 2 * kLanes;  // rows read together, all heads
  const AttentionJob& job = c.job;
  const int64_t kv_heads = job.shape.kv_heads;
  const int64_t heads = job.shape.heads;
  const Visible v = VisibleAt(job.shape, job.first_position);
  const int64_t len = v.end - v.begin;
  const int64_t parts = pool.threads();
  const int64_t part_len =
      ((len + parts - 1) / parts + kStep - 1) / kStep * kStep;
  float* scores = Reserve(scratch[0].scores, size_t(heads * len));

  // Scores: rows in sequence, all heads of a few rows at a time.
  pool.ParallelFor(parts, 1, [&](int tid, int64_t i0, int64_t i1) {
    AttentionScratch& s = scratch[size_t(tid)];
    float* block = Reserve(s.block, size_t(kAttnPositionBlock * c.d));
    // One query set per KV head; the scratch keeps only the current one, so
    // the sets are built here once per part.
    std::vector<AttentionScratch> own(static_cast<size_t>(kv_heads));
    std::vector<Queries> q(static_cast<size_t>(kv_heads));
    for (int64_t h = 0; h < kv_heads; ++h) {
      for (int64_t g = 0; g < c.group; ++g) {
        q[size_t(h)].rows.push_back(job.q + (h * c.group + g) * c.d);
      }
      PrepareQueries(c, own[size_t(h)], &q[size_t(h)]);
    }
    for (int64_t part = i0; part < i1; ++part) {
      const int64_t end = std::min(len, (part + 1) * part_len);
      for (int64_t p = part * part_len; p < end; p += kStep) {
        const int64_t np = std::min(kStep, end - p);
        for (int64_t h = 0; h < kv_heads; ++h) {
          ScoreBlock(c, q[size_t(h)], h, v.begin + p, np, block,
                     scores + h * c.group * len + p, len);
        }
      }
    }
  });
  pool.ParallelFor(heads, 1, [&](int, int64_t h0, int64_t h1) {
    for (int64_t h = h0; h < h1; ++h) FinishScores(c, scores + h * len, len);
  });
  // Values: every part mixes into its own copy of the output row.
  const int64_t width = heads * c.d;
  float* partial = Reserve(scratch[0].partial, size_t(parts * width));
  pool.ParallelFor(parts, 1, [&](int tid, int64_t i0, int64_t i1) {
    float* block =
        Reserve(scratch[size_t(tid)].block, size_t(kAttnPositionBlock * c.d));
    for (int64_t part = i0; part < i1; ++part) {
      float* out = partial + part * width;
      std::memset(out, 0, size_t(width) * sizeof(float));
      const int64_t end = std::min(len, (part + 1) * part_len);
      for (int64_t p = part * part_len; p < end; p += kStep) {
        const int64_t p0 = v.begin + p;
        const int64_t p1 = v.begin + std::min(end, p + kStep);
        for (int64_t h = 0; h < kv_heads; ++h) {
          LoadValues(c, h, p0, p1 - p0, block);
          for (int64_t g = 0; g < c.group; ++g) {
            const int64_t head = h * c.group + g;
            MixBlock(c, scores + head * len + p, h, p0, p1 - p0, p0, p1, block,
                     out + head * c.d);
          }
        }
      }
    }
  });
  for (int64_t i = 0; i < width; ++i) {
    float sum = 0.0f;
    for (int64_t part = 0; part < parts; ++part) {
      sum += partial[part * width + i];
    }
    job.out[i] = sum;
  }
}

}  // namespace

void RunAttention(const AttentionJob& job, const CpuFacts& facts, CpuPool& pool,
                  std::vector<AttentionScratch>& scratch) {
  if (scratch.size() < size_t(pool.threads())) {
    scratch.resize(size_t(pool.threads()));
  }
  const Context c(job, facts);
  const Visible last = VisibleAt(job.shape, job.first_position + job.n - 1);
  if (job.n == 1 && pool.threads() > 1 &&
      last.end - last.begin >= kSplitPositions) {
    AttendSplitPositions(c, pool, scratch);
    return;
  }
  const int64_t rows = AttnRowsPerBlock(c.group, last.end);
  const int64_t blocks = (job.n + rows - 1) / rows;
  const int64_t kv_heads = job.shape.kv_heads;
  pool.ParallelFor(blocks * kv_heads, 1, [&](int tid, int64_t i0, int64_t i1) {
    for (int64_t i = i0; i < i1; ++i) {
      const int64_t r0 = i / kv_heads * rows;
      AttendRows(c, i % kv_heads, r0, std::min(job.n, r0 + rows),
                 scratch[size_t(tid)]);
    }
  });
}

}  // namespace odana::cpu
