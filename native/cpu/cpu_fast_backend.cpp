// Native fast CPU backend implementation (see cpu_fast_backend.h).
// Step 3 baseline: multi-threaded portable kernels, demand-paged mmap KV cache
// (FP32 / FP16 / Q8_0), memory-aware context policy, selector logging, and
// per-op profiling. Step 4 plugs ARM64 SDOT / repacked 4x4 GEMM / NEON
// kernels directly into the dispatch points marked below.

#include "cpu/cpu_fast_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <string_view>

#include "base/bytes.h"
#include "cpu/cpu_kernels_arm64.h"
#if defined(__aarch64__)
#include "cpu/cpu_gemm_arm64.h"
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include "cpu/cpu_kernels_x86.h"
#endif
#include "models/gguf_lookup.h"
#include "quants/dequant.h"
#include "quants/hadamard.h"

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace odana::cpu {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int64_t kQ8Block = 32;
constexpr int64_t kQ8BlockBytes = 34;  // fp16 scale + 32 int8 values
constexpr float kSoftplusLinear = 20.0f;
// RAM kept free on Linux when picking the default CPU max context: leaves room
// for OS services, activations, and repacking scratch (Pi 5 8 GB safe margin).
constexpr uint64_t kRamReserveBytes = uint64_t(1536) << 20;  // 1.5 GiB
constexpr int32_t kFallbackMaxCtx = 4096;

inline double ElapsedUs(Clock::time_point t0) {
  return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

inline uint16_t FloatToHalf(float value) {
  uint32_t x = 0;
  std::memcpy(&x, &value, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = int32_t((x >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = x & 0x007fffffu;
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant = (mant | 0x00800000u) >> (1 - exp);
    return uint16_t(sign | ((mant + 0x00001000u) >> 13));
  }
  if (exp >= 31) return uint16_t(sign | 0x7bffu);
  const uint32_t rounded = mant + 0x00001000u;
  if (rounded & 0x00800000u) {
    ++exp;
    if (exp >= 31) return uint16_t(sign | 0x7bffu);
    return uint16_t(sign | (uint32_t(exp) << 10));
  }
  return uint16_t(sign | (uint32_t(exp) << 10) | (rounded >> 13));
}

inline float HalfToFloatFast(uint16_t h) { return quants::HalfToFloat(h); }

#if !defined(__aarch64__)  // ARM64 uses the NEON version
inline void QuantizeQ8_0Row(const float* src, int64_t cols, uint8_t* dst) {
  const int64_t blocks = cols / kQ8Block;
  for (int64_t b = 0; b < blocks; ++b) {
    const float* x = src + b * kQ8Block;
    float amax = 0.0f;
    for (int64_t i = 0; i < kQ8Block; ++i) {
      amax = std::max(amax, std::fabs(x[i]));
    }
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const uint16_t dh = FloatToHalf(d);
    uint8_t* out = dst + b * kQ8BlockBytes;
    std::memcpy(out, &dh, sizeof(dh));
    int8_t* q = reinterpret_cast<int8_t*>(out + 2);
    for (int64_t i = 0; i < kQ8Block; ++i) {
      const float v = std::round(x[i] * id);
      q[i] = int8_t(std::clamp(v, -127.0f, 127.0f));
    }
  }
}
#endif

inline void DequantQ8_0Row(const uint8_t* src, int64_t cols, float* dst) {
  const int64_t blocks = cols / kQ8Block;
  for (int64_t b = 0; b < blocks; ++b) {
    const uint8_t* in = src + b * kQ8BlockBytes;
    uint16_t dh = 0;
    std::memcpy(&dh, in, sizeof(dh));
    const float d = HalfToFloatFast(dh);
    const int8_t* q = reinterpret_cast<const int8_t*>(in + 2);
    float* y = dst + b * kQ8Block;
    for (int64_t i = 0; i < kQ8Block; ++i) y[i] = d * float(q[i]);
  }
}

inline void RmsNormRow(const float* x, const float* w, int64_t cols, float eps,
                       float* y) {
  double sum = 0.0;
  for (int64_t i = 0; i < cols; ++i) sum += double(x[i]) * double(x[i]);
  const float scale = float(1.0 / std::sqrt(sum / double(cols) + double(eps)));
  if (w != nullptr) {
    for (int64_t i = 0; i < cols; ++i) y[i] = x[i] * scale * w[i];
  } else {
    for (int64_t i = 0; i < cols; ++i) y[i] = x[i] * scale;
  }
}

inline void L2NormalizeRow(float* x, int64_t cols, float eps) {
  double sum = 0.0;
  for (int64_t i = 0; i < cols; ++i) sum += double(x[i]) * double(x[i]);
  const float scale = float(1.0 / std::sqrt(sum + double(eps)));
  for (int64_t i = 0; i < cols; ++i) x[i] *= scale;
}

inline float Silu(float g) { return g / (1.0f + std::exp(-g)); }
inline float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float Softplus(float x) {
  return x > kSoftplusLinear ? x : std::log(1.0f + std::exp(x));
}

inline float DotF32(const float* a, const float* b, int64_t cols) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  int64_t i = 0;
  for (; i + 4 <= cols; i += 4) {
    s0 += a[i + 0] * b[i + 0];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  float s = (s0 + s1) + (s2 + s3);
  for (; i < cols; ++i) s += a[i] * b[i];
  return s;
}

std::string ReadArch(const gguf::File& file) {
  const gguf::Kv* kv = gguf::FindKey(file, "general.architecture"_str);
  if (kv == nullptr || kv->type != gguf::ValueType::kString) return {};
  const uint64_t len = LoadLe<uint64_t>(file.bytes.data + kv->value_offset);
  return std::string(
      reinterpret_cast<const char*>(file.bytes.data + kv->value_offset + 8),
      size_t(len));
}

bool ReadMetaNumber(const gguf::File& file, const std::string& key,
                    double* out) {
  return models::Number(file, {key.data(), key.size()}, out);
}

}  // namespace

uint64_t ReadAvailableRamBytes() {
#if defined(__linux__)
  std::FILE* f = std::fopen("/proc/meminfo", "r");
  if (f == nullptr) return 0;
  char line[256];
  unsigned long long avail_kb = 0;
  while (std::fgets(line, sizeof(line), f) != nullptr) {
    if (std::sscanf(line, "MemAvailable: %llu kB", &avail_kb) == 1) {
      break;
    }
  }
  std::fclose(f);
  return uint64_t(avail_kb) * 1024ull;
#else
  return 0;
#endif
}

int32_t ComputeMaxCpuContext(const gguf::File& file, uint64_t model_bytes,
                             KvFormat kv_format, int32_t fallback_ctx,
                             uint64_t avail_override) {
  const std::string arch = ReadArch(file);
  if (arch.empty()) return fallback_ctx;
  double ctx_d = 0, layers_d = 0, kv_heads_d = 0, key_d = 0, val_d = 0;
  if (!ReadMetaNumber(file, arch + ".context_length", &ctx_d) ||
      !ReadMetaNumber(file, arch + ".block_count", &layers_d) ||
      !ReadMetaNumber(file, arch + ".attention.head_count_kv", &kv_heads_d)) {
    return fallback_ctx;
  }
  if (!ReadMetaNumber(file, arch + ".attention.key_length", &key_d)) {
    double hidden_d = 0, heads_d = 0;
    if (ReadMetaNumber(file, arch + ".embedding_length", &hidden_d) &&
        ReadMetaNumber(file, arch + ".attention.head_count", &heads_d) &&
        heads_d > 0) {
      key_d = hidden_d / heads_d;
    }
  }
  if (!ReadMetaNumber(file, arch + ".attention.value_length", &val_d)) {
    val_d = key_d;
  }
  if (ctx_d <= 0 || layers_d <= 0 || kv_heads_d <= 0 || key_d <= 0) {
    return fallback_ctx;
  }
  // Hybrid models only hold KV caches on full-attention layers.
  double attn_layers = layers_d;
  double interval_d = 0;
  if (ReadMetaNumber(file, arch + ".full_attention_interval", &interval_d) &&
      interval_d >= 2) {
    attn_layers = std::floor(layers_d / interval_d);
    if (attn_layers < 1) attn_layers = 1;
  }
  const double kv_bytes_per_tok =
      attn_layers * kv_heads_d * (key_d + val_d) * KvBytesPerValue(kv_format);
  if (kv_bytes_per_tok <= 0) return fallback_ctx;

  const uint64_t avail =
      avail_override > 0 ? avail_override : ReadAvailableRamBytes();
  if (avail == 0) return fallback_ctx;
  // Assume weights may occupy up to ~1x model_bytes in RAM if not yet paged.
  const uint64_t needed_base = kRamReserveBytes + model_bytes;
  if (avail <= needed_base) return std::min(fallback_ctx, int32_t(ctx_d));
  const uint64_t kv_budget = avail - needed_base;
  const int64_t fit = int64_t(double(kv_budget) / kv_bytes_per_tok);
  // Align down to a clean multiple of 1024 when >= 1024.
  const int64_t aligned = fit >= 1024 ? (fit / 1024) * 1024 : fit;
  const int32_t max_model = int32_t(std::min<double>(ctx_d, 1 << 20));
  return std::max<int32_t>(kFallbackMaxCtx,
                           std::min<int32_t>(max_model, int32_t(aligned)));
}

CpuFastBackend::~CpuFastBackend() {
  FreeRepacked();
  FreeBuffers();
  pmu_.Close();
  pool_.Shutdown();
}

void CpuFastBackend::MmapDeleter::operator()(uint8_t* p) const {
#if defined(__linux__)
  if (p != nullptr && bytes > 0) munmap(p, bytes);
#else
  (void)p;
#endif
}

void CpuFastBackend::AlignedDeleter::operator()(uint8_t* p) const {
  if (p != nullptr) std::free(p);
}

void CpuFastBackend::FreeRepacked() { repacked_.clear(); }

const void* CpuFastBackend::FindRepacked(uint32_t tensor_index) const {
  if (tensor_index >= repacked_.size()) return nullptr;
  return repacked_[tensor_index].ptr.get();
}

void CpuFastBackend::PrepareRepackedWeights() {
  FreeRepacked();
#if defined(__aarch64__)
  if (!facts_.has_dotprod || file_ == nullptr) return;
  if (const char* env = std::getenv("ODANA_CPU_REPACK");
      env != nullptr && std::strcmp(env, "0") == 0) {
    return;
  }
  const auto t0 = Clock::now();
  const uint64_t count = file_->tensors.size;
  repacked_.resize(size_t(count));
  const uint64_t avail = ReadAvailableRamBytes();
  const uint64_t budget =
      avail > kRamReserveBytes ? avail - kRamReserveBytes : 0;

  uint64_t src_total = 0;
  uint64_t dst_total = 0;
  int tensors_repacked = 0;

  for (uint64_t i = 0; i < count; ++i) {
    const gguf::TensorInfo& t = file_->tensors[i];
    if (t.n_dims != 2) continue;
    const int64_t cols = int64_t(t.dims[0]);
    const int64_t rows = int64_t(t.dims[1]);
    // Skip tiny tensors and giant vocab output projections (only run at n=1).
    if (rows < 256 || rows > 65536 || (rows % 4) != 0 ||
        (cols % arm64::kQK) != 0) {
      continue;
    }
    const uint32_t type = t.type;
    if (type != kTypeQ4_K && type != kTypeQ5_K && type != kTypeQ6_K) continue;

    const int64_t nblocks = cols / arm64::kQK;
    const int64_t strips = rows / 4;
    const uint64_t block_size =
        type == kTypeQ4_K ? sizeof(arm64::RepackedQ4K4)
                          : (type == kTypeQ5_K ? sizeof(arm64::RepackedQ5K4)
                                               : sizeof(arm64::RepackedQ6K4));
    const uint64_t need = uint64_t(strips) * uint64_t(nblocks) * block_size;
    if (budget > 0 && dst_total + need > budget) continue;

    void* mem = nullptr;
    if (posix_memalign(&mem, 64, size_t(need)) != 0 || mem == nullptr) {
      continue;
    }
    std::unique_ptr<uint8_t, AlignedDeleter> dst_owner(
        static_cast<uint8_t*>(mem));
    uint8_t* dst = dst_owner.get();
    const uint8_t* src = data_.data + t.offset;
    const int64_t rb = quants::RowBytes(type, cols);

    const int64_t grain = std::max<int64_t>(4, strips / (facts_.threads * 8));
    pool_.ParallelFor(strips, grain, [&](int, int64_t s0, int64_t s1) {
      for (int64_t s = s0; s < s1; ++s) {
        const uint8_t* wbase = src + s * 4 * rb;
        uint8_t* d = dst + uint64_t(s) * uint64_t(nblocks) * block_size;
        if (type == kTypeQ4_K) {
          arm64::RepackQ4KStrip4(wbase, rb, nblocks,
                                 reinterpret_cast<arm64::RepackedQ4K4*>(d));
        } else if (type == kTypeQ5_K) {
          arm64::RepackQ5KStrip4(wbase, rb, nblocks,
                                 reinterpret_cast<arm64::RepackedQ5K4*>(d));
        } else {
          arm64::RepackQ6KStrip4(wbase, rb, nblocks,
                                 reinterpret_cast<arm64::RepackedQ6K4*>(d));
        }
      }
    });

#if defined(__linux__)
    // Release the original mmap pages immediately so RSS stays ~1x model size
    // instead of 2x (aligned strictly inside the tensor range).
    const uintptr_t ps =
        uintptr_t(facts_.page_size > 0 ? facts_.page_size : 4096);
    const uintptr_t s_addr = reinterpret_cast<uintptr_t>(src);
    const uintptr_t e_addr = s_addr + uintptr_t(t.nbytes);
    const uintptr_t a_start = (s_addr + ps - 1) & ~(ps - 1);
    const uintptr_t a_end = e_addr & ~(ps - 1);
    if (a_end > a_start) {
      (void)madvise(reinterpret_cast<void*>(a_start), size_t(a_end - a_start),
                    MADV_DONTNEED);
    }
#endif

    repacked_[size_t(i)] = {std::move(dst_owner), need, type, rows, cols};
    src_total += t.nbytes;
    dst_total += need;
    ++tensors_repacked;
  }

  if (tensors_repacked > 0) {
    const double ms = ElapsedUs(t0) / 1000.0;
    std::fprintf(stderr, "[repack: %d tensors, %.1f MB -> %.1f MB (%.2f s)]\n",
                 tensors_repacked, double(src_total) / (1024.0 * 1024.0),
                 double(dst_total) / (1024.0 * 1024.0), ms / 1000.0);
  }
#endif
}

void CpuFastBackend::FreeBuffers() { buffers_.clear(); }

void CpuFastBackend::Attach(const gguf::File& file, Bytes data,
                            int num_threads) {
  FreeBuffers();
  file_ = &file;
  data_ = data;
  buffers_.emplace_back();  // slot 0 = invalid tensor
  const int threads = num_threads > 0 ? num_threads : DefaultThreadCount();
  facts_ = DetectCpuFacts(threads);
  pool_.Init(facts_.threads);
  (void)pmu_.Open();

  // KV format selection: Q8_0 via ODANA_KV_Q8=1; else FP16 by default.
  kv_format_ = KvFormat::kFp16;
  if (const char* env = std::getenv("ODANA_KV_Q8")) {
    if (std::strcmp(env, "1") == 0) kv_format_ = KvFormat::kQ8_0;
  }
  gdn_fp16_ = false;
  if (const char* env = std::getenv("ODANA_GDN_FP16")) {
    if (std::strcmp(env, "1") == 0) gdn_fp16_ = true;
  }

  thread_row_.resize(size_t(facts_.threads));
  thread_scores_.resize(size_t(facts_.threads));
  thread_kv_tmp_.resize(size_t(facts_.threads));
  avail_ram_before_repack_ = ReadAvailableRamBytes();
  PrepareRepackedWeights();
}

std::string CpuFastBackend::Describe() const {
  const char* kv =
      kv_format_ == KvFormat::kQ8_0
          ? "KV Q8_0"
          : (kv_format_ == KvFormat::kFp16 ? "KV FP16" : "KV FP32");
  std::string out = "cpu-fast (";
  out += std::to_string(facts_.threads) + "T, ";
  out += std::to_string(facts_.page_size / 1024) + "K page";
  if (facts_.has_dotprod) out += ", SDOT";
  if (facts_.has_fp16) out += ", FP16";
  if (facts_.has_avx2 && facts_.has_fma) out += ", AVX2";
  if (gdn_fp16_) out += ", GDN FP16";
  out += ", ";
  out += kv;
  out += ")";
  return out;
}

int64_t CpuFastBackend::RowBytesFor(int64_t cols, KvFormat fmt) const {
  switch (fmt) {
    case KvFormat::kFp32:
      return cols * int64_t(sizeof(float));
    case KvFormat::kFp16:
      return cols * int64_t(sizeof(uint16_t));
    case KvFormat::kQ8_0:
      return (cols % kQ8Block == 0) ? (cols / kQ8Block) * kQ8BlockBytes
                                    : cols * int64_t(sizeof(float));
  }
  return cols * int64_t(sizeof(float));
}

const uint8_t* CpuFastBackend::WeightPtr(const backend::Weight& w) const {
  return data_.data + file_->tensors[w.index].offset;
}

const float* CpuFastBackend::F32Weight(const backend::Weight& w) const {
  if (w.rows == 0) return nullptr;
  return reinterpret_cast<const float*>(WeightPtr(w));
}

void CpuFastBackend::EnableProfiling(bool enable) {
  if (enable) {
    ResetProfile();
    profiling_ = true;
    pmu_.Start();
  } else {
    if (profiling_) {
      last_pmu_ = pmu_.Stop();
    }
    profiling_ = false;
  }
}

void CpuFastBackend::ResetProfile() {
  profile_.clear();
  profile_wall_us_ = 0.0;
  last_pmu_ = {};
}

void CpuFastBackend::RecordProfile(const char* kernel, uint32_t type,
                                   int64_t rows, int64_t cols, int64_t n,
                                   ProfileKind kind, double us, double flops,
                                   double bytes) {
  if (!profiling_) return;
  ProfileKey key{kernel, type, rows, cols, n};
  ProfileTotals& tot = profile_[key];
  tot.kind = kind;
  tot.calls += 1;
  tot.us += us;
  tot.flops += flops;
  tot.bytes += bytes;
  profile_wall_us_ += us;
}

backend::Tensor CpuFastBackend::Allocate(int64_t rows, int64_t cols) {
  uint64_t bytes = 0;
  if (rows <= 0 || cols <= 0) return {0, rows, cols};
  const int64_t rb = cols * int64_t(sizeof(float));
  if (rb <= 0 || !CheckedMul(uint64_t(rows), uint64_t(rb), &bytes)) {
    return {0, rows, cols};
  }
  std::unique_ptr<uint8_t[]> mem(new (std::nothrow) uint8_t[size_t(bytes)]());
  if (!mem) return {0, rows, cols};
  Buffer b;
  b.heap = std::move(mem);
  b.bytes = bytes;
  b.rows = rows;
  b.cols = cols;
  b.row_bytes = rb;
  b.format = KvFormat::kFp32;
  const uint32_t id = uint32_t(buffers_.size());
  buffers_.push_back(std::move(b));
  return {id, rows, cols};
}

backend::Tensor CpuFastBackend::AllocateKv(int64_t rows, int64_t cols) {
  if (rows <= 0 || cols <= 0) return {0, rows, cols};
  KvFormat fmt = kv_format_;
  if (fmt == KvFormat::kQ8_0 && (cols % kQ8Block) != 0) fmt = KvFormat::kFp16;
  const int64_t rb = RowBytesFor(cols, fmt);
  uint64_t bytes = 0;
  if (rb <= 0 || !CheckedMul(uint64_t(rows), uint64_t(rb), &bytes)) {
    return {0, rows, cols};
  }
  Buffer b;
  b.bytes = bytes;
  b.rows = rows;
  b.cols = cols;
  b.row_bytes = rb;
  b.format = fmt;
#if defined(__linux__)
  // Demand-paged anonymous mmap: zero eager RSS and zero startup zeroing.
  void* p = mmap(nullptr, size_t(bytes), PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return {0, rows, cols};
  b.mmap = std::unique_ptr<uint8_t, MmapDeleter>(static_cast<uint8_t*>(p),
                                                 MmapDeleter{size_t(bytes)});
#else
  std::unique_ptr<uint8_t[]> mem(new (std::nothrow) uint8_t[size_t(bytes)]());
  if (!mem) return {0, rows, cols};
  b.heap = std::move(mem);
#endif
  const uint32_t id = uint32_t(buffers_.size());
  buffers_.push_back(std::move(b));
  return {id, rows, cols};
}

backend::Tensor CpuFastBackend::AllocateState(int64_t rows, int64_t cols) {
  if (!gdn_fp16_) return Allocate(rows, cols);
  if (rows <= 0 || cols <= 0) return {0, rows, cols};
  const int64_t rb = RowBytesFor(cols, KvFormat::kFp16);
  uint64_t bytes = 0;
  if (rb <= 0 || !CheckedMul(uint64_t(rows), uint64_t(rb), &bytes)) {
    return {0, rows, cols};
  }
  std::unique_ptr<uint8_t[]> mem(new (std::nothrow) uint8_t[size_t(bytes)]());
  if (!mem) return {0, rows, cols};
  Buffer b;
  b.bytes = bytes;
  b.rows = rows;
  b.cols = cols;
  b.row_bytes = rb;
  b.format = KvFormat::kFp16;
  b.heap = std::move(mem);
  const uint32_t id = uint32_t(buffers_.size());
  buffers_.push_back(std::move(b));
  return {id, rows, cols};
}

void CpuFastBackend::Upload(backend::Tensor t, Span<const float> values) {
  UploadRows(t, 0, values);
}

void CpuFastBackend::UploadRows(backend::Tensor t, int64_t first_row,
                                Span<const float> values) {
  if (t.id == 0 || t.id >= buffers_.size() || first_row < 0 || t.cols <= 0) {
    return;
  }
  Buffer& b = buffers_[t.id];
  uint64_t start = 0;
  if (!CheckedMul(uint64_t(first_row), uint64_t(t.cols), &start)) return;
  uint64_t total_elems = 0;
  if (!CheckedMul(uint64_t(b.rows), uint64_t(b.cols), &total_elems) ||
      start > total_elems || values.size > total_elems - start) {
    return;
  }
  if (b.format == KvFormat::kFp32) {
    std::memcpy(b.data() + start * sizeof(float), values.data,
                size_t(values.size * sizeof(float)));
  } else if (b.format == KvFormat::kFp16) {
    uint8_t* dst = b.data() + start * sizeof(uint16_t);
    for (uint64_t i = 0; i < values.size; ++i) {
      const uint16_t h = FloatToHalf(values[i]);
      std::memcpy(dst + i * sizeof(uint16_t), &h, sizeof(h));
    }
  } else if (b.format == KvFormat::kQ8_0) {
    if (values.size % uint64_t(t.cols) != 0) return;
    const int64_t nrows = int64_t(values.size / uint64_t(t.cols));
    for (int64_t r = 0; r < nrows; ++r) {
      StoreKvRow(b, first_row + r, values.data + r * t.cols, t.cols);
    }
  }
}

void CpuFastBackend::Read(backend::Tensor t, int64_t row, Span<float> out) {
  ReadRows(t, row, 1, out);
}

void CpuFastBackend::ReadRows(backend::Tensor t, int64_t first_row,
                              int64_t rows, Span<float> out) {
  int64_t end = 0;
  if (t.id == 0 || t.id >= buffers_.size() || rows <= 0 || first_row < 0 ||
      t.cols <= 0 || !CheckedAddI64(first_row, rows, &end)) {
    return;
  }
  const Buffer& b = buffers_[t.id];
  if (end > b.rows) return;
  uint64_t start = 0, need = 0;
  if (!CheckedMul(uint64_t(first_row), uint64_t(t.cols), &start) ||
      !CheckedMul(uint64_t(rows), uint64_t(t.cols), &need) ||
      out.size != need) {
    return;
  }
  if (b.format == KvFormat::kFp32) {
    std::memcpy(out.data, b.data() + start * sizeof(float),
                size_t(out.size * sizeof(float)));
  } else if (b.format == KvFormat::kFp16) {
    const uint8_t* src = b.data() + start * sizeof(uint16_t);
    for (uint64_t i = 0; i < out.size; ++i) {
      uint16_t h = 0;
      std::memcpy(&h, src + i * sizeof(uint16_t), sizeof(h));
      out[i] = HalfToFloatFast(h);
    }
  } else if (b.format == KvFormat::kQ8_0) {
    for (int64_t r = 0; r < rows; ++r) {
      const uint8_t* rp =
          b.data() + uint64_t(first_row + r) * uint64_t(b.row_bytes);
      DequantQ8_0Row(rp, t.cols, out.data + r * t.cols);
    }
  }
}

int64_t CpuFastBackend::TensorBytes(backend::Tensor t) const {
  if (t.id == 0 || t.id >= buffers_.size()) return 0;
  return int64_t(buffers_[t.id].bytes);
}

bool CpuFastBackend::ReadBytesAt(backend::Tensor t, uint64_t offset,
                                 Span<uint8_t> out) {
  if (t.id == 0 || t.id >= buffers_.size()) return false;
  const Buffer& b = buffers_[t.id];
  if (offset > b.bytes || out.size > b.bytes - offset) return false;
  std::memcpy(out.data, b.data() + offset, size_t(out.size));
  return true;
}

bool CpuFastBackend::UploadBytesAt(backend::Tensor t, uint64_t offset,
                                   Span<const uint8_t> src) {
  if (t.id == 0 || t.id >= buffers_.size()) return false;
  Buffer& b = buffers_[t.id];
  if (offset > b.bytes || src.size > b.bytes - offset) return false;
  std::memcpy(b.data() + offset, src.data, size_t(src.size));
  return true;
}

void CpuFastBackend::LoadKvRow(const Buffer& src, int64_t row, int64_t kv_head,
                               int64_t d, float* dst) const {
  const uint8_t* rp = src.data() + uint64_t(row) * uint64_t(src.row_bytes);
  if (src.format == KvFormat::kFp32) {
    std::memcpy(dst, rp + uint64_t(kv_head * d) * sizeof(float),
                size_t(d) * sizeof(float));
  } else if (src.format == KvFormat::kFp16) {
    const uint8_t* h = rp + uint64_t(kv_head * d) * sizeof(uint16_t);
    for (int64_t i = 0; i < d; ++i) {
      uint16_t bits = 0;
      std::memcpy(&bits, h + i * sizeof(uint16_t), sizeof(bits));
      dst[i] = HalfToFloatFast(bits);
    }
  } else {
    DequantQ8_0Row(rp + kv_head * (d / kQ8Block) * kQ8BlockBytes, d, dst);
  }
}

void CpuFastBackend::StoreKvRow(Buffer& dst, int64_t row, const float* src,
                                int64_t cols) {
  uint8_t* row_ptr = dst.data() + uint64_t(row) * uint64_t(dst.row_bytes);
  if (dst.format == KvFormat::kFp32) {
    std::memcpy(row_ptr, src, size_t(cols) * sizeof(float));
  } else if (dst.format == KvFormat::kFp16) {
#if defined(__aarch64__)
    arm64::FloatToHalfRow(src, reinterpret_cast<uint16_t*>(row_ptr), cols);
#else
    for (int64_t i = 0; i < cols; ++i) {
      const uint16_t h = FloatToHalf(src[i]);
      std::memcpy(row_ptr + i * sizeof(uint16_t), &h, sizeof(h));
    }
#endif
  } else {
#if defined(__aarch64__)
    arm64::QuantizeQ8_0(src, row_ptr, cols);
#else
    QuantizeQ8_0Row(src, cols, row_ptr);
#endif
  }
}

int32_t CpuFastBackend::Argmax(backend::Tensor t, int64_t row) {
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  const float* data = F32Data(t) + row * t.cols;
  int64_t best = 0;
  float best_val = data[0];
  for (int64_t i = 1; i < t.cols; ++i) {
    if (data[i] > best_val) {
      best_val = data[i];
      best = i;
    }
  }
  if (profiling_) {
    RecordProfile("argmax", kTypeF32, 1, t.cols, 1, ProfileKind::kOther,
                  ElapsedUs(t0), 0.0, double(t.cols * sizeof(float)));
  }
  return int32_t(best);
}

void CpuFastBackend::Embed(const backend::Weight& w, Span<const int32_t> tokens,
                           backend::Tensor out) {
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  const int64_t rb = quants::RowBytes(w.type, w.cols);
  const uint8_t* base = WeightPtr(w);
  float* dst = F32Data(out);
  for (uint64_t r = 0; r < tokens.size; ++r) {
    quants::Dequantize(w.type, base + int64_t(tokens[r]) * rb, w.cols,
                       dst + int64_t(r) * w.cols);
  }
  if (profiling_) {
    RecordProfile("embed", w.type, int64_t(tokens.size), w.cols,
                  int64_t(tokens.size), ProfileKind::kOther, ElapsedUs(t0), 0.0,
                  double(int64_t(tokens.size) * rb));
  }
}

const float* CpuFastBackend::NormalizedRows(backend::Tensor x, int64_t first,
                                            int64_t n, backend::Norm norm) {
  const float* src = F32Data(x) + first * x.cols;
  if (!norm.enabled) return src;
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  const int64_t cols = x.cols;
  if (int64_t(norm_scratch_.size()) < n * cols) {
    norm_scratch_.resize(size_t(n * cols));
  }
  const float* nw = F32Weight(norm.weight);
  pool_.ParallelFor(n, 4, [&](int, int64_t b, int64_t e) {
    for (int64_t r = b; r < e; ++r) {
#if defined(__aarch64__)
      arm64::RmsNormF32(src + r * cols, nw, cols, norm.eps,
                        norm_scratch_.data() + r * cols);
#elif defined(__x86_64__) || defined(_M_X64)
      if (facts_.has_avx2 && facts_.has_fma) {
        x86::RmsNormF32_Avx2(src + r * cols, nw, cols, norm.eps,
                             norm_scratch_.data() + r * cols);
      } else {
        RmsNormRow(src + r * cols, nw, cols, norm.eps,
                   norm_scratch_.data() + r * cols);
      }
#else
      RmsNormRow(src + r * cols, nw, cols, norm.eps,
                 norm_scratch_.data() + r * cols);
#endif
    }
  });
  if (profiling_) {
    RecordProfile("rms_norm", kTypeF32, n, cols, n, ProfileKind::kNorm,
                  ElapsedUs(t0), double(n * cols * 4),
                  double((n * cols * 2 + cols) * sizeof(float)));
  }
  return norm_scratch_.data();
}

void CpuFastBackend::QuantizeInputFor(uint32_t type, const float* input,
                                      int64_t n, int64_t cols) {
#if defined(__aarch64__)
  if (!facts_.has_dotprod) return;
  if ((type == kTypeQ4_K || type == kTypeQ5_K || type == kTypeQ6_K) &&
      (cols % arm64::kQK) == 0) {
    const int64_t nb = cols / arm64::kQK;
    const size_t need = size_t(n * nb);
    if (q8k_scratch_.size() < need) q8k_scratch_.resize(need);
    arm64::BlockQ8K* dst = q8k_scratch_.data();
    if (n == 1) {
      arm64::QuantizeQ8K(input, dst, cols);
    } else {
      pool_.ParallelFor(n, 4, [&](int, int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
          arm64::QuantizeQ8K(input + t * cols, dst + t * nb, cols);
        }
      });
    }
  } else if (type == kTypeQ8_0 && (cols % arm64::kQ8_0Block) == 0) {
    const int64_t rb = (cols / arm64::kQ8_0Block) * arm64::kQ8_0Bytes;
    const size_t need = size_t(n * rb);
    if (q8_0_scratch_.size() < need) q8_0_scratch_.resize(need);
    if (n == 1) {
      arm64::QuantizeQ8_0(input, q8_0_scratch_.data(), cols);
    } else {
      pool_.ParallelFor(n, 4, [&](int, int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
          arm64::QuantizeQ8_0(input + t * cols, q8_0_scratch_.data() + t * rb,
                              cols);
        }
      });
    }
  }
#else
  (void)type;
  (void)input;
  (void)n;
  (void)cols;
#endif
}

/// Prompt matmul over repacked 4-row strips: y[t][r] for n tokens whose Q8_K
/// form is in q8k_scratch_. Tokens are cut into tiles that share one unpack of
/// each weight block; columns are cut so a tile's activations stay in L2.
void CpuFastBackend::GemmRepacked(const backend::Weight& w, const void* strips,
                                  int64_t n, float* y, int64_t y_stride,
                                  bool add) {
#if defined(__aarch64__)
  const int64_t nb = w.cols / arm64::kQK;
  const int64_t panels = (n + arm64::kPanelTokens - 1) / arm64::kPanelTokens;
  const arm64::BlockQ8K* q8 = q8k_scratch_.data();
  const size_t need_panels = size_t(panels * nb);
  if (q8k_packed_.size() < need_panels) q8k_packed_.resize(need_panels);
  arm64::PanelQ8K* packed = q8k_packed_.data();

  constexpr int64_t kTile = kGemmTilePanels;
  pool_.ParallelFor(panels, 1, [&](int, int64_t p0, int64_t p1) {
    for (int64_t p = p0; p < p1; ++p) {
      const int64_t tile = p / kTile * kTile;
      const int64_t width = std::min(kTile, panels - tile);
      const int64_t first = tile * arm64::kPanelTokens;
      arm64::PackTileQ8K(q8 + first * nb, nb, n - first, p - tile,
                         p - tile + 1, width, packed + tile * nb);
    }
  });

  arm64::StripType type = arm64::StripType::kQ4K;
  size_t strip_bytes = size_t(nb) * sizeof(arm64::RepackedQ4K4);
  if (w.type == kTypeQ5_K) {
    type = arm64::StripType::kQ5K;
    strip_bytes = size_t(nb) * sizeof(arm64::RepackedQ5K4);
  } else if (w.type == kTypeQ6_K) {
    type = arm64::StripType::kQ6K;
    strip_bytes = size_t(nb) * sizeof(arm64::RepackedQ6K4);
  }
  const auto* base = static_cast<const uint8_t*>(strips);
  const int64_t count = w.rows / arm64::kRepackRows;
  const int64_t grain = std::max<int64_t>(2, count / (facts_.threads * 8));
  pool_.ParallelFor(count, grain, [&](int, int64_t s0, int64_t s1) {
    for (int64_t tile = 0; tile < panels; tile += kTile) {
      const int64_t width = std::min(kTile, panels - tile);
      const int64_t first = tile * arm64::kPanelTokens;
      const int64_t tokens = std::min(width * arm64::kPanelTokens, n - first);
      const int64_t chunk = 
          GemmChunkBlocks(nb, width, sizeof(arm64::PanelQ8K));
      for (int64_t b = 0; b < nb; b += chunk) {
        const int64_t b1 = std::min(nb, b + chunk);
        for (int64_t s = s0; s < s1; s += 2) {
          const int strips_now = s + 1 < s1 ? 2 : 1;
          arm64::GemmStripTile(type, base + size_t(s) * strip_bytes, strips_now,
                               nb, packed + tile * nb, width, tokens, b, b1,
                               y + first * y_stride + s * arm64::kRepackRows,
                               y_stride, add || b > 0);
        }
      }
    }
  });
#else
  (void)w;
  (void)strips;
  (void)n;
  (void)y;
  (void)y_stride;
  (void)add;
#endif
}

void CpuFastBackend::MatmulDispatch(const backend::Weight& w,
                                    const float* input, int64_t n, float* y,
                                    int64_t y_stride, backend::Output mode,
                                    const char* op_tag, bool input_quantized) {
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  const CpuOpKey key{CpuOp::kLinear, w.type, w.rows, w.cols, n,
                     FindRepacked(w.index) != nullptr};
  const CpuChoice choice = Select(key, facts_);
  LogFallbackOnce(key, choice);

  const int64_t cols = w.cols;
  const int64_t rb = quants::RowBytes(w.type, cols);
  const uint8_t* wbase = WeightPtr(w);
  const bool add = mode == backend::Output::kAdd;

#if defined(__aarch64__)
  if (facts_.has_dotprod &&
      (w.type == kTypeQ4_K || w.type == kTypeQ5_K || w.type == kTypeQ6_K) &&
      (cols % arm64::kQK) == 0) {
    const int64_t nb = cols / arm64::kQK;
    if (!input_quantized) QuantizeInputFor(w.type, input, n, cols);
    const arm64::BlockQ8K* q8 = q8k_scratch_.data();
    if (const void* rptr = FindRepacked(w.index); rptr != nullptr) {
      const int64_t strips = w.rows / 4;
      const int64_t grain = std::max<int64_t>(2, strips / (facts_.threads * 8));
      if (n == 1) {
        pool_.ParallelFor(strips, grain, [&](int, int64_t s0, int64_t s1) {
          for (int64_t s = s0; s < s1; ++s) {
            const int64_t r = s * 4;
            float res[4];
            if (w.type == kTypeQ4_K) {
              arm64::MatvecQ4KRepacked4(
                  static_cast<const arm64::RepackedQ4K4*>(rptr) + s * nb, q8,
                  nb, res);
            } else if (w.type == kTypeQ5_K) {
              arm64::MatvecQ5KRepacked4(
                  static_cast<const arm64::RepackedQ5K4*>(rptr) + s * nb, q8,
                  nb, res);
            } else {
              arm64::MatvecQ6KRepacked4(
                  static_cast<const arm64::RepackedQ6K4*>(rptr) + s * nb, q8,
                  nb, res);
            }
            float* dst = y + r;
            if (add) {
              dst[0] += res[0];
              dst[1] += res[1];
              dst[2] += res[2];
              dst[3] += res[3];
            } else {
              dst[0] = res[0];
              dst[1] = res[1];
              dst[2] = res[2];
              dst[3] = res[3];
            }
          }
        });
      } else {
        GemmRepacked(w, rptr, n, y, y_stride, add);
      }
      if (profiling_) {
        const double flops = 2.0 * double(w.rows) * double(cols) * double(n);
        const double bytes = double(w.rows) * double(rb) +
                             double(n) * double(cols + w.rows) * sizeof(float);
        RecordProfile(op_tag, w.type, w.rows, cols, n, ProfileKind::kMatmul,
                      ElapsedUs(t0), flops, bytes);
      }
      return;
    }
    if (w.type == kTypeQ4_K) {
      if (cols >= 4096) {
        // Wide rows: 2-row grouping keeps hardware DRAM prefetchers happy
        // on 32-bit LPDDR4X (4 streams at >4 KB stride stalled on Pi 5).
        const int64_t rows2 = w.rows / 2;
        const int64_t grain =
            std::max<int64_t>(4, rows2 / (facts_.threads * 8));
        pool_.ParallelFor(rows2, grain, [&](int, int64_t g0, int64_t g1) {
          for (int64_t g = g0; g < g1; ++g) {
            const int64_t r = g * 2;
            const uint8_t* wp = wbase + r * rb;
            for (int64_t t = 0; t < n; ++t) {
              float res[2];
              arm64::DotQ4K_Q8K_2Rows(wp, rb, q8 + t * nb, nb, res);
              float* dst = y + t * y_stride + r;
              if (add) {
                dst[0] += res[0];
                dst[1] += res[1];
              } else {
                dst[0] = res[0];
                dst[1] = res[1];
              }
            }
          }
        });
        for (int64_t r = rows2 * 2; r < w.rows; ++r) {
          for (int64_t t = 0; t < n; ++t) {
            const float s = arm64::DotQ4K_Q8K(wbase + r * rb, q8 + t * nb, nb);
            float& dst = y[t * y_stride + r];
            dst = add ? dst + s : s;
          }
        }
      } else {
        const int64_t rows4 = w.rows / 4;
        const int64_t grain =
            std::max<int64_t>(4, rows4 / (facts_.threads * 8));
        pool_.ParallelFor(rows4, grain, [&](int, int64_t g0, int64_t g1) {
          for (int64_t g = g0; g < g1; ++g) {
            const int64_t r = g * 4;
            const uint8_t* wp = wbase + r * rb;
            for (int64_t t = 0; t < n; ++t) {
              float res[4];
              arm64::DotQ4K_Q8K_4Rows(wp, rb, q8 + t * nb, nb, res);
              float* dst = y + t * y_stride + r;
              if (add) {
                dst[0] += res[0];
                dst[1] += res[1];
                dst[2] += res[2];
                dst[3] += res[3];
              } else {
                dst[0] = res[0];
                dst[1] = res[1];
                dst[2] = res[2];
                dst[3] = res[3];
              }
            }
          }
        });
        for (int64_t r = rows4 * 4; r < w.rows; ++r) {
          for (int64_t t = 0; t < n; ++t) {
            const float s = arm64::DotQ4K_Q8K(wbase + r * rb, q8 + t * nb, nb);
            float& dst = y[t * y_stride + r];
            dst = add ? dst + s : s;
          }
        }
      }
    } else if (w.type == kTypeQ5_K) {
      const int64_t rows2 = w.rows / 2;
      const int64_t grain = std::max<int64_t>(4, rows2 / (facts_.threads * 8));
      pool_.ParallelFor(rows2, grain, [&](int, int64_t g0, int64_t g1) {
        for (int64_t g = g0; g < g1; ++g) {
          const int64_t r = g * 2;
          const uint8_t* wp = wbase + r * rb;
          for (int64_t t = 0; t < n; ++t) {
            float res[2];
            arm64::DotQ5K_Q8K_2Rows(wp, rb, q8 + t * nb, nb, res);
            float* dst = y + t * y_stride + r;
            if (add) {
              dst[0] += res[0];
              dst[1] += res[1];
            } else {
              dst[0] = res[0];
              dst[1] = res[1];
            }
          }
        }
      });
      for (int64_t r = rows2 * 2; r < w.rows; ++r) {
        for (int64_t t = 0; t < n; ++t) {
          const float s = arm64::DotQ5K_Q8K(wbase + r * rb, q8 + t * nb, nb);
          float& dst = y[t * y_stride + r];
          dst = add ? dst + s : s;
        }
      }
    } else {
      const int64_t rows2 = w.rows / 2;
      const int64_t grain = std::max<int64_t>(4, rows2 / (facts_.threads * 8));
      pool_.ParallelFor(rows2, grain, [&](int, int64_t g0, int64_t g1) {
        for (int64_t g = g0; g < g1; ++g) {
          const int64_t r = g * 2;
          const uint8_t* wp = wbase + r * rb;
          for (int64_t t = 0; t < n; ++t) {
            float res[2];
            arm64::DotQ6K_Q8K_2Rows(wp, rb, q8 + t * nb, nb, res);
            float* dst = y + t * y_stride + r;
            if (add) {
              dst[0] += res[0];
              dst[1] += res[1];
            } else {
              dst[0] = res[0];
              dst[1] = res[1];
            }
          }
        }
      });
      for (int64_t r = rows2 * 2; r < w.rows; ++r) {
        for (int64_t t = 0; t < n; ++t) {
          const float s = arm64::DotQ6K_Q8K(wbase + r * rb, q8 + t * nb, nb);
          float& dst = y[t * y_stride + r];
          dst = add ? dst + s : s;
        }
      }
    }
    if (profiling_) {
      const double flops = 2.0 * double(w.rows) * double(cols) * double(n);
      const double bytes = double(w.rows) * double(rb) +
                           double(n) * double(cols + w.rows) * sizeof(float);
      RecordProfile(op_tag, w.type, w.rows, cols, n, ProfileKind::kMatmul,
                    ElapsedUs(t0), flops, bytes);
    }
    return;
  }

  if (facts_.has_dotprod && w.type == kTypeQ8_0 &&
      (cols % arm64::kQ8_0Block) == 0) {
    const int64_t nb = cols / arm64::kQ8_0Block;
    const int64_t xrb = nb * arm64::kQ8_0Bytes;
    if (!input_quantized) QuantizeInputFor(w.type, input, n, cols);
    const uint8_t* q8 = q8_0_scratch_.data();
    const int64_t rows4 = w.rows / 4;
    const int64_t grain = std::max<int64_t>(4, rows4 / (facts_.threads * 8));
    pool_.ParallelFor(rows4, grain, [&](int, int64_t g0, int64_t g1) {
      for (int64_t g = g0; g < g1; ++g) {
        const int64_t r = g * 4;
        for (int64_t t = 0; t < n; ++t) {
          float res[4];
          arm64::DotQ8_0_Q8_0_4Rows(wbase + r * rb, rb, q8 + t * xrb, nb, res);
          float* dst = y + t * y_stride + r;
          if (add) {
            dst[0] += res[0];
            dst[1] += res[1];
            dst[2] += res[2];
            dst[3] += res[3];
          } else {
            dst[0] = res[0];
            dst[1] = res[1];
            dst[2] = res[2];
            dst[3] = res[3];
          }
        }
      }
    });
    for (int64_t r = rows4 * 4; r < w.rows; ++r) {
      for (int64_t t = 0; t < n; ++t) {
        const float s = arm64::DotQ8_0_Q8_0(wbase + r * rb, q8 + t * xrb, nb);
        float& dst = y[t * y_stride + r];
        dst = add ? dst + s : s;
      }
    }
    if (profiling_) {
      const double flops = 2.0 * double(w.rows) * double(cols) * double(n);
      const double bytes = double(w.rows) * double(rb) +
                           double(n) * double(cols + w.rows) * sizeof(float);
      RecordProfile(op_tag, w.type, w.rows, cols, n, ProfileKind::kMatmul,
                    ElapsedUs(t0), flops, bytes);
    }
    return;
  }

  if (w.type == kTypeF16 || w.type == kTypeF32) {
    const int64_t grain = std::max<int64_t>(8, w.rows / (facts_.threads * 8));
    pool_.ParallelFor(w.rows, grain, [&](int, int64_t r0, int64_t r1) {
      for (int64_t r = r0; r < r1; ++r) {
        const uint8_t* wr = wbase + r * rb;
        for (int64_t t = 0; t < n; ++t) {
          const float s =
              w.type == kTypeF16
                  ? arm64::DotF16_F32(reinterpret_cast<const uint16_t*>(wr),
                                      input + t * cols, cols)
                  : arm64::DotF32_F32(reinterpret_cast<const float*>(wr),
                                      input + t * cols, cols);
          float& dst = y[t * y_stride + r];
          dst = add ? dst + s : s;
        }
      }
    });
    if (profiling_) {
      const double flops = 2.0 * double(w.rows) * double(cols) * double(n);
      const double bytes = double(w.rows) * double(rb) +
                           double(n) * double(cols + w.rows) * sizeof(float);
      RecordProfile(op_tag, w.type, w.rows, cols, n, ProfileKind::kMatmul,
                    ElapsedUs(t0), flops, bytes);
    }
    return;
  }
#else
  (void)input_quantized;
#endif

#if defined(__x86_64__) || defined(_M_X64)
  if (facts_.has_avx2 && facts_.has_fma &&
      (w.type == kTypeF32 || w.type == kTypeF16 ||
       (w.type == kTypeQ8_0 && (cols % 32) == 0) ||
       ((w.type == kTypeQ4_K || w.type == kTypeQ5_K || w.type == kTypeQ6_K) &&
        (cols % 256) == 0))) {
    const int64_t grain = std::max<int64_t>(4, w.rows / (facts_.threads * 8));
    pool_.ParallelFor(w.rows, grain, [&](int, int64_t r0, int64_t r1) {
      for (int64_t r = r0; r < r1; ++r) {
        const uint8_t* wr = wbase + r * rb;
        for (int64_t t = 0; t < n; ++t) {
          const float* xp = input + t * cols;
          float sum = 0.0f;
          if (w.type == kTypeF32) {
            sum = x86::DotF32_Avx2(reinterpret_cast<const float*>(wr), xp,
                                   cols);
          } else if (w.type == kTypeF16) {
            sum = x86::DotF16_F32_Avx2(reinterpret_cast<const uint16_t*>(wr),
                                       xp, cols);
          } else if (w.type == kTypeQ8_0) {
            sum = x86::DotQ8_0_F32_Avx2(wr, xp, cols);
          } else if (w.type == kTypeQ4_K) {
            sum = x86::DotQ4K_F32_Avx2(wr, xp, cols);
          } else if (w.type == kTypeQ5_K) {
            sum = x86::DotQ5K_F32_Avx2(wr, xp, cols);
          } else {
            sum = x86::DotQ6K_F32_Avx2(wr, xp, cols);
          }
          float& dst = y[t * y_stride + r];
          dst = add ? dst + sum : sum;
        }
      }
    });
    if (profiling_) {
      const double flops = 2.0 * double(w.rows) * double(cols) * double(n);
      const double bytes = double(w.rows) * double(rb) +
                           double(n) * double(cols + w.rows) * sizeof(float);
      RecordProfile(op_tag, w.type, w.rows, cols, n, ProfileKind::kMatmul,
                    ElapsedUs(t0), flops, bytes);
    }
    return;
  }
#endif

  for (auto& buf : thread_row_) {
    if (int64_t(buf.size()) < cols) buf.resize(size_t(cols));
  }
  const int64_t grain = std::max<int64_t>(4, w.rows / (facts_.threads * 8));
  pool_.ParallelFor(w.rows, grain, [&](int tid, int64_t r0, int64_t r1) {
    float* wrow = thread_row_[size_t(tid)].data();
    for (int64_t r = r0; r < r1; ++r) {
      const float* wr = nullptr;
      if (w.type == kTypeF32) {
        wr = reinterpret_cast<const float*>(wbase + r * rb);
      } else {
        quants::Dequantize(w.type, wbase + r * rb, cols, wrow);
        wr = wrow;
      }
      for (int64_t t = 0; t < n; ++t) {
        const float sum = DotF32(wr, input + t * cols, cols);
        float& dst = y[t * y_stride + r];
        dst = add ? dst + sum : sum;
      }
    }
  });

  if (profiling_) {
    const double flops = 2.0 * double(w.rows) * double(cols) * double(n);
    const double bytes = double(w.rows) * double(rb) +
                         double(n) * double(cols + w.rows) * sizeof(float);
    RecordProfile(op_tag, w.type, w.rows, cols, n, ProfileKind::kMatmul,
                  ElapsedUs(t0), flops, bytes);
  }
}

void CpuFastBackend::Linear(const backend::Weight& w, backend::Rows x,
                            int64_t n, backend::Norm norm, backend::Output mode,
                            backend::Rows y) {
  const float* input = NormalizedRows(x.tensor, x.first, n, norm);
  Buffer& yb = buffers_[y.tensor.id];
  if (yb.format == KvFormat::kFp32) {
    float* out = F32Data(y.tensor) + y.first * y.tensor.cols;
    MatmulDispatch(w, input, n, out, y.tensor.cols, mode, "linear");
    return;
  }
  // Destination is a quantized/FP16 KV cache (e.g. V projection from
  // QkvNormRope): compute into FP32 scratch, then pack into cache format.
  const int64_t need = n * w.rows;
  if (int64_t(gate_up_scratch_.size()) < need) {
    gate_up_scratch_.resize(size_t(need));
  }
  MatmulDispatch(w, input, n, gate_up_scratch_.data(), w.rows,
                 backend::Output::kOverwrite, "linear_kv");
  pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      StoreKvRow(yb, y.first + r, gate_up_scratch_.data() + r * w.rows, w.rows);
    }
  });
}

void CpuFastBackend::LinearMany(Span<const backend::Weight> weights,
                                backend::Rows x, int64_t n, backend::Norm norm,
                                Span<const backend::Rows> outputs) {
  const float* input = NormalizedRows(x.tensor, x.first, n, norm);
#if defined(__aarch64__)
  bool q8k_ready = false;
  bool q8_0_ready = false;
  int64_t q8k_cols = -1;
  int64_t q8_0_cols = -1;
#endif
  for (uint64_t i = 0; i < weights.size; ++i) {
    const backend::Weight& w = weights[i];
    bool prequant = false;
#if defined(__aarch64__)
    if (facts_.has_dotprod) {
      if ((w.type == kTypeQ4_K || w.type == kTypeQ5_K || w.type == kTypeQ6_K) &&
          (w.cols % arm64::kQK) == 0) {
        if (!q8k_ready || q8k_cols != w.cols) {
          QuantizeInputFor(w.type, input, n, w.cols);
          q8k_ready = true;
          q8k_cols = w.cols;
        }
        prequant = true;
      } else if (w.type == kTypeQ8_0 && (w.cols % arm64::kQ8_0Block) == 0) {
        if (!q8_0_ready || q8_0_cols != w.cols) {
          QuantizeInputFor(w.type, input, n, w.cols);
          q8_0_ready = true;
          q8_0_cols = w.cols;
        }
        prequant = true;
      }
    }
#endif
    const backend::Rows& y = outputs[i];
    Buffer& yb = buffers_[y.tensor.id];
    if (yb.format == KvFormat::kFp32) {
      float* out = F32Data(y.tensor) + y.first * y.tensor.cols;
      MatmulDispatch(w, input, n, out, y.tensor.cols,
                     backend::Output::kOverwrite, "linear_many", prequant);
    } else {
      const int64_t need = n * w.rows;
      if (int64_t(gate_up_scratch_.size()) < need) {
        gate_up_scratch_.resize(size_t(need));
      }
      MatmulDispatch(w, input, n, gate_up_scratch_.data(), w.rows,
                     backend::Output::kOverwrite, "linear_many_kv", prequant);
      pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
          StoreKvRow(yb, y.first + r, gate_up_scratch_.data() + r * w.rows,
                     w.rows);
        }
      });
    }
  }
}

void CpuFastBackend::GateUp(const backend::Weight& gate,
                            const backend::Weight& up, backend::Tensor x,
                            int64_t n, backend::Norm norm,
                            backend::Tensor out) {
  const float* input = NormalizedRows(x, 0, n, norm);
  const int64_t ff = gate.rows;
#if defined(__aarch64__)
  // Fused single-barrier Gate + Up + SiLU for decode (n == 1) on Q4_K:
  // quantizes input ONCE and keeps intermediate g/u values in registers.
  if (n == 1 && facts_.has_dotprod && gate.type == up.type &&
      gate.type == kTypeQ4_K && (gate.cols % arm64::kQK) == 0 &&
      (ff % 4) == 0) {
    const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
    const int64_t cols = gate.cols;
    const int64_t nb = cols / arm64::kQK;
    const int64_t rb = quants::RowBytes(gate.type, cols);
    QuantizeInputFor(gate.type, input, 1, cols);
    const arm64::BlockQ8K* q8 = q8k_scratch_.data();
    const auto* rg =
        static_cast<const arm64::RepackedQ4K4*>(FindRepacked(gate.index));
    const auto* ru =
        static_cast<const arm64::RepackedQ4K4*>(FindRepacked(up.index));
    const uint8_t* gbase = WeightPtr(gate);
    const uint8_t* ubase = WeightPtr(up);
    float* dst = F32Data(out);
    const int64_t groups = ff / 4;
    const int64_t grain = std::max<int64_t>(4, groups / (facts_.threads * 8));
    pool_.ParallelFor(groups, grain, [&](int, int64_t g0, int64_t g1) {
      for (int64_t g = g0; g < g1; ++g) {
        const int64_t r = g * 4;
        float gv[4], uv[4];
        if (rg != nullptr && ru != nullptr) {
          arm64::MatvecQ4KRepacked4(rg + g * nb, q8, nb, gv);
          arm64::MatvecQ4KRepacked4(ru + g * nb, q8, nb, uv);
        } else {
          arm64::DotQ4K_Q8K_4Rows(gbase + r * rb, rb, q8, nb, gv);
          arm64::DotQ4K_Q8K_4Rows(ubase + r * rb, rb, q8, nb, uv);
        }
        arm64::SiluMulF32(gv, uv, 4);
        std::memcpy(dst + r, gv, sizeof(gv));
      }
    });
    if (profiling_) {
      const double flops = 4.0 * double(ff) * double(cols) + 4.0 * double(ff);
      const double bytes =
          2.0 * double(ff) * double(rb) + double(cols + ff) * sizeof(float);
      RecordProfile("gate_up_fused", gate.type, ff, cols, 1,
                    ProfileKind::kMatmul, ElapsedUs(t0), flops, bytes);
    }
    return;
  }
#endif
  if (int64_t(gate_up_scratch_.size()) < n * ff) {
    gate_up_scratch_.resize(size_t(n * ff));
  }
  const bool same_q = gate.type == up.type &&
                      (gate.type == kTypeQ4_K || gate.type == kTypeQ5_K ||
                       gate.type == kTypeQ6_K || gate.type == kTypeQ8_0);
  if (same_q) QuantizeInputFor(gate.type, input, n, gate.cols);
  MatmulDispatch(gate, input, n, F32Data(out), out.cols,
                 backend::Output::kOverwrite, "gate", same_q);
  MatmulDispatch(up, input, n, gate_up_scratch_.data(), ff,
                 backend::Output::kOverwrite, "up", same_q);
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  float* g = F32Data(out);
  const float* u = gate_up_scratch_.data();
  pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      float* gr = g + r * out.cols;
      const float* ur = u + r * ff;
#if defined(__aarch64__)
      arm64::SiluMulF32(gr, ur, ff);
#elif defined(__x86_64__) || defined(_M_X64)
      if (facts_.has_avx2 && facts_.has_fma) {
        x86::SiluMul_Avx2(gr, ur, ff);
      } else {
        for (int64_t i = 0; i < ff; ++i) gr[i] = Silu(gr[i]) * ur[i];
      }
#else
      for (int64_t i = 0; i < ff; ++i) gr[i] = Silu(gr[i]) * ur[i];
#endif
    }
  });
  if (profiling_) {
    RecordProfile("silu_mul", kTypeF32, n, ff, n, ProfileKind::kOther,
                  ElapsedUs(t0), double(n * ff * 4),
                  double(n * ff * 3 * sizeof(float)));
  }
}

void CpuFastBackend::NormRope(backend::Tensor x, int64_t n, backend::Norm norm,
                              int64_t head_dim, backend::Tensor table,
                              int32_t first_position, backend::Rows out) {
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  const int64_t half = head_dim / 2;
  const int64_t heads = x.cols / head_dim;
  const float* nw = F32Weight(norm.weight);
  const float* xdata = F32Data(x);
  const float* tdata = F32Data(table);
  Buffer& dst = buffers_[out.tensor.id];

  pool_.ParallelFor(n, 4, [&](int tid, int64_t r0, int64_t r1) {
    std::vector<float>& tmp = thread_kv_tmp_[size_t(tid)];
    if (int64_t(tmp.size()) < x.cols) tmp.resize(size_t(x.cols));
    for (int64_t r = r0; r < r1; ++r) {
      const float* angles = tdata + (first_position + r) * table.cols;
      const float* src = xdata + r * x.cols;
      for (int64_t h = 0; h < heads; ++h) {
        float* head = tmp.data() + h * head_dim;
        RmsNormRow(src + h * head_dim, nw, head_dim, norm.eps, head);
        for (int64_t i = 0; i < half; ++i) {
          const float c = angles[i], s = angles[half + i];
          const float a = head[i], b = head[i + half];
          head[i] = a * c - b * s;
          head[i + half] = a * s + b * c;
        }
      }
      StoreKvRow(dst, out.first + r, tmp.data(), x.cols);
    }
  });
  if (profiling_) {
    RecordProfile("norm_rope", kTypeF32, n, x.cols, n, ProfileKind::kNorm,
                  ElapsedUs(t0), double(n * x.cols * 6),
                  double(n * (x.cols * sizeof(float) + dst.row_bytes)));
  }
}

void CpuFastBackend::HeadNormRope(backend::Heads x, int64_t n,
                                  backend::Norm norm, int64_t head_dim,
                                  int64_t rope_dims, backend::Tensor table,
                                  int32_t first_position, backend::Rows out) {
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  const int64_t half = rope_dims / 2;
  const int64_t width = out.tensor.cols;
  const int64_t heads = width / head_dim;
  const float* nw = F32Weight(norm.weight);
  const float* xdata = F32Data(x.tensor);
  const float* tdata = F32Data(table);
  Buffer& dst = buffers_[out.tensor.id];

  pool_.ParallelFor(n, 4, [&](int tid, int64_t r0, int64_t r1) {
    std::vector<float>& tmp = thread_kv_tmp_[size_t(tid)];
    if (int64_t(tmp.size()) < width) tmp.resize(size_t(width));
    for (int64_t r = r0; r < r1; ++r) {
      const float* angles =
          half > 0 ? tdata + (first_position + r) * table.cols : nullptr;
      const float* src = xdata + r * x.tensor.cols + x.offset;
      for (int64_t h = 0; h < heads; ++h) {
        float* head = tmp.data() + h * head_dim;
        RmsNormRow(src + h * x.stride, nw, head_dim, norm.eps, head);
        for (int64_t i = 0; i < half; ++i) {
          const float c = angles[i], s = angles[half + i];
          const float a = head[i], b = head[i + half];
          head[i] = a * c - b * s;
          head[i + half] = a * s + b * c;
        }
      }
      if (dst.format == KvFormat::kFp32) {
        // Honor Reshaped FP32 views (out.tensor.cols may differ from alloc).
        std::memcpy(dst.data() +
                        uint64_t(out.first + r) * uint64_t(width) * sizeof(float),
                    tmp.data(), size_t(width) * sizeof(float));
      } else {
        StoreKvRow(dst, out.first + r, tmp.data(), width);
      }
    }
  });
  if (profiling_) {
    RecordProfile("head_norm_rope", kTypeF32, n, width, n, ProfileKind::kNorm,
                  ElapsedUs(t0), double(n * width * 6),
                  double(n * (width * sizeof(float) + dst.row_bytes)));
  }
}

void CpuFastBackend::CopyRows(backend::Tensor src, int64_t n,
                              backend::Rows dst) {
  CopyRowRange({src, 0}, n, dst);
}

void CpuFastBackend::CopyRowRange(backend::Rows src, int64_t n,
                                  backend::Rows dst) {
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  Buffer& db = buffers_[dst.tensor.id];
  const float* sdata = F32Data(src.tensor);
  for (int64_t r = 0; r < n; ++r) {
    StoreKvRow(db, dst.first + r, sdata + (src.first + r) * src.tensor.cols,
               src.tensor.cols);
  }
  if (profiling_) {
    RecordProfile("copy_rows", uint32_t(db.format), n, src.tensor.cols, n,
                  ProfileKind::kOther, ElapsedUs(t0), 0.0,
                  double(n * (src.tensor.cols * sizeof(float) + db.row_bytes)));
  }
}

void CpuFastBackend::Attention(backend::Tensor q, int64_t n,
                               backend::Tensor keys, backend::Tensor values,
                               const backend::AttentionShape& shape,
                               int32_t first_position, backend::Tensor out) {
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  const Buffer& kb = buffers_[keys.id];
  const Buffer& vb = buffers_[values.id];
  const int64_t d = shape.head_dim;
  const int64_t heads = shape.heads;
  AttentionJob job;
  job.keys = {kb.data(), kb.row_bytes, RowBytesFor(d, kb.format), kb.format};
  job.values = {vb.data(), vb.row_bytes, RowBytesFor(d, vb.format), vb.format};
  job.q = F32Data(q);
  job.q_stride = q.cols;
  job.out = F32Data(out);
  job.out_stride = out.cols;
  job.n = n;
  job.first_position = first_position;
  job.shape = shape;
  RunAttention(job, facts_, pool_, attention_scratch_);

  if (profiling_) {
    const double avg_len = double(first_position) + 0.5 * double(n + 1);
    const double flops = 4.0 * double(n * heads) * avg_len * double(d);
    // A block of query rows shares one pass over the cache.
    const int64_t block =
        AttnRowsPerBlock(heads / shape.kv_heads, first_position + n);
    const double passes = double((n + block - 1) / block);
    const double kv_bytes =
        passes * avg_len * double(kb.row_bytes + vb.row_bytes);
    RecordProfile("attention", uint32_t(kb.format), heads, d, n,
                  ProfileKind::kAttention, ElapsedUs(t0), flops, kv_bytes);
  }
}

void CpuFastBackend::SigmoidGate(backend::Tensor y, int64_t n,
                                 backend::Heads gate, int64_t head_dim) {
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  float* ydata = F32Data(y);
  const float* gdata = F32Data(gate.tensor);
  pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      float* yr = ydata + r * y.cols;
      const float* gr = gdata + r * gate.tensor.cols + gate.offset;
      if (gate.stride == head_dim) {
#if defined(__aarch64__)
        arm64::SigmoidMulF32(yr, gr, y.cols);
        continue;
#endif
      }
      for (int64_t h = 0; h < y.cols / head_dim; ++h) {
        for (int64_t i = 0; i < head_dim; ++i) {
          yr[h * head_dim + i] *= Sigmoid(gr[h * gate.stride + i]);
        }
      }
    }
  });
  if (profiling_) {
    RecordProfile("sigmoid_gate", kTypeF32, n, y.cols, n, ProfileKind::kOther,
                  ElapsedUs(t0), double(n * y.cols * 2),
                  double(n * y.cols * 3 * sizeof(float)));
  }
}

void CpuFastBackend::CausalConvSilu(backend::Tensor x, int64_t n,
                                    const backend::Weight& kernel,
                                    backend::Tensor state,
                                    backend::Tensor out) {
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  const int64_t ch = x.cols;
  const int64_t k = kernel.cols;
  if (ch <= 0 || k <= 0 || n <= 0) return;
  const float* kdata = F32Weight(kernel);
  const float* xdata = F32Data(x);
  float* sdata = F32Data(state);
  float* odata = F32Data(out);

#if defined(__aarch64__)
  // Row-major streaming across channels (fixes 32 KB stride cache thrash
  // seen on Qwen3.5 pp532 where causal_conv_silu took 4.53 s / 1.4% eff!).
  if (n >= 4) {
    pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
      if (r0 == 0) {
        arm64::CausalConvSiluRowMajorF32(xdata, kdata, sdata, r1, ch, k, odata);
      } else {
        const float* prev = xdata + (r0 - (k - 1)) * ch;
        if (r0 >= k - 1) {
          arm64::CausalConvSiluRowMajorF32(xdata + r0 * ch, kdata, prev,
                                           r1 - r0, ch, k, odata + r0 * ch);
        } else {
          // Small boundary tile: run sequentially with original state.
          for (int64_t r = r0; r < r1; ++r) {
            for (int64_t c = 0; c < ch; ++c) {
              float sum = 0.0f;
              for (int64_t j = 0; j < k; ++j) {
                const int64_t sr = r - k + 1 + j;
                const float v =
                    sr < 0 ? sdata[(k - 1 + sr) * ch + c] : xdata[sr * ch + c];
                sum += kdata[c * k + j] * v;
              }
              odata[r * ch + c] = Silu(sum);
            }
          }
        }
      }
    });
  } else {
    arm64::CausalConvSiluRowMajorF32(xdata, kdata, sdata, n, ch, k, odata);
  }
#else
  pool_.ParallelFor(ch, 64, [&](int, int64_t c0, int64_t c1) {
    for (int64_t c = c0; c < c1; ++c) {
      const float* kc = kdata + c * k;
      for (int64_t r = 0; r < n; ++r) {
        float sum = 0.0f;
        for (int64_t j = 0; j < k; ++j) {
          const int64_t src_r = r - k + 1 + j;
          const float v = src_r < 0 ? sdata[(k - 1 + src_r) * ch + c]
                                    : xdata[src_r * ch + c];
          sum += kc[j] * v;
        }
        odata[r * ch + c] = Silu(sum);
      }
    }
  });
#endif
  for (int64_t s = 0; s < k - 1; ++s) {
    const int64_t src_r = n - (k - 1) + s;
    float* dst = sdata + s * ch;
    if (src_r < 0) {
      std::memmove(dst, sdata + (k - 1 + src_r) * ch,
                   size_t(ch) * sizeof(float));
    } else {
      std::memcpy(dst, xdata + src_r * ch, size_t(ch) * sizeof(float));
    }
  }
  if (profiling_) {
    RecordProfile("causal_conv_silu", kTypeF32, n, ch, n, ProfileKind::kOther,
                  ElapsedUs(t0), double(n * ch * k * 2),
                  double((n * ch * 2 + ch * k) * sizeof(float)));
  }
}

void CpuFastBackend::GatedDeltaNet(backend::Tensor qkv, backend::Tensor alpha,
                                   backend::Tensor beta, int64_t n,
                                   const backend::Weight& dt_bias,
                                   const backend::Weight& decay,
                                   const backend::DeltaNetShape& shape,
                                   backend::Tensor state, backend::Tensor out) {
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  const int64_t kd = shape.k_dim;
  const int64_t vd = shape.v_dim;
  const int64_t k_width = shape.k_heads * kd;
  const float* qkv_data = F32Data(qkv);
  const float* a_data = F32Data(alpha);
  const float* b_data = F32Data(beta);
  const float* dtb = F32Weight(dt_bias);
  const float* dec = F32Weight(decay);
  Buffer& state_buf = buffers_[state.id];
  const bool state_fp16 = state_buf.format == KvFormat::kFp16;
  float* s_data = state_fp16 ? nullptr : F32Data(state);
  uint16_t* s_hdata =
      state_fp16 ? reinterpret_cast<uint16_t*>(state_buf.data()) : nullptr;
  float* o_data = F32Data(out);
  const float q_scale = 1.0f / std::sqrt(float(kd));

  pool_.ParallelFor(shape.v_heads, 1, [&](int, int64_t h0, int64_t h1) {
    std::vector<float> qn(static_cast<size_t>(2 * kd));
    std::vector<float> kn(static_cast<size_t>(2 * kd));
    std::vector<float> delta(static_cast<size_t>(2 * vd));
    std::vector<float> state_tmp;
    if (state_fp16) state_tmp.resize(static_cast<size_t>(kd * vd));
    for (int64_t h = h0; h < h1; ++h) {
      const int64_t kh =
          shape.contiguous_heads ? (h / (shape.v_heads / shape.k_heads))
                                 : (h % shape.k_heads);
      float* S = state_fp16 ? state_tmp.data() : s_data + h * kd * vd;
      if (state_fp16) {
        const uint16_t* Sh = s_hdata + h * kd * vd;
#if defined(__aarch64__)
        arm64::HalfToFloatRow(Sh, S, kd * vd);
#else
        for (int64_t i = 0; i < kd * vd; ++i) S[i] = HalfToFloatFast(Sh[i]);
#endif
      }
#if defined(__aarch64__)
      // Two token slots: the update pass of token r also decays for r + 1.
      const auto prepare = [&](int64_t r) {
        const size_t slot = size_t(r % 2);
        float* qs = qn.data() + slot * size_t(kd);
        float* ks = kn.data() + slot * size_t(kd);
        const float* row = qkv_data + r * qkv.cols;
        std::memcpy(qs, row + kh * kd, size_t(kd) * sizeof(float));
        std::memcpy(ks, row + k_width + kh * kd, size_t(kd) * sizeof(float));
        std::memcpy(delta.data() + slot * size_t(vd),
                    row + 2 * k_width + h * vd, size_t(vd) * sizeof(float));
        L2NormalizeRow(qs, kd, shape.eps);
        L2NormalizeRow(ks, kd, shape.eps);
        for (int64_t i = 0; i < kd; ++i) qs[i] *= q_scale;
      };
      const auto decay = [&](int64_t r) {
        if (shape.decay_stride > 1 && (r % shape.decay_stride) != 0) {
          return 1.0f;
        }
        return std::exp(dec[h] * Softplus(a_data[r * alpha.cols + h] + dtb[h]));
      };
      prepare(0);
      arm64::DeltaNetDecayF32(S, decay(0), kn.data(), kd, vd, delta.data());
      for (int64_t r = 0; r < n; ++r) {
        const size_t slot = size_t(r % 2);
        float* ds = delta.data() + slot * size_t(vd);
        const float bt = Sigmoid(b_data[r * beta.cols + h]);
        for (int64_t j = 0; j < vd; ++j) ds[j] *= bt;
        arm64::DeltaNetNext next{};
        const bool has_next = r + 1 < n;
        if (has_next) {
          prepare(r + 1);
          next = {decay(r + 1), kn.data() + (1 - slot) * size_t(kd),
                  delta.data() + (1 - slot) * size_t(vd)};
        }
        arm64::DeltaNetUpdateF32(S, kn.data() + slot * size_t(kd), ds,
                                 qn.data() + slot * size_t(kd), kd, vd,
                                 o_data + r * out.cols + h * vd,
                                 has_next ? &next : nullptr);
      }
#else
      for (int64_t r = 0; r < n; ++r) {
        const float* row = qkv_data + r * qkv.cols;
        std::memcpy(qn.data(), row + kh * kd, size_t(kd) * sizeof(float));
        std::memcpy(kn.data(), row + k_width + kh * kd,
                    size_t(kd) * sizeof(float));
        const float* v = row + 2 * k_width + h * vd;
        L2NormalizeRow(qn.data(), kd, shape.eps);
        L2NormalizeRow(kn.data(), kd, shape.eps);
        for (int64_t i = 0; i < kd; ++i) qn[i] *= q_scale;

        const float g =
            (shape.decay_stride > 1 && (r % shape.decay_stride) != 0)
                ? 1.0f
                : std::exp(dec[h] *
                           Softplus(a_data[r * alpha.cols + h] + dtb[h]));
        const float bt = Sigmoid(b_data[r * beta.cols + h]);

        float* oh = o_data + r * out.cols + h * vd;
        for (int64_t i = 0; i < kd * vd; ++i) S[i] *= g;
        for (int64_t j = 0; j < vd; ++j) delta[j] = v[j];
        for (int64_t i = 0; i < kd; ++i) {
          const float ki = kn[i];
          const float* Si = S + i * vd;
          for (int64_t j = 0; j < vd; ++j) delta[j] -= Si[j] * ki;
        }
        for (int64_t j = 0; j < vd; ++j) delta[j] *= bt;
        std::memset(oh, 0, size_t(vd) * sizeof(float));
        for (int64_t i = 0; i < kd; ++i) {
          const float ki = kn[i];
          const float qi = qn[i];
          float* Si = S + i * vd;
          for (int64_t j = 0; j < vd; ++j) {
            Si[j] += ki * delta[j];
            oh[j] += Si[j] * qi;
          }
        }
      }
#endif
      if (state_fp16) {
        uint16_t* Sh = s_hdata + h * kd * vd;
#if defined(__aarch64__)
        arm64::FloatToHalfRow(S, Sh, kd * vd);
#else
        for (int64_t i = 0; i < kd * vd; ++i) Sh[i] = FloatToHalf(S[i]);
#endif
      }
    }
  });
  if (profiling_) {
    const double flops =
        double(n) * double(shape.v_heads) * double(kd) * double(vd) * 6.0;
    const double bytes = double(n) * double(shape.v_heads) * double(kd * vd) *
                         2.0 * sizeof(float);
    RecordProfile("gated_delta_net", kTypeF32, shape.v_heads, kd, n,
                  ProfileKind::kOther, ElapsedUs(t0), flops, bytes);
  }
}

void CpuFastBackend::GatedRmsNorm(backend::Tensor x, int64_t n,
                                  backend::Norm norm, int64_t head_dim,
                                  backend::Tensor z) {
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  const int64_t heads = x.cols / head_dim;
  const float* nw = F32Weight(norm.weight);
  float* xdata = F32Data(x);
  const float* zdata = F32Data(z);
  pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      float* xr = xdata + r * x.cols;
      const float* zr = zdata + r * z.cols;
      for (int64_t h = 0; h < heads; ++h) {
        float* head = xr + h * head_dim;
#if defined(__aarch64__)
        arm64::RmsNormF32(head, nw, head_dim, norm.eps, head);
#elif defined(__x86_64__) || defined(_M_X64)
        if (facts_.has_avx2 && facts_.has_fma) {
          x86::RmsNormF32_Avx2(head, nw, head_dim, norm.eps, head);
        } else {
          RmsNormRow(head, nw, head_dim, norm.eps, head);
        }
#else
        RmsNormRow(head, nw, head_dim, norm.eps, head);
#endif
      }
#if defined(__aarch64__)
      arm64::MulSiluF32(xr, zr, x.cols);
#else
      for (int64_t i = 0; i < x.cols; ++i) xr[i] *= Silu(zr[i]);
#endif
    }
  });
  if (profiling_) {
    RecordProfile("gated_rms_norm", kTypeF32, n, x.cols, n, ProfileKind::kNorm,
                  ElapsedUs(t0), double(n * x.cols * 6),
                  double(n * x.cols * 3 * sizeof(float)));
  }
}

void CpuFastBackend::HadamardTransform(backend::Tensor x, int64_t n,
                                       int64_t block_size,
                                       const backend::Weight* signs,
                                       backend::Tensor out) {
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  const float* sign_ptr = signs != nullptr ? F32Weight(*signs) : nullptr;
  const float* xdata = F32Data(x);
  float* odata = F32Data(out);
  pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
    quants::HadamardTransformRows(xdata + r0 * x.cols, r1 - r0, x.cols,
                                  block_size, sign_ptr, odata + r0 * out.cols);
  });
  if (profiling_) {
    double log2b = 0.0;
    for (int64_t s = 1; s < block_size; s <<= 1) log2b += 1.0;
    RecordProfile("hadamard", kTypeF32, n, x.cols, n, ProfileKind::kNorm,
                  ElapsedUs(t0), double(n * x.cols) * log2b,
                  double(n * x.cols * 2 * sizeof(float)));
  }
}

void CpuFastBackend::RmsNormRows(backend::Tensor x, int64_t n,
                                 backend::Norm norm, backend::Rows out) {
  const float* w = norm.weight.rows > 0 ? F32Weight(norm.weight) : nullptr;
  const float* xdata = F32Data(x);
  float* odata = F32Data(out.tensor);
  pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const float* xr = xdata + r * x.cols;
      float* yr = odata + (out.first + r) * out.tensor.cols;
#if defined(__aarch64__)
      if (w != nullptr) {
        arm64::RmsNormF32(xr, w, x.cols, norm.eps, yr);
      } else {
        RmsNormRow(xr, nullptr, x.cols, norm.eps, yr);
      }
#elif defined(__x86_64__) || defined(_M_X64)
      if (facts_.has_avx2 && facts_.has_fma) {
        x86::RmsNormF32_Avx2(xr, w, x.cols, norm.eps, yr);
      } else {
        RmsNormRow(xr, w, x.cols, norm.eps, yr);
      }
#else
      RmsNormRow(xr, w, x.cols, norm.eps, yr);
#endif
    }
  });
}

// --- Feature::kVision (ARCHITECTURE 4.8).

void CpuFastBackend::LayerNorm(backend::Tensor x, int64_t n,
                               const backend::Weight& w,
                               const backend::Weight& b, float eps,
                               backend::Rows out) {
  const float* weight = F32Weight(w);
  const float* bias = F32Weight(b);
  const float* xdata = F32Data(x);
  float* odata = F32Data(out.tensor);
  const int64_t cols = x.cols;
  pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const float* src = xdata + r * cols;
      float* dst = odata + (out.first + r) * out.tensor.cols;
      double mean = 0.0, var = 0.0;
      for (int64_t i = 0; i < cols; ++i) mean += src[i];
      mean /= double(cols);
      for (int64_t i = 0; i < cols; ++i) {
        const double d = double(src[i]) - mean;
        var += d * d;
      }
      var /= double(cols);
      const double inv = 1.0 / std::sqrt(var + double(eps));
      for (int64_t i = 0; i < cols; ++i) {
        dst[i] = float((double(src[i]) - mean) * inv) * weight[i] + bias[i];
      }
    }
  });
}

void CpuFastBackend::AddBias(backend::Rows y, int64_t n,
                             const backend::Weight& bias) {
  const float* b = F32Weight(bias);
  float* ydata = F32Data(y.tensor);
  const int64_t cols = y.tensor.cols;
  pool_.ParallelFor(n, 8, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      float* row = ydata + (y.first + r) * cols;
      for (int64_t i = 0; i < cols; ++i) row[i] += b[i];
    }
  });
}

void CpuFastBackend::AddScaled(backend::Tensor x, int64_t n,
                               const backend::Weight& scale, backend::Rows y) {
  const float* s = F32Weight(scale);
  const float* xdata = F32Data(x);
  float* ydata = F32Data(y.tensor);
  const int64_t cols = y.tensor.cols;
  pool_.ParallelFor(n, 8, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const float* src = xdata + r * x.cols;
      float* dst = ydata + (y.first + r) * cols;
      for (int64_t i = 0; i < cols; ++i) dst[i] += s[i] * src[i];
    }
  });
}

void CpuFastBackend::Gelu(backend::Tensor x, int64_t n,
                          backend::GeluKind kind) {
  constexpr double kSqrtTwoOverPi = 0.79788456080286535588;
  constexpr double kCubic = 0.044715;
  constexpr double kInvSqrtTwo = 0.70710678118654752440;
  float* data = F32Data(x);
  const int64_t total = n * x.cols;
  pool_.ParallelFor(total, 1024, [&](int, int64_t i0, int64_t i1) {
    for (int64_t i = i0; i < i1; ++i) {
      const double d = data[i];
      const double inner =
          kind == backend::GeluKind::kTanh
              ? std::tanh(kSqrtTwoOverPi * (d + kCubic * d * d * d))
              : std::erf(d * kInvSqrtTwo);
      data[i] = float(0.5 * d * (1.0 + inner));
    }
  });
}

void CpuFastBackend::EmbedBlend(const backend::Weight& table,
                                Span<const int32_t> index,
                                Span<const float> weights, int64_t taps,
                                backend::Tensor out) {
  const float* t = F32Weight(table);
  float* odata = F32Data(out);
  const int64_t cols = table.cols;
  pool_.ParallelFor(out.rows, 8, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      float* dst = odata + r * out.cols;
      std::memset(dst, 0, size_t(cols) * sizeof(float));
      for (int64_t k = 0; k < taps; ++k) {
        const int64_t at = r * taps + k;
        const float* src = t + int64_t(index[uint64_t(at)]) * cols;
        const float w = weights[uint64_t(at)];
        for (int64_t i = 0; i < cols; ++i) dst[i] += w * src[i];
      }
    }
  });
}

void CpuFastBackend::Rope(backend::Heads x, int64_t n, int64_t head_dim,
                          int64_t rope_dims, backend::Tensor table,
                          int64_t table_first, backend::Rows out,
                          bool normal_pairs) {
  const int64_t half = rope_dims / 2;
  const int64_t heads = out.tensor.cols / head_dim;
  const float* xdata = F32Data(x.tensor);
  const float* tdata = F32Data(table);
  float* odata = F32Data(out.tensor);
  pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const float* angles = tdata + (table_first + r) * table.cols;
      const float* src = xdata + r * x.tensor.cols;
      float* dst = odata + (out.first + r) * out.tensor.cols;
      for (int64_t h = 0; h < heads; ++h) {
        const float* in = src + x.offset + h * x.stride;
        float* head = dst + h * head_dim;
        std::memcpy(head, in, size_t(head_dim) * sizeof(float));
        for (int64_t i = 0; i < half; ++i) {
          const float c = angles[i], s = angles[half + i];
          const int64_t i0 = normal_pairs ? 2 * i : i;
          const int64_t i1 = normal_pairs ? 2 * i + 1 : i + half;
          const float a = head[i0], b = head[i1];
          head[i0] = a * c - b * s;
          head[i1] = a * s + b * c;
        }
      }
    }
  });
}

void CpuFastBackend::FullAttention(backend::Heads q, backend::Heads k,
                                   backend::Heads v, int64_t n,
                                   const backend::AttentionShape& shape,
                                   backend::Tensor out) {
  const int64_t d = shape.head_dim;
  const int64_t heads = shape.heads;
  const int64_t group = heads / shape.kv_heads;
  const float* qdata = F32Data(q.tensor);
  const float* kdata = F32Data(k.tensor);
  const float* vdata = F32Data(v.tensor);
  float* odata = F32Data(out);
  const int64_t jobs = n * heads;
  for (auto& s : thread_scores_) {
    if (int64_t(s.size()) < n) s.resize(size_t(n));
  }
  pool_.ParallelFor(jobs, 4, [&](int tid, int64_t j0, int64_t j1) {
    float* scores = thread_scores_[size_t(tid)].data();
    for (int64_t job = j0; job < j1; ++job) {
      const int64_t r = job / heads;
      const int64_t h = job % heads;
      const int64_t g = h / group;
      const float* qh = qdata + r * q.tensor.cols + q.offset + h * q.stride;
      float max_s = -INFINITY;
      for (int64_t t = 0; t < n; ++t) {
        const float* kh = kdata + t * k.tensor.cols + k.offset + g * k.stride;
        float dot = 0.0f;
#if defined(__x86_64__) || defined(_M_X64)
        if (facts_.has_avx2 && facts_.has_fma) {
          dot = x86::DotF32_Avx2(qh, kh, d);
        } else {
          dot = DotF32(qh, kh, d);
        }
#else
        dot = DotF32(qh, kh, d);
#endif
        const float s = dot * shape.scale;
        scores[t] = s;
        if (s > max_s) max_s = s;
      }
      float total = 0.0f;
      for (int64_t t = 0; t < n; ++t) {
        scores[t] = std::exp(scores[t] - max_s);
        total += scores[t];
      }
      const float inv = 1.0f / total;
      float* oh = odata + r * out.cols + h * d;
      std::memset(oh, 0, size_t(d) * sizeof(float));
      if (!(total > 0.0f) || !std::isfinite(total)) continue;
      for (int64_t t = 0; t < n; ++t) {
        const float p = scores[t] * inv;
        const float* vh = vdata + t * v.tensor.cols + v.offset + g * v.stride;
        for (int64_t i = 0; i < d; ++i) oh[i] += p * vh[i];
      }
    }
  });
}

// --- Feature::kQwen4 (ARCHITECTURE 4.10.1).

void CpuFastBackend::CopyColumns(backend::Tensor src, int64_t n,
                                 int64_t first_col, backend::Tensor dst) {
  const float* sdata = F32Data(src);
  float* ddata = F32Data(dst);
  pool_.ParallelFor(n, 8, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      std::memcpy(ddata + r * dst.cols, sdata + r * src.cols + first_col,
                  size_t(dst.cols) * sizeof(float));
    }
  });
}

void CpuFastBackend::HcNorm(backend::Tensor x, int64_t n, int64_t hc,
                            backend::Norm norm, backend::Tensor out) {
  const int64_t dim = x.cols / hc;
  const float* nw = F32Weight(norm.weight);
  const float* xdata = F32Data(x);
  float* odata = F32Data(out);
  pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      for (int64_t s = 0; s < hc; ++s) {
        RmsNormRow(xdata + r * x.cols + s * dim, nw + s * dim, dim, norm.eps,
                   odata + r * out.cols + s * dim);
      }
    }
  });
}

void CpuFastBackend::HcLowRank(backend::Tensor v, int64_t n, int64_t hc,
                               backend::Tensor lo, backend::Tensor weights) {
  const float inv = 1.0f / float(hc);
  const float* vdata = F32Data(v);
  float* ldata = F32Data(lo);
  float* wdata = weights.valid() ? F32Data(weights) : nullptr;
  pool_.ParallelFor(n, 8, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const float* src = vdata + r * v.cols;
      float* low = ldata + r * lo.cols;
      for (int64_t i = 0; i < lo.cols; ++i) low[i] = Silu(src[i] * inv);
      if (wdata != nullptr) {
        float* w = wdata + r * weights.cols;
        for (int64_t s = 0; s < hc; ++s) {
          w[s] = 2.0f * Sigmoid(src[lo.cols + s] * inv);
        }
      }
    }
  });
}

void CpuFastBackend::HcMixMean(backend::Tensor xn, backend::Tensor gate,
                               int64_t n, int64_t hc, backend::Tensor out) {
  const int64_t dim = out.cols;
  const float inv = 1.0f / float(hc);
  const float* xdata = F32Data(xn);
  const float* gdata = F32Data(gate);
  float* odata = F32Data(out);
  pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const float* x = xdata + r * xn.cols;
      const float* g = gdata + r * gate.cols;
      float* o = odata + r * dim;
      for (int64_t i = 0; i < dim; ++i) {
        float sum = 0.0f;
        for (int64_t s = 0; s < hc; ++s) {
          sum += x[s * dim + i] * Sigmoid(g[s * dim + i]);
        }
        o[i] = sum * inv;
      }
    }
  });
}

void CpuFastBackend::HcCombine(backend::Tensor res, backend::Tensor block,
                               backend::Tensor weights, int64_t n, int64_t hc) {
  const int64_t dim = block.cols;
  float* rdata = F32Data(res);
  const float* bdata = F32Data(block);
  const float* wdata = F32Data(weights);
  pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      float* x = rdata + r * res.cols;
      const float* b = bdata + r * dim;
      const float* w = wdata + r * weights.cols;
      for (int64_t s = 0; s < hc; ++s) {
        const float ws = w[s];
        for (int64_t i = 0; i < dim; ++i) x[s * dim + i] += ws * b[i];
      }
    }
  });
}

void CpuFastBackend::PleGate(backend::Tensor key, backend::Tensor query,
                             backend::Tensor value, int64_t n, int64_t hc,
                             backend::Tensor out) {
  const int64_t dim = value.cols;
  const float inv_sqrt = 1.0f / std::sqrt(float(dim));
  const float* kdata = F32Data(key);
  const float* qdata = F32Data(query);
  const float* vdata = F32Data(value);
  float* odata = F32Data(out);
  pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const float* v = vdata + r * dim;
      float* o = odata + r * out.cols;
      for (int64_t s = 0; s < hc; ++s) {
        const float g = DotF32(kdata + r * key.cols + s * dim,
                               qdata + r * query.cols + s * dim, dim) *
                        inv_sqrt;
        const float abs_g = std::fabs(g);
        const float mag = std::sqrt(abs_g > 1e-6f ? abs_g : 1e-6f);
        const float sign = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
        const float gate = Sigmoid(sign * mag);
        for (int64_t i = 0; i < dim; ++i) o[s * dim + i] = v[i] * gate;
      }
    }
  });
}

void CpuFastBackend::DilatedConvSiluAdd(backend::Tensor x, int64_t n,
                                        const backend::Weight& kernel,
                                        int64_t dilation, backend::Tensor state,
                                        backend::Tensor add,
                                        backend::Tensor out) {
  const int64_t taps = kernel.cols;
  const int64_t ch = x.cols;
  if (taps <= 0 || ch <= 0 || dilation < 0 || n <= 0) return;
  const int64_t history = (taps - 1) * dilation;
  if (dilated_w_.size() < size_t(ch * taps)) {
    dilated_w_.resize(size_t(ch * taps));
  }
  float* w = dilated_w_.data();
  const int64_t krb = quants::RowBytes(kernel.type, taps);
  const uint8_t* kbase = WeightPtr(kernel);
  for (int64_t c = 0; c < ch; ++c) {
    quants::Dequantize(kernel.type, kbase + c * krb, taps, w + c * taps);
  }
  const float* xdata = F32Data(x);
  const float* adata = F32Data(add);
  float* sdata = F32Data(state);
  float* odata = F32Data(out);
  if (dilated_win_.size() < size_t((history + n) * ch)) {
    dilated_win_.resize(size_t((history + n) * ch));
  }
  float* win = dilated_win_.data();
  if (history > 0) {
    std::memcpy(win, sdata, size_t(history * ch) * sizeof(float));
  }
  std::memcpy(win + history * ch, xdata, size_t(n * ch) * sizeof(float));
  pool_.ParallelFor(ch, 64, [&](int, int64_t c0, int64_t c1) {
    for (int64_t c = c0; c < c1; ++c) {
      const float* wc = w + c * taps;
      for (int64_t r = 0; r < n; ++r) {
        float sum = 0.0f;
        for (int64_t k = 0; k < taps; ++k) {
          const int64_t at = history + r - (taps - 1 - k) * dilation;
          sum += wc[k] * win[size_t(at * ch + c)];
        }
        odata[r * out.cols + c] += adata[r * add.cols + c] + Silu(sum);
      }
    }
  });
  if (history > 0) {
    std::memcpy(sdata, win + n * ch, size_t(history * ch) * sizeof(float));
  }
}

void CpuFastBackend::SigmoidGatedRmsNorm(backend::Tensor x, int64_t n,
                                         backend::Norm norm, int64_t head_dim,
                                         backend::Tensor z) {
  const int64_t heads = x.cols / head_dim;
  const float* nw = norm.weight.rows > 0 ? F32Weight(norm.weight) : nullptr;
  float* xdata = F32Data(x);
  const float* zdata = F32Data(z);
  pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      float* xr = xdata + r * x.cols;
      const float* zr = zdata + r * z.cols;
      for (int64_t h = 0; h < heads; ++h) {
        float* head = xr + h * head_dim;
        RmsNormRow(head, nw, head_dim, norm.eps, head);
        for (int64_t i = 0; i < head_dim; ++i) {
          head[i] *= Sigmoid(zr[h * head_dim + i]);
        }
      }
    }
  });
}

void CpuFastBackend::MoeSoftmaxFfn(backend::Tensor x, int64_t n,
                                   const backend::Weight& router,
                                   const backend::Weight& gate,
                                   const backend::Weight& up,
                                   const backend::Weight& down, int64_t used,
                                   backend::Output mode, backend::Rows out) {
  constexpr float kSoftmaxSumMin = 6.103515625e-5f;
  const int64_t experts = router.rows;
  if (experts <= 0 || gate.rows <= 0 || n <= 0) return;
  const int64_t ff = gate.rows / experts;
  const int64_t dim = x.cols;
  const float* xdata = F32Data(x);
  float* odata = F32Data(out.tensor);
  if (moe_probs_.size() < size_t(n * experts)) {
    moe_probs_.resize(size_t(n * experts));
  }
  MatmulDispatch(router, xdata, n, moe_probs_.data(), experts,
                 backend::Output::kOverwrite, "moe_router");
  const int64_t grb = quants::RowBytes(gate.type, gate.cols);
  const int64_t urb = quants::RowBytes(up.type, up.cols);
  const int64_t drb = quants::RowBytes(down.type, down.cols);
  const uint8_t* gbase = WeightPtr(gate);
  const uint8_t* ubase = WeightPtr(up);
  const uint8_t* dbase = WeightPtr(down);
  const int64_t max_cols = std::max(gate.cols, down.cols);
  for (auto& buf : thread_row_) {
    if (int64_t(buf.size()) < max_cols) buf.resize(size_t(max_cols));
  }
  if (moe_g_.size() < size_t(ff)) moe_g_.resize(size_t(ff));
  if (moe_y_.size() < size_t(dim)) moe_y_.resize(size_t(dim));
  if (moe_chosen_.size() < size_t(experts)) moe_chosen_.resize(size_t(experts));
  float* g = moe_g_.data();
  float* y = moe_y_.data();
  uint8_t* chosen = moe_chosen_.data();
  const int64_t k_top = std::min(used, experts);
  const auto is_masked = [&](int64_t e) {
    if (moe_debug_hook_ == nullptr || moe_debug_hook_->mask.size != 8) {
      return false;
    }
    const uint32_t w = moe_debug_hook_->mask[uint64_t(e >> 5)];
    return (w & (1u << (e & 31))) != 0u;
  };
  for (int64_t r = 0; r < n; ++r) {
    const float* h = xdata + r * dim;
    float* pr = moe_probs_.data() + r * experts;
    float max_l = -std::numeric_limits<float>::infinity();
    bool any_unmasked = false;
    for (int64_t e = 0; e < experts; ++e) {
      if (is_masked(e)) continue;
      if (!any_unmasked || pr[e] > max_l) {
        max_l = pr[e];
        any_unmasked = true;
      }
    }
    if (!any_unmasked) continue;
    float total = 0.0f;
    for (int64_t e = 0; e < experts; ++e) {
      if (is_masked(e)) {
        pr[e] = 0.0f;
        continue;
      }
      pr[e] = std::exp(pr[e] - max_l);
      total += pr[e];
    }
    if (!(total > 0.0f) || !std::isfinite(total)) continue;
    for (int64_t e = 0; e < experts; ++e) pr[e] /= total;
    std::fill_n(chosen, size_t(experts), uint8_t{0});
    float picked = 0.0f;
    int32_t captured = 0;
    const bool capture = (r == n - 1 && moe_debug_hook_ != nullptr &&
                          moe_debug_hook_->out_count != nullptr);
    for (int64_t k = 0; k < k_top; ++k) {
      int64_t best = -1;
      for (int64_t e = 0; e < experts; ++e) {
        if (is_masked(e)) continue;
        if (!chosen[size_t(e)] && (best < 0 || pr[e] > pr[best])) best = e;
      }
      if (best < 0) break;
      chosen[size_t(best)] = 1;
      picked += pr[best];
      if (capture && uint64_t(captured) < moe_debug_hook_->out_ids.size &&
          uint64_t(captured) < moe_debug_hook_->out_weights.size) {
        moe_debug_hook_->out_ids[uint64_t(captured)] = int32_t(best);
        moe_debug_hook_->out_weights[uint64_t(captured)] = pr[best];
        ++captured;
      }
    }
    const float norm = picked > kSoftmaxSumMin ? picked : kSoftmaxSumMin;
    if (capture) {
      for (int32_t k = 0; k < captured; ++k) {
        moe_debug_hook_->out_weights[uint64_t(k)] /= norm;
      }
      *moe_debug_hook_->out_count = captured;
    }
    std::fill_n(y, size_t(dim), 0.0f);
    for (int64_t e = 0; e < experts; ++e) {
      if (!chosen[size_t(e)]) continue;
      pool_.ParallelFor(ff, 16, [&](int tid, int64_t i0, int64_t i1) {
        float* row = thread_row_[size_t(tid)].data();
        for (int64_t i = i0; i < i1; ++i) {
          const int64_t er = e * ff + i;
          quants::Dequantize(gate.type, gbase + er * grb, gate.cols, row);
          const float gv = DotF32(row, h, gate.cols);
          quants::Dequantize(up.type, ubase + er * urb, up.cols, row);
          const float uv = DotF32(row, h, up.cols);
          g[size_t(i)] = Silu(gv) * uv;
        }
      });
      const float w = pr[e] / norm;
      pool_.ParallelFor(dim, 16, [&](int tid, int64_t i0, int64_t i1) {
        float* row = thread_row_[size_t(tid)].data();
        for (int64_t i = i0; i < i1; ++i) {
          quants::Dequantize(down.type, dbase + (e * dim + i) * drb, down.cols,
                             row);
          y[size_t(i)] += w * DotF32(row, g, down.cols);
        }
      });
    }
    float* dst = odata + (out.first + r) * out.tensor.cols;
    if (mode == backend::Output::kAdd) {
      for (int64_t i = 0; i < dim; ++i) dst[i] += y[size_t(i)];
    } else {
      std::memcpy(dst, y, size_t(dim) * sizeof(float));
    }
  }
}

void CpuFastBackend::ScaleRowsBySigmoid(backend::Tensor y, int64_t n,
                                        backend::Tensor s) {
  float* ydata = F32Data(y);
  const float* sdata = F32Data(s);
  pool_.ParallelFor(n, 8, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const float sc = Sigmoid(sdata[r * s.cols]);
      float* row = ydata + r * y.cols;
      for (int64_t i = 0; i < y.cols; ++i) row[i] *= sc;
    }
  });
}

void CpuFastBackend::IndexerPool(backend::Tensor raw, int64_t first_block,
                                 int64_t blocks, int64_t ratio,
                                 backend::Norm norm, int64_t rope_dims,
                                 backend::Tensor table,
                                 backend::Tensor pooled) {
  const int64_t d = raw.cols;
  const int64_t half = rope_dims / 2;
  const float* nw = F32Weight(norm.weight);
  const float* rdata = F32Data(raw);
  const float* tdata = F32Data(table);
  float* pdata = F32Data(pooled);
  pool_.ParallelFor(blocks, 4, [&](int, int64_t b0, int64_t b1) {
    for (int64_t bi = b0; bi < b1; ++bi) {
      const int64_t b = first_block + bi;
      float* dst = pdata + b * pooled.cols;
      for (int64_t i = 0; i < d; ++i) {
        float sum = 0.0f;
        for (int64_t m = 0; m < ratio; ++m) {
          sum += rdata[(b * ratio + m) * raw.cols + i];
        }
        dst[i] = sum / float(ratio);
      }
      RmsNormRow(dst, nw, d, norm.eps, dst);
      const float* angles = tdata + (b * ratio) * table.cols;
      for (int64_t i = 0; i < half; ++i) {
        const float c = angles[i], s = angles[half + i];
        const float a = dst[i], v = dst[i + half];
        dst[i] = a * c - v * s;
        dst[i + half] = a * s + v * c;
      }
    }
  });
}

void CpuFastBackend::QsaAttention(backend::Tensor q, int64_t n,
                                  backend::Tensor keys, backend::Tensor values,
                                  const backend::AttentionShape& shape,
                                  int32_t first_position,
                                  backend::Tensor index_q,
                                  backend::Tensor pooled,
                                  const backend::QsaShape& qsa,
                                  backend::Tensor out) {
  const int64_t d = shape.head_dim;
  const int64_t id = qsa.index_dim;
  if (d <= 0 || id <= 0 || qsa.ratio <= 0 || shape.kv_heads <= 0) return;
  const int64_t group = shape.heads / shape.kv_heads;
  const float iscale = 1.0f / std::sqrt(float(id));
  const float* qdata = F32Data(q);
  const float* iqdata = F32Data(index_q);
  const float* pdata = F32Data(pooled);
  const Buffer& kb = buffers_[keys.id];
  const Buffer& vb = buffers_[values.id];
  float* odata = F32Data(out);
  pool_.ParallelFor(n, 1, [&](int, int64_t r0, int64_t r1) {
    std::vector<float> score, ktmp(static_cast<size_t>(d)),
        vtmp(static_cast<size_t>(d));
    std::vector<uint8_t> chosen;
    std::vector<int32_t> rows;
    std::vector<float> attn_scores;
    for (int64_t r = r0; r < r1; ++r) {
      const int64_t p = first_position + r;
      const int64_t visible = (p + 1) / qsa.ratio;
      score.resize(size_t(visible));
      chosen.assign(size_t(visible), 0);
      for (int64_t b = 0; b < visible; ++b) {
        float sum = 0.0f;
        for (int64_t h = 0; h < qsa.index_heads; ++h) {
          const float dot = DotF32(iqdata + r * index_q.cols + h * id,
                                   pdata + b * pooled.cols, id);
          if (dot > 0.0f) sum += dot;
        }
        score[size_t(b)] = sum * iscale;
      }
      const int64_t top = std::min(visible, qsa.top_blocks);
      for (int64_t k = 0; k < top; ++k) {
        int64_t best = -1;
        for (int64_t b = 0; b < visible; ++b) {
          if (!chosen[size_t(b)] &&
              (best < 0 || score[size_t(b)] > score[size_t(best)])) {
            best = b;
          }
        }
        chosen[size_t(best)] = 1;
      }
      rows.clear();
      for (int64_t b = 0; b < visible; ++b) {
        if (!chosen[size_t(b)]) continue;
        for (int64_t m = 0; m < qsa.ratio; ++m) {
          rows.push_back(int32_t(b * qsa.ratio + m));
        }
      }
      for (int64_t t = visible * qsa.ratio; t <= p; ++t) {
        rows.push_back(int32_t(t));
      }
      attn_scores.resize(rows.size());
      for (int64_t h = 0; h < shape.heads; ++h) {
        const int64_t kvh = h / group;
        const float* qh = qdata + r * q.cols + h * d;
        float max_s = -INFINITY;
        for (size_t i = 0; i < rows.size(); ++i) {
          LoadKvRow(kb, rows[i], kvh, d, ktmp.data());
          const float s = DotF32(qh, ktmp.data(), d) * shape.scale;
          attn_scores[i] = s;
          if (s > max_s) max_s = s;
        }
        float total = 0.0f;
        for (size_t i = 0; i < rows.size(); ++i) {
          attn_scores[i] = std::exp(attn_scores[i] - max_s);
          total += attn_scores[i];
        }
        const float inv = 1.0f / total;
        float* oh = odata + r * out.cols + h * d;
        std::memset(oh, 0, size_t(d) * sizeof(float));
        if (!(total > 0.0f) || !std::isfinite(total)) continue;
        for (size_t i = 0; i < rows.size(); ++i) {
          LoadKvRow(vb, rows[i], kvh, d, vtmp.data());
          const float wt = attn_scores[i] * inv;
          for (int64_t j = 0; j < d; ++j) oh[j] += wt * vtmp[size_t(j)];
        }
      }
    }
  });
}

// --- Feature::kInkling (ARCHITECTURE 5.3.8).

void CpuFastBackend::MoeFfn(backend::Tensor x, int64_t n, backend::Norm norm,
                            const backend::Weight& router,
                            const backend::Weight& probs_bias,
                            const backend::Weight& gate_up,
                            const backend::Weight& gate_up_scale,
                            const backend::Weight& down,
                            const backend::Weight& down_scale,
                            const backend::MoeShape& shape,
                            backend::Output mode, backend::Rows out) {
  constexpr float kNormEps = 1e-20f;
  const int64_t experts = router.rows;
  if (experts <= 0 || gate_up.rows <= 0 || n <= 0 ||
      !(shape.situ_beta > 0.0f) || !std::isfinite(shape.situ_beta)) {
    return;
  }
  const int64_t ff = gate_up.rows / (2 * experts);
  const int64_t dim = x.cols;
  const float* input = NormalizedRows(x, 0, n, norm);
  const float* bias = probs_bias.rows > 0 ? F32Weight(probs_bias) : nullptr;
  const float* gu_sc =
      gate_up_scale.rows > 0 ? F32Weight(gate_up_scale) : nullptr;
  const float* d_sc = down_scale.rows > 0 ? F32Weight(down_scale) : nullptr;
  if (moe_probs_.size() < size_t(n * experts)) {
    moe_probs_.resize(size_t(n * experts));
  }
  MatmulDispatch(router, input, n, moe_probs_.data(), experts,
                 backend::Output::kOverwrite, "inkling_router");
  const int64_t gurb = quants::RowBytes(gate_up.type, gate_up.cols);
  const int64_t drb = quants::RowBytes(down.type, down.cols);
  const uint8_t* gubase = WeightPtr(gate_up);
  const uint8_t* dbase = WeightPtr(down);
  const int64_t max_cols = std::max(gate_up.cols, down.cols);
  for (auto& buf : thread_row_) {
    if (int64_t(buf.size()) < max_cols) buf.resize(size_t(max_cols));
  }
  float* odata = F32Data(out.tensor);
  if (moe_u_.size() < size_t(experts)) moe_u_.resize(size_t(experts));
  if (moe_g_.size() < size_t(ff)) moe_g_.resize(size_t(ff));
  if (moe_y_.size() < size_t(dim)) moe_y_.resize(size_t(dim));
  if (moe_chosen_.size() < size_t(experts)) moe_chosen_.resize(size_t(experts));
  float* probs = moe_u_.data();
  float* act = moe_g_.data();
  float* y = moe_y_.data();
  uint8_t* chosen = moe_chosen_.data();
  const int64_t k_top = std::min(shape.used, experts);
  const auto is_masked = [&](int64_t e) {
    if (moe_debug_hook_ == nullptr || moe_debug_hook_->mask.size != 8) {
      return false;
    }
    const uint32_t w = moe_debug_hook_->mask[uint64_t(e >> 5)];
    return (w & (1u << (e & 31))) != 0u;
  };
  for (int64_t r = 0; r < n; ++r) {
    const float* h = input + r * dim;
    const float* lr = moe_probs_.data() + r * experts;
    for (int64_t e = 0; e < experts; ++e) {
      probs[size_t(e)] = is_masked(e) ? 0.0f : Sigmoid(lr[e]);
    }
    std::fill_n(chosen, size_t(experts), uint8_t{0});
    float psum = 0.0f;
    int32_t captured = 0;
    const bool capture = (r == n - 1 && moe_debug_hook_ != nullptr &&
                          moe_debug_hook_->out_count != nullptr);
    for (int64_t k = 0; k < k_top; ++k) {
      int64_t best = -1;
      float best_s = -INFINITY;
      for (int64_t e = 0; e < experts; ++e) {
        if (chosen[size_t(e)] || is_masked(e)) continue;
        const float sc =
            probs[size_t(e)] + (bias != nullptr ? bias[e] : 0.0f);
        if (best < 0 || sc > best_s) {
          best = e;
          best_s = sc;
        }
      }
      if (best < 0) break;
      chosen[size_t(best)] = 1;
      psum += probs[size_t(best)];
      if (capture && uint64_t(captured) < moe_debug_hook_->out_ids.size &&
          uint64_t(captured) < moe_debug_hook_->out_weights.size) {
        moe_debug_hook_->out_ids[uint64_t(captured)] = int32_t(best);
        moe_debug_hook_->out_weights[uint64_t(captured)] = probs[size_t(best)];
        ++captured;
      }
    }
    const float wscale = shape.weights_scale / (psum + kNormEps);
    if (capture) {
      for (int32_t k = 0; k < captured; ++k) {
        moe_debug_hook_->out_weights[uint64_t(k)] *= wscale;
      }
      *moe_debug_hook_->out_count = captured;
    }
    std::fill_n(y, size_t(dim), 0.0f);
    for (int64_t e = 0; e < experts; ++e) {
      if (!chosen[size_t(e)]) continue;
      const float gs = gu_sc != nullptr ? gu_sc[e] : 1.0f;
      const float ds = d_sc != nullptr ? d_sc[e] : 1.0f;
      pool_.ParallelFor(ff, 16, [&](int tid, int64_t i0, int64_t i1) {
        float* row = thread_row_[size_t(tid)].data();
        for (int64_t i = i0; i < i1; ++i) {
          const int64_t gr = e * 2 * ff + i;
          const int64_t ur = gr + ff;
          quants::Dequantize(gate_up.type, gubase + gr * gurb, gate_up.cols,
                             row);
          const float gv = DotF32(row, h, gate_up.cols) * gs;
          quants::Dequantize(gate_up.type, gubase + ur * gurb, gate_up.cols,
                             row);
          const float uv = DotF32(row, h, gate_up.cols) * gs;
          const float gact = shape.situ_beta *
                             std::tanh(gv / shape.situ_beta) * Sigmoid(gv);
          const float uact =
              shape.situ_linear_beta > 0.0f
                  ? shape.situ_linear_beta *
                        std::tanh(uv / shape.situ_linear_beta)
                  : uv;
          act[size_t(i)] = gact * uact;
        }
      });
      const float wt = probs[size_t(e)] * wscale * ds;
      pool_.ParallelFor(dim, 16, [&](int tid, int64_t i0, int64_t i1) {
        float* row = thread_row_[size_t(tid)].data();
        for (int64_t i = i0; i < i1; ++i) {
          quants::Dequantize(down.type, dbase + (e * dim + i) * drb, down.cols,
                             row);
          y[size_t(i)] += wt * DotF32(row, act, down.cols);
        }
      });
    }
    float* dst = odata + (out.first + r) * out.tensor.cols;
    if (mode == backend::Output::kAdd) {
      for (int64_t i = 0; i < dim; ++i) dst[i] += y[size_t(i)];
    } else {
      std::memcpy(dst, y, size_t(dim) * sizeof(float));
    }
  }
}

void CpuFastBackend::DepthMix(backend::Tensor stack, int64_t blocks,
                              int64_t stack_stride, backend::Tensor cur,
                              int64_t n, const backend::Weight& query,
                              float eps, backend::Tensor out,
                              int64_t out_stride) {
  const int64_t dim = cur.cols;
  const int64_t states = blocks + 1;
  const int64_t queries = query.rows;
  const float inv_sqrt = 1.0f / std::sqrt(float(dim));
  const float* sdata = F32Data(stack);
  const float* cdata = F32Data(cur);
  const float* qdata = F32Weight(query);
  float* odata = F32Data(out);
  pool_.ParallelFor(n, 1, [&](int, int64_t r0, int64_t r1) {
    std::vector<float> normed(static_cast<size_t>(states * dim));
    std::vector<float> scores(static_cast<size_t>(states));
    for (int64_t r = r0; r < r1; ++r) {
      for (int64_t s = 0; s < blocks; ++s) {
        RmsNormRow(sdata + (s * stack_stride + r) * dim, nullptr, dim, eps,
                   normed.data() + s * dim);
      }
      RmsNormRow(cdata + r * dim, nullptr, dim, eps,
                 normed.data() + blocks * dim);
      for (int64_t j = 0; j < queries; ++j) {
        const float* qj = qdata + j * dim;
        float max_s = -INFINITY;
        for (int64_t s = 0; s < states; ++s) {
          const float v = DotF32(normed.data() + s * dim, qj, dim) * inv_sqrt;
          scores[size_t(s)] = v;
          if (v > max_s) max_s = v;
        }
        float total = 0.0f;
        for (int64_t s = 0; s < states; ++s) {
          scores[size_t(s)] = std::exp(scores[size_t(s)] - max_s);
          total += scores[size_t(s)];
        }
        float* dst = odata + (j * out_stride + r) * dim;
        std::memset(dst, 0, size_t(dim) * sizeof(float));
        if (!(total > 0.0f) || !std::isfinite(total)) continue;
        for (int64_t s = 0; s < states; ++s) {
          const float wt = scores[size_t(s)] / total;
          const float* ns = normed.data() + s * dim;
          for (int64_t i = 0; i < dim; ++i) dst[i] += wt * ns[i];
        }
      }
    }
  });
}

void CpuFastBackend::ShortConv(backend::Tensor x, int64_t n,
                               const backend::Weight& kernel,
                               backend::Tensor dyn, int64_t head_size,
                               backend::Tensor state, backend::Tensor residual,
                               backend::Rows out) {
  constexpr int64_t kTaps = 4;
  const int64_t ch = x.cols;
  const bool has_dyn = dyn.id != 0;
  if (ch <= 0 || n <= 0 || (has_dyn && head_size <= 0)) return;
  const bool has_res = residual.id != 0;
  const float out_scale = 1.0f / std::sqrt(float(kTaps * (has_dyn ? 2 : 1) + 1));
  const float* xdata = F32Data(x);
  const float* kdata = F32Weight(kernel);
  const float* ddata = has_dyn ? F32Data(dyn) : nullptr;
  const float* rdata = has_res ? F32Data(residual) : nullptr;
  float* sdata = F32Data(state);
  float* odata = F32Data(out.tensor);
  pool_.ParallelFor(ch, 64, [&](int, int64_t c0, int64_t c1) {
    for (int64_t c = c0; c < c1; ++c) {
      float win[kTaps];
      for (int64_t k = 0; k + 1 < kTaps; ++k) win[k] = sdata[k * ch + c];
      const int64_t head = has_dyn ? c / head_size : 0;
      const float* wc = kdata + c * kTaps;
      for (int64_t t = 0; t < n; ++t) {
        const float xv = xdata[t * ch + c];
        win[kTaps - 1] = xv;
        float acc = 0.0f;
        for (int64_t k = 0; k < kTaps; ++k) acc += wc[k] * win[k];
        if (has_dyn) {
          const float* dt = ddata + t * dyn.cols + head * kTaps;
          for (int64_t lag = 0; lag < kTaps; ++lag) {
            acc += dt[lag] * win[kTaps - 1 - lag];
          }
        }
        const float res = has_res ? rdata[t * residual.cols + c] : 0.0f;
        odata[(out.first + t) * out.tensor.cols + c] =
            res + (xv + acc) * out_scale;
        for (int64_t k = 0; k + 1 < kTaps; ++k) win[k] = win[k + 1];
      }
      for (int64_t k = 0; k + 1 < kTaps; ++k) sdata[k * ch + c] = win[k];
    }
  });
}

void CpuFastBackend::ClipQKV(backend::Tensor q, backend::Tensor r,
                             backend::Tensor k, backend::Tensor v, int64_t n,
                             const backend::Weight& q_clip,
                             const backend::Weight& r_clip,
                             const backend::ClipShape& shape,
                             int32_t first_position, backend::Tensor keys,
                             backend::Tensor values) {
  constexpr int64_t d = 128;
  const int64_t n_rel = shape.n_rel;
  const int64_t kv_cols = shape.kv_heads * d;
  float* qdata = F32Data(q);
  float* rdata = F32Data(r);
  const float* kdata = F32Data(k);
  const float* vdata = F32Data(v);
  const float* qc = F32Weight(q_clip);
  const float* rc = F32Weight(r_clip);
  Buffer& kb = buffers_[keys.id];
  Buffer& vb = buffers_[values.id];
  const int64_t ring = keys.rows;
  if (ring <= 0 || n <= 0 || !(shape.qk_clip > 0.0f) ||
      !(shape.r_clip > 0.0f) ||
      (shape.log_scale && !(shape.scale_floor > 0.0f))) {
    return;
  }
  pool_.ParallelFor(n, 4, [&](int, int64_t t0, int64_t t1) {
    std::vector<float> tmp(static_cast<size_t>(kv_cols));
    for (int64_t t = t0; t < t1; ++t) {
      const int64_t pos = first_position + t;
      const float tau =
          shape.log_scale
              ? 1.0f + shape.scale_alpha *
                           std::log(std::max(1.0f, float(pos + 1) /
                                                       shape.scale_floor))
              : 1.0f;
      const int64_t row = pos % ring;
      for (int64_t h = 0; h < shape.heads; ++h) {
        float* qh = qdata + (t * shape.heads + h) * d;
        const float* qch = qc + h * d;
        double ss = 0.0;
        for (int64_t i = 0; i < d; ++i) {
          qh[i] *= qch[i];
          ss += double(qh[i]) * double(qh[i]);
        }
        const float f =
            shape.qk_clip / std::max(float(std::sqrt(ss)), shape.qk_clip);
        for (int64_t i = 0; i < d; ++i) qh[i] *= f * tau;

        float* rh = rdata + (t * shape.heads + h) * n_rel;
        const float* rch = rc + h * n_rel;
        double rss = 0.0;
        for (int64_t i = 0; i < n_rel; ++i) {
          rh[i] *= rch[i];
          rss += double(rh[i]) * double(rh[i]);
        }
        const float rf =
            shape.r_clip / std::max(float(std::sqrt(rss)), shape.r_clip);
        for (int64_t i = 0; i < n_rel; ++i) rh[i] *= rf * tau;
      }
      for (int64_t h = 0; h < shape.kv_heads; ++h) {
        const float* kh = kdata + t * kv_cols + h * d;
        double ss = 0.0;
        for (int64_t i = 0; i < d; ++i) ss += double(kh[i]) * double(kh[i]);
        const float f =
            shape.qk_clip / std::max(float(std::sqrt(ss)), shape.qk_clip);
        for (int64_t i = 0; i < d; ++i) tmp[size_t(h * d + i)] = kh[i] * f;
      }
      StoreKvRow(kb, row, tmp.data(), kv_cols);
      for (int64_t h = 0; h < shape.kv_heads; ++h) {
        const float* vh = vdata + t * kv_cols + h * d;
        RmsNormRow(vh, nullptr, d, shape.eps, tmp.data() + h * d);
      }
      StoreKvRow(vb, row, tmp.data(), kv_cols);
    }
  });
}

void CpuFastBackend::RelAttention(backend::Tensor q, backend::Tensor r,
                                  backend::Tensor sinks, int64_t n,
                                  backend::Tensor keys, backend::Tensor values,
                                  const backend::Weight& rel_bias,
                                  const backend::RelAttentionShape& shape,
                                  int32_t first_position, backend::Tensor out) {
  constexpr int64_t d = 128;
  const int64_t heads = shape.heads;
  const int64_t group = heads / shape.kv_heads;
  const int64_t ring = keys.rows;
  if (ring <= 0 || heads <= 0 || shape.kv_heads <= 0 || n <= 0) return;
  const float* qdata = F32Data(q);
  const float* rdata = F32Data(r);
  const float* sdata = F32Data(sinks);
  const float* rbdata = F32Weight(rel_bias);
  const Buffer& kb = buffers_[keys.id];
  const Buffer& vb = buffers_[values.id];
  float* odata = F32Data(out);
  pool_.ParallelFor(n * heads, 4, [&](int, int64_t j0, int64_t j1) {
    std::vector<float> ktmp(static_cast<size_t>(d)),
        vtmp(static_cast<size_t>(d)), scores;
    for (int64_t job = j0; job < j1; ++job) {
      const int64_t t = job / heads;
      const int64_t h = job % heads;
      const int64_t kvh = h / group;
      const int64_t pos = first_position + t;
      const int64_t start =
          shape.window > 0 ? std::max<int64_t>(0, pos - shape.window + 1) : 0;
      const int64_t len = pos - start + 1;
      scores.resize(size_t(len));
      const float* qh = qdata + (t * heads + h) * d;
      const float* rh = rdata + (t * heads + h) * shape.n_rel;
      const float sink = sdata[t * sinks.cols + h];
      float max_s = 0.0f;  // sink key with logit 0
      for (int64_t i = 0; i < len; ++i) {
        const int64_t kp = start + i;
        const int64_t dist = pos - kp;
        LoadKvRow(kb, kp % ring, kvh, d, ktmp.data());
        float bias = 0.0f;
        if (dist < shape.extent) {
          bias = DotF32(rbdata + dist * shape.n_rel, rh, shape.n_rel);
        }
        const float sc = DotF32(qh, ktmp.data(), d) * shape.scale + bias - sink;
        scores[size_t(i)] = sc;
        if (sc > max_s) max_s = sc;
      }
      float denom = std::exp(-max_s);  // sink contribution exp(0 - max_s)
      for (int64_t i = 0; i < len; ++i) {
        scores[size_t(i)] = std::exp(scores[size_t(i)] - max_s);
        denom += scores[size_t(i)];
      }
      float* oh = odata + (t * heads + h) * d;
      std::memset(oh, 0, size_t(d) * sizeof(float));
      if (!(denom > 0.0f) || !std::isfinite(denom)) continue;
      for (int64_t i = 0; i < len; ++i) {
        LoadKvRow(vb, (start + i) % ring, kvh, d, vtmp.data());
        const float wt = scores[size_t(i)] / denom;
        for (int64_t c = 0; c < d; ++c) oh[c] += wt * vtmp[size_t(c)];
      }
    }
  });
}

void CpuFastBackend::LoopControl(backend::Rows x, backend::Rows m, int64_t n,
                                 const backend::Weight& down,
                                 const backend::Weight& gain,
                                 const backend::Weight& forget, float eps,
                                 backend::Rows out) {
  const int64_t dim = x.tensor.cols;
  const int64_t rank = down.rows;
  if (dim <= 0 || rank <= 0 || n <= 0) return;
  const float* xdata = F32Data(x.tensor);
  const float* mdata = F32Data(m.tensor);
  float* odata = F32Data(out.tensor);
  if (ctrl_cat_.size() < size_t(n * 2 * dim)) {
    ctrl_cat_.resize(size_t(n * 2 * dim));
  }
  for (int64_t r = 0; r < n; ++r) {
    RmsNormRow(xdata + (x.first + r) * dim, nullptr, dim, eps,
               ctrl_cat_.data() + r * 2 * dim);
    RmsNormRow(mdata + (m.first + r) * dim, nullptr, dim, eps,
               ctrl_cat_.data() + r * 2 * dim + dim);
  }
  if (ctrl_g_.size() < size_t(n * rank)) ctrl_g_.resize(size_t(n * rank));
  if (ctrl_gv_.size() < size_t(n * dim)) ctrl_gv_.resize(size_t(n * dim));
  if (ctrl_fv_.size() < size_t(n * dim)) ctrl_fv_.resize(size_t(n * dim));
  MatmulDispatch(down, ctrl_cat_.data(), n, ctrl_g_.data(), rank,
                 backend::Output::kOverwrite, "ctrl_down");
  MatmulDispatch(gain, ctrl_g_.data(), n, ctrl_gv_.data(), dim,
                 backend::Output::kOverwrite, "ctrl_gain");
  MatmulDispatch(forget, ctrl_g_.data(), n, ctrl_fv_.data(), dim,
                 backend::Output::kOverwrite, "ctrl_forget");
  pool_.ParallelFor(n, 4, [&](int, int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const float* xr = xdata + (x.first + r) * dim;
      const float* mr = mdata + (m.first + r) * dim;
      const float* gr = ctrl_gv_.data() + r * dim;
      const float* fr = ctrl_fv_.data() + r * dim;
      float* orow = odata + (out.first + r) * dim;
      for (int64_t i = 0; i < dim; ++i) {
        const float xv = xr[i];
        orow[i] = xv - std::tanh(fr[i]) * xv + std::tanh(gr[i]) * mr[i];
      }
    }
  });
}

void CpuFastBackend::Softcap(backend::Tensor x, int64_t count, float cap) {
  if (!(cap > 0.0f) || !std::isfinite(cap) || count <= 0) return;
  float* data = F32Data(x);
  const float inv = 1.0f / cap;
  pool_.ParallelFor(count, 1024, [&](int, int64_t i0, int64_t i1) {
    for (int64_t i = i0; i < i1; ++i) data[i] = cap * std::tanh(data[i] * inv);
  });
}

void CpuFastBackend::Clamp(backend::Tensor x, int64_t count, float lo,
                           float hi) {
  float* data = F32Data(x);
  pool_.ParallelFor(count, 1024, [&](int, int64_t i0, int64_t i1) {
    for (int64_t i = i0; i < i1; ++i) {
      data[i] = std::max(lo, std::min(hi, data[i]));
    }
  });
}

void CpuFastBackend::Copy2D(backend::Tensor src, int64_t src_stride,
                            int64_t src_offset, backend::Tensor dst,
                            int64_t dst_stride, int64_t dst_offset,
                            int64_t rows, int64_t cols) {
  if (rows <= 0 || cols <= 0 || src.id == 0 || src.id >= buffers_.size() ||
      dst.id == 0 || dst.id >= buffers_.size()) {
    return;
  }
  const float* s = F32Data(src) + src_offset;
  float* d = F32Data(dst) + dst_offset;
  for (int64_t r = 0; r < rows; ++r) {
    std::memcpy(d + r * dst_stride, s + r * src_stride,
                size_t(cols) * sizeof(float));
  }
}

void CpuFastBackend::ElemBinary(backend::Tensor a, int64_t a_offset,
                                backend::Tensor b, int64_t b_offset,
                                int64_t count, uint32_t op, float scale_a,
                                float scale_b, int64_t b_wrap) {
  int64_t a_end = 0, b_end = 0;
  const int64_t b_span = b_wrap > 0 ? b_wrap : count;
  if (count <= 0 || a_offset < 0 || b_offset < 0 || a.id == 0 ||
      a.id >= buffers_.size() || b.id == 0 || b.id >= buffers_.size() ||
      !CheckedAddI64(a_offset, count, &a_end) ||
      !CheckedAddI64(b_offset, b_span, &b_end) ||
      uint64_t(a_end) > buffers_[a.id].bytes / sizeof(float) ||
      uint64_t(b_end) > buffers_[b.id].bytes / sizeof(float)) {
    return;
  }
  float* da = F32Data(a) + a_offset;
  const float* db = F32Data(b) + b_offset;
  pool_.ParallelFor(count, 1024, [&](int, int64_t i0, int64_t i1) {
    if (op == 0u) {
      for (int64_t i = i0; i < i1; ++i)
        da[i] *= db[b_wrap > 0 ? (i % b_wrap) : i] * scale_b;
    } else if (op == 1u) {
      for (int64_t i = i0; i < i1; ++i) {
        da[i] = scale_a * da[i] + scale_b * db[b_wrap > 0 ? (i % b_wrap) : i];
      }
    } else if (op == 2u) {
      for (int64_t i = i0; i < i1; ++i) da[i] *= scale_a;
    } else if (op == 3u) {
      for (int64_t i = i0; i < i1; ++i) {
        da[i] /= 1.0f + std::exp(-db[b_wrap > 0 ? (i % b_wrap) : i]);
      }
    } else if (op == 4u) {
      for (int64_t i = i0; i < i1; ++i) {
        da[i] /= 1.0f + std::exp(-da[i]);
      }
    } else if (op == 5u) {
      for (int64_t i = i0; i < i1; ++i) {
        const float r = da[i] > 0.0f ? da[i] : 0.0f;
        da[i] = r * r;
      }
    } else if (op == 6u) {
      for (int64_t i = i0; i < i1; ++i) {
        da[i] = scale_a * da[i] + scale_b;
      }
    } else if (op == 7u) {
      for (int64_t i = i0; i < i1; ++i) {
        da[i] = Softplus(da[i]);
      }
    } else if (op == 8u) {
      for (int64_t i = i0; i < i1; ++i) {
        da[i] = 1.0f / (1.0f + std::exp(-da[i]));
      }
    }
  });
}

}  // namespace odana::cpu
