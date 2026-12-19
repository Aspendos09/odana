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
#include <string>
#include <string_view>

#include "base/bytes.h"
#include "cpu/cpu_kernels_arm64.h"
#include "models/gguf_lookup.h"
#include "quants/dequant.h"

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
  for (int64_t i = 0; i < cols; ++i) y[i] = x[i] * scale * w[i];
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
  uint64_t avail_kb = 0;
  while (std::fgets(line, sizeof(line), f) != nullptr) {
    if (std::sscanf(line, "MemAvailable: %llu kB",
                    reinterpret_cast<unsigned long long*>(&avail_kb)) == 1) {
      break;
    }
  }
  std::fclose(f);
  return avail_kb * 1024ull;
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

void CpuFastBackend::FreeRepacked() {
  for (RepackedWeight& rw : repacked_) {
    if (rw.ptr != nullptr) {
      std::free(rw.ptr);
      rw.ptr = nullptr;
      rw.bytes = 0;
    }
  }
  repacked_.clear();
}

const void* CpuFastBackend::FindRepacked(uint32_t tensor_index) const {
  if (tensor_index >= repacked_.size()) return nullptr;
  return repacked_[tensor_index].ptr;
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
    auto* dst = static_cast<uint8_t*>(mem);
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

    repacked_[size_t(i)] = {dst, need, type, rows, cols};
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

void CpuFastBackend::FreeBuffers() {
  for (Buffer& b : buffers_) {
    if (b.ptr == nullptr) continue;
#if defined(__linux__)
    if (b.mmapped) {
      munmap(b.ptr, size_t(b.bytes));
      b.ptr = nullptr;
      continue;
    }
#endif
    delete[] b.ptr;
    b.ptr = nullptr;
  }
  buffers_.clear();
}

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
  if (rows <= 0 || cols <= 0) return {0, rows, cols};
  const int64_t rb = cols * int64_t(sizeof(float));
  const uint64_t bytes = uint64_t(rows) * uint64_t(rb);
  Buffer b;
  b.ptr = new uint8_t[bytes]();
  b.bytes = bytes;
  b.rows = rows;
  b.cols = cols;
  b.row_bytes = rb;
  b.format = KvFormat::kFp32;
  b.mmapped = false;
  const uint32_t id = uint32_t(buffers_.size());
  buffers_.push_back(b);
  return {id, rows, cols};
}

backend::Tensor CpuFastBackend::AllocateKv(int64_t rows, int64_t cols) {
  if (rows <= 0 || cols <= 0) return {0, rows, cols};
  KvFormat fmt = kv_format_;
  if (fmt == KvFormat::kQ8_0 && (cols % kQ8Block) != 0) fmt = KvFormat::kFp16;
  const int64_t rb = RowBytesFor(cols, fmt);
  const uint64_t bytes = uint64_t(rows) * uint64_t(rb);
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
  b.ptr = static_cast<uint8_t*>(p);
  b.mmapped = true;
#else
  b.ptr = new uint8_t[bytes]();
  b.mmapped = false;
#endif
  const uint32_t id = uint32_t(buffers_.size());
  buffers_.push_back(b);
  return {id, rows, cols};
}

void CpuFastBackend::Upload(backend::Tensor t, Span<const float> values) {
  UploadRows(t, 0, values);
}

void CpuFastBackend::UploadRows(backend::Tensor t, int64_t first_row,
                                Span<const float> values) {
  if (t.id == 0 || t.id >= buffers_.size()) return;
  Buffer& b = buffers_[t.id];
  if (b.format != KvFormat::kFp32 || first_row < 0) return;
  const uint64_t off = uint64_t(first_row * t.cols) * sizeof(float);
  const uint64_t len = values.size * sizeof(float);
  if (off + len > b.bytes) return;
  std::memcpy(b.ptr + off, values.data, size_t(len));
}

void CpuFastBackend::Read(backend::Tensor t, int64_t row, Span<float> out) {
  ReadRows(t, row, 1, out);
}

void CpuFastBackend::ReadRows(backend::Tensor t, int64_t first_row,
                              int64_t rows, Span<float> out) {
  if (t.id == 0 || t.id >= buffers_.size() || rows <= 0 || first_row < 0) {
    return;
  }
  const Buffer& b = buffers_[t.id];
  if (b.format != KvFormat::kFp32) return;
  const uint64_t off = uint64_t(first_row * t.cols) * sizeof(float);
  const uint64_t len = out.size * sizeof(float);
  if (off + len > b.bytes) return;
  std::memcpy(out.data, b.ptr + off, size_t(len));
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
  std::memcpy(out.data, b.ptr + offset, size_t(out.size));
  return true;
}

bool CpuFastBackend::UploadBytesAt(backend::Tensor t, uint64_t offset,
                                   Span<const uint8_t> src) {
  if (t.id == 0 || t.id >= buffers_.size()) return false;
  Buffer& b = buffers_[t.id];
  if (offset > b.bytes || src.size > b.bytes - offset) return false;
  std::memcpy(b.ptr + offset, src.data, size_t(src.size));
  return true;
}

void CpuFastBackend::StoreKvRow(Buffer& dst, int64_t row, const float* src,
                                int64_t cols) {
  uint8_t* row_ptr = dst.ptr + uint64_t(row) * uint64_t(dst.row_bytes);
  if (dst.format == KvFormat::kFp32) {
    std::memcpy(row_ptr, src, size_t(cols) * sizeof(float));
  } else if (dst.format == KvFormat::kFp16) {
    uint16_t* h = reinterpret_cast<uint16_t*>(row_ptr);
    for (int64_t i = 0; i < cols; ++i) h[i] = FloatToHalf(src[i]);
  } else {
    QuantizeQ8_0Row(src, cols, row_ptr);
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
    const size_t need = size_t(n * nb) * sizeof(arm64::BlockQ8K);
    if (q8k_scratch_.size() < need) q8k_scratch_.resize(need);
    auto* dst = reinterpret_cast<arm64::BlockQ8K*>(q8k_scratch_.data());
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

void CpuFastBackend::MatmulDispatch(const backend::Weight& w,
                                    const float* input, int64_t n, float* y,
                                    int64_t y_stride, backend::Output mode,
                                    const char* op_tag, bool input_quantized) {
  const auto t0 = profiling_ ? Clock::now() : Clock::time_point{};
  const CpuOpKey key{CpuOp::kLinear, w.type, w.rows, w.cols, n, false};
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
    const auto* q8 =
        reinterpret_cast<const arm64::BlockQ8K*>(q8k_scratch_.data());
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
        // Pack all tokens into contiguous [panel][b][4] BlockQ8K panels ONCE
        // before ParallelFor so every thread streams packed L2-hot panels with
        // zero stride overhead and zero MLA.4S stalls.
        const int64_t panels = (n + 3) / 4;
        const size_t pack_bytes =
            size_t(panels * nb * 4) * sizeof(arm64::BlockQ8K);
        if (q8k_packed_.size() < pack_bytes) q8k_packed_.resize(pack_bytes);
        auto* xp = reinterpret_cast<arm64::BlockQ8K*>(q8k_packed_.data());
        pool_.ParallelFor(panels, 1, [&](int, int64_t p0, int64_t p1) {
          for (int64_t p = p0; p < p1; ++p) {
            const int64_t tb = p * 4;
            const int nt = int(std::min<int64_t>(4, n - tb));
            arm64::PackQ8KPanel4(q8 + tb * nb, nb, nb, nt, xp + p * nb * 4);
          }
        });
        constexpr int64_t kTileP = 16;  // 16 * 4 = 64 tokens per L2 tile
        pool_.ParallelFor(strips, grain, [&](int, int64_t s0, int64_t s1) {
          for (int64_t pb = 0; pb < panels; pb += kTileP) {
            const int64_t pe = std::min<int64_t>(panels, pb + kTileP);
            for (int64_t s = s0; s < s1; ++s) {
              const int64_t r = s * 4;
              for (int64_t p = pb; p < pe; ++p) {
                const int64_t tb = p * 4;
                const int nt = int(std::min<int64_t>(4, n - tb));
                float* dst = y + tb * y_stride + r;
                const arm64::BlockQ8K* psrc = xp + p * nb * 4;
                if (w.type == kTypeQ4_K) {
                  arm64::GemmQ4K4x4Packed(
                      static_cast<const arm64::RepackedQ4K4*>(rptr) + s * nb,
                      psrc, nb, nt, dst, y_stride, add);
                } else if (w.type == kTypeQ5_K) {
                  arm64::GemmQ5K4x4Packed(
                      static_cast<const arm64::RepackedQ5K4*>(rptr) + s * nb,
                      psrc, nb, nt, dst, y_stride, add);
                } else {
                  arm64::GemmQ6K4x4Packed(
                      static_cast<const arm64::RepackedQ6K4*>(rptr) + s * nb,
                      psrc, nb, nt, dst, y_stride, add);
                }
              }
            }
          }
        });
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
  for (int64_t r = 0; r < n; ++r) {
    StoreKvRow(yb, y.first + r, gate_up_scratch_.data() + r * w.rows, w.rows);
  }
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
      for (int64_t r = 0; r < n; ++r) {
        StoreKvRow(yb, y.first + r, gate_up_scratch_.data() + r * w.rows,
                   w.rows);
      }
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
    const auto* q8 =
        reinterpret_cast<const arm64::BlockQ8K*>(q8k_scratch_.data());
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
        dst[r + 0] = Silu(gv[0]) * uv[0];
        dst[r + 1] = Silu(gv[1]) * uv[1];
        dst[r + 2] = Silu(gv[2]) * uv[2];
        dst[r + 3] = Silu(gv[3]) * uv[3];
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
      const float* angles = tdata + (first_position + r) * table.cols;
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
      StoreKvRow(dst, out.first + r, tmp.data(), width);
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
  const int64_t kv_heads = shape.kv_heads;
  const int64_t group = heads / kv_heads;
  const int64_t max_len = first_position + n;
  const float scale = shape.scale;
  const float* qdata = F32Data(q);
  float* odata = F32Data(out);

  const size_t score_need = size_t(group * max_len);
  for (auto& buf : thread_scores_) {
    if (buf.size() < score_need) buf.resize(score_need);
  }
  const size_t kv_tmp_need = size_t(std::max<int64_t>(keys.cols, d * 2));
  for (auto& buf : thread_kv_tmp_) {
    if (buf.size() < kv_tmp_need) buf.resize(kv_tmp_need);
  }
#if defined(__aarch64__)
  const bool use_q8_sdot = facts_.has_dotprod && kb.format == KvFormat::kQ8_0 &&
                           vb.format == KvFormat::kQ8_0 &&
                           (d % arm64::kQ8_0Block) == 0;
  const int64_t q8_nb = d / arm64::kQ8_0Block;
  const int64_t kv_head_bytes =
      kb.format == KvFormat::kQ8_0 ? q8_nb * arm64::kQ8_0Bytes : d * 2;
  if (use_q8_sdot) {
    if (thread_q_q8_.size() < thread_scores_.size()) {
      thread_q_q8_.resize(thread_scores_.size());
    }
    const size_t q8_need = size_t(group * kv_head_bytes);
    for (auto& buf : thread_q_q8_) {
      if (buf.size() < q8_need) buf.resize(q8_need);
    }
  }
#endif

  // Parallelize over (query token, KV head) so every K/V cache row is read
  // ONCE and shared across all `group` query heads (fixes 1/group roofline).
  pool_.ParallelFor(n * kv_heads, 1, [&](int tid, int64_t i0, int64_t i1) {
    float* scores_base = thread_scores_[size_t(tid)].data();
    float* ktmp = thread_kv_tmp_[size_t(tid)].data();
    float* vtmp = ktmp + d;
    std::vector<float> max_s(static_cast<size_t>(group));
    std::vector<float> dots(static_cast<size_t>(group));
    std::vector<float> weights(static_cast<size_t>(group));
    std::vector<float*> out_ptrs(static_cast<size_t>(group));
    std::vector<const float*> q_f32_ptrs(static_cast<size_t>(group));
#if defined(__aarch64__)
    std::vector<const uint8_t*> q_q8_ptrs(static_cast<size_t>(group));
    uint8_t* q_q8_base =
        use_q8_sdot ? thread_q_q8_[size_t(tid)].data() : nullptr;
#endif
    for (int64_t idx = i0; idx < i1; ++idx) {
      const int64_t r = idx / kv_heads;
      const int64_t kvh = idx % kv_heads;
      const int64_t len = first_position + r + 1;
      const int64_t h0 = kvh * group;
      for (int64_t g = 0; g < group; ++g) {
        q_f32_ptrs[size_t(g)] = qdata + r * q.cols + (h0 + g) * d;
        out_ptrs[size_t(g)] = odata + r * out.cols + (h0 + g) * d;
        std::memset(out_ptrs[size_t(g)], 0, size_t(d) * sizeof(float));
        max_s[size_t(g)] = -INFINITY;
      }
#if defined(__aarch64__)
      if (use_q8_sdot) {
        for (int64_t g = 0; g < group; ++g) {
          uint8_t* qp = q_q8_base + g * kv_head_bytes;
          arm64::QuantizeQ8_0(q_f32_ptrs[size_t(g)], qp, d);
          q_q8_ptrs[size_t(g)] = qp;
        }
        const uint8_t* kbase = kb.ptr + kvh * kv_head_bytes;
        for (int64_t p = 0; p < len; ++p) {
          if (p + 2 < len) {
            __builtin_prefetch(kbase + uint64_t(p + 2) * uint64_t(kb.row_bytes),
                               0, 0);
          }
          arm64::DotQ8_0_Q8_0_Group(
              q_q8_ptrs.data(), int(group),
              kbase + uint64_t(p) * uint64_t(kb.row_bytes), q8_nb, dots.data());
          for (int64_t g = 0; g < group; ++g) {
            const float s = dots[size_t(g)] * scale;
            scores_base[g * max_len + p] = s;
            max_s[size_t(g)] = std::max(max_s[size_t(g)], s);
          }
        }
        for (int64_t g = 0; g < group; ++g) {
          arm64::SoftmaxRowF32(scores_base + g * max_len, len,
                               max_s[size_t(g)]);
        }
        const uint8_t* vbase = vb.ptr + kvh * kv_head_bytes;
        for (int64_t p = 0; p < len; ++p) {
          if (p + 2 < len) {
            __builtin_prefetch(vbase + uint64_t(p + 2) * uint64_t(vb.row_bytes),
                               0, 0);
          }
          for (int64_t g = 0; g < group; ++g) {
            weights[size_t(g)] = scores_base[g * max_len + p];
          }
          arm64::AccumQ8_0_F32_Group(
              weights.data(), int(group),
              vbase + uint64_t(p) * uint64_t(vb.row_bytes), q8_nb,
              out_ptrs.data());
        }
        continue;
      }
      if (kb.format == KvFormat::kFp16 && vb.format == KvFormat::kFp16) {
        for (int64_t p = 0; p < len; ++p) {
          if (p + 2 < len) {
            __builtin_prefetch(kb.ptr +
                                   uint64_t(p + 2) * uint64_t(kb.row_bytes) +
                                   kvh * kv_head_bytes,
                               0, 0);
          }
          const auto* kp = reinterpret_cast<const uint16_t*>(
                               kb.ptr + uint64_t(p) * uint64_t(kb.row_bytes)) +
                           kvh * d;
          arm64::DotF16_F32_Group(q_f32_ptrs.data(), int(group), kp, d,
                                  dots.data());
          for (int64_t g = 0; g < group; ++g) {
            const float s = dots[size_t(g)] * scale;
            scores_base[g * max_len + p] = s;
            max_s[size_t(g)] = std::max(max_s[size_t(g)], s);
          }
        }
        for (int64_t g = 0; g < group; ++g) {
          arm64::SoftmaxRowF32(scores_base + g * max_len, len,
                               max_s[size_t(g)]);
        }
        for (int64_t p = 0; p < len; ++p) {
          if (p + 2 < len) {
            __builtin_prefetch(vb.ptr +
                                   uint64_t(p + 2) * uint64_t(vb.row_bytes) +
                                   kvh * kv_head_bytes,
                               0, 0);
          }
          const auto* vp = reinterpret_cast<const uint16_t*>(
                               vb.ptr + uint64_t(p) * uint64_t(vb.row_bytes)) +
                           kvh * d;
          for (int64_t g = 0; g < group; ++g) {
            weights[size_t(g)] = scores_base[g * max_len + p];
          }
          arm64::AccumF16_F32_Group(weights.data(), int(group), vp, d,
                                    out_ptrs.data());
        }
        continue;
      }
#endif
      for (int64_t p = 0; p < len; ++p) {
        const uint8_t* kp = kb.ptr + uint64_t(p) * uint64_t(kb.row_bytes);
        const float* kh = nullptr;
        if (kb.format == KvFormat::kFp32) {
          kh = reinterpret_cast<const float*>(kp) + kvh * d;
        } else if (kb.format == KvFormat::kFp16) {
          const uint16_t* hptr =
              reinterpret_cast<const uint16_t*>(kp) + kvh * d;
          for (int64_t j = 0; j < d; ++j) ktmp[j] = HalfToFloatFast(hptr[j]);
          kh = ktmp;
        } else {
          DequantQ8_0Row(kp + kvh * (d / kQ8Block) * kQ8BlockBytes, d, ktmp);
          kh = ktmp;
        }
        for (int64_t g = 0; g < group; ++g) {
          const float s = DotF32(q_f32_ptrs[size_t(g)], kh, d) * scale;
          scores_base[g * max_len + p] = s;
          max_s[size_t(g)] = std::max(max_s[size_t(g)], s);
        }
      }
      for (int64_t g = 0; g < group; ++g) {
        float* sg = scores_base + g * max_len;
        float sum = 0.0f;
        for (int64_t p = 0; p < len; ++p) {
          sg[p] = std::exp(sg[p] - max_s[size_t(g)]);
          sum += sg[p];
        }
        const float inv = 1.0f / sum;
        for (int64_t p = 0; p < len; ++p) sg[p] *= inv;
      }
      for (int64_t p = 0; p < len; ++p) {
        const uint8_t* vp = vb.ptr + uint64_t(p) * uint64_t(vb.row_bytes);
        const float* vh = nullptr;
        if (vb.format == KvFormat::kFp32) {
          vh = reinterpret_cast<const float*>(vp) + kvh * d;
        } else if (vb.format == KvFormat::kFp16) {
          const uint16_t* hptr =
              reinterpret_cast<const uint16_t*>(vp) + kvh * d;
          for (int64_t j = 0; j < d; ++j) vtmp[j] = HalfToFloatFast(hptr[j]);
          vh = vtmp;
        } else {
          DequantQ8_0Row(vp + kvh * (d / kQ8Block) * kQ8BlockBytes, d, vtmp);
          vh = vtmp;
        }
        for (int64_t g = 0; g < group; ++g) {
          const float w = scores_base[g * max_len + p];
          float* oh = out_ptrs[size_t(g)];
          for (int64_t j = 0; j < d; ++j) oh[j] += w * vh[j];
        }
      }
    }
  });

  if (profiling_) {
    const double avg_len = double(first_position) + 0.5 * double(n + 1);
    const double flops = 4.0 * double(n * heads) * avg_len * double(d);
    const double kv_bytes = double(n * shape.kv_heads) * avg_len *
                            double(kb.row_bytes + vb.row_bytes) /
                            double(shape.kv_heads);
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
  float* s_data = F32Data(state);
  float* o_data = F32Data(out);
  const float q_scale = 1.0f / std::sqrt(float(kd));

  pool_.ParallelFor(shape.v_heads, 1, [&](int, int64_t h0, int64_t h1) {
    std::vector<float> qn(static_cast<size_t>(kd));
    std::vector<float> kn(static_cast<size_t>(kd));
    std::vector<float> delta(static_cast<size_t>(vd));
    for (int64_t h = h0; h < h1; ++h) {
      const int64_t kh = h % shape.k_heads;
      float* S = s_data + h * kd * vd;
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
            std::exp(dec[h] * Softplus(a_data[r * alpha.cols + h] + dtb[h]));
        const float bt = Sigmoid(b_data[r * beta.cols + h]);

        float* oh = o_data + r * out.cols + h * vd;
#if defined(__aarch64__)
        arm64::DeltaNetStepF32(S, qn.data(), kn.data(), v, g, bt, kd, vd,
                               delta.data(), oh);
#else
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

}  // namespace odana::cpu
