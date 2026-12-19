// Native engine (see engine.h).

#include "engine/engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <utility>

#include "models/gguf_lookup.h"
#include "quants/dequant.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace odana::engine {
namespace {

/// general.architecture as a string view into the file; empty when absent.
Str Architecture(const gguf::File& file) {
  const gguf::Kv* kv = gguf::FindKey(file, "general.architecture"_str);
  if (kv == nullptr || kv->type != gguf::ValueType::kString) return {};
  // A GGUF string is a little-endian u64 length, then the bytes.
  const uint64_t size = LoadLe<uint64_t>(file.bytes.data + kv->value_offset);
  return {reinterpret_cast<const char*>(file.bytes.data + kv->value_offset + 8),
          size};
}

/// Text of a Str as std::string (for messages).
std::string Text(Str s) { return {s.data, s.size}; }

#ifdef ODANA_WITH_VULKAN
/// Block number of a "blk.<i>.<rest>" tensor name and its rest; -1 for other
/// names.
int64_t BlockOf(std::string_view name, std::string_view* rest) {
  constexpr std::string_view kPrefix = "blk.";
  if (!name.starts_with(kPrefix)) return -1;
  int64_t block = 0;
  size_t at = kPrefix.size();
  for (; at < name.size() && name[at] >= '0' && name[at] <= '9'; ++at) {
    block = block * 10 + (name[at] - '0');
  }
  if (at == kPrefix.size() || at >= name.size() || name[at] != '.') return -1;
  *rest = name.substr(at + 1);
  return block;
}

/// Where each weight goes on Vulkan (ARCHITECTURE 4.10.1 decision 1):
/// blocks past the trunk (nextn_predict_layers MTP blocks, never run) are
/// skipped; MoE expert tensors ("ffn_*_exps") of blocks >= moe_gpu_layers
/// go to host memory (moe_gpu_layers < 0: all on the device);
/// skip_embedding: token_embd is only read on the host (Qwen4: Embed reads
/// the mapped file). *host_layers: how many blocks have experts in host
/// memory.
std::vector<vulkan::WeightPlace> WeightPlaces(const gguf::File& file, Str arch,
                                              int64_t moe_gpu_layers,
                                              bool skip_embedding,
                                              int64_t* host_layers) {
  const auto key = [&](const char* suffix) {
    return std::string(arch.data, arch.size) + "." + suffix;
  };
  const auto number = [&](const char* suffix) {
    double value = 0;
    const std::string k = key(suffix);
    return models::Number(file, {k.data(), k.size()}, &value) ? int64_t(value)
                                                              : int64_t(0);
  };
  const int64_t trunk = number("block_count") - number("nextn_predict_layers");
  std::vector<vulkan::WeightPlace> places(size_t(file.tensors.size),
                                          vulkan::WeightPlace::kDevice);
  std::vector<bool> host_block;
  for (uint64_t i = 0; i < file.tensors.size; ++i) {
    const gguf::TensorInfo& t = file.tensors[i];
    const std::string_view name(
        reinterpret_cast<const char*>(file.bytes.data + t.name_offset),
        size_t(t.name_size));
    if (skip_embedding && name == "token_embd.weight") {
      places[i] = vulkan::WeightPlace::kSkip;
      continue;
    }
    std::string_view rest;
    const int64_t block = BlockOf(name, &rest);
    if (block < 0) continue;
    if (block >= trunk && trunk > 0) {
      places[i] = vulkan::WeightPlace::kSkip;
    } else if (moe_gpu_layers >= 0 && block >= moe_gpu_layers &&
               rest.starts_with("ffn_") && rest.ends_with("_exps.weight")) {
      places[i] = vulkan::WeightPlace::kHost;
      if (host_block.size() <= size_t(block))
        host_block.resize(size_t(block) + 1);
      host_block[size_t(block)] = true;
    }
  }
  *host_layers = std::count(host_block.begin(), host_block.end(), true);
  return places;
}

/// VRAM kept free for activations, scratch and driver overhead when experts
/// are placed automatically (measured on Qwen4 at max_batch 512: see
/// docs/ARCHITECTURE.md 4.10.1).
constexpr int64_t kActivationReserveBytes = int64_t(512) << 20;
// Q8 KV cache bytes per value: 144 bytes per 128 values (vk AllocateKv).
constexpr double kQ8KvBytesPerValue = 144.0 / 128.0;

/// The most blocks whose experts fit in free_bytes of VRAM next to every
/// other device weight (all_device places), context_bytes and the reserve;
/// -1 when all fit (ARCHITECTURE 4.10.1 decision 1).
int64_t AutoMoeGpuLayers(const gguf::File& file,
                         const std::vector<vulkan::WeightPlace>& all_device,
                         int64_t free_bytes, int64_t context_bytes) {
  std::vector<int64_t> expert_bytes;  // per block
  int64_t other = 0;
  for (uint64_t i = 0; i < file.tensors.size; ++i) {
    if (all_device[i] != vulkan::WeightPlace::kDevice) continue;
    const gguf::TensorInfo& t = file.tensors[i];
    const std::string_view name(
        reinterpret_cast<const char*>(file.bytes.data + t.name_offset),
        size_t(t.name_size));
    std::string_view rest;
    const int64_t block = BlockOf(name, &rest);
    if (block >= 0 && rest.starts_with("ffn_") &&
        rest.ends_with("_exps.weight")) {
      if (expert_bytes.size() <= size_t(block))
        expert_bytes.resize(size_t(block) + 1);
      expert_bytes[size_t(block)] += int64_t(t.nbytes);
    } else {
      other += int64_t(t.nbytes);
    }
  }
  int64_t left = free_bytes - other - context_bytes - kActivationReserveBytes;
  for (size_t b = 0; b < expert_bytes.size(); ++b) {
    left -= expert_bytes[b];
    if (left < 0) return int64_t(b);
  }
  return -1;
}
#endif

}  // namespace

std::string Engine::ParseOverrides() {
  Str bad;
  const Str text{overrides_text_.data(), overrides_text_.size()};
  switch (models::ParseKvOverrides(text, &overrides_, &bad)) {
    case models::OverrideParse::kOk:
      return "";
    case models::OverrideParse::kFormat:
      return "override-kv: '" + Text(bad) + "' is not KEY=TYPE:VALUE";
    case models::OverrideParse::kType:
      return "override-kv: unknown type in '" + Text(bad) +
             "' (int, float, bool, str)";
    case models::OverrideParse::kValue:
      return "override-kv: bad value in '" + Text(bad) + "'";
    case models::OverrideParse::kTooMany:
      return "override-kv: more than " +
             std::to_string(models::kMaxKvOverrides) + " lines";
  }
  return "override-kv: parse error";
}

MappedFile::~MappedFile() {
#ifdef _WIN32
  if (bytes_.data != nullptr) UnmapViewOfFile(bytes_.data);
  if (map_handle_ != 0) CloseHandle(reinterpret_cast<HANDLE>(map_handle_));
  if (file_handle_ != 0) CloseHandle(reinterpret_cast<HANDLE>(file_handle_));
#else
  if (bytes_.data != nullptr) {
    munmap(const_cast<uint8_t*>(bytes_.data), size_t(bytes_.size));
  }
#endif
}

bool MappedFile::Open(const char* path) {
#ifdef _WIN32
  HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (f == INVALID_HANDLE_VALUE) return false;
  LARGE_INTEGER sz{};
  if (!GetFileSizeEx(f, &sz) || sz.QuadPart <= 0) {
    CloseHandle(f);
    return false;
  }
  HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!m) {
    CloseHandle(f);
    return false;
  }
  const void* view = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
  if (!view) {
    CloseHandle(m);
    CloseHandle(f);
    return false;
  }
  file_handle_ = reinterpret_cast<uintptr_t>(f);
  map_handle_ = reinterpret_cast<uintptr_t>(m);
  bytes_ = {static_cast<const uint8_t*>(view), uint64_t(sz.QuadPart)};
  return true;
#else
  const int fd = open(path, O_RDONLY);
  if (fd < 0) return false;
  struct stat st {};
  const bool sized = fstat(fd, &st) == 0 && st.st_size > 0;
  void* map =
      sized ? mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0)
            : MAP_FAILED;
  close(fd);
  if (map == MAP_FAILED) return false;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  if (const char* thp = std::getenv("ODANA_CPU_THP");
      thp != nullptr && std::strcmp(thp, "1") == 0) {
    (void)madvise(map, size_t(st.st_size), MADV_HUGEPAGE);
  }
#endif
  bytes_ = {static_cast<const uint8_t*>(map), uint64_t(st.st_size)};
  return true;
#endif
}

std::string Engine::OpenSplitParts(const std::string& path) {
  double count = 0;
  if (!models::Number(file_, "split.count"_str, &count) || count <= 1)
    return "";
  // llama.cpp split naming: "<prefix>-%05d-of-%05d.gguf".
  constexpr const char* kFirst = "-00001-of-";
  constexpr size_t kNumberDigits = 5;
  const size_t at = path.rfind(kFirst);
  if (at == std::string::npos) {
    return "split model: open its first part (\"...-00001-of-...gguf\")";
  }
  for (int part = 2; part <= int(count); ++part) {
    std::string name = path;
    std::string number = std::to_string(part);
    number.insert(0, kNumberDigits - number.size(), '0');
    name.replace(at + 1, kNumberDigits, number);
    auto map = std::make_unique<MappedFile>();
    if (!map->Open(name.c_str())) return "cannot open split part " + name;
    gguf::File file{};
    const Bytes bytes = map->bytes();
    if (gguf::Parse(bytes, bytes.size, Heap(), &file) != gguf::Status::kOk) {
      return "GGUF: cannot parse split part " + name;
    }
    part_maps_.push_back(std::move(map));
    part_files_.push_back(file);
  }
  return "";
}

models::HostTable Engine::HostTensor(Str name) const {
  const auto find = [&](const gguf::File& file,
                        Bytes bytes) -> models::HostTable {
    bool found = true;
    const backend::Weight w = models::FindWeight(file, name, found);
    if (!found) return {};
    const uint64_t offset = file.data_offset + file.tensors[w.index].offset;
    const int64_t size = quants::RowBytes(w.type, w.cols) * w.rows;
    if (size <= 0 || offset + uint64_t(size) > bytes.size) return {};
    return {w.type, w.cols, w.rows, {bytes.data + offset, uint64_t(size)}};
  };
  if (models::HostTable t = find(file_, map_.bytes()); !t.bytes.empty()) {
    return t;
  }
  for (size_t i = 0; i < part_files_.size(); ++i) {
    if (models::HostTable t = find(part_files_[i], part_maps_[i]->bytes());
        !t.bytes.empty())
      return t;
  }
  return {};
}

std::string Engine::Load(const char* path, bool use_vulkan, bool fast_math,
                         std::string overrides) {
  overrides_text_ = std::move(overrides);
  if (std::string err = ParseOverrides(); !err.empty()) return err;
  if (!map_.Open(path)) return "cannot open or map model file";
  const Bytes bytes = map_.bytes();
  const auto status = gguf::Parse(bytes, bytes.size, Heap(), &file_);
  if (status != gguf::Status::kOk) {
    return std::string("GGUF: ") + gguf::StatusName(status);
  }
  if (std::string err = OpenSplitParts(path); !err.empty()) return err;
  const Bytes tensor_data{bytes.data + file_.data_offset,
                          bytes.size - file_.data_offset};
  backend::Backend* chosen = &cpu_backend_;
  int32_t max_batch = kMaxBatchCpu;
  int32_t max_context = kMaxContextCpu;
  if (use_vulkan) {
#ifdef ODANA_WITH_VULKAN
    vk_backend_.emplace();
    // ODANA_MOE_GPU_LAYERS=N: experts of the first N blocks in VRAM, the
    // rest in host memory (--moe-gpu-layers). Unset, for Qwen4: as many as
    // fit next to the context's caches in the free VRAM; else all in VRAM.
    const Str arch = Architecture(file_);
    const bool qwen4 = models::SameText(arch, "qwen4exp"_str);
    const char* moe_env = std::getenv("ODANA_MOE_GPU_LAYERS");
    const auto place = [&](int64_t free_bytes) {
      int64_t moe_gpu_layers = -1, host_layers = 0;
      if (moe_env != nullptr) {
        moe_gpu_layers = std::max(0, std::atoi(moe_env));
      } else if (qwen4) {
        int64_t context =
            fast_math ? kMaxContextVulkanFast : kMaxContextVulkanExact;
        if (const char* env = std::getenv("ODANA_MAX_CONTEXT")) {
          context = std::max(1, std::atoi(env));
        }
        // Init decided the cache format before placing weights.
        const bool kv_q8 = vk_backend_->kv_q8();
        const double kv_value_bytes =
            !fast_math ? 4.0 : (kv_q8 ? kQ8KvBytesPerValue : 2.0);
        const int64_t context_bytes =
            models::Qwen4ContextBytes(file_, context, kv_value_bytes);
        moe_gpu_layers = AutoMoeGpuLayers(
            file_, WeightPlaces(file_, arch, -1, true, &host_layers),
            free_bytes, context_bytes);
        std::fprintf(stderr,
                     "vram free %.2f GB, context %lld%s needs %.2f GB: experts "
                     "of %s blocks in VRAM\n",
                     double(free_bytes) / 1e9, static_cast<long long>(context),
                     kv_q8 ? " (KV Q8)" : "", double(context_bytes) / 1e9,
                     moe_gpu_layers < 0
                         ? "all"
                         : std::to_string(moe_gpu_layers).c_str());
      }
      std::vector<vulkan::WeightPlace> places =
          WeightPlaces(file_, arch, moe_gpu_layers, qwen4, &host_layers);
      if (host_layers > 0) {
        std::fprintf(stderr, "experts in host memory: %lld layers\n",
                     static_cast<long long>(host_layers));
      }
      return places;
    };
    // Qwen4 --fast: Q8 KV cache by default (KL against exact <= 0.0033 over
    // the answer, RESEARCH 36); the room goes to experts in VRAM.
    vk_backend_->SetKvQ8Default(qwen4);
    const std::string err =
        vk_backend_->Init(file_, tensor_data, fast_math, place);
    if (!err.empty()) {
      vk_backend_.reset();
      return "Vulkan: " + err;
    }
    chosen = &*vk_backend_;
    max_batch = kMaxBatchVulkan;
    max_context = vk_backend_->fast_math() ? kMaxContextVulkanFast
                                           : kMaxContextVulkanExact;
    backend_info_ =
        "vulkan (" + vk_backend_->device_name() +
        (vk_backend_->rebar_active() ? ", ReBAR/SAM" : ", staging") +
        (vk_backend_->fast_math() ? ", fast)" : ", exact)");
#else
    (void)fast_math;
    return "built without Vulkan support";
#endif
  } else if (fast_math) {
    cpu_fast_backend_.emplace();
    cpu_fast_backend_->Attach(file_, tensor_data);
    chosen = &*cpu_fast_backend_;
    max_batch = kMaxBatchVulkan;  // 512: matches tiled GEMM prefill chunks
    max_context = cpu::ComputeMaxCpuContext(
        file_, bytes.size, cpu_fast_backend_->kv_format(), kMaxContextCpu,
        cpu_fast_backend_->avail_ram_before_repack());
    backend_info_ =
        cpu_fast_backend_->Describe() + ", ctx " + std::to_string(max_context);
  } else {
    cpu_backend_.Attach(file_, tensor_data, Heap());
    backend_info_ = "cpu";
  }
  if (const char* env = std::getenv("ODANA_MAX_CONTEXT")) {
    max_context = std::max(1, std::atoi(env));
  }
  // Tests: small prompt chunks exercise chunk boundaries and ring caches.
  if (const char* env = std::getenv("ODANA_MAX_BATCH")) {
    max_batch = std::max(1, std::min(max_batch, std::atoi(env)));
  }
  const Str arch = Architecture(file_);
  architecture_.assign(arch.data, arch.size);
  models::InitStatus init = models::InitStatus::kOk;
  if (models::SameText(arch, "qwen35"_str)) {
    if (const auto* bad = models::UnusableQwen35Override(overrides_.view())) {
      return "override-kv: " + Text(bad->key) +
             " is not a qwen35 key this engine reads, or has the wrong type";
    }
    model_ = &qwen35_;
    init = qwen35_.Init(file_, *chosen, Heap(), max_context, max_batch,
                        overrides_.view());
  } else if (models::SameText(arch, "inkling2_loop"_str)) {
    if (overrides_.size > 0) {
      return "override-kv: not supported for inkling2_loop yet";
    }
    model_ = &inkling2_;
    init = inkling2_.Init(file_, *chosen, Heap(), max_context, max_batch);
  } else if (models::SameText(arch, "qwen4exp"_str)) {
    if (overrides_.size > 0) {
      return "override-kv: not supported for qwen4exp yet";
    }
    model_ = &qwen4_;
    init = qwen4_.Init(file_, *chosen, Heap(), max_context, max_batch,
                       HostTensor("per_layer_token_embd.weight"_str));
  } else if (models::SameText(arch, "qwen3"_str)) {
    if (overrides_.size > 0) {
      return "override-kv: not supported for qwen3 yet (ARCHITECTURE 4.1)";
    }
    model_ = &qwen3_;
    init = qwen3_.Init(file_, *chosen, Heap(), max_context, max_batch);
  } else {
    return "unsupported architecture \"" + std::string(arch.data, arch.size) +
           "\"";
  }
  if (init != models::InitStatus::kOk) {
    return "model init failed (" + std::to_string(int(init)) + ")";
  }
  if (!tokenizer_.Load(file_)) return "missing tokenizer";
  models::Name key;
  key.Add(arch).Add(".embedding_length"_str);
  double hidden = 0;
  if (models::Number(file_, key.view(), &hidden)) hidden_ = int64_t(hidden);
  return "";
}

}  // namespace odana::engine
