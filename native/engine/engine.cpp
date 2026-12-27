// Native engine (see engine.h).

#include "engine/engine.h"
#include "engine/policy.h"
#include "engine/runtime_config.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "io/hf_mapping.h"
#include "io/safetensors.h"
#include "models/gguf_lookup.h"
#include "models/qwen35_layout.h"
#include "quants/dequant.h"
#include "server/json.h"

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
  return ParseBlockIndex(name, rest);
}

/// Where each weight goes on Vulkan (ARCHITECTURE 4.10.1 decision 1):
/// blocks past the trunk (nextn_predict_layers MTP blocks) are skipped unless
/// keep_mtp is true; MoE expert tensors ("ffn_*_exps") of blocks >=
/// moe_gpu_layers go to host memory (moe_gpu_layers < 0: all on the device);
/// skip_embedding: token_embd is only read on the host (Qwen4: Embed reads
/// the mapped file). *host_layers: how many blocks have experts in host
/// memory.
std::vector<vulkan::WeightPlace> WeightPlaces(const gguf::File& file, Str arch,
                                              int64_t moe_gpu_layers,
                                              bool skip_embedding,
                                              bool keep_mtp,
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
    const std::string_view name = TensorName(file, t);
    if (skip_embedding && name == "token_embd.weight") {
      places[i] = vulkan::WeightPlace::kSkip;
      continue;
    }
    std::string_view rest;
    const int64_t block = BlockOf(name, &rest);
    if (block < 0) continue;
    if (!keep_mtp && block >= trunk && trunk > 0) {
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
  if (mapping_ != nullptr) {
    munmap(mapping_, static_cast<size_t>(bytes_.size));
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
  mapping_ = map;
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
    if (number.size() > kNumberDigits) {
      return "split model: part index out of range (" + number + ")";
    }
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

namespace {

std::string ReadSmallTextFile(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) return {};
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

void AppendLeU64(std::string* buf, uint64_t v) {
  uint8_t bytes[8];
  StoreLe<uint64_t>(bytes, v);
  for (uint8_t b : bytes) buf->push_back(char(b));
}

void AppendLeF64(std::string* buf, double v) {
  AppendLeU64(buf, BitCast<uint64_t>(v));
}

}  // namespace

std::string Engine::LoadSafetensors(const std::string& path,
                                    Bytes* out_tensor_data,
                                    bool* out_tokenizer_loaded) {
  namespace fs = std::filesystem;
  *out_tokenizer_loaded = false;
  std::error_code ec;
  const fs::path target(path);
  const bool is_dir = fs::is_directory(target, ec);
  const fs::path dir = is_dir ? target : target.parent_path();

  std::vector<fs::path> shard_paths;
  if (is_dir) {
    const fs::path pack_path = dir / "pack.json";
    const fs::path idx_path = dir / "model.safetensors.index.json";
    if (fs::is_regular_file(pack_path, ec)) {
      const auto names = io::PackJsonShards(ReadSmallTextFile(pack_path));
      for (const std::string& n : names) shard_paths.push_back(dir / n);
    } else if (fs::is_regular_file(idx_path, ec)) {
      std::string err;
      const auto root = server::json::Parse(ReadSmallTextFile(idx_path), &err);
      if (!root || !root->IsObject()) {
        return "model.safetensors.index.json: " + err;
      }
      if (const auto* wm = root->Find("weight_map"); wm && wm->IsObject()) {
        for (const auto& [k, v] : wm->members) {
          (void)k;
          if (!v.IsString()) continue;
          const fs::path sp = dir / v.text;
          if (std::find(shard_paths.begin(), shard_paths.end(), sp) ==
              shard_paths.end()) {
            shard_paths.push_back(sp);
          }
        }
      }
    } else {
      for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.is_regular_file(ec) &&
            entry.path().extension() == ".safetensors") {
          shard_paths.push_back(entry.path());
        }
      }
      std::sort(shard_paths.begin(), shard_paths.end());
    }
  } else {
    shard_paths.push_back(target);
  }
  if (shard_paths.empty()) return "safetensors: no shard files found";

  io::SafetensorsSource src;
  const fs::path cfg_path = dir / "config.json";
  if (fs::is_regular_file(cfg_path, ec)) {
    const std::string cfg_text = ReadSmallTextFile(cfg_path);
    if (std::string err = src.LoadConfigJson(cfg_text); !err.empty()) {
      return err;
    }
    io::ApplyHfConfigMapping(&src);
  }

  for (size_t i = 0; i < shard_paths.size(); ++i) {
    auto m = std::make_unique<MappedFile>();
    const std::string shard_str = shard_paths[i].string();
    if (!m->Open(shard_str.c_str())) {
      return "safetensors: cannot open " + shard_str;
    }
    if (std::string err = src.AddShard(m->bytes(), uint32_t(i)); !err.empty()) {
      return err;
    }
    part_maps_.push_back(std::move(m));
  }

  // Single shard is zero-copy straight from MappedFile; multi-shard packs raw
  // tensor data slices into a contiguous arena so every backend works cleanly.
  const auto& entries = src.entries();
  const auto& shards = src.shards();
  std::vector<uint64_t> tensor_offsets(entries.size(), 0);
  if (shards.size() == 1) {
    const Bytes sbytes = shards[0].bytes;
    const uint64_t doff = shards[0].data_offset;
    *out_tensor_data = {sbytes.data + doff, sbytes.size - doff};
    for (size_t i = 0; i < entries.size(); ++i) {
      tensor_offsets[i] = entries[i].offset;
    }
  } else {
    uint64_t total = 0;
    for (const auto& e : entries) {
      total = (total + 31ull) & ~31ull;
      total += e.nbytes;
    }
    st_data_arena_.assign(size_t(total), 0);
    uint64_t cursor = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
      cursor = (cursor + 31ull) & ~31ull;
      const Bytes raw = src.TensorBytes(i);
      if (raw.size > 0) {
        std::memcpy(st_data_arena_.data() + cursor, raw.data, size_t(raw.size));
      }
      tensor_offsets[i] = cursor;
      cursor += raw.size;
    }
    *out_tensor_data = {st_data_arena_.data(), st_data_arena_.size()};
  }

  // Serialize KV pairs into st_meta_buf_ using GGUF wire layout.
  st_meta_buf_.clear();
  const auto& strs = src.strings();
  const auto& nums = src.numbers();
  Span<gguf::Kv> kvs =
      AllocateSpan<gguf::Kv>(Heap(), uint64_t(strs.size() + nums.size()));
  uint64_t kv_i = 0;
  for (const auto& [k, v] : strs) {
    const uint64_t koff = st_meta_buf_.size();
    st_meta_buf_.append(k);
    const uint64_t voff = st_meta_buf_.size();
    AppendLeU64(&st_meta_buf_, v.size());
    st_meta_buf_.append(v);
    kvs[kv_i++] = {koff, k.size(), gguf::ValueType::kString,
                   gguf::ValueType::kString, 1, voff};
  }
  for (const auto& [k, v] : nums) {
    const uint64_t koff = st_meta_buf_.size();
    st_meta_buf_.append(k);
    const uint64_t voff = st_meta_buf_.size();
    AppendLeF64(&st_meta_buf_, v);
    kvs[kv_i++] = {koff, k.size(), gguf::ValueType::kF64, gguf::ValueType::kF64,
                   1, voff};
  }

  Str arch_str = "qwen3"_str;
  (void)src.GetString("general.architecture"_str, &arch_str);
  const std::string_view arch_sv(arch_str.data, arch_str.size);
  st_mapped_names_.clear();
  st_mapped_names_.reserve(entries.size());
  Span<gguf::TensorInfo> tinfos =
      AllocateSpan<gguf::TensorInfo>(Heap(), uint64_t(entries.size()));
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    st_mapped_names_.push_back(io::MapHfTensorName(e.name, arch_sv));
    const std::string& mname = st_mapped_names_.back();
    gguf::TensorInfo ti{};
    ti.name_offset = 0;
    ti.name_size = mname.size();
    ti.n_dims = e.n_dims;
    ti.type = e.codec_id;
    for (int d = 0; d < 4; ++d) ti.dims[d] = e.dims[d];
    ti.offset = tensor_offsets[i];
    ti.nbytes = e.nbytes;
    ti.info_offset = 0;
    ti.alias = reinterpret_cast<const uint8_t*>(mname.data());
    tinfos[i] = ti;
  }

  file_ = {};
  file_.bytes = {reinterpret_cast<const uint8_t*>(st_meta_buf_.data()),
                 st_meta_buf_.size()};
  file_.version = 3;
  file_.alignment = 32;
  file_.kvs = kvs;
  file_.tensors = tinfos;
  file_.data_offset = 0;
  file_.data_size = out_tensor_data->size;
  st_loaded_ = true;

  const fs::path tok_path = dir / "tokenizer.json";
  if (fs::is_regular_file(tok_path, ec)) {
    const std::string tok_json = ReadSmallTextFile(tok_path);
    const fs::path tcfg_path = dir / "tokenizer_config.json";
    const std::string tcfg_json = fs::is_regular_file(tcfg_path, ec)
                                      ? ReadSmallTextFile(tcfg_path)
                                      : std::string{};
    if (!tokenizer_.LoadHfJson(tok_json, tcfg_json)) {
      return "tokenizer.json: failed to parse";
    }
    *out_tokenizer_loaded = true;
  }
  return "";
}

std::string Engine::Load(const char* path, bool use_vulkan, bool fast_math,
                         std::string overrides, bool enable_mtp) {
  // Reset any state from a prior Load() attempt so reload/error paths stay clean.
  model_ = nullptr;
  architecture_.clear();
  backend_info_.clear();
  hidden_ = {};
  part_maps_.clear();
  part_files_.clear();
  st_mapped_names_.clear();
  st_data_arena_.clear();
  st_loaded_ = false;
  file_ = {};
#ifdef ODANA_WITH_VULKAN
  vk_backend_.reset();
#endif
  cpu_fast_backend_.reset();

  overrides_text_ = std::move(overrides);
  if (std::string err = ParseOverrides(); !err.empty()) return err;
  std::error_code ec;
  const std::string_view path_sv =
      path != nullptr ? std::string_view(path) : "";
  const bool is_st =
      !path_sv.empty() &&
      (std::filesystem::is_directory(path_sv, ec) ||
       path_sv.ends_with(".safetensors"));
  Bytes bytes{};
  Bytes tensor_data{};
  bool tokenizer_loaded = false;
  if (is_st) {
    if (std::string err = LoadSafetensors(std::string(path_sv), &tensor_data,
                                          &tokenizer_loaded);
        !err.empty()) {
      return err;
    }
    bytes = tensor_data;
  } else {
    if (!map_.Open(path)) return "cannot open or map model file";
    bytes = map_.bytes();
    const auto status = gguf::Parse(bytes, bytes.size, Heap(), &file_);
    if (status != gguf::Status::kOk) {
      return std::string("GGUF: ") + gguf::StatusName(status);
    }
    if (std::string err = OpenSplitParts(path); !err.empty()) return err;
    if (models::SameText(Architecture(file_), "qwen35"_str)) {
      const models::InitStatus lay =
          models::NormalizeQwen35Layout(&file_, Heap(), overrides_.view());
      if (lay != models::InitStatus::kOk) {
        return "qwen35 layout: shape mismatch or out of memory";
      }
    }
    tensor_data = {bytes.data + file_.data_offset,
                   bytes.size - file_.data_offset};
  }
  backend::Backend* chosen = &cpu_backend_;
  int32_t max_batch = kMaxBatchCpu;
  int32_t max_context = kMaxContextCpu;
  if (use_vulkan) {
#ifdef ODANA_WITH_VULKAN
    vk_backend_.emplace();
    // Property-based policy (ARCHITECTURE 16.6): no model-name branches.
    // Quality-gated defaults come from docs/quality.md (KL < 0.01).
    // Resolve ODANA_VK_FAST=1 before ComputePolicy so VRAM, hybrid KV, and
    // Q8 KV default budgeting match the active backend mode.
    const bool effective_fast = fast_math || EnvFlag("ODANA_VK_FAST");
    const Str arch = Architecture(file_);
    const ModelProperties props = ExtractModelProperties(file_, path);
    QualityTable quality;
    quality.LoadFromEnvOrDefaults();
    const int32_t default_ctx =
        effective_fast ? kMaxContextVulkanFast : kMaxContextVulkanExact;
    const int32_t req_ctx = int32_t(
        EnvIntStrict("ODANA_MAX_CONTEXT", default_ctx, 1, 1 << 22));
    const EnginePolicy initial_pol =
        ComputePolicy(props, 0, effective_fast, req_ctx, quality,
                      int64_t(cpu::ReadAvailableRamBytes()));
    const int64_t kv_gpu_env_val =
        EnvIntStrict("ODANA_KV_GPU_LAYERS", -1, 0, 1 << 16);
    if (kv_gpu_env_val >= 0) {
      vk_backend_->SetKvGpuLayers(int32_t(kv_gpu_env_val));
    }
    const int64_t moe_env_val =
        EnvIntStrict("ODANA_MOE_GPU_LAYERS", -1, 0, 1 << 16);
    const auto place = [&](int64_t free_bytes) {
      int64_t moe_gpu_layers = -1, host_layers = 0;
      const EnginePolicy pol =
          ComputePolicy(props, free_bytes, effective_fast, req_ctx, quality,
                        int64_t(cpu::ReadAvailableRamBytes()));
      if (kv_gpu_env_val < 0 && pol.hybrid_kv) {
        vk_backend_->SetKvVramBudget(pol.kv_vram_budget_bytes);
      }
      if (moe_env_val >= 0) {
        moe_gpu_layers = moe_env_val;
      } else if (props.has_moe_experts) {
        moe_gpu_layers = pol.moe_gpu_layers;
        std::fprintf(stderr,
                     "vram free %.2f GB, context %lld%s needs %.2f GB: "
                     "experts of %s blocks in VRAM\n",
                     double(free_bytes) / 1e9,
                     static_cast<long long>(pol.max_context),
                     vk_backend_->kv_q8() ? " (KV Q8)" : "",
                     double(pol.context_bytes) / 1e9,
                     moe_gpu_layers < 0
                         ? "all"
                         : std::to_string(moe_gpu_layers).c_str());
      }
      std::vector<vulkan::WeightPlace> places =
          WeightPlaces(file_, arch, moe_gpu_layers, props.host_only_embedding,
                       enable_mtp, &host_layers);
      if (host_layers > 0) {
        std::fprintf(stderr, "experts in host memory: %lld layers\n",
                     static_cast<long long>(host_layers));
      }
      return places;
    };
    vk_backend_->SetKvQ8Default(initial_pol.kv_q8_default);
    const std::string err =
        vk_backend_->Init(file_, tensor_data, effective_fast, place);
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
  max_context = int32_t(
      EnvIntStrict("ODANA_MAX_CONTEXT", max_context, 1, 1 << 22));
  // Tests: small prompt chunks exercise chunk boundaries and ring caches.
  const int64_t env_batch =
      EnvIntStrict("ODANA_MAX_BATCH", max_batch, 1, max_batch);
  max_batch = int32_t(env_batch);
  const Str arch = Architecture(file_);
  architecture_.assign(arch.data, arch.size);
  const bool force_graph = EnvFlag("ODANA_FORCE_GRAPH_MODEL");
  models::InitStatus init = models::InitStatus::kOk;
  if (!force_graph && models::SameText(arch, "inkling2_loop"_str)) {
    if (overrides_.size > 0) {
      return "override-kv: not supported for inkling2_loop yet";
    }
    model_ = &inkling2_;
    init = inkling2_.Init(file_, *chosen, Heap(), max_context, max_batch);
  } else if (!force_graph && models::SameText(arch, "qwen4exp"_str)) {
    if (overrides_.size > 0) {
      return "override-kv: not supported for qwen4exp yet";
    }
    model_ = &qwen4_;
    init = qwen4_.Init(file_, *chosen, Heap(), max_context, max_batch,
                       HostTensor("per_layer_token_embd.weight"_str));
  } else if (!force_graph && models::SameText(arch, "dory2"_str)) {
    // Allow optional adaptive loop override via ODANA_DORY_LOOPS (clamped to
    // 1..max_loops if present in metadata).
    models::KvOverrides dory_overrides;
    for (const models::KvOverride& o : overrides_.view()) {
      if (dory_overrides.size < models::kMaxKvOverrides) {
        dory_overrides.items[dory_overrides.size++] = o;
      }
    }
    if (const char* env_loops = std::getenv("ODANA_DORY_LOOPS")) {
      char* end = nullptr;
      const long v = std::strtol(env_loops, &end, 10);
      if (end != env_loops && *end == '\0' && v >= 1) {
        double max_l = 0;
        long clamped = v;
        if (models::Number(file_, "dory2.loop_conditioning.max_loops"_str,
                           &max_l) &&
            max_l >= 1 && clamped > long(max_l)) {
          clamped = long(max_l);
        }
        if (dory_overrides.size < models::kMaxKvOverrides) {
          models::KvOverride lo{};
          lo.key = "dory2.num_loops"_str;
          lo.type = models::OverrideType::kInt;
          lo.int_value = int64_t(clamped);
          dory_overrides.items[dory_overrides.size++] = lo;
        }
      }
    }
    if (const auto* bad = models::UnusableDory2Override(dory_overrides.view())) {
      return "override-kv: " + Text(bad->key) +
             " is not a dory2 key this engine reads, or has the wrong type";
    }
    model_ = &dory2_;
    init = dory2_.Init(file_, *chosen, Heap(), max_context, max_batch,
                       dory_overrides.view());
  } else {
    if (const auto* bad =
            models::UnusableRecipeOverride(arch, overrides_.view())) {
      return "override-kv: " + Text(bad->key) +
             " is not a supported key for " + Text(arch) +
             ", or has the wrong type";
    }
    models::RecipeDiagnostic diag{};
    model_ = &graph_model_;
    init = graph_model_.Init(file_, *chosen, Heap(), max_context, max_batch,
                             overrides_.view(), &diag, enable_mtp);
    if (init != models::InitStatus::kOk) {
      std::string msg = "unsupported architecture \"" +
                        std::string(arch.data, arch.size) + "\"";
      if (diag.missing_key.view().size > 0) {
        msg += " (missing key: " + Text(diag.missing_key.view()) + ")";
      } else if (diag.unrecognized_count > 0) {
        msg += " (unrecognized tensors: ";
        for (uint32_t i = 0; i < diag.unrecognized_count; ++i) {
          if (i > 0) msg += ", ";
          msg += Text(diag.unrecognized[i].view());
        }
        msg += ")";
      } else {
        msg += " (graph_model init status " + std::to_string(int(init)) + ")";
      }
      return msg;
    }
  }
  if (init != models::InitStatus::kOk) {
    return "model init failed (" + std::to_string(int(init)) + ")";
  }
  if (!tokenizer_loaded && !tokenizer_.Load(file_)) return "missing tokenizer";
  models::Name key;
  key.Add(arch).Add(".embedding_length"_str);
  double hidden = 0;
  if (models::Number(file_, key.view(), &hidden)) hidden_ = int64_t(hidden);
  return "";
}

}  // namespace odana::engine
