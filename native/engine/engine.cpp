// Native engine (see engine.h).

#include "engine/engine.h"

#include <algorithm>
#include <cstdlib>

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
  bytes_ = {static_cast<const uint8_t*>(map), uint64_t(st.st_size)};
  return true;
#endif
}

std::string Engine::Load(const char* path, bool use_vulkan, bool fast_math) {
  if (!map_.Open(path)) return "cannot open or map model file";
  const Bytes bytes = map_.bytes();
  const auto status = gguf::Parse(bytes, bytes.size, Heap(), &file_);
  if (status != gguf::Status::kOk) {
    return std::string("GGUF: ") + gguf::StatusName(status);
  }
  const Bytes tensor_data{bytes.data + file_.data_offset,
                          bytes.size - file_.data_offset};
  backend::Backend* chosen = &cpu_backend_;
  int32_t max_batch = kMaxBatchCpu;
  int32_t max_context = kMaxContextCpu;
  if (use_vulkan) {
#ifdef ODANA_WITH_VULKAN
    vk_backend_.emplace();
    const std::string err = vk_backend_->Init(file_, tensor_data, fast_math);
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
  } else {
    (void)fast_math;
    cpu_backend_.Attach(file_, tensor_data, Heap());
    backend_info_ = "cpu";
  }
  if (const char* env = std::getenv("ODANA_MAX_CONTEXT")) {
    max_context = std::max(1, std::atoi(env));
  }
  const auto init = model_.Init(file_, *chosen, Heap(), max_context, max_batch);
  if (init != models::InitStatus::kOk) {
    return "model init failed (" + std::to_string(int(init)) + ")";
  }
  if (!tokenizer_.Load(file_)) return "missing tokenizer";
  return "";
}

}  // namespace odana::engine
