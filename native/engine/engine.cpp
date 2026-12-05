// Native engine (see engine.h).

#include "engine/engine.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace odana::engine {

MappedFile::~MappedFile() {
  if (bytes_.data != nullptr) {
    munmap(const_cast<uint8_t*>(bytes_.data), size_t(bytes_.size));
  }
}

bool MappedFile::Open(const char* path) {
  const int fd = open(path, O_RDONLY);
  if (fd < 0) return false;
  struct stat st {};
  const bool sized = fstat(fd, &st) == 0 && st.st_size > 0;
  void* map = sized ? mmap(nullptr, size_t(st.st_size), PROT_READ,
                           MAP_PRIVATE, fd, 0)
                    : MAP_FAILED;
  close(fd);
  if (map == MAP_FAILED) return false;
  bytes_ = {static_cast<const uint8_t*>(map), uint64_t(st.st_size)};
  return true;
}

std::string Engine::Load(const char* path) {
  if (!map_.Open(path)) return "cannot open or map model file";
  const Bytes bytes = map_.bytes();
  const auto status = gguf::Parse(bytes, bytes.size, Heap(), &file_);
  if (status != gguf::Status::kOk) {
    return std::string("GGUF: ") + gguf::StatusName(status);
  }
  backend_.Attach(file_,
                  {bytes.data + file_.data_offset, bytes.size - file_.data_offset},
                  Heap());
  const auto init = model_.Init(file_, backend_, Heap(), kMaxContext, kMaxBatch);
  if (init != models::InitStatus::kOk) {
    return "model init failed (" + std::to_string(int(init)) + ")";
  }
  if (!tokenizer_.Load(file_)) return "missing tokenizer";
  return "";
}

}  // namespace odana::engine
