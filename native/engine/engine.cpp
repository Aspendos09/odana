// Native engine (see engine.h).

#include "engine/engine.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "quants/dequant.h"

namespace odana::engine {

const uint8_t* CpuBackend::Data(const backend::Weight& w) const {
  return file_->bytes.data + file_->data_offset +
         file_->tensors[w.index].offset;
}

void CpuBackend::Matvec(const backend::Weight& w, const float* x, float* y) {
  const int64_t row_bytes = quants::RowBytes(w.type, w.cols);
  const uint8_t* data = Data(w);
  row_.resize(size_t(w.cols));
  for (int64_t r = 0; r < w.rows; ++r) {
    quants::Dequantize(w.type, data + r * row_bytes, w.cols, row_.data());
    float sum = 0;
    for (int64_t c = 0; c < w.cols; ++c) sum += row_[c] * x[c];
    y[r] = sum;
  }
}

void CpuBackend::Row(const backend::Weight& w, int64_t row, float* out) {
  const int64_t row_bytes = quants::RowBytes(w.type, w.cols);
  quants::Dequantize(w.type, Data(w) + row * row_bytes, w.cols, out);
}

const float* CpuBackend::F32(const backend::Weight& w) {
  return reinterpret_cast<const float*>(Data(w));  // 32-byte aligned in GGUF
}

std::string Engine::Load(const char* path) {
  const int fd = open(path, O_RDONLY);
  if (fd < 0) return "cannot open model file";
  struct stat st {};
  fstat(fd, &st);
  void* map = mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (map == MAP_FAILED) return "mmap failed";
  const auto status =
      gguf::Parse({static_cast<const uint8_t*>(map), uint64_t(st.st_size)},
                  uint64_t(st.st_size), Heap(), &file_);
  if (status != gguf::Status::kOk) {
    return std::string("GGUF: ") + gguf::StatusName(status);
  }
  backend_.Attach(&file_);
  const auto init = model_.Init(file_, backend_, Heap(), kMaxContext);
  if (init != models::InitStatus::kOk) {
    return "model init failed (" + std::to_string(int(init)) + ")";
  }
  if (!tokenizer_.Load(file_)) return "missing tokenizer";
  return "";
}

}  // namespace odana::engine
