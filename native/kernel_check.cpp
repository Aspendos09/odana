// odana_kernel_check: runs one backend Linear on a weight from a GGUF file, so
// tests can check a kernel on the real GPU without a model (ARCHITECTURE 5.3.8).
//
// Usage: odana_kernel_check W.gguf X.bin N Y.bin [--vulkan] [--fast]
//   W.gguf  a GGUF holding a tensor named "w" (cols = ne[0], rows = ne[1]) in
//           any ggml type; other tensors are ignored but must load
//   X.bin   N x cols float32, row-major (little-endian)
//   Y.bin   written: N x rows float32, Y[t] = W . X[t]
// Without --vulkan the CPU backend runs; with it the Vulkan device that
// ODANA_VK_DEVICE selects (the real GPU by default). Prints "ok on DEVICE" or
// an error
// (exit 1), e.g. "Vulkan: unsupported ggml tensor type ..." for a type the
// backend does not have yet.
// Leaves to others: the expected values (the Python test computes them).
//
// Extending: a new checked operation (MoE matvec) is another tensor name and
// a --op switch here.

#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "backend/cpu_backend.h"
#include "base/heap.h"
#include "gguf/gguf.h"
#include "models/gguf_lookup.h"
#ifdef ODANA_WITH_VULKAN
#include "vulkan/vk_backend.h"
#endif

namespace {

using odana::Bytes;
using odana::Span;
using odana::operator""_str;
namespace backend = odana::backend;
namespace gguf = odana::gguf;

/// The whole file; empty when it cannot be read.
std::vector<uint8_t> ReadFile(const char* path) {
  std::vector<uint8_t> data;
  FILE* f = std::fopen(path, "rb");
  if (f == nullptr) return data;
  std::fseek(f, 0, SEEK_END);
  const long size = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (size > 0) {
    data.resize(size_t(size));
    if (std::fread(data.data(), 1, data.size(), f) != data.size()) data.clear();
  }
  std::fclose(f);
  return data;
}

int Fail(const std::string& message) {
  std::fprintf(stderr, "%s\n", message.c_str());
  return 1;
}

/// Uploads X, runs y = W x for n rows on the backend, reads Y back.
std::vector<float> RunLinear(backend::Backend& be, const backend::Weight& w,
                             const std::vector<float>& x, int64_t n) {
  const backend::Tensor xt = be.Allocate(n, w.cols);
  const backend::Tensor yt = be.Allocate(n, w.rows);
  be.Upload(xt, {const_cast<float*>(x.data()), uint64_t(x.size())});
  be.Linear(w, {xt, 0}, n, backend::Norm::None(), backend::Output::kOverwrite,
            {yt, 0});
  std::vector<float> y(size_t(n * w.rows));
  for (int64_t t = 0; t < n; ++t) {
    be.Read(yt, t, {y.data() + t * w.rows, uint64_t(w.rows)});
  }
  return y;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    return Fail(
        "usage: odana_kernel_check W.gguf X.bin N Y.bin [--vulkan] [--fast]");
  }
  bool use_vulkan = false, fast = false;
  for (int i = 5; i < argc; ++i) {
    use_vulkan = use_vulkan || std::strcmp(argv[i], "--vulkan") == 0;
    fast = fast || std::strcmp(argv[i], "--fast") == 0;
  }
  const std::vector<uint8_t> file_bytes = ReadFile(argv[1]);
  if (file_bytes.empty()) return Fail("cannot read weight file");
  gguf::File file;
  const Bytes bytes{file_bytes.data(), uint64_t(file_bytes.size())};
  if (gguf::Parse(bytes, bytes.size, odana::Heap(), &file) !=
      gguf::Status::kOk) {
    return Fail("GGUF parse failed");
  }
  bool found = true;
  const backend::Weight w = odana::models::FindWeight(file, "w"_str, found);
  if (!found) return Fail("no tensor named w");

  const int64_t n = std::atoll(argv[3]);
  const std::vector<uint8_t> x_bytes = ReadFile(argv[2]);
  if (n <= 0 || int64_t(x_bytes.size()) != n * w.cols * 4) {
    return Fail("X.bin must hold N x cols float32");
  }
  std::vector<float> x(size_t(n * w.cols));
  std::memcpy(x.data(), x_bytes.data(), x_bytes.size());

  const Bytes tensor_data{bytes.data + file.data_offset,
                          bytes.size - file.data_offset};
  std::vector<float> y;
  std::string device = "cpu";
  if (use_vulkan) {
#ifdef ODANA_WITH_VULKAN
    static odana::vulkan::VkBackend vk;  // large: keep it off the stack
    if (std::string err = vk.Init(file, tensor_data, fast); !err.empty()) {
      return Fail("Vulkan: " + err);
    }
    y = RunLinear(vk, w, x, n);
    device = vk.device_name();
#else
    return Fail("built without Vulkan");
#endif
  } else {
    static backend::CpuBackend cpu;
    cpu.Attach(file, tensor_data, odana::Heap());
    y = RunLinear(cpu, w, x, n);
  }
  FILE* out = std::fopen(argv[4], "wb");
  if (out == nullptr) return Fail("cannot write Y.bin");
  std::fwrite(y.data(), sizeof(float), y.size(), out);
  std::fclose(out);
  std::printf("ok on %s\n", device.c_str());
  return 0;
}
