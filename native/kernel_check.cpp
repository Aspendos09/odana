// odana_kernel_check: runs one backend operation on weights from a GGUF file,
// so tests can check a kernel on the real GPU without a model (ARCHITECTURE
// 5.3.8).
//
// Usage: odana_kernel_check W.gguf X.bin N Y.bin [--vulkan] [--fast]
//                           [--embed | --moe]
//   W.gguf  weights by name (cols = ne[0], rows = the other dims multiplied)
//   X.bin   N x cols float32 input rows, row-major (little-endian)
//   Y.bin   written, float32:
//     default  Linear of tensor "w": N x rows, Y[t] = W . X[t]
//     --embed  Embed of tensor "w": rows 0 .. N - 1 of W (N x cols; X unused)
//     --moe    MoeFfn (no input norm) of "router" (F32, experts rows),
//              optional "probs_b" (F32 [experts]), "gate_up" (experts x 2 ff
//              rows), optional "gate_up_s" (F32 [experts]), "down" (experts x
//              dim rows, ff cols), optional "down_s"; N x dim. Fixed shape
//              constants: kMoeUsed experts per token, kMoeWeightsScale,
//              kSituBeta, kSituLinearBeta (Inkling 2 Mini's values).
// Without --vulkan the CPU backend runs; with it the Vulkan device that
// ODANA_VK_DEVICE selects (the real GPU by default). Prints "ok on DEVICE", or
// an error and exits 1 (e.g. "Vulkan: unsupported ggml tensor type ..." for a
// type the backend does not have yet).
// Leaves to others: the expected values (the Python tests compute them).
//
// Extending: a new checked operation is a Run<Op> function and a flag here.

#include <cstdio>
#include <cstring>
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
using odana::Str;
using odana::operator""_str;
namespace backend = odana::backend;
namespace gguf = odana::gguf;

// Inkling 2 Mini's MoE constants (RESEARCH 13): 8 of the experts, weights
// normalized then x8, situ softcaps 4 (gate) and 25 (up).
constexpr int64_t kMoeUsed = 8;
constexpr float kMoeWeightsScale = 8.0f;
constexpr float kSituBeta = 4.0f;
constexpr float kSituLinearBeta = 25.0f;

enum class Op { kLinear, kEmbed, kMoe };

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

/// The weight called name, or an empty Weight (rows 0) when absent.
backend::Weight Optional(const gguf::File& file, Str name) {
  bool found = true;
  const backend::Weight w = odana::models::FindWeight(file, name, found);
  return found ? w : backend::Weight{};
}

/// Rows 0 .. n - 1 of `t` (cols floats each) read back from the backend.
std::vector<float> ReadRows(backend::Backend& be, backend::Tensor t,
                            int64_t n) {
  std::vector<float> y(size_t(n * t.cols));
  for (int64_t r = 0; r < n; ++r) {
    be.Read(t, r, {y.data() + r * t.cols, uint64_t(t.cols)});
  }
  return y;
}

/// x (n rows of cols floats) uploaded to a new backend tensor.
backend::Tensor UploadRows(backend::Backend& be, const std::vector<float>& x,
                           int64_t n, int64_t cols) {
  const backend::Tensor t = be.Allocate(n, cols);
  be.Upload(t, {const_cast<float*>(x.data()), uint64_t(n * cols)});
  return t;
}

/// Rows 0 .. n - 1 of w through the backend's Embed.
std::vector<float> RunEmbed(backend::Backend& be, const backend::Weight& w,
                            int64_t n) {
  std::vector<int32_t> tokens(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) tokens[size_t(i)] = int32_t(i);
  const backend::Tensor out = be.Allocate(n, w.cols);
  be.Embed(w, {tokens.data(), uint64_t(n)}, out);
  return ReadRows(be, out, n);
}

/// y = W x for n rows.
std::vector<float> RunLinear(backend::Backend& be, const backend::Weight& w,
                             const std::vector<float>& x, int64_t n) {
  const backend::Tensor xt = UploadRows(be, x, n, w.cols);
  const backend::Tensor yt = be.Allocate(n, w.rows);
  be.Linear(w, {xt, 0}, n, backend::Norm::None(), backend::Output::kOverwrite,
            {yt, 0});
  return ReadRows(be, yt, n);
}

/// MoeFfn of the named MoE tensors (see the usage comment) for n rows.
std::vector<float> RunMoe(backend::Backend& be, const gguf::File& file,
                          const std::vector<float>& x, int64_t n) {
  const backend::Weight router = Optional(file, "router"_str);
  const backend::Weight down = Optional(file, "down"_str);
  const backend::MoeShape shape{router.rows, kMoeUsed,         down.cols,
                                kMoeWeightsScale, kSituBeta, kSituLinearBeta};
  const int64_t dim = router.cols;
  const backend::Tensor xt = UploadRows(be, x, n, dim);
  const backend::Tensor yt = be.Allocate(n, dim);
  be.MoeFfn(xt, n, backend::Norm::None(), router, Optional(file, "probs_b"_str),
            Optional(file, "gate_up"_str), Optional(file, "gate_up_s"_str), down,
            Optional(file, "down_s"_str), shape, backend::Output::kOverwrite,
            {yt, 0});
  return ReadRows(be, yt, n);
}

/// Runs the chosen operation on a backend.
std::vector<float> Run(backend::Backend& be, Op op, const gguf::File& file,
                       const std::vector<float>& x, int64_t n) {
  bool found = true;
  const backend::Weight w = odana::models::FindWeight(file, "w"_str, found);
  switch (op) {
    case Op::kEmbed:
      return RunEmbed(be, w, n);
    case Op::kMoe:
      return RunMoe(be, file, x, n);
    case Op::kLinear:
      break;
  }
  return RunLinear(be, w, x, n);
}

/// Input columns of the chosen operation.
int64_t InputCols(Op op, const gguf::File& file) {
  return Optional(file, op == Op::kMoe ? "router"_str : "w"_str).cols;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    return Fail(
        "usage: odana_kernel_check W.gguf X.bin N Y.bin [--vulkan] [--fast] "
        "[--embed | --moe]");
  }
  bool use_vulkan = false, fast = false;
  Op op = Op::kLinear;
  for (int i = 5; i < argc; ++i) {
    if (std::strcmp(argv[i], "--embed") == 0) op = Op::kEmbed;
    if (std::strcmp(argv[i], "--moe") == 0) op = Op::kMoe;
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
  const int64_t cols = InputCols(op, file);
  if (cols == 0) return Fail("missing weight tensor");

  const int64_t n = std::atoll(argv[3]);
  const std::vector<uint8_t> x_bytes = ReadFile(argv[2]);
  if (n <= 0 || (op != Op::kEmbed && int64_t(x_bytes.size()) != n * cols * 4)) {
    return Fail("X.bin must hold N x cols float32");
  }
  std::vector<float> x(size_t(n * cols));
  if (op != Op::kEmbed) std::memcpy(x.data(), x_bytes.data(), x_bytes.size());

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
    y = Run(vk, op, file, x, n);
    device = vk.device_name();
#else
    return Fail("built without Vulkan");
#endif
  } else {
    static backend::CpuBackend cpu;
    cpu.Attach(file, tensor_data, odana::Heap());
    y = Run(cpu, op, file, x, n);
  }
  FILE* out = std::fopen(argv[4], "wb");
  if (out == nullptr) return Fail("cannot write Y.bin");
  std::fwrite(y.data(), sizeof(float), y.size(), out);
  std::fclose(out);
  std::printf("ok on %s\n", device.c_str());
  return 0;
}
