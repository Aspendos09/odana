// Native engine: memory-maps a GGUF file and runs core/models/qwen3 on the
// CPU reference backend (core/backend/cpu_backend), with the native tokenizer
// (docs/ARCHITECTURE.md 4.3-4.5).
//
// Engine::Load(path) -> "" on success, else the reason. Forward(tokens,
// first_position) runs a prompt or one decode step and returns the greedy
// next token; Logits() the last token's vocab floats. The mapping is released
// by the destructor (RAII).
//
// Extending: a faster CPU path is another backend::Backend; other
// architectures add a model member chosen by general.architecture.

#pragma once

#include <cstdint>
#include <span>
#include <string>

#include "backend/cpu_backend.h"
#include "engine/tokenizer.h"
#include "gguf/gguf.h"
#include "models/qwen3.h"

namespace odana::engine {

inline constexpr int32_t kMaxContext = 2048;  // KV cache positions
inline constexpr int32_t kMaxBatch = 64;      // prompt tokens per chunk

/// A read-only memory mapping of a whole file; unmapped on destruction.
class MappedFile {
 public:
  MappedFile() = default;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  ~MappedFile();
  /// Maps path; false when it cannot be opened or mapped.
  [[nodiscard]] bool Open(const char* path);
  [[nodiscard]] Bytes bytes() const { return bytes_; }

 private:
  Bytes bytes_;
};

class Engine {
 public:
  [[nodiscard]] std::string Load(const char* path);
  [[nodiscard]] int32_t Forward(std::span<const int32_t> tokens,
                                int32_t first_position) {
    return model_.Forward({tokens.data(), tokens.size()}, first_position);
  }
  [[nodiscard]] int32_t Step(int32_t token, int32_t position) {
    return model_.Step(token, position);
  }
  [[nodiscard]] std::span<const float> Logits() {
    const Span<const float> logits = model_.Logits();
    return {logits.data, logits.size};
  }
  [[nodiscard]] int64_t vocab() const { return model_.vocab(); }
  [[nodiscard]] const Tokenizer& tokenizer() const { return tokenizer_; }

 private:
  MappedFile map_;
  gguf::File file_;
  backend::CpuBackend backend_;
  models::Qwen3 model_;
  Tokenizer tokenizer_;
};

}  // namespace odana::engine
