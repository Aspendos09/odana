// Native engine: memory-maps a GGUF file and runs core/models/qwen3 on the
// CPU backend, with the native tokenizer (docs/ARCHITECTURE.md 4.3, 4.4).
//
// CpuBackend implements backend::Backend over the mapped file: Matvec
// dequantizes one row at a time (core/quants) and takes a float32 dot product;
// Row dequantizes one row; F32 points into the mapping. Single thread.
// Engine::Load(path) -> "" on success, else the reason; Step(token, position)
// -> greedy next token; Logits() -> vocab floats of the last step.
//
// Extending: a faster CPU path replaces CpuBackend::Matvec only; other
// architectures add a model member chosen by general.architecture.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "engine/tokenizer.h"
#include "gguf/gguf.h"
#include "models/qwen3.h"

namespace odana::engine {

inline constexpr int32_t kMaxContext = 2048;  // KV cache positions

class CpuBackend final : public backend::Backend {
 public:
  void Attach(const gguf::File* file) { file_ = file; }
  void Matvec(const backend::Weight& w, const float* x, float* y) override;
  void Row(const backend::Weight& w, int64_t row, float* out) override;
  const float* F32(const backend::Weight& w) override;

 private:
  const uint8_t* Data(const backend::Weight& w) const;
  const gguf::File* file_ = nullptr;
  std::vector<float> row_;
};

class Engine {
 public:
  std::string Load(const char* path);
  int32_t Step(int32_t token, int32_t position) {
    return model_.Step(token, position);
  }
  const float* Logits() const { return model_.Logits(); }
  int64_t vocab() const { return model_.vocab(); }
  const Tokenizer& tokenizer() const { return tokenizer_; }

 private:
  gguf::File file_;
  CpuBackend backend_;
  models::Qwen3 model_;
  Tokenizer tokenizer_;
};

}  // namespace odana::engine
