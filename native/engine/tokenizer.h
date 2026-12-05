// GPT-2 style byte-level BPE tokenizer read from GGUF (tokenizer.ggml.*),
// as used by Qwen2/Qwen3 (tokenizer.ggml.pre = "qwen2").
//
// Encode(text) -> token ids: special tokens (types CONTROL and USER_DEFINED)
// are matched whole; the rest is split by an approximation of llama.cpp's
// qwen2 pre-tokenizer regex (ASCII rules exact; every non-ASCII UTF-8 byte
// counts as a letter), each piece is mapped to GPT-2 byte symbols and merged
// by merge rank. Decode(id) -> the token's bytes.
// Known gap: Unicode letter/number classes beyond ASCII (ARCHITECTURE 4.3).
//
// Extending: other pre-tokenizers are another Split function chosen by
// tokenizer.ggml.pre; SentencePiece (Gemma) is a separate class.

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gguf/gguf.h"

namespace odana::engine {

class Tokenizer {
 public:
  /// Reads vocabulary, token types and merges; false if missing.
  bool Load(const gguf::File& file);
  std::vector<int32_t> Encode(std::string_view text) const;
  std::string Decode(int32_t id) const;
  int32_t eos() const { return eos_; }

 private:
  void EncodePiece(std::string_view piece, std::vector<int32_t>& out) const;
  void EncodeText(std::string_view text, std::vector<int32_t>& out) const;

  std::vector<std::string> tokens_;
  std::vector<uint8_t> special_;
  std::unordered_map<std::string, int32_t> ids_;
  std::unordered_map<std::string, int32_t> merge_rank_;
  std::vector<int32_t> specials_;  // special token ids, longest text first
  std::array<std::string, 256> byte_symbol_;  // GPT-2 byte -> UTF-8 symbol
  std::unordered_map<std::string, uint8_t> symbol_byte_;
  int32_t eos_ = -1;
};

}  // namespace odana::engine
