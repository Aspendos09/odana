// GPT-2 style byte-level BPE tokenizer read from GGUF (tokenizer.ggml.*),
// supporting Qwen2/Qwen3 (tokenizer.ggml.pre = "qwen2") and Inkling 2 / GPT-4o
// (tokenizer.ggml.pre = "inkling2" / "gpt-4o" / "o200k" -> o200k_base rules
// and ignore_merges).
//
// Encode(text) -> token ids: special tokens (types CONTROL and USER_DEFINED)
// are matched whole; the rest is split by the selected pre-tokenizer using
// Unicode categories (unicode_cat.h), each piece is mapped to GPT-2 byte
// symbols, matched whole when ignore_merges is active, or merged by merge rank.
// Decode(id) -> the token's bytes.
// Leaves to others: GGUF parsing (core/gguf), Unicode tables (unicode_cat.h),
// SentencePiece (Gemma, not implemented here).
//
// Extending: other pre-tokenizers add a PreTokenizer enum value and a
// MatchLength helper chosen by tokenizer.ggml.pre in Tokenizer::Load.

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gguf/gguf.h"

namespace odana::engine {

/// Pre-tokenizer regex family selected from GGUF tokenizer.ggml.pre.
enum class PreTokenizer : uint8_t {
  kQwen2 = 0,
  kGpt4o = 1,
};

/// Returns the byte end offsets of pre-tokenizer pieces covering text.
std::vector<size_t> Pretokenize(PreTokenizer pre, std::string_view text);

class Tokenizer {
 public:
  /// Reads vocabulary, token types, pre-tokenizer, ignore_merges, and merges;
  /// false if required keys are missing.
  bool Load(const gguf::File& file);
  /// Reads HuggingFace tokenizer.json (and optional tokenizer_config.json for
  /// eos_token); false if JSON is malformed or missing model.vocab/merges.
  bool LoadHfJson(std::string_view tokenizer_json,
                  std::string_view tokenizer_config_json = {});
  std::vector<int32_t> Encode(std::string_view text) const;
  std::string Decode(int32_t id) const;
  int32_t eos() const { return eos_; }
  PreTokenizer pre_tokenizer() const { return pre_; }
  bool ignore_merges() const { return ignore_merges_; }

 private:
  void EncodePiece(std::string_view piece, std::vector<int32_t>& out) const;
  void EncodeText(std::string_view text, std::vector<int32_t>& out) const;

  std::vector<std::string> tokens_;
  std::vector<uint8_t> special_;
  std::unordered_map<std::string, int32_t> ids_;
  std::unordered_map<std::string, int32_t> merge_rank_;
  std::vector<int32_t> specials_;  // special token ids, longest text first
  std::array<bool, 256> special_first_{};     // first byte of any special token
  std::array<std::string, 256> byte_symbol_;  // GPT-2 byte -> UTF-8 symbol
  std::unordered_map<std::string, uint8_t> symbol_byte_;
  PreTokenizer pre_ = PreTokenizer::kQwen2;
  bool ignore_merges_ = false;
  int32_t eos_ = -1;
};

}  // namespace odana::engine
