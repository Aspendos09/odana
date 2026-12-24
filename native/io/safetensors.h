// Zero-copy safetensors reader (single and multi-shard via
// model.safetensors.index.json or LoyalAI pack.json, ARCHITECTURE 16.11).
//
// Format: uint64 LE header_len + UTF-8 JSON header + raw aligned tensor bytes.
// Inputs: mapped shard bytes (must outlive the reader) or directory path.
// Outputs: TensorSource view over all shards + parsed metadata JSON objects.
// Leaves to others: HF->GGUF name/key translation (native/io/hf_mapping),
// codec decoding (core/quants/ternary).

#ifndef ODANA_NATIVE_IO_SAFETENSORS_H_
#define ODANA_NATIVE_IO_SAFETENSORS_H_

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "base/bytes.h"
#include "io/tensor_source.h"
#include "server/json.h"

namespace odana::io {

/// Maps a safetensors dtype string ("F32", "F16", "BF16", "U8", "I8", ...) to
/// a ggml type id (<1000) or Od Ana codec id (>=1000); UINT32_MAX if unknown.
uint32_t SafetensorsDtypeToCodec(std::string_view dtype);

struct SafetensorsEntry {
  std::string name;
  uint32_t codec_id = 0;
  int64_t dims[4] = {1, 1, 1, 1};  // ggml order: dims[0] = innermost (cols)
  uint32_t n_dims = 0;
  uint64_t offset = 0;  // relative to shard data_offset
  uint64_t nbytes = 0;
  uint32_t shard_index = 0;
};

struct SafetensorsShard {
  Bytes bytes{};
  uint64_t data_offset = 0;
};

class SafetensorsSource final : public TensorSource {
 public:
  /// Parses one in-memory safetensors shard and appends its tensors.
  /// Returns "" on success, else an error message.
  std::string AddShard(Bytes file_bytes, uint32_t shard_index);

  /// Loads config.json / pack.json metadata into the lookup maps.
  /// Returns "" on success, else an error message.
  std::string LoadConfigJson(std::string_view json_text);

  /// Sets a string metadata entry directly (used by HF->GGUF mapping).
  void SetString(std::string key, std::string value);
  void SetNumber(std::string key, double value);

  [[nodiscard]] uint64_t TensorCount() const override {
    return tensors_.size();
  }
  [[nodiscard]] bool TensorAt(uint64_t index, TensorMeta* out) const override;
  [[nodiscard]] bool FindTensor(Str name, TensorMeta* out) const override;
  [[nodiscard]] Bytes TensorBytes(uint64_t index) const override;
  [[nodiscard]] bool GetNumber(Str key, double* out) const override;
  [[nodiscard]] bool GetString(Str key, Str* out) const override;
  [[nodiscard]] bool GetArrayNumber(Str key, uint64_t idx,
                                    double* out) const override;

  [[nodiscard]] const std::vector<SafetensorsEntry>& entries() const {
    return tensors_;
  }
  [[nodiscard]] const std::vector<SafetensorsShard>& shards() const {
    return shards_;
  }
  [[nodiscard]] const std::vector<std::pair<std::string, std::string>>&
  strings() const {
    return strings_;
  }
  [[nodiscard]] const std::vector<std::pair<std::string, double>>& numbers()
      const {
    return numbers_;
  }
  [[nodiscard]] std::optional<server::json::Value> config_json() const {
    return config_;
  }

 private:
  std::vector<SafetensorsShard> shards_;
  std::vector<SafetensorsEntry> tensors_;
  std::vector<std::pair<std::string, std::string>> strings_;
  std::vector<std::pair<std::string, double>> numbers_;
  std::optional<server::json::Value> config_;
};

}  // namespace odana::io

#endif  // ODANA_NATIVE_IO_SAFETENSORS_H_
