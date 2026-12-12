// Conversations on disk (ARCHITECTURE 4.7.4): lets a chat continue after the
// server process was stopped, and after it was pushed out of host memory.
//
// A stored chat is the state after its first n tokens: the token ids, the
// model's recurrent / sliding state (Engine::SaveState bytes) and the KV rows
// [0, n) (Engine::SaveKvRows bytes, in parts). Files in one folder:
//   <model key>-<chat id>.meta   header, part list, tokens, state
//   <model key>-<part id>.rows   the rows of one part
// Part files never change once written, so chats with a common start share
// them, and a longer turn of a chat adds only its new rows. A chat exists once
// its meta file was renamed into place; everything is checked by checksums
// when read, so a half-written or damaged file is a miss, never a wrong reply.
//
// Inputs: token ids, raw bytes from the engine. Units: rows = token positions,
// sizes in bytes. One thread, no exceptions; failures are false or a message.
// Leaves to others: what to save and when, and reading rows from the device
// (chat_api).
//
// Extending: change kMagic when the meaning of any stored byte changes (also
// the engine's state or row layout): older files are then deleted at Open.

#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace odana::server {

/// 64-bit checksum of bytes, continuing from seed. Detects accidental damage;
/// not a cryptographic hash.
[[nodiscard]] uint64_t HashBytes(std::span<const uint8_t> bytes, uint64_t seed);

/// Names the model and the stored formats: stored chats are used only by a
/// server with the same key. file: the GGUF (its start and evenly spread
/// samples are hashed); backend: Engine::backend_info (the device and
/// precision decide the cache format).
[[nodiscard]] uint64_t ModelKey(std::span<const uint8_t> file,
                                std::string_view backend, int64_t row_bytes,
                                int64_t state_bytes);

/// Rows [first, first + count) of a stored chat, in one file.
struct StoredPart {
  int64_t first = 0, count = 0;
  uint64_t file = 0;  // part id in the file name
  uint64_t bytes = 0;
  uint64_t checksum = 0;
};

struct StoredChat {
  uint64_t model = 0;
  uint64_t id = 0;
  std::vector<int32_t> tokens;
  std::vector<StoredPart> parts;  // consecutive, covering [0, tokens.size())
  uint64_t state_bytes = 0;
  uint64_t state_checksum = 0;
  std::filesystem::file_time_type last_used;  // the meta file's mtime
};

class ChatStore {
 public:
  using Time = std::filesystem::file_time_type;

  /// Reads the folder (created when missing): drops unreadable, expired and
  /// ownerless files. limit_bytes bounds all stored chats, every model's.
  /// "" or the reason it cannot be used.
  [[nodiscard]] std::string Open(const std::string& dir, uint64_t limit_bytes,
                                 uint64_t model, int64_t row_bytes);

  /// This model's longest chat whose tokens start prompt and end before its
  /// last token; null when there is none. Valid until the next non-const call.
  [[nodiscard]] const StoredChat* FindPrefix(
      const std::vector<int32_t>& prompt) const;
  /// Whether exactly these tokens are stored for this model.
  [[nodiscard]] bool Contains(const std::vector<int32_t>& tokens) const;

  /// Starts (or goes on with) saving the chat with these tokens and makes
  /// room for it among chats used before last_used. Returns the first row
  /// still to be written (tokens.size() = all there), or -1 when it does not
  /// fit the limit next to more recently used chats.
  [[nodiscard]] int64_t Begin(const std::vector<int32_t>& tokens,
                              uint64_t state_bytes, Time last_used);
  /// Writes the next count rows of the chat Begin named; false on an I/O
  /// error (e.g. a full disk).
  [[nodiscard]] bool Append(int64_t count, std::span<const uint8_t> rows);
  /// Publishes the chat once all its rows are written. Of its shorter turns
  /// the longest stays (the newest one may have been a background question
  /// that the chat does not go on from); the others are replaced. false on an
  /// I/O error.
  [[nodiscard]] bool Commit(std::span<const uint8_t> state, Time last_used);

  /// Reads and checks one part / the state; false when missing or damaged.
  [[nodiscard]] bool ReadRows(const StoredChat& chat, const StoredPart& part,
                              std::vector<uint8_t>* out) const;
  [[nodiscard]] bool ReadState(const StoredChat& chat,
                               std::vector<uint8_t>* out) const;
  /// Marks a chat as used now.
  void Touch(uint64_t id);
  /// Deletes a chat and the parts only it used.
  void Remove(uint64_t id);

  [[nodiscard]] size_t chats() const { return chats_.size(); }
  /// Bytes of all stored chats (shared parts counted once).
  [[nodiscard]] uint64_t TotalBytes() const;

 private:
  /// A chat being written: its parts so far cover [0, rows written).
  struct Pending {
    std::vector<int32_t> tokens;
    std::vector<StoredPart> parts;
  };
  [[nodiscard]] std::filesystem::path PathOf(uint64_t model, uint64_t id,
                                             const char* extension) const;
  /// Reads a meta file without its state; false when it is not a whole one.
  [[nodiscard]] static bool ReadMeta(const std::filesystem::path& path,
                                     StoredChat* out);
  /// Ids of the stored chats that saving tokens replaces (see Commit).
  [[nodiscard]] std::vector<uint64_t> ReplacedBy(
      const std::vector<int32_t>& tokens) const;
  /// Deletes those of parts (of model) that no chat and not pending_ uses.
  void Release(uint64_t model, const std::vector<StoredPart>& parts);
  /// Leading parts of parts whose rows hold tokens' first tokens, when from
  /// is what those parts were computed from.
  [[nodiscard]] static std::vector<StoredPart> Reusable(
      const std::vector<StoredPart>& parts, const std::vector<int32_t>& from,
      const std::vector<int32_t>& tokens);
  /// A new id, unique in the folder (time based).
  uint64_t NewId();

  std::filesystem::path dir_;
  uint64_t limit_bytes_ = 0;
  uint64_t model_ = 0;
  int64_t row_bytes_ = 0;
  std::vector<StoredChat> chats_;
  Pending pending_;
  uint64_t last_id_ = 0;
};

}  // namespace odana::server
