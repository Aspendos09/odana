// Conversations on disk (see chat_store.h).

#include "base/bytes.h"
#include "server/chat_store.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <utility>

namespace odana::server {
namespace {

namespace fs = std::filesystem;

// First bytes of a meta file; the last two digits are the format version.
constexpr char kMagic[8] = {'O', 'D', 'C', 'H', 'A', 'T', '0', '1'};
// Chats not used for this long are deleted: the files hold what was said.
constexpr auto kMaxAge = std::chrono::hours(24 * 7);
// Ownerless part files may belong to another server that is saving right now;
// older ones are what a stopped save left behind.
constexpr auto kOrphanAge = std::chrono::hours(1);
// ModelKey samples: 64 x 256 KB = 16 MB, read in milliseconds and spread over
// the whole file, so another quantization or fine-tune differs in some.
constexpr size_t kSamples = 64;
constexpr size_t kSampleBytes = 256 * 1024;
// Largest counts accepted from a meta file (a damaged one must not make the
// server allocate by its numbers): 2^24 positions, 1 GB of state.
constexpr uint64_t kMaxTokens = uint64_t{1} << 24;
constexpr uint64_t kMaxStateBytes = uint64_t{1} << 30;

constexpr uint64_t kHashPrime = 0x9E3779B97F4A7C15ull;  // 2^64 / golden ratio

/// The fixed start of a meta file. Followed by the parts, the tokens (both
/// covered by head_checksum, as is this struct with that field 0) and the
/// state (state_checksum).
struct MetaHead {
  char magic[8];
  uint64_t model, tokens, parts, state_bytes, state_checksum, head_checksum;
};
static_assert(sizeof(MetaHead) == 56);
static_assert(sizeof(StoredPart) == 40);

template <class T>
std::span<const uint8_t> AsBytes(std::span<const T> items) {
  const auto raw = std::as_bytes(items);
  return {reinterpret_cast<const uint8_t*>(raw.data()), raw.size()};
}

template <class T>
std::span<const uint8_t> AsBytes(const T* data, size_t count) {
  return AsBytes(std::span<const T>(data, count));
}

uint64_t HeadChecksum(MetaHead head, std::span<const StoredPart> parts,
                      std::span<const int32_t> tokens) {
  head.head_checksum = 0;
  uint64_t h = HashBytes(AsBytes(std::span<const MetaHead>{&head, 1}), 0);
  h = HashBytes(AsBytes(parts), h);
  return HashBytes(AsBytes(tokens), h);
}

bool WriteAll(std::ofstream& out, std::span<const uint8_t> bytes) {
  out.write(reinterpret_cast<const char*>(bytes.data()),
            std::streamsize(bytes.size()));
  return bool(out);
}

bool ReadAll(std::ifstream& in, void* to, uint64_t bytes) {
  in.read(static_cast<char*>(to), std::streamsize(bytes));
  return uint64_t(in.gcount()) == bytes;
}

/// Splits "<16 hex>-<16 hex>.<extension>"; false for any other name (files
/// this store did not write are never touched).
bool ParseName(const std::string& name, uint64_t* model, uint64_t* id,
               std::string* extension) {
  constexpr size_t kHex = 16;
  if (name.size() < 2 * kHex + 3 || name[kHex] != '-' ||
      name[2 * kHex + 1] != '.') {
    return false;
  }
  const auto hex = [&](size_t at, uint64_t* out) {
    const char* end = name.data() + at + kHex;
    const auto r = std::from_chars(name.data() + at, end, *out, 16);
    return r.ec == std::errc() && r.ptr == end;
  };
  *extension = name.substr(2 * kHex + 1);
  return hex(0, model) && hex(kHex + 1, id) &&
         (*extension == ".meta" || *extension == ".rows" ||
          *extension == ".tmp");
}

bool StartsWith(const std::vector<int32_t>& tokens,
                const std::vector<int32_t>& start) {
  return start.size() <= tokens.size() &&
         std::equal(start.begin(), start.end(), tokens.begin());
}

/// Size of a meta file.
uint64_t MetaBytes(size_t tokens, size_t parts, uint64_t state_bytes) {
  return sizeof(MetaHead) + parts * sizeof(StoredPart) +
         tokens * sizeof(int32_t) + state_bytes;
}

void Delete(const fs::path& path) {
  std::error_code ignored;  // already gone, or in use: nothing else to do
  fs::remove(path, ignored);
}

}  // namespace

uint64_t HashBytes(std::span<const uint8_t> bytes, uint64_t seed) {
  // Each step is a bijection of h, so one changed word always changes the
  // result. The length is mixed in for the zero-padded tail.
  uint64_t h = (seed ^ bytes.size()) * kHashPrime;
  const auto mix = [&h](uint64_t word) {
    h = (h ^ word) * kHashPrime;
    h ^= h >> 32;
  };
  size_t i = 0;
  for (; i + 8 <= bytes.size(); i += 8) {
    uint64_t word;
    std::memcpy(&word, bytes.data() + i, 8);
    mix(word);
  }
  if (i < bytes.size()) {
    uint64_t word = 0;
    std::memcpy(&word, bytes.data() + i, bytes.size() - i);
    mix(word);
  }
  return h;
}

uint64_t ModelKey(std::span<const uint8_t> file, std::string_view backend,
                  int64_t row_bytes, int64_t state_bytes) {
  uint64_t h = HashBytes(AsBytes(kMagic, sizeof(kMagic)), file.size());
  if (file.size() <= kSamples * kSampleBytes) {
    h = HashBytes(file, h);
  } else {
    const size_t step = (file.size() - kSampleBytes) / (kSamples - 1);
    for (size_t i = 0; i < kSamples; ++i) {
      h = HashBytes(file.subspan(i * step, kSampleBytes), h);
    }
  }
  h = HashBytes(AsBytes(backend.data(), backend.size()), h);
  const int64_t sizes[] = {row_bytes, state_bytes};
  return HashBytes(AsBytes(sizes, 2), h);
}

fs::path ChatStore::PathOf(uint64_t model, uint64_t id,
                           const char* extension) const {
  char name[64];
  std::snprintf(name, sizeof(name), "%016llx-%016llx%s",
                static_cast<unsigned long long>(model),
                static_cast<unsigned long long>(id), extension);
  return dir_ / name;
}

uint64_t ChatStore::NewId() {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  const uint64_t us = uint64_t(
      std::chrono::duration_cast<std::chrono::microseconds>(now).count());
  last_id_ = std::max(last_id_ + 1, us);
  return last_id_;
}

bool ChatStore::ReadMeta(const fs::path& path, StoredChat* out) {
  std::ifstream in(path, std::ios::binary);
  MetaHead head;
  if (!in || !ReadAll(in, &head, sizeof(head)) ||
      std::memcmp(head.magic, kMagic, sizeof(kMagic)) != 0 ||
      head.tokens == 0 || head.tokens > kMaxTokens ||
      head.parts > head.tokens || head.state_bytes > kMaxStateBytes) {
    return false;
  }
  std::error_code ec;
  if (fs::file_size(path, ec) !=
          MetaBytes(head.tokens, head.parts, head.state_bytes) ||
      ec) {
    return false;
  }
  out->parts.resize(head.parts);
  out->tokens.resize(head.tokens);
  if (!ReadAll(in, out->parts.data(), head.parts * sizeof(StoredPart)) ||
      !ReadAll(in, out->tokens.data(), head.tokens * sizeof(int32_t)) ||
      HeadChecksum(head, out->parts, out->tokens) != head.head_checksum) {
    return false;
  }
  out->model = head.model;
  out->state_bytes = head.state_bytes;
  out->state_checksum = head.state_checksum;
  return true;
}

std::string ChatStore::Open(const std::string& dir, uint64_t limit_bytes,
                            uint64_t model, int64_t row_bytes) {
  dir_ = fs::path(dir);
  limit_bytes_ = limit_bytes;
  model_ = model;
  row_bytes_ = row_bytes;
  std::error_code ec;
  if (fs::create_directories(dir_, ec)) {
    // A new folder: only this user may read what was said (no effect on
    // Windows, where the folder inherits the user profile's or drive's rules).
    std::error_code ignored;
    fs::permissions(dir_, fs::perms::owner_all, ignored);
  }
  if (!fs::is_directory(dir_, ec)) return "cannot create " + dir;

  const Time now = Time::clock::now();
  std::vector<std::pair<fs::path, uint64_t>> rows;  // path, part id
  fs::directory_iterator it(dir_, ec), end;
  if (ec) return "cannot read " + dir;
  for (; it != end; it.increment(ec)) {
    if (ec) return "cannot read " + dir;
    const fs::path path = it->path();
    uint64_t file_model = 0, id = 0;
    std::string extension;
    if (!ParseName(path.filename().string(), &file_model, &id, &extension)) {
      continue;
    }
    const Time modified = fs::last_write_time(path, ec);
    if (ec) continue;
    if (extension == ".rows") {
      if (now - modified > kOrphanAge) rows.emplace_back(path, id);
    } else if (extension == ".tmp") {
      if (now - modified > kOrphanAge) Delete(path);
    } else {
      StoredChat chat;
      if (now - modified > kMaxAge || !ReadMeta(path, &chat) ||
          chat.model != file_model) {
        Delete(path);
        continue;
      }
      chat.id = id;
      chat.last_used = modified;
      chats_.push_back(std::move(chat));
    }
  }
  std::set<uint64_t> used;
  for (const StoredChat& chat : chats_) {
    for (const StoredPart& p : chat.parts) used.insert(p.file);
  }
  for (const auto& [path, id] : rows) {
    if (!used.contains(id)) Delete(path);
  }
  return "";
}

uint64_t ChatStore::TotalBytes() const {
  uint64_t total = 0;
  std::set<uint64_t> seen;
  for (const StoredChat& chat : chats_) {
    total += MetaBytes(chat.tokens.size(), chat.parts.size(), chat.state_bytes);
    for (const StoredPart& p : chat.parts) {
      if (seen.insert(p.file).second) total += p.bytes;
    }
  }
  return total;
}

const StoredChat* ChatStore::FindPrefix(
    const std::vector<int32_t>& prompt) const {
  const StoredChat* best = nullptr;
  for (const StoredChat& chat : chats_) {
    if (chat.model == model_ && chat.tokens.size() < prompt.size() &&
        (best == nullptr || chat.tokens.size() > best->tokens.size()) &&
        StartsWith(prompt, chat.tokens)) {
      best = &chat;
    }
  }
  return best;
}

bool ChatStore::Contains(const std::vector<int32_t>& tokens) const {
  return std::ranges::any_of(chats_, [&](const StoredChat& chat) {
    return chat.model == model_ && chat.tokens == tokens;
  });
}

std::vector<uint64_t> ChatStore::ReplacedBy(
    const std::vector<int32_t>& tokens) const {
  std::vector<const StoredChat*> turns;
  for (const StoredChat& chat : chats_) {
    if (chat.model == model_ && StartsWith(tokens, chat.tokens)) {
      turns.push_back(&chat);
    }
  }
  std::vector<uint64_t> ids;
  if (turns.empty()) return ids;
  const StoredChat* kept = *std::ranges::max_element(
      turns, {}, [](const StoredChat* chat) { return chat->tokens.size(); });
  for (const StoredChat* chat : turns) {
    if (chat != kept) ids.push_back(chat->id);
  }
  return ids;
}

void ChatStore::Release(uint64_t model, const std::vector<StoredPart>& parts) {
  const auto holds = [](const std::vector<StoredPart>& list, uint64_t file) {
    return std::ranges::any_of(
        list, [&](const StoredPart& p) { return p.file == file; });
  };
  for (const StoredPart& part : parts) {
    if (model == model_ && holds(pending_.parts, part.file)) continue;
    if (std::ranges::any_of(chats_, [&](const StoredChat& chat) {
          return holds(chat.parts, part.file);
        })) {
      continue;
    }
    Delete(PathOf(model, part.file, ".rows"));
  }
}

std::vector<StoredPart> ChatStore::Reusable(
    const std::vector<StoredPart>& parts, const std::vector<int32_t>& from,
    const std::vector<int32_t>& tokens) {
  const size_t limit = std::min(from.size(), tokens.size());
  const auto shared =
      std::mismatch(from.begin(), from.begin() + ptrdiff_t(limit),
                    tokens.begin())
          .first -
      from.begin();
  std::vector<StoredPart> out;
  for (const StoredPart& p : parts) {
    if (p.first + p.count > shared) break;
    out.push_back(p);
  }
  return out;
}

int64_t ChatStore::Begin(const std::vector<int32_t>& tokens,
                         uint64_t state_bytes, Time last_used) {
  const auto written = [&] {
    return pending_.parts.empty()
               ? int64_t{0}
               : pending_.parts.back().first + pending_.parts.back().count;
  };
  if (pending_.tokens == tokens) return written();

  // Refuse first: what it needs must fit beside the chats used since.
  const uint64_t need = tokens.size() * uint64_t(row_bytes_) +
                        MetaBytes(tokens.size(), 0, state_bytes);
  const std::vector<uint64_t> replaced = ReplacedBy(tokens);
  const auto is_replaced = [&](const StoredChat& chat) {
    return std::ranges::find(replaced, chat.id) != replaced.end();
  };
  uint64_t newer = 0;
  std::set<uint64_t> counted;  // parts; those this chat shares are in need
  for (const StoredChat& chat : chats_) {
    if (chat.last_used < last_used || is_replaced(chat)) continue;
    newer += chat.state_bytes;
    if (chat.model == model_) {
      for (const StoredPart& p : Reusable(chat.parts, chat.tokens, tokens)) {
        counted.insert(p.file);
      }
    }
    for (const StoredPart& p : chat.parts) {
      if (counted.insert(p.file).second) newer += p.bytes;
    }
  }
  if (newer + need > limit_bytes_) return -1;

  // Keep the longest run of parts already on disk: an interrupted save's or
  // those of a chat with the same start.
  std::vector<StoredPart> best =
      Reusable(pending_.parts, pending_.tokens, tokens);
  for (const StoredChat& chat : chats_) {
    if (chat.model != model_) continue;
    std::vector<StoredPart> parts = Reusable(chat.parts, chat.tokens, tokens);
    const auto rows = [](const std::vector<StoredPart>& list) {
      return list.empty() ? int64_t{0} : list.back().first + list.back().count;
    };
    if (rows(parts) > rows(best)) best = std::move(parts);
  }
  const std::vector<StoredPart> old = std::move(pending_.parts);
  pending_.tokens = tokens;
  pending_.parts = std::move(best);
  Release(model_, old);

  // Make room: least recently used first, except the turns this chat replaces
  // (Commit drops those). Reused rows are part of TotalBytes already.
  uint64_t reused = 0;
  for (const StoredPart& p : pending_.parts) reused += p.bytes;
  while (TotalBytes() + need - reused > limit_bytes_) {
    const StoredChat* oldest = nullptr;
    for (const StoredChat& chat : chats_) {
      if (is_replaced(chat) || chat.last_used >= last_used) continue;
      if (oldest == nullptr || chat.last_used < oldest->last_used) {
        oldest = &chat;
      }
    }
    if (oldest == nullptr) break;
    Remove(oldest->id);
  }
  return written();
}

bool ChatStore::Append(int64_t count, std::span<const uint8_t> rows) {
  StoredPart part;
  part.first = pending_.parts.empty()
                   ? 0
                   : pending_.parts.back().first + pending_.parts.back().count;
  part.count = count;
  part.file = NewId();
  part.bytes = rows.size();
  part.checksum = HashBytes(rows, 0);
  const fs::path path = PathOf(model_, part.file, ".rows");
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  const bool written = out && WriteAll(out, rows);
  out.close();
  if (!written || !out) {
    Delete(path);
    return false;
  }
  pending_.parts.push_back(part);
  return true;
}

bool ChatStore::Commit(std::span<const uint8_t> state, Time last_used) {
  StoredChat chat;
  chat.model = model_;
  chat.tokens = pending_.tokens;
  chat.parts = pending_.parts;
  chat.state_bytes = state.size();
  chat.state_checksum = HashBytes(state, 0);
  chat.last_used = last_used;
  // The first replaced turn's file is overwritten, the others are deleted.
  const std::vector<uint64_t> replaced = ReplacedBy(chat.tokens);
  chat.id = replaced.empty() ? NewId() : replaced.front();

  MetaHead head{};
  std::memcpy(head.magic, kMagic, sizeof(kMagic));
  head.model = model_;
  head.tokens = chat.tokens.size();
  head.parts = chat.parts.size();
  head.state_bytes = chat.state_bytes;
  head.state_checksum = chat.state_checksum;
  head.head_checksum = HeadChecksum(head, chat.parts, chat.tokens);
  const fs::path tmp = PathOf(model_, chat.id, ".tmp");
  const fs::path path = PathOf(model_, chat.id, ".meta");
  std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
  const bool written =
      out && WriteAll(out, AsBytes(&head, 1)) &&
      WriteAll(out, AsBytes(chat.parts.data(), chat.parts.size())) &&
      WriteAll(out, AsBytes(chat.tokens.data(), chat.tokens.size())) &&
      WriteAll(out, state);
  out.close();
  std::error_code ec;
  if (written && out) {
    fs::last_write_time(tmp, last_used, ec);
    fs::rename(tmp, path, ec);
  }
  if (!written || !out || ec) {
    Delete(tmp);
    return false;
  }
  for (size_t i = 1; i < replaced.size(); ++i) Remove(replaced[i]);
  std::vector<StoredPart> old_parts;
  if (!replaced.empty()) {
    const auto at = std::ranges::find(chats_, chat.id, &StoredChat::id);
    old_parts = std::move(at->parts);
    chats_.erase(at);
  }
  chats_.push_back(std::move(chat));
  pending_ = Pending{};
  Release(model_, old_parts);
  return true;
}

bool ChatStore::ReadRows(const StoredChat& chat, const StoredPart& part,
                         std::vector<uint8_t>* out) const {
  uint64_t expected = 0;
  if (part.count < 0 || row_bytes_ < 0 ||
      !CheckedMul(uint64_t(part.count), uint64_t(row_bytes_), &expected) ||
      part.bytes != expected) {
    return false;
  }
  std::ifstream in(PathOf(chat.model, part.file, ".rows"), std::ios::binary);
  if (!in) return false;
  out->resize(part.bytes);
  return ReadAll(in, out->data(), part.bytes) &&
         HashBytes(*out, 0) == part.checksum;
}

bool ChatStore::ReadState(const StoredChat& chat,
                          std::vector<uint8_t>* out) const {
  const std::filesystem::path meta_path = PathOf(chat.model, chat.id, ".meta");
  std::error_code ec;
  const uint64_t file_size = std::filesystem::file_size(meta_path, ec);
  const uint64_t off = MetaBytes(chat.tokens.size(), chat.parts.size(), 0);
  if (ec || off > file_size || chat.state_bytes > file_size - off) return false;
  std::ifstream in(meta_path, std::ios::binary);
  if (!in) return false;
  in.seekg(std::streamoff(off));
  out->resize(chat.state_bytes);
  return in && ReadAll(in, out->data(), chat.state_bytes) &&
         HashBytes(*out, 0) == chat.state_checksum;
}

void ChatStore::Touch(uint64_t id) {
  const auto at = std::ranges::find(chats_, id, &StoredChat::id);
  if (at == chats_.end()) return;
  at->last_used = Time::clock::now();
  std::error_code ignored;  // only the eviction order after a restart
  fs::last_write_time(PathOf(at->model, id, ".meta"), at->last_used, ignored);
}

void ChatStore::Remove(uint64_t id) {
  const auto at = std::ranges::find(chats_, id, &StoredChat::id);
  if (at == chats_.end()) return;
  const uint64_t model = at->model;
  const std::vector<StoredPart> parts = std::move(at->parts);
  chats_.erase(at);
  // The meta first: a chat without its rows must never be visible.
  Delete(PathOf(model, id, ".meta"));
  Release(model, parts);
}

}  // namespace odana::server
