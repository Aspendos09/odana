"""Wires native/server/chat_store into the engine and server (ARCHITECTURE 4.7.4).

Every replacement must match exactly once; nothing is written otherwise.
"""

from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/odana")
out: dict[str, str] = {}


def edit(name: str, pairs: list[tuple[str, str]]) -> None:
    text = out.get(name) or (ROOT / name).read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:80]!r}")
        text = text.replace(old, new)
    out[name] = text


# --- core: copy a row range out of host bytes ------------------------------
edit(
    "core/models/kv_rows.h",
    [
        (
            "/// Model::RestoreKvRows over the given caches.\n",
            "/// Model::SliceKvRows over the given caches: no device access, both sides\n"
            "/// are host bytes in the SaveKvRows layout.\n"
            "inline bool SliceKvRowsOf(const backend::Backend& b,\n"
            "                          Span<const backend::Tensor> caches,\n"
            "                          Span<const uint8_t> src, int64_t src_count,\n"
            "                          int64_t first, int64_t count, Span<uint8_t> dst) {\n"
            "  if (first + count > src_count ||\n"
            "      src.size != uint64_t(src_count * KvRowBytesOf(b, caches))) {\n"
            "    return false;\n"
            "  }\n"
            "  uint64_t tensor_at = 0;  // where this cache's rows start in src\n"
            "  return ForEachKvRange(\n"
            "      b, caches, first, count, dst.size,\n"
            "      [&](backend::Tensor t, uint64_t at, uint64_t off, uint64_t bytes) {\n"
            "        for (uint64_t i = 0; i < bytes; ++i) {\n"
            "          dst[off + i] = src[tensor_at + at + i];\n"
            "        }\n"
            "        tensor_at += uint64_t(src_count * KvTensorRowBytes(b, t));\n"
            "        return true;\n"
            "      });\n"
            "}\n\n"
            "/// Model::RestoreKvRows over the given caches.\n",
        )
    ],
)
edit(
    "core/models/model.h",
    [
        (
            "  /// Writes positions [first, first + count) back from `src` (SaveKvRows'\n",
            "  /// Copies rows [first, first + count) of `src`, which holds src_count rows\n"
            "  /// in SaveKvRows' layout, into `dst` in the same layout (host only).\n"
            "  [[nodiscard]] virtual bool SliceKvRows(Span<const uint8_t> src,\n"
            "                                         int64_t src_count, int64_t first,\n"
            "                                         int64_t count,\n"
            "                                         Span<uint8_t> dst) const {\n"
            "    (void)src_count;\n"
            "    (void)first;\n"
            "    return count == 0 && src.empty() && dst.empty();\n"
            "  }\n"
            "  /// Writes positions [first, first + count) back from `src` (SaveKvRows'\n",
        )
    ],
)
for cls, stem in (("Qwen35", "qwen35"), ("Inkling2", "inkling2")):
    edit(
        f"core/models/{stem}.h",
        [
            (
                "  [[nodiscard]] bool RestoreKvRows(int64_t first, int64_t count,\n"
                "                                   Span<const uint8_t> src) override;\n",
                "  [[nodiscard]] bool SliceKvRows(Span<const uint8_t> src, int64_t src_count,\n"
                "                                 int64_t first, int64_t count,\n"
                "                                 Span<uint8_t> dst) const override;\n"
                "  [[nodiscard]] bool RestoreKvRows(int64_t first, int64_t count,\n"
                "                                   Span<const uint8_t> src) override;\n",
            )
        ],
    )
    edit(
        f"core/models/{stem}.cpp",
        [
            (
                f"bool {cls}::RestoreKvRows(int64_t first, int64_t count,\n",
                f"bool {cls}::SliceKvRows(Span<const uint8_t> src, int64_t src_count,\n"
                "    int64_t first, int64_t count, Span<uint8_t> dst) const {\n"
                "  return SliceKvRowsOf(*backend_, kv_caches_, src, src_count, first, count,\n"
                "                       dst);\n"
                "}\n\n"
                f"bool {cls}::RestoreKvRows(int64_t first, int64_t count,\n",
            )
        ],
    )

# --- engine ----------------------------------------------------------------
edit(
    "native/engine/engine.h",
    [
        (
            "  [[nodiscard]] bool RestoreKvRows(int64_t first, int64_t count,\n",
            "  /// Model::SliceKvRows: a row range out of SaveKvRows bytes.\n"
            "  [[nodiscard]] bool SliceKvRows(std::span<const uint8_t> src,\n"
            "                                 int64_t src_count, int64_t first,\n"
            "                                 int64_t count,\n"
            "                                 std::span<uint8_t> dst) const {\n"
            "    return model_->SliceKvRows({src.data(), src.size()}, src_count, first,\n"
            "                               count, {dst.data(), dst.size()});\n"
            "  }\n"
            "  /// The mapped model file (to tell models apart, ARCHITECTURE 4.7.4).\n"
            "  [[nodiscard]] std::span<const uint8_t> file_bytes() const {\n"
            "    return {map_.bytes().data, map_.bytes().size};\n"
            "  }\n"
            "  [[nodiscard]] bool RestoreKvRows(int64_t first, int64_t count,\n",
        )
    ],
)

# --- http: idle work between requests ---------------------------------------
edit(
    "native/server/http.h",
    [
        (
            "using Handler = std::function<void(const Request&, Responder&)>;\n",
            "using Handler = std::function<void(const Request&, Responder&)>;\n"
            "/// One short step of background work; false when none is left.\n"
            "using IdleWork = std::function<bool()>;\n",
        ),
        (
            "  /// Accepts connections forever, one at a time.\n"
            "  void Serve(const Handler& handler);\n",
            "  /// Accepts connections forever, one at a time. After a request, once no\n"
            "  /// connection came for kIdleDelayMs, runs idle step by step until it has\n"
            "  /// no more work or a connection waits.\n"
            "  void Serve(const Handler& handler, const IdleWork& idle = {});\n",
        ),
    ],
)
edit(
    "native/server/http.cpp",
    [
        (
            "constexpr int kListenBacklog = 16;\n",
            "constexpr int kListenBacklog = 16;\n"
            "// Quiet time before idle work: an agent's next request usually follows its\n"
            "// tool call within this, and then nothing needs to be interrupted.\n"
            "constexpr int kIdleDelayMs = 2000;\n",
        ),
        ("#include <netinet/in.h>\n", "#include <netinet/in.h>\n#include <poll.h>\n"),
        (
            "const char* Reason(int status) {\n",
            "/// Whether a connection is waiting on the listening socket s, waiting up to\n"
            "/// timeout_ms for one.\n"
            "bool ConnectionWaiting(intptr_t s, int timeout_ms) {\n"
            "#ifdef _WIN32\n"
            "  WSAPOLLFD entry{SockHandle(s), POLLIN, 0};\n"
            "  return WSAPoll(&entry, 1, timeout_ms) > 0;\n"
            "#else\n"
            "  pollfd entry{SockHandle(s), POLLIN, 0};\n"
            "  return poll(&entry, 1, timeout_ms) > 0;\n"
            "#endif\n"
            "}\n\n"
            "const char* Reason(int status) {\n",
        ),
        (
            "void Server::Serve(const Handler& handler) {\n  for (;;) {\n",
            "void Server::Serve(const Handler& handler, const IdleWork& idle) {\n"
            "  bool idle_pending = false;  // set by each request\n"
            "  for (;;) {\n"
            "    if (idle && idle_pending && !ConnectionWaiting(listener_, kIdleDelayMs)) {\n"
            "      while ((idle_pending = idle()) && !ConnectionWaiting(listener_, 0)) {\n"
            "      }\n"
            "    }\n",
        ),
        ("    SockClose(intptr_t(client));\n  }\n}\n", "    SockClose(intptr_t(client));\n    idle_pending = true;\n  }\n}\n"),
    ],
)

# --- metrics ---------------------------------------------------------------
edit(
    "native/server/metrics.h",
    [
        (
            '  const char* cache = "none";  // where prefill started: prefix, ckpt, none\n',
            '  const char* cache = "none";  // prefill start: prefix, ckpt, disk, none\n',
        ),
        (
            "  int64_t context_max = 0;       // positions the model can hold\n",
            "  int64_t disk_chats = 0;        // conversations stored on disk\n"
            "  int64_t disk_bytes = 0;        // their files\n"
            "  int64_t context_max = 0;       // positions the model can hold\n",
        ),
        ("  void RecordResume() { ++resumes_; }\n", "  void RecordResume() { ++resumes_; }\n  void RecordDiskLoad() { ++disk_loads_; }\n"),
        ("  int64_t loops_ = 0, parks_ = 0, resumes_ = 0;\n", "  int64_t loops_ = 0, parks_ = 0, resumes_ = 0, disk_loads_ = 0;\n"),
    ],
)
edit(
    "native/server/metrics.cpp",
    [
        (
            '  Metric(&out, "odana_context_max", "gauge",\n',
            '  Metric(&out, "odana_disk_loads_total", "counter",\n'
            '         "Conversations continued from disk.", double(disk_loads_));\n'
            '  Metric(&out, "odana_disk_chats", "gauge",\n'
            '         "Conversations stored on disk.", double(g.disk_chats));\n'
            '  Metric(&out, "odana_disk_bytes", "gauge",\n'
            '         "Size of the conversations stored on disk.", double(g.disk_bytes));\n'
            '  Metric(&out, "odana_context_max", "gauge",\n',
        )
    ],
)

# --- chat api ---------------------------------------------------------------
edit(
    "native/server/chat_api.h",
    [
        ('#include "server/http.h"\n', '#include "server/chat_store.h"\n#include "server/http.h"\n'),
        (
            "  /// The sampling defaults in effect (for main.cpp to change one field).\n",
            "  /// Keeps conversations in folder dir, up to limit_bytes (--cache-disk,\n"
            "  /// ARCHITECTURE 4.7.4); \"\" or the reason it stays off.\n"
            "  std::string SetDiskCache(const std::string& dir, uint64_t limit_bytes);\n"
            "  /// One step (tens of ms) of saving conversations to disk, for the time\n"
            "  /// between requests; false when everything is saved.\n"
            "  bool IdleStep();\n"
            "  /// The sampling defaults in effect (for main.cpp to change one field).\n",
        ),
        (
            "    std::vector<Rows> rows;\n    Checkpoint checkpoint;\n",
            "    std::vector<Rows> rows;\n    Checkpoint checkpoint;\n"
            "    ChatStore::Time last_used;  // when its last request was processed\n",
        ),
        (
            "  /// Copies device rows [first, end) into a new part of parked.rows.\n",
            "  /// The longest history checkpoint of the current sequence; null if none.\n"
            "  [[nodiscard]] const Checkpoint* CurrentCheckpoint() const;\n"
            "  enum class SaveResult { kNothing, kMore };\n"
            "  /// One step of storing a checkpoint's sequence on disk: up to\n"
            "  /// kDiskChunkRows rows, or the final commit. parked: where its rows are,\n"
            "  /// null = the device. kNothing: stored already, not storable, or the disk\n"
            "  /// cache is off.\n"
            "  SaveResult SaveStep(const Checkpoint& checkpoint, const Parked* parked,\n"
            "                      ChatStore::Time last_used);\n"
            "  /// Stores a parked sequence that is about to be dropped.\n"
            "  void SaveParked(const Parked& parked);\n"
            "  /// Continues prompt from disk when a stored chat reaches at least\n"
            "  /// kMinParkTokens past start (what memory offers). Returns the new start;\n"
            "  /// 0 with consumed_ cleared when a file turned out damaged.\n"
            "  size_t LoadFromDisk(const std::vector<int32_t>& prompt, size_t start);\n"
            "  /// Adds cp to rolling_cps_ unless one with its tokens exists; drops the\n"
            "  /// oldest beyond kMaxRollingCheckpoints.\n"
            "  void KeepCheckpoint(Checkpoint cp);\n"
            "  /// Copies device rows [first, end) into a new part of parked.rows.\n",
        ),
        (
            "  size_t park_limit_bytes_ = size_t{4096} << 20;  // SetParkLimit\n",
            "  size_t park_limit_bytes_ = size_t{4096} << 20;  // SetParkLimit\n"
            "  std::optional<ChatStore> store_;  // SetDiskCache; empty = off\n"
            "  bool store_writable_ = true;      // false after a write error\n"
            "  ChatStore::Time consumed_at_;     // when consumed_ was last extended\n",
        ),
        ('    const char* cache = "none";  // prefix, ckpt, none\n', '    const char* cache = "none";  // prefix, ckpt, disk, none\n'),
    ],
)
header = out["native/server/chat_api.h"]
if "#include <optional>" not in header:
    edit("native/server/chat_api.h", [("#include <map>\n", "#include <map>\n#include <optional>\n")])

edit(
    "native/server/chat_api.cpp",
    [
        (
            "constexpr size_t kMaxParked = 4;\n",
            "constexpr size_t kMaxParked = 4;\n"
            "// Rows written to disk per step (ARCHITECTURE 4.7.4): ~18 MB, some tens of\n"
            "// ms, the longest a new request waits for an idle save.\n"
            "constexpr int64_t kDiskChunkRows = 1024;\n",
        ),
        (
            "  g.context_max = max_context_;\n",
            "  g.context_max = max_context_;\n"
            "  if (store_) {\n"
            "    g.disk_chats = int64_t(store_->chats());\n"
            "    g.disk_bytes = int64_t(store_->TotalBytes());\n"
            "  }\n",
        ),
        (
            "  if (park_limit_bytes_ == 0) return;\n"
            "  Parked parked;\n"
            "  parked.tokens = consumed_;\n"
            "  parked.lo = start;\n"
            "  // Its history checkpoint goes along: side requests may push it out of\n"
            "  // rolling_cps_ (kMaxRollingCheckpoints).\n"
            "  for (const Checkpoint& cp : rolling_cps_) {\n"
            "    if (cp.tokens.size() > parked.checkpoint.tokens.size() &&\n"
            "        cp.tokens.size() <= consumed_.size() &&\n"
            "        std::equal(cp.tokens.begin(), cp.tokens.end(), consumed_.begin())) {\n"
            "      parked.checkpoint = cp;\n"
            "    }\n"
            "  }\n",
            "  if (park_limit_bytes_ == 0 && !store_) return;\n"
            "  Parked parked;\n"
            "  parked.tokens = consumed_;\n"
            "  parked.lo = start;\n"
            "  parked.last_used = consumed_at_;\n"
            "  // Its history checkpoint goes along: side requests may push it out of\n"
            "  // rolling_cps_ (kMaxRollingCheckpoints).\n"
            "  if (const Checkpoint* cp = CurrentCheckpoint()) parked.checkpoint = *cp;\n",
        ),
        (
            "            Mb(parked_.front().Bytes()));\n    parked_.erase(parked_.begin());\n",
            "            Mb(parked_.front().Bytes()));\n"
            "    SaveParked(parked_.front());\n"
            "    parked_.erase(parked_.begin());\n",
        ),
        (
            "  consumed_ = std::move(resumed.tokens);\n"
            "  if (!resumed.checkpoint.tokens.empty() &&\n"
            "      std::ranges::find_if(rolling_cps_, [&](const Checkpoint& cp) {\n"
            "        return cp.tokens == resumed.checkpoint.tokens;\n"
            "      }) == rolling_cps_.end()) {\n"
            "    if (rolling_cps_.size() >= kMaxRollingCheckpoints) {\n"
            "      rolling_cps_.erase(rolling_cps_.begin());\n"
            "    }\n"
            "    rolling_cps_.push_back(std::move(resumed.checkpoint));\n"
            "  }\n"
            "  return true;\n"
            "}\n",
            "  consumed_ = std::move(resumed.tokens);\n"
            "  consumed_at_ = resumed.last_used;\n"
            "  if (!resumed.checkpoint.tokens.empty()) {\n"
            "    KeepCheckpoint(std::move(resumed.checkpoint));\n"
            "  }\n"
            "  return true;\n"
            "}\n"
            "\n"
            "void ChatApi::KeepCheckpoint(Checkpoint cp) {\n"
            "  if (std::ranges::find(rolling_cps_, cp.tokens, &Checkpoint::tokens) !=\n"
            "      rolling_cps_.end()) {\n"
            "    return;\n"
            "  }\n"
            "  if (rolling_cps_.size() >= kMaxRollingCheckpoints) {\n"
            "    rolling_cps_.erase(rolling_cps_.begin());\n"
            "  }\n"
            "  rolling_cps_.push_back(std::move(cp));\n"
            "}\n"
            "\n"
            "const ChatApi::Checkpoint* ChatApi::CurrentCheckpoint() const {\n"
            "  const Checkpoint* best = nullptr;\n"
            "  for (const Checkpoint& cp : rolling_cps_) {\n"
            "    if ((best == nullptr || cp.tokens.size() > best->tokens.size()) &&\n"
            "        cp.tokens.size() <= consumed_.size() &&\n"
            "        std::equal(cp.tokens.begin(), cp.tokens.end(), consumed_.begin())) {\n"
            "      best = &cp;\n"
            "    }\n"
            "  }\n"
            "  return best;\n"
            "}\n"
            "\n"
            "std::string ChatApi::SetDiskCache(const std::string& dir,\n"
            "                                  uint64_t limit_bytes) {\n"
            "  const int64_t row_bytes = engine_.KvRowBytes();\n"
            "  if (row_bytes <= 0) return \"this model's state cannot be saved\";\n"
            "  store_.emplace();\n"
            "  std::string error = store_->Open(\n"
            "      dir, limit_bytes,\n"
            "      ModelKey(engine_.file_bytes(), engine_.backend_info(), row_bytes,\n"
            "               engine_.StateBytes()),\n"
            "      row_bytes);\n"
            "  if (!error.empty()) store_.reset();\n"
            "  return error;\n"
            "}\n"
            "\n"
            "ChatApi::SaveResult ChatApi::SaveStep(const Checkpoint& checkpoint,\n"
            "                                      const Parked* parked,\n"
            "                                      ChatStore::Time last_used) {\n"
            "  const std::vector<int32_t>& tokens = checkpoint.tokens;\n"
            "  // Image runs are pseudo ids of this process: meaningless in another one.\n"
            "  if (!store_ || !store_writable_ || tokens.size() < kMinParkTokens ||\n"
            "      std::ranges::any_of(tokens, [](int32_t t) { return t < 0; }) ||\n"
            "      store_->Contains(tokens)) {\n"
            "    return SaveResult::kNothing;\n"
            "  }\n"
            "  const int64_t first =\n"
            "      store_->Begin(tokens, checkpoint.state.size(), last_used);\n"
            "  if (first < 0) return SaveResult::kNothing;\n"
            "  const int64_t end = int64_t(tokens.size());\n"
            "  bool ok = false;\n"
            "  if (first == end) {\n"
            "    ok = store_->Commit(checkpoint.state, last_used);\n"
            "    if (ok) {\n"
            "      LogLine(\"save tokens=%zu chats=%zu disk_mb=%.1f\", tokens.size(),\n"
            "              store_->chats(), Mb(store_->TotalBytes()));\n"
            "    }\n"
            "  } else {\n"
            "    // One chunk from one place: the device, or one part of the parked rows.\n"
            "    int64_t stop = std::min(end, first + kDiskChunkRows);\n"
            "    const Parked::Rows* part = nullptr;\n"
            "    if (parked != nullptr && first >= int64_t(parked->lo)) {\n"
            "      for (const Parked::Rows& r : parked->rows) {\n"
            "        if (first >= r.first && first < r.first + r.count) part = &r;\n"
            "      }\n"
            "      if (part == nullptr) return SaveResult::kNothing;\n"
            "      stop = std::min(stop, part->first + part->count);\n"
            "    } else if (parked != nullptr) {\n"
            "      stop = std::min(stop, int64_t(parked->lo));\n"
            "    }\n"
            "    const int64_t count = stop - first;\n"
            "    std::vector<uint8_t> rows(size_t(count * engine_.KvRowBytes()));\n"
            "    ok = (part ? engine_.SliceKvRows(part->bytes, part->count,\n"
            "                                     first - part->first, count, rows)\n"
            "               : engine_.SaveKvRows(first, count, rows)) &&\n"
            "         store_->Append(count, rows);\n"
            "  }\n"
            "  if (!ok) {\n"
            "    store_writable_ = false;\n"
            "    LogLine(\"disk cache: saving stopped, write failed (disk full?)\");\n"
            "    return SaveResult::kNothing;\n"
            "  }\n"
            "  return SaveResult::kMore;\n"
            "}\n"
            "\n"
            "void ChatApi::SaveParked(const Parked& parked) {\n"
            "  const ScopedMs timed(&phase_.park_ms);\n"
            "  while (SaveStep(parked.checkpoint, &parked, parked.last_used) ==\n"
            "         SaveResult::kMore) {\n"
            "  }\n"
            "}\n"
            "\n"
            "bool ChatApi::IdleStep() {\n"
            "  // The current chat first: it is the one most likely to come back.\n"
            "  if (const Checkpoint* cp = CurrentCheckpoint();\n"
            "      cp != nullptr &&\n"
            "      SaveStep(*cp, nullptr, consumed_at_) == SaveResult::kMore) {\n"
            "    return true;\n"
            "  }\n"
            "  for (size_t i = parked_.size(); i-- > 0;) {\n"
            "    const Parked& p = parked_[i];\n"
            "    if (SaveStep(p.checkpoint, &p, p.last_used) == SaveResult::kMore) {\n"
            "      return true;\n"
            "    }\n"
            "  }\n"
            "  return false;\n"
            "}\n"
            "\n"
            "size_t ChatApi::LoadFromDisk(const std::vector<int32_t>& prompt,\n"
            "                             size_t start) {\n"
            "  if (!store_) return start;\n"
            "  const StoredChat* found = store_->FindPrefix(prompt);\n"
            "  if (found == nullptr || found->tokens.size() < start + kMinParkTokens) {\n"
            "    return start;\n"
            "  }\n"
            "  // A copy: protecting the current rows may save and evict stored chats.\n"
            "  const StoredChat chat = *found;\n"
            "  store_->Touch(chat.id);\n"
            "  const auto t0 = std::chrono::steady_clock::now();\n"
            "  const double parked_before = phase_.park_ms;\n"
            "  Checkpoint cp;\n"
            "  cp.tokens = chat.tokens;\n"
            "  if (!store_->ReadState(chat, &cp.state)) {\n"
            "    LogLine(\"disk load failed tokens=%zu (state)\", chat.tokens.size());\n"
            "    store_->Remove(chat.id);\n"
            "    return start;  // nothing was overwritten yet\n"
            "  }\n"
            "  // Rows the current sequence shares with the chat are there already.\n"
            "  const size_t have = SharedPrefix(consumed_, chat.tokens);\n"
            "  ProtectRows(prompt, have);\n"
            "  bool ok = true;\n"
            "  uint64_t bytes = cp.state.size();\n"
            "  std::vector<uint8_t> rows;\n"
            "  for (const StoredPart& part : chat.parts) {\n"
            "    if (part.first + part.count <= int64_t(have)) continue;\n"
            "    ok = store_->ReadRows(chat, part, &rows) &&\n"
            "         engine_.RestoreKvRows(part.first, part.count, rows);\n"
            "    if (!ok) break;\n"
            "    bytes += rows.size();\n"
            "  }\n"
            "  ok = ok && engine_.RestoreState(cp.state, int32_t(cp.tokens.size()));\n"
            "  // Parking the current sequence has its own timer (park_ms).\n"
            "  phase_.restore_ms += MsBetween(t0, std::chrono::steady_clock::now()) -\n"
            "                       (phase_.park_ms - parked_before);\n"
            "  if (!ok) {\n"
            "    LogLine(\"disk load failed tokens=%zu (rows)\", chat.tokens.size());\n"
            "    store_->Remove(chat.id);\n"
            "    consumed_.clear();  // rows unknown\n"
            "    phase_.cache = \"none\";\n"
            "    return 0;\n"
            "  }\n"
            "  LogLine(\"disk load tokens=%zu mb=%.1f ms=%lld\", chat.tokens.size(),\n"
            "          Mb(bytes), (long long)MsSince(t0));\n"
            "  metrics_.RecordDiskLoad();\n"
            "  phase_.cache = \"disk\";\n"
            "  consumed_ = chat.tokens;\n"
            "  KeepCheckpoint(std::move(cp));\n"
            "  return consumed_.size();\n"
            "}\n",
        ),
        (
            "  cached_tokens_ = int64_t(start);\n  ProtectRows(prompt, start);\n",
            "  start = LoadFromDisk(prompt, start);\n"
            "  cached_tokens_ = int64_t(start);\n"
            "  ProtectRows(prompt, start);\n"
            "  consumed_at_ = ChatStore::Time::clock::now();\n",
        ),
    ],
)

# --- main and build ----------------------------------------------------------
edit(
    "native/server/main.cpp",
    [
        ("//        [--cache-ram MB]\n", "//        [--cache-ram MB] [--cache-disk DIR] [--cache-disk-mb MB]\n"),
        (
            '                 "[--max-tokens N] [--cache-ram MB] [--temp T] [--top-p P] [--top-k K] "\n',
            '                 "[--max-tokens N] [--cache-ram MB] [--cache-disk DIR] "\n'
            '                 "[--cache-disk-mb MB] [--temp T] [--top-p P] [--top-k K] "\n',
        ),
        (
            "  int64_t cache_ram_mb = 4096;\n",
            "  int64_t cache_ram_mb = 4096;\n"
            "  // --cache-disk: folder for conversations that outlive the process\n"
            "  // (ARCHITECTURE 4.7.4), \"\" = off; --cache-disk-mb: its size limit.\n"
            "  std::string cache_disk;\n"
            "  int64_t cache_disk_mb = 8192;\n",
        ),
        (
            "      cache_ram_mb = std::atoll(value().c_str());\n",
            "      cache_ram_mb = std::atoll(value().c_str());\n"
            '    else if (std::strcmp(argv[i], "--cache-disk") == 0)\n'
            "      cache_disk = value();\n"
            '    else if (std::strcmp(argv[i], "--cache-disk-mb") == 0)\n'
            "      cache_disk_mb = std::atoll(value().c_str());\n",
        ),
        (
            "  api.SetParkLimit(size_t(cache_ram_mb < 0 ? 0 : cache_ram_mb) << 20);\n",
            "  api.SetParkLimit(size_t(cache_ram_mb < 0 ? 0 : cache_ram_mb) << 20);\n"
            "  if (!cache_disk.empty()) {\n"
            "    // Only a cache: without it the server still answers.\n"
            "    const uint64_t limit = uint64_t(cache_disk_mb < 0 ? 0 : cache_disk_mb);\n"
            "    if (const std::string error = api.SetDiskCache(cache_disk, limit << 20);\n"
            "        !error.empty()) {\n"
            '      std::fprintf(stderr, "disk cache off: %s\\n", error.c_str());\n'
            "    }\n"
            "  }\n",
        ),
        (
            "          odana::server::http::Responder& out) { api.Handle(request, out); });\n",
            "          odana::server::http::Responder& out) { api.Handle(request, out); },\n"
            "      [&] { return api.IdleStep(); });\n",
        ),
    ],
)
edit(
    "build.zig",
    [
        (
            '    "native/server/chat_api.cpp",\n',
            '    "native/server/chat_api.cpp",\n    "native/server/chat_store.cpp",\n',
        )
    ],
)
edit(
    "docs/ARCHITECTURE.md",
    [
        (
            "- **Dosyalar** (`native/server/chat_store`): `<model özeti>-<sohbet>.meta` (başlık, parça listesi, token'lar, durum) ve\n"
            "  `<model özeti>-<sohbet>-<ilk satır>.rows` (motorun `SaveKvRows` düzeni). Önce",
            "- **Dosyalar** (`native/server/chat_store`): `<model özeti>-<sohbet>.meta` (başlık, parça listesi, token'lar, durum) ve\n"
            "  `<model özeti>-<parça>.rows` (en çok 1024 satır, motorun `SaveKvRows` düzeni). Parça yazıldıktan sonra değişmez;\n"
            "  aynı başlayan sohbetler parçaları paylaşır. Inkling'de durum 139 MB, satır 18 KB (2026-12-12, sunucu günlüğü):\n"
            "  2K token'lık turun kaydı ~175 MB. Önce",
        )
    ],
)
for name, text in out.items():
    (ROOT / name).write_text(text, encoding="utf-8")
print("patched", *out)
