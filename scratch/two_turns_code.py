"""Parked and stored chats keep their last two checkpoints."""

from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/odana")


def edit(name: str, pairs: list[tuple[str, str]]) -> None:
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:80]!r}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


edit(
    "native/server/chat_api.h",
    [
        ("    Checkpoint checkpoint;\n", "    std::vector<Checkpoint> checkpoints;  // CurrentCheckpoints when parked\n"),
        (
            "  /// The longest history checkpoint of the current sequence; null if none.\n"
            "  [[nodiscard]] const Checkpoint* CurrentCheckpoint() const;\n",
            "  /// The kKeptCheckpoints longest checkpoints of the current sequence,\n"
            "  /// shortest first. Valid until rolling_cps_ changes.\n"
            "  [[nodiscard]] std::vector<const Checkpoint*> CurrentCheckpoints() const;\n",
        ),
    ],
)
edit(
    "native/server/chat_api.cpp",
    [
        (
            "constexpr size_t kMaxParked = 4;\n",
            "constexpr size_t kMaxParked = 4;\n"
            "// Resume points kept per set-aside chat: its last request and the one before,\n"
            "// since the last one may be a background summary (the chat plus a question that\n"
            "// its next turn does not contain).\n"
            "constexpr size_t kKeptCheckpoints = 2;\n",
        ),
        (
            "  size_t bytes = checkpoint.state.size() + live_state.size();\n",
            "  size_t bytes = live_state.size();\n"
            "  for (const Checkpoint& cp : checkpoints) bytes += cp.state.size();\n",
        ),
        (
            "  // Its history checkpoint goes along: side requests may push it out of\n",
            "  // Its history checkpoints go along: side requests may push them out of\n",
        ),
        (
            "  if (const Checkpoint* cp = CurrentCheckpoint()) parked.checkpoint = *cp;\n",
            "  for (const Checkpoint* cp : CurrentCheckpoints()) {\n"
            "    parked.checkpoints.push_back(*cp);\n"
            "  }\n",
        ),
        (
            "  if (!resumed.checkpoint.tokens.empty()) {\n"
            "    KeepCheckpoint(std::move(resumed.checkpoint));\n"
            "  }\n",
            "  for (Checkpoint& cp : resumed.checkpoints) KeepCheckpoint(std::move(cp));\n",
        ),
    ],
)
path = ROOT / "native/server/chat_api.cpp"
text = path.read_text(encoding="utf-8")


def block(start: str, end: str, new: str) -> None:
    global text
    if text.count(start) != 1:
        raise SystemExit(f"{text.count(start)} matches for {start[:70]!r}")
    a = text.index(start)
    text = text[:a] + new + text[text.index(end, a) :]


block(
    "const ChatApi::Checkpoint* ChatApi::CurrentCheckpoint() const {\n",
    "std::string ChatApi::SetDiskCache(",
    """std::vector<const ChatApi::Checkpoint*> ChatApi::CurrentCheckpoints() const {
  std::vector<const Checkpoint*> out;
  for (const Checkpoint& cp : rolling_cps_) {
    if (cp.tokens.size() <= consumed_.size() &&
        std::equal(cp.tokens.begin(), cp.tokens.end(), consumed_.begin())) {
      out.push_back(&cp);
    }
  }
  std::ranges::sort(out, {}, [](const Checkpoint* cp) {
    return cp->tokens.size();
  });
  if (out.size() > kKeptCheckpoints) {
    out.erase(out.begin(), out.end() - ptrdiff_t(kKeptCheckpoints));
  }
  return out;
}

""",
)
block(
    "  while (SaveStep(parked.checkpoint, &parked, parked.last_used) ==\n",
    "bool ChatApi::IdleStep() {\n",
    """  for (const Checkpoint& cp : parked.checkpoints) {
    while (SaveStep(cp, &parked, parked.last_used) == SaveResult::kMore) {
    }
  }
}

""",
)
block(
    "  if (const Checkpoint* cp = CurrentCheckpoint();\n",
    "  return false;\n",
    """  for (const Checkpoint* cp : CurrentCheckpoints()) {
    if (SaveStep(*cp, nullptr, consumed_at_) == SaveResult::kMore) return true;
  }
  for (size_t i = parked_.size(); i-- > 0;) {
    const Parked& p = parked_[i];
    for (const Checkpoint& cp : p.checkpoints) {
      if (SaveStep(cp, &p, p.last_used) == SaveResult::kMore) return true;
    }
  }
""",
)
path.write_text(text, encoding="utf-8")

edit(
    "native/server/chat_store.h",
    [
        (
            "  /// Whether a chat of this model already starts with tokens.\n",
            "  /// Whether exactly these tokens are stored for this model.\n",
        ),
        (
            "  /// Publishes the chat once all its rows are written; shorter turns of the\n"
            "  /// same chat are replaced. false on an I/O error.\n",
            "  /// Publishes the chat once all its rows are written. Of its shorter turns\n"
            "  /// the longest stays (the newest one may have been a background question\n"
            "  /// that the chat does not go on from); the others are replaced. false on an\n"
            "  /// I/O error.\n",
        ),
        (
            "  /// Deletes those of parts (of model)",
            "  /// Ids of the stored chats that saving tokens replaces (see Commit).\n"
            "  [[nodiscard]] std::vector<uint64_t> ReplacedBy(\n"
            "      const std::vector<int32_t>& tokens) const;\n"
            "  /// Deletes those of parts (of model)",
        ),
    ],
)
edit(
    "native/server/chat_store.cpp",
    [
        (
            "    return chat.model == model_ && StartsWith(chat.tokens, tokens);\n  });\n}\n",
            "    return chat.model == model_ && chat.tokens == tokens;\n  });\n}\n\n"
            "std::vector<uint64_t> ChatStore::ReplacedBy(\n"
            "    const std::vector<int32_t>& tokens) const {\n"
            "  std::vector<const StoredChat*> turns;\n"
            "  for (const StoredChat& chat : chats_) {\n"
            "    if (chat.model == model_ && StartsWith(tokens, chat.tokens)) {\n"
            "      turns.push_back(&chat);\n"
            "    }\n"
            "  }\n"
            "  std::vector<uint64_t> ids;\n"
            "  if (turns.empty()) return ids;\n"
            "  const StoredChat* kept =\n"
            "      *std::ranges::max_element(turns, {}, [](const StoredChat* chat) {\n"
            "        return chat->tokens.size();\n"
            "      });\n"
            "  for (const StoredChat* chat : turns) {\n"
            "    if (chat != kept) ids.push_back(chat->id);\n"
            "  }\n"
            "  return ids;\n"
            "}\n",
        ),
        (
            "  uint64_t newer = 0;\n",
            "  const std::vector<uint64_t> replaced = ReplacedBy(tokens);\n"
            "  const auto is_replaced = [&](const StoredChat& chat) {\n"
            "    return std::ranges::find(replaced, chat.id) != replaced.end();\n"
            "  };\n"
            "  uint64_t newer = 0;\n",
        ),
        (
            "    const bool replaced =\n        chat.model == model_ && StartsWith(tokens, chat.tokens);\n"
            "    if (chat.last_used < last_used || replaced) continue;\n",
            "    if (chat.last_used < last_used || is_replaced(chat)) continue;\n",
        ),
        (
            "      if (chat.model == model_ && StartsWith(tokens, chat.tokens)) continue;\n"
            "      if (chat.last_used >= last_used) continue;\n",
            "      if (is_replaced(chat) || chat.last_used >= last_used) continue;\n",
        ),
        (
            "  // The shorter turns of this chat; the first one's file is replaced.\n"
            "  std::vector<uint64_t> replaced;\n"
            "  for (const StoredChat& old : chats_) {\n"
            "    if (old.model == model_ && StartsWith(chat.tokens, old.tokens)) {\n"
            "      replaced.push_back(old.id);\n"
            "    }\n"
            "  }\n",
            "  // The first replaced turn's file is overwritten, the others are deleted.\n"
            "  const std::vector<uint64_t> replaced = ReplacedBy(chat.tokens);\n",
        ),
    ],
)
print("ok")
