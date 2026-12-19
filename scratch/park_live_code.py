"""A parked sequence keeps its end state (ARCHITECTURE 4.7.2)."""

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
    "docs/ARCHITECTURE.md",
    [
        (
            "  - Bir park, yeni parkın öneki ise (aynı sohbetin eski turu) atılır.\n",
            "  - Bir park, yeni parkın öneki ise (aynı sohbetin eski turu) atılır.\n"
            "  - Park, sohbetin **son durumunu** da (üretilen metin dahil, `live_state`) taşır. Araç döngüsü cevabı aynen geri\n"
            "    yollar; yalnız geçmiş checkpoint'iyle üretilen metin her geçişte yeniden işleniyordu (Inkling alt ajanında\n"
            "    9235 token'lık cevaptan sonra 21 s). Maliyeti park başına bir durum kopyası (Inkling 139 MB, ~0,1 s).\n",
        )
    ],
)
edit(
    "native/server/chat_api.h",
    [
        (
            "    Checkpoint checkpoint;\n    ChatStore::Time last_used;",
            "    Checkpoint checkpoint;\n"
            "    // The state after the last of tokens: continues the sequence right after\n"
            "    // its reply when the next prompt repeats it. Empty = not saved.\n"
            "    std::vector<uint8_t> live_state;\n"
            "    ChatStore::Time last_used;",
        ),
        (
            "    /// Host bytes held: rows and checkpoint state.\n",
            "    /// Host bytes held: rows and states.\n",
        ),
        (
            "  bool store_writable_ = true;",
            "  // The state after consumed_, saved by Prefill before it restores another\n"
            "  // one, for ParkCurrent. Empty when consumed_ will not be parked.\n"
            "  std::vector<uint8_t> live_state_;\n"
            "  bool store_writable_ = true;",
        ),
        (
            "  /// Saves device rows [start, lo) of every parked sequence that still\n",
            "  /// Fills live_state_ when prompt will push the current sequence aside.\n"
            "  void SaveLiveState(const std::vector<int32_t>& prompt);\n"
            "  /// Saves device rows [start, lo) of every parked sequence that still\n",
        ),
    ],
)
edit(
    "native/server/chat_api.cpp",
    [
        (
            "  size_t bytes = checkpoint.state.size();\n",
            "  size_t bytes = checkpoint.state.size() + live_state.size();\n",
        ),
        (
            "  if (const Checkpoint* cp = CurrentCheckpoint()) parked.checkpoint = *cp;\n",
            "  if (const Checkpoint* cp = CurrentCheckpoint()) parked.checkpoint = *cp;\n"
            "  parked.live_state = std::move(live_state_);\n"
            "  live_state_.clear();\n",
        ),
        (
            "void ChatApi::ExtendParked(size_t start) {\n",
            "void ChatApi::SaveLiveState(const std::vector<int32_t>& prompt) {\n"
            "  live_state_.clear();\n"
            "  if (park_limit_bytes_ == 0 ||\n"
            "      !ShouldPark(consumed_.size(), SharedPrefix(consumed_, prompt))) {\n"
            "    return;\n"
            "  }\n"
            "  const ScopedMs timed(&phase_.park_ms);\n"
            "  live_state_.resize(size_t(engine_.StateBytes()));\n"
            "  if (!engine_.SaveState(live_state_)) live_state_.clear();\n"
            "}\n\n"
            "void ChatApi::ExtendParked(size_t start) {\n",
        ),
        (
            "    ParkCurrent(resumed.lo);\n  }\n",
            "    ParkCurrent(resumed.lo);\n  }\n  live_state_.clear();  // not the resumed sequence's\n",
        ),
        (
            "    KeepCheckpoint(std::move(resumed.checkpoint));\n  }\n",
            "    KeepCheckpoint(std::move(resumed.checkpoint));\n  }\n"
            "  if (!resumed.live_state.empty() && consumed_.size() < prompt.size() &&\n"
            "      std::equal(consumed_.begin(), consumed_.end(), prompt.begin())) {\n"
            "    KeepCheckpoint({consumed_, std::move(resumed.live_state)});\n"
            "  }\n",
        ),
        (
            "  // After an unpark the KV rows hold consumed_ but the live recurrent state\n",
            "  SaveLiveState(prompt);\n"
            "  // After an unpark the KV rows hold consumed_ but the live recurrent state\n",
        ),
    ],
)
print("ok")
