"""Step 2: several parked conversations in ChatApi (ARCHITECTURE 4.7.2).

Every replacement must match exactly once; nothing is written otherwise.
"""

from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/odana")

H = [
    (
        "  /// The sampling defaults in effect (for main.cpp to change one field).\n",
        "  /// Host memory for parked sequences, bytes (--cache-ram); 0 parks nothing.\n"
        "  void SetParkLimit(size_t bytes) { park_limit_bytes_ = bytes; }\n"
        "  /// The sampling defaults in effect (for main.cpp to change one field).\n",
    ),
    (
        "    std::vector<Rows> rows;\n    Checkpoint checkpoint;\n  };\n",
        "    std::vector<Rows> rows;\n    Checkpoint checkpoint;\n"
        "    /// Host bytes held: rows and checkpoint state.\n"
        "    [[nodiscard]] size_t Bytes() const;\n  };\n",
    ),
    (
        "  /// Before Prefill writes KV rows from `start` on for prompt: parks the\n"
        "  /// current sequence (ShouldPark), or else extends the parked rows down to\n"
        "  /// start.\n",
        "  /// Before Prefill writes KV rows from `start` on for prompt: extends every\n"
        "  /// parked sequence down to start, and parks the current one (ShouldPark).\n",
    ),
    (
        "  /// Parks consumed_ with its rows [start, size) and its longest history\n"
        "  /// checkpoint, replacing whatever was parked.\n"
        "  void ParkCurrent(size_t start);\n"
        "  /// Swaps the parked sequence back in when prompt continues it further than\n"
        "  /// it continues consumed_ (the current sequence may be parked in turn);\n"
        "  /// true when it did (the live recurrent state is then not consumed_'s).\n",
        "  /// Parks consumed_ with its rows [start, size) and its longest history\n"
        "  /// checkpoint; drops parked older turns of the same chat, then the least\n"
        "  /// recently used ones beyond kMaxParked or the memory limit.\n"
        "  void ParkCurrent(size_t start);\n"
        "  /// Saves device rows [start, lo) of every parked sequence that still\n"
        "  /// relies on them (they are about to be overwritten).\n"
        "  void ExtendParked(size_t start);\n"
        "  /// Swaps the parked sequence that prompt continues furthest back in, when\n"
        "  /// that is further than it continues consumed_ (the current sequence may\n"
        "  /// be parked in turn); true when it did (the live recurrent state is then\n"
        "  /// not consumed_'s).\n",
    ),
    (
        "  /// Copies device rows [first, end) into a new part of parked_.rows.\n"
        "  bool SaveParkedRows(size_t first, size_t end);\n"
        "  /// Policy: whether to park the current sequence (current_tokens long, of\n"
        "  /// which the next prompt keeps the first shared_tokens), dropping the\n"
        "  /// parked one (parked_tokens long; 0 = nothing parked).\n"
        "  [[nodiscard]] static bool ShouldPark(size_t current_tokens,\n"
        "                                       size_t shared_tokens,\n"
        "                                       size_t parked_tokens);\n",
        "  /// Copies device rows [first, end) into a new part of parked.rows.\n"
        "  bool SaveParkedRows(Parked& parked, size_t first, size_t end);\n"
        "  /// Policy: whether the current sequence (current_tokens long, of which the\n"
        "  /// next prompt keeps the first shared_tokens) is worth parking.\n"
        "  [[nodiscard]] static bool ShouldPark(size_t current_tokens,\n"
        "                                       size_t shared_tokens);\n",
    ),
    (
        "  Parked parked_;                        // tokens empty = nothing parked\n",
        "  std::vector<Parked> parked_;           // least recently used first\n"
        "  size_t park_limit_bytes_ = size_t{4096} << 20;  // SetParkLimit\n",
    ),
]

CPP = [
    (
        "constexpr size_t kMinParkTokens = 256;\n",
        "constexpr size_t kMinParkTokens = 256;\n"
        "// Sequences parked at once: an agent's main session, a few subagents and a\n"
        "// title or summary request. Their memory is bounded by SetParkLimit.\n"
        "constexpr size_t kMaxParked = 4;\n",
    ),
    (
        "  g.parked_tokens = int64_t(parked_.tokens.size());\n",
        "  g.parked_sequences = int64_t(parked_.size());\n"
        "  for (const Parked& p : parked_) g.parked_tokens += int64_t(p.tokens.size());\n",
    ),
    (
        "  size_t bytes = sticky_cp_.state.size() + parked_.checkpoint.state.size();\n",
        "  size_t bytes = sticky_cp_.state.size();\n",
    ),
    (
        "  for (const Parked::Rows& part : parked_.rows) bytes += part.bytes.size();\n",
        "  for (const Parked& p : parked_) bytes += p.Bytes();\n",
    ),
    (
        "  if (holds(parked_.tokens)) parked_ = Parked{};\n",
        "  std::erase_if(parked_, [&](const Parked& p) { return holds(p.tokens); });\n",
    ),
    (
        "bool ChatApi::ShouldPark(size_t current_tokens, size_t shared_tokens,\n"
        "                         size_t parked_tokens) {\n",
        "bool ChatApi::ShouldPark(size_t current_tokens, size_t shared_tokens) {\n",
    ),
    (
        "  if (current_tokens < kMinParkTokens) return false;\n"
        "  // One slot: the longer sequence (an agent's main chat) is the one whose\n"
        "  // loss costs the most prefill.\n"
        "  return current_tokens > parked_tokens;\n",
        "  return current_tokens >= kMinParkTokens;\n",
    ),
    (
        "bool ChatApi::SaveParkedRows(size_t first, size_t end) {\n",
        "size_t ChatApi::Parked::Bytes() const {\n"
        "  size_t bytes = checkpoint.state.size();\n"
        "  for (const Rows& part : rows) bytes += part.bytes.size();\n"
        "  return bytes;\n"
        "}\n\n"
        "bool ChatApi::SaveParkedRows(Parked& parked, size_t first, size_t end) {\n",
    ),
    ("  parked_.rows.push_back(std::move(part));\n", "  parked.rows.push_back(std::move(part));\n"),
]

# The bodies of ParkCurrent, ProtectRows and the head of Unpark are replaced
# as one block: from ParkCurrent's definition up to the restore loop.
BLOCK_START = "void ChatApi::ParkCurrent(size_t start) {\n"
BLOCK_END = "  const auto t0 = std::chrono::steady_clock::now();\n  size_t restored = 0;\n"
BLOCK = """void ChatApi::ParkCurrent(size_t start) {
  if (park_limit_bytes_ == 0) return;
  Parked parked;
  parked.tokens = consumed_;
  parked.lo = start;
  // Its history checkpoint goes along: side requests may push it out of
  // rolling_cps_ (kMaxRollingCheckpoints).
  for (const Checkpoint& cp : rolling_cps_) {
    if (cp.tokens.size() > parked.checkpoint.tokens.size() &&
        cp.tokens.size() <= consumed_.size() &&
        std::equal(cp.tokens.begin(), cp.tokens.end(), consumed_.begin())) {
      parked.checkpoint = cp;
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  if (!SaveParkedRows(parked, start, consumed_.size())) {
    LogLine("park failed tokens=%zu", consumed_.size());
    return;
  }
  metrics_.RecordPark();
  LogLine("park tokens=%zu rows=%zu..%zu mb=%.1f ms=%lld", consumed_.size(),
          start, consumed_.size(),
          Mb(parked.rows.empty() ? 0 : parked.rows.back().bytes.size()),
          (long long)MsSince(t0));
  // An older turn of the same chat is contained in this one.
  std::erase_if(parked_, [&](const Parked& old) {
    return old.tokens.size() <= consumed_.size() &&
           std::equal(old.tokens.begin(), old.tokens.end(), consumed_.begin());
  });
  parked_.push_back(std::move(parked));
  const auto total = [&] {
    size_t bytes = 0;
    for (const Parked& p : parked_) bytes += p.Bytes();
    return bytes;
  };
  while (!parked_.empty() &&
         (parked_.size() > kMaxParked || total() > park_limit_bytes_)) {
    LogLine("park drop tokens=%zu mb=%.1f", parked_.front().tokens.size(),
            Mb(parked_.front().Bytes()));
    parked_.erase(parked_.begin());
  }
}

void ChatApi::ExtendParked(size_t start) {
  // Device rows [0, lo) hold a parked sequence's tokens; those about to be
  // written are saved first. One that cannot be saved is lost.
  std::erase_if(parked_, [&](Parked& p) {
    if (start >= p.lo) return false;
    if (!SaveParkedRows(p, start, p.lo)) return true;
    LogLine("park extend tokens=%zu rows=%zu..%zu", p.tokens.size(), start,
            p.lo);
    p.lo = start;
    return false;
  });
}

void ChatApi::ProtectRows(const std::vector<int32_t>& prompt, size_t start) {
  ExtendParked(start);
  if (start < consumed_.size() &&
      ShouldPark(consumed_.size(), SharedPrefix(consumed_, prompt))) {
    ParkCurrent(start);
  }
}

bool ChatApi::Unpark(const std::vector<int32_t>& prompt) {
  size_t best = 0, best_shared = 0;
  for (size_t i = 0; i < parked_.size(); ++i) {
    const size_t shared = SharedPrefix(parked_[i].tokens, prompt);
    // Only unpark when prompt is a meaningful continuation of the parked
    // sequence (same threshold as ShouldPark), not an unrelated side request
    // that happens to share a few leading tokens.
    if (shared > best_shared &&
        shared * kContinuationShare >= parked_[i].tokens.size()) {
      best = i;
      best_shared = shared;
    }
  }
  if (best_shared <= SharedPrefix(consumed_, prompt)) return false;
  Parked resumed = std::move(parked_[best]);
  parked_.erase(parked_.begin() + ptrdiff_t(best));
  // Restoring rewrites rows from resumed.lo: the others' rows there are saved
  // first, and the current sequence may be parked.
  ExtendParked(resumed.lo);
  if (resumed.lo < consumed_.size() &&
      ShouldPark(consumed_.size(), SharedPrefix(consumed_, prompt))) {
    ParkCurrent(resumed.lo);
  }
"""

MAIN = [
    ("[--max-tokens N]\n", "[--max-tokens N]\n//        [--cache-ram MB]\n"),
    ('                 "[--max-tokens N] [--temp T]', '                 "[--max-tokens N] [--cache-ram MB] [--temp T]'),
    (
        "  int64_t max_tokens = 0;  // --max-tokens: default cap per request, 0 = none\n",
        "  int64_t max_tokens = 0;  // --max-tokens: default cap per request, 0 = none\n"
        "  // --cache-ram: host MB for parked conversations (llama-server's flag name);\n"
        "  // a 75K-token Inkling chat takes ~1.5 GB (Q8 KV).\n"
        "  int64_t cache_ram_mb = 4096;\n",
    ),
    (
        "  if (max_tokens > 0) api.SetDefaultMaxTokens(max_tokens);\n",
        "  if (max_tokens > 0) api.SetDefaultMaxTokens(max_tokens);\n"
        "  api.SetParkLimit(size_t(cache_ram_mb < 0 ? 0 : cache_ram_mb) << 20);\n",
    ),
]


def apply(name: str, pairs: list[tuple[str, str]], text: str | None = None) -> str:
    text = text if text is not None else (ROOT / name).read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:70]!r}")
        text = text.replace(old, new)
    return text


out = {"native/server/chat_api.h": apply("native/server/chat_api.h", H)}
cpp = (ROOT / "native/server/chat_api.cpp").read_text(encoding="utf-8")
a, b = cpp.index(BLOCK_START), cpp.index(BLOCK_END)
out["native/server/chat_api.cpp"] = apply("native/server/chat_api.cpp", CPP, cpp[:a] + BLOCK + cpp[b:])

main = apply("native/server/main.cpp", MAIN)
flag = '    else if (std::strcmp(argv[i], "--max-tokens") == 0)\n'
i = main.index(flag)
value_line = main[i + len(flag) : main.index("\n", i + len(flag)) + 1]
if "max_tokens" not in value_line:
    raise SystemExit(f"main.cpp: unexpected --max-tokens handler {value_line!r}")
main = (
    main[: i + len(flag)]
    + value_line
    + flag.replace("--max-tokens", "--cache-ram")
    + value_line.replace("max_tokens", "cache_ram_mb")
    + main[i + len(flag) + len(value_line) :]
)
out["native/server/main.cpp"] = main

out["native/server/metrics.h"] = apply(
    "native/server/metrics.h",
    [
        (
            "  int64_t parked_tokens = 0;     // tokens of the parked sequence\n",
            "  int64_t parked_sequences = 0;  // conversations parked in host memory\n"
            "  int64_t parked_tokens = 0;     // their tokens, summed\n",
        )
    ],
)
out["native/server/metrics.cpp"] = apply(
    "native/server/metrics.cpp",
    [
        (
            '  Metric(&out, "odana_parked_tokens", "gauge",\n'
            '         "Tokens of the parked sequence (0 = none).", double(g.parked_tokens));\n',
            '  Metric(&out, "odana_parked_sequences", "gauge",\n'
            '         "Conversations parked in host memory.", double(g.parked_sequences));\n'
            '  Metric(&out, "odana_parked_tokens", "gauge",\n'
            '         "Tokens of the parked conversations.", double(g.parked_tokens));\n',
        )
    ],
)
for name, text in out.items():
    (ROOT / name).write_text(text, encoding="utf-8")
print("patched", list(out))
