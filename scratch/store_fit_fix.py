"""ChatStore::Begin: rows shared with the chat being saved are counted once."""

from pathlib import Path

path = Path("/home/aspendos/claude_zone/odana/native/server/chat_store.cpp")
text = path.read_text(encoding="utf-8")
PAIRS = [
    (
        "  uint64_t newer = 0;\n",
        "  uint64_t newer = 0;\n"
        "  std::set<uint64_t> counted;  // parts; those this chat shares are in need\n",
    ),
    (
        "    newer += chat.state_bytes;\n    for (const StoredPart& p : chat.parts) newer += p.bytes;\n",
        "    newer += chat.state_bytes;\n"
        "    if (chat.model == model_) {\n"
        "      for (const StoredPart& p : Reusable(chat.parts, chat.tokens, tokens)) {\n"
        "        counted.insert(p.file);\n"
        "      }\n"
        "    }\n"
        "    for (const StoredPart& p : chat.parts) {\n"
        "      if (counted.insert(p.file).second) newer += p.bytes;\n"
        "    }\n",
    ),
]
for old, new in PAIRS:
    if text.count(old) != 1:
        raise SystemExit(f"{text.count(old)} matches for {old[:60]!r}")
    text = text.replace(old, new)
path.write_text(text, encoding="utf-8")
print("ok")
