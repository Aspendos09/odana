"""ChatStore::Begin: count rows that are reused only once when making room."""

from pathlib import Path

path = Path("/home/aspendos/claude_zone/odana/native/server/chat_store.cpp")
text = path.read_text(encoding="utf-8")
PAIRS = [
    (
        "  // Make room: least recently used first. The chats this one replaces are the\n"
        "  // last resort's exception: they go at Commit.\n"
        "  while (TotalBytes() + need > limit_bytes_) {\n",
        "  // Make room: least recently used first, except the turns this chat replaces\n"
        "  // (Commit drops those). Reused rows are part of TotalBytes already.\n"
        "  uint64_t reused = 0;\n"
        "  for (const StoredPart& p : pending_.parts) reused += p.bytes;\n"
        "  while (TotalBytes() + need - reused > limit_bytes_) {\n",
    ),
]
for old, new in PAIRS:
    if text.count(old) != 1:
        raise SystemExit(f"{text.count(old)} matches for {old[:60]!r}")
    text = text.replace(old, new)
path.write_text(text, encoding="utf-8")
print("ok")
