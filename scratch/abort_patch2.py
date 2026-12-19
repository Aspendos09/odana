"""Follow-up of abort_patch.py: a prompt that fits the tiny model; header comment."""

from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/odana")
for name, old, new in [
    ("tests/test_server_http.py", '"long prompt " * 500', '"long prompt " * 250'),
    ("tests/test_server_http.py", '_start_server(native, model, "--ctx", "8192")\n        try:\n            if hang_up', "_start_server(native, model)\n        try:\n            if hang_up"),
    ("native/server/chat_api.h", "  /// ends; 0 = prompt.size()). Token counts, not bytes.\n",
     "  /// ends; 0 = prompt.size()). Token counts, not bytes. wanted is asked\n"
     "  /// every kAbortCheckTokens; when it says no, Prefill returns false and\n"
     "  /// consumed_ holds the part that was fed.\n"),
]:
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise SystemExit(f"{name}: {text.count(old)} matches for {old[:60]!r}")
    path.write_text(text.replace(old, new), encoding="utf-8")
print("ok")
