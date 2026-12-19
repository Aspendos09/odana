"""Add qwen3.5-4b-128k to the PC profiles and to setup_opencode.sh's model list.

Also corrects qwen3.5-9b's context there: its llama-swap profile has 64K, not 32K.
Every replacement must match exactly once; nothing is written otherwise.
"""

from pathlib import Path

OCAK = Path("/home/aspendos/claude_zone/ocak")
EDITS = {
    "llama-swap-pc-odana.yaml": [
        (
            "  qwen3.5-9b-fast:\n",
            "  qwen3.5-4b-128k:\n"
            "    # Small, fast coding-agent candidate (same settings as qwen3.5-9b-128k)\n"
            "    ttl: 120\n"
            "    cmd: >\n"
            "      ${odana}\n"
            "      ${models}\\qwen3.5-4b\\Qwen3.5-4B-Q4_K_M.gguf\n"
            "      --host 127.0.0.1 --port ${PORT} --vulkan --fast --kv-q8\n"
            "      --ctx 131072 --alias qwen3.5-4b-128k\n"
            "      --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0\n"
            "\n"
            "  qwen3.5-9b-fast:\n",
        )
    ],
    "setup_opencode.sh": [
        (
            '"qwen3.5-9b:32768:8192" "qwen3.5-9b-128k:131072:16384")',
            '"qwen3.5-9b:65536:16384" "qwen3.5-9b-128k:131072:16384" "qwen3.5-4b-128k:131072:16384")',
        )
    ],
}
out = {}
for name, pairs in EDITS.items():
    text = (OCAK / name).read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:60]!r}")
        text = text.replace(old, new)
    out[name] = text
for name, text in out.items():
    (OCAK / name).write_text(text, encoding="utf-8")
print("patched", list(out))
