"""ocak: one server process per model file; the other profile names are aliases."""

from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/ocak")


def edit(name: str, pairs: list[tuple[str, str]]) -> None:
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:70]!r}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


path = ROOT / "llama-swap-pc-odana.yaml"
text = path.read_text(encoding="utf-8")


def drop(profile: str) -> None:
    """Removes one model entry (up to the blank line that ends it)."""
    global text
    start = text.index(f"\n  {profile}:\n") + 1
    end = text.index("\n\n", start) + 2
    text = text[:start] + text[end:]


def swap(old: str, new: str) -> None:
    global text
    if text.count(old) != 1:
        raise SystemExit(f"yaml: {text.count(old)} matches for {old[:70]!r}")
    text = text.replace(old, new)


for profile in ("qwen3.5-9b-128k", "qwen3.5-9b-fast", "inkling-2-mini-96k", "inkling-2-mini-32k"):
    drop(profile)
DISK = "--cache-disk ${chats} --cache-disk-mb 8192"
swap(
    "# Notes:\n",
    "# One process per model file: the other names of a model are aliases, so switching between\n"
    "# them (daily chat, agent, background summary) neither reloads the model nor loses the chat\n"
    "# cache. odana keeps up to 4 other chats in RAM (--cache-ram, 4 GB) and the rest on disk.\n"
    "#\n"
    "# Notes:\n",
)
swap("logLevel: info\n", "logLevel: info\nincludeAliasesInList: true\n")
swap(
    "  # Coding-agent chats kept on disk, so a session goes on after ttl or game mode\n"
    "  # unloaded the model. The files hold what was said: only the agent profiles\n"
    "  # write them, at most 8 GB, deleted after 7 days without use.\n",
    "  # Chats kept on disk, so one goes on after ttl or game mode unloaded the model. The\n"
    "  # files hold what was said (family chats too): at most 8 GB for all models, deleted\n"
    "  # after 7 days without use. Remove --cache-disk from a profile to keep it off disk.\n",
)
swap(
    "    # Fast daily assistant (odana Vulkan --fast + Q8 KV + DeltaNet prefix checkpoints), 64K\n    ttl: 120\n",
    "    # Fast daily assistant (odana Vulkan --fast + Q8 KV + DeltaNet prefix checkpoints), 128K\n"
    "    ttl: 120\n"
    "    aliases: [qwen3.5-9b-128k]\n"
    "    filters:\n"
    "      setParamsByID:\n"
    "        # Open WebUI's background summaries: no thinking, focused sampling\n"
    "        qwen3.5-9b-fast:\n"
    "          temperature: 0.3\n"
    "          top_p: 0.9\n"
    "          chat_template_kwargs:\n"
    "            enable_thinking: false\n",
)
swap("--ctx 65536 --alias qwen3.5-9b\n", f"--ctx 131072 --alias qwen3.5-9b\n      {DISK}\n")
swap(
    "    # Tool-calling & reasoning model (odana, UD-Q2_K_XL, Q8 KV, 64K: fits 12 GB, RESEARCH 32)\n    ttl: 120\n",
    "    # Tool-calling & reasoning model, also the coding agent's (odana, UD-Q2_K_XL, Q8 KV).\n"
    "    # 96K: 11.5 GB of 12 with the desktop running (measured 2026-12-12)\n"
    "    ttl: 120\n"
    "    aliases: [inkling-2-mini-96k, inkling-2-mini-32k]\n",
)
swap("--ctx 65536 --alias inkling-2-mini\n", f"--ctx 98304 --alias inkling-2-mini\n      {DISK}\n")
path.write_text(text, encoding="utf-8")

edit(
    "setup_opencode.sh",
    [
        (
            'MODELS=("${AGENT_MODEL}:${AGENT_CTX}:16384" "inkling-2-mini:65536:16384"\n'
            '        "qwen3.5-9b:65536:16384" "qwen3.5-9b-128k:131072:16384" "qwen3.5-4b-128k:131072:16384")\n',
            'MODELS=("${AGENT_MODEL}:${AGENT_CTX}:16384" "qwen3.5-9b:131072:16384" "qwen3.5-4b-128k:131072:16384")\n',
        )
    ],
)
edit("ocak.env", [("AGENT_MODEL=inkling-2-mini-96k", "AGENT_MODEL=inkling-2-mini")])
edit(
    "setup_rpi.sh",
    [
        (
            "    # Uzun sohbetlerde düşünmesiz hızlı qwen3.5-9b-fast (--reasoning-budget 0) ile özetle/sıkıştır\n",
            "    # Uzun sohbetleri qwen3.5-9b-fast ile özetle: qwen3.5-9b'nin düşünmesiz adı (aynı süreç,\n"
            "    # model yeniden yüklenmez; llama-swap-pc-odana.yaml)\n",
        ),
        (
            "    # Sohbet sıkıştırma eşiği: bağlamın ~%75i (PC odana profilleri 64K, Bonsai 32K).\n"
            '    compact_thresholds = {"qwen3.5-9b": 48000, "inkling-2-mini": 48000, "bonsai-2.5-27b": 24000}\n',
            "    # Sohbet sıkıştırma eşiği: bağlamın ~%75i (qwen3.5-9b 128K, inkling-2-mini 96K, Bonsai 32K).\n"
            '    compact_thresholds = {"qwen3.5-9b": 96000, "inkling-2-mini": 72000, "bonsai-2.5-27b": 24000}\n',
        ),
    ],
)
print("ok")
