"""ocak settings: disk cache for the agent profiles, subagents allowed again."""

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


DISK = "\n      --cache-disk ${chats} --cache-disk-mb 8192"
edit(
    "llama-swap-pc-odana.yaml",
    [
        (
            '  models: "E:\\\\local-llm\\\\models"\n',
            '  models: "E:\\\\local-llm\\\\models"\n'
            "  # Coding-agent chats kept on disk, so a session goes on after ttl or game mode\n"
            "  # unloaded the model. The files hold what was said: only the agent profiles\n"
            "  # write them, at most 8 GB, deleted after 7 days without use.\n"
            '  chats: "E:\\\\local-llm\\\\chats"\n',
        ),
        ("--ctx 131072 --alias qwen3.5-9b-128k\n", "--ctx 131072 --alias qwen3.5-9b-128k" + DISK + "\n"),
        ("--ctx 131072 --alias qwen3.5-4b-128k\n", "--ctx 131072 --alias qwen3.5-4b-128k" + DISK + "\n"),
        ("--ctx 98304 --alias inkling-2-mini-96k\n", "--ctx 98304 --alias inkling-2-mini-96k" + DISK + "\n"),
        (
            "    # Same as inkling-2-mini with UD-IQ3_XXS (10.86 GiB, KLD between Q2 and Q3; fit at 64K Q8 KV unmeasured)\n"
            "    # NOT LOADABLE YET (2026-12-12): the file has IQ4_NL tensors, odana Vulkan lacks that type.\n",
            "    # Same as inkling-2-mini with UD-IQ3_XXS (KLD between Q2 and Q3). Not for agents: the weights\n"
            "    # take 10.86 GiB, which leaves ~0.3 GiB for KV with the desktop running (calculated, not loaded).\n",
        ),
    ],
)
edit(
    "setup_opencode.sh",
    [
        (
            "  // Alt ajan yok: sunucu tek sohbeti önbellekte tutar. Alt ajanla ana oturum sırayla birbirinin\n"
            "  // önbelleğini siliyordu (adım 5 s -> 60-160 s) ve aynı not dosyasına yazıyorlardı (2026-12-12).\n"
            '  "permissions": [{ "action": "subagent", "resource": "*", "effect": "deny" }],\n',
            "",
        )
    ],
)
edit(
    "opencode_AGENTS.md",
    [
        (
            "   prints 0), write the final answer from the notes in the user's language and\n"
            "   stop. Do not write it earlier.\n",
            "   prints 0), write the final answer from the notes in the user's language and\n"
            "   stop. Do not write it earlier.\n"
            "10. Subagents: name the files to work on and a notes file of its own,\n"
            "    `.opencode/notes-<topic>.md`, in the task you give. Copy what it found\n"
            "    into NOTES.md yourself. If you ARE a subagent: work only on the files in\n"
            "    your task, never write to `.opencode/NOTES.md`, and end with your findings\n"
            "    (file:line, what, why).\n",
        )
    ],
)
print("ok")
