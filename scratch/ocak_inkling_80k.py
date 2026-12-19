"""ocak: Inkling at 80K, so a document search (bge-m3) fits beside it on the GPU."""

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


edit(
    "llama-swap-pc-odana.yaml",
    [
        (
            "    # 96K: 11.5 GB of 12 with the desktop running (measured 2026-12-12)\n",
            "    # 80K, not more: at 96K the GPU was full (11.6 of 12 GB) and a document search\n"
            "    # (bge-m3) spilled into shared memory, slowing replies by 1.7x (measured 2026-12-12)\n",
        ),
        ("    aliases: [inkling-2-mini-96k, inkling-2-mini-32k]\n", "    aliases: [inkling-2-mini-32k]\n"),
        ("--ctx 98304 --alias inkling-2-mini\n", "--ctx 81920 --alias inkling-2-mini\n"),
    ],
)
edit("ocak.env", [("AGENT_CTX=98304", "AGENT_CTX=81920")])
edit(
    "setup_rpi.sh",
    [
        ("inkling-2-mini 96K, Bonsai 32K", "inkling-2-mini 80K, Bonsai 32K"),
        ('"inkling-2-mini": 72000', '"inkling-2-mini": 60000'),
    ],
)
print("ok")
