"""ocak: Inkling 80K -> 64K everywhere; deploy's unload is a GET."""

from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/ocak")


def edit(name, pairs):
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:80]!r}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


edit("README.md", [("yerel Inkling 2 Mini, 80K)", "yerel Inkling 2 Mini, 64K)")])
edit("ocak.env", [("AGENT_CTX=81920", "AGENT_CTX=65536")])
yaml = (ROOT / "llama-swap-pc-odana.yaml").read_text(encoding="utf-8").splitlines(keepends=True)
at = next(i for i, x in enumerate(yaml) if "# 80K, not more: at 96K" in x)
end = next(i for i in range(at, len(yaml)) if not yaml[i].lstrip().startswith("#"))
yaml[at:end] = [
    "    # 64K, not more: with ~2 GB of desktop programs on the GPU, 80K spilled 0.5 GB into shared\n",
    "    # memory and ran at 39.5 t/s; 64K does not spill and runs at 67 t/s (2026-12-12, RX 6700 XT).\n",
    "    # If replies get slow again, look at \"shared GPU memory\" of odana_server in Task Manager.\n",
]
(ROOT / "llama-swap-pc-odana.yaml").write_text("".join(yaml), encoding="utf-8")
edit("llama-swap-pc-odana.yaml", [("--ctx 81920 --alias inkling-2-mini\n", "--ctx 65536 --alias inkling-2-mini\n")])
edit("setup_rpi.sh", [("inkling-2-mini 80K, Bonsai", "inkling-2-mini 64K, Bonsai"), ('"inkling-2-mini": 60000', '"inkling-2-mini": 46000')])
edit("ODANA_ENTEGRASYON.md", [
    ("| `inkling-2-mini` (80K);", "| `inkling-2-mini` (64K);"),
    ("~73 t/s; 11,3 GB VRAM, `bge-m3` ile birlikte 11,6 GB;", "67 t/s (2026-12-12; 80K'da kart taşıyor, 39,5 t/s); 10,4 GB VRAM;")])
edit("deploy_odana.sh", [('/unload" -Method Post -TimeoutSec 2', '/unload" -TimeoutSec 10')])
print("ok")
