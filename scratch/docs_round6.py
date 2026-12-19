"""PENDING_CHECKS: result of the 57-file run with little thinking; the 64K speed
claim corrected."""

import subprocess
from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/odana")
path = ROOT / "docs/PENDING_CHECKS.md"
lines = path.read_text(encoding="utf-8").split("\n")


def replace_item(start, new):
    """Replaces one list item (its first line contains start) and its indented lines."""
    at = [i for i, x in enumerate(lines) if start in x]
    if len(at) != 1:
        raise SystemExit(f"{len(at)} matches for {start!r}")
    end = at[0] + 1
    while end < len(lines) and lines[end].startswith("      "):
        end += 1
    lines[at[0]:end] = new


replace_item("- [ ] 57 dosyalık görev low + 64K", [
    "- [x] 57 dosyalık görev low + 64K + alt ajan başına en çok 6 dosya (`stress_r5_inkling_big_low`, 2026-12-12): 60 dk sınırında",
    "      kesildi, son rapor yok. 8 hatanın 5'i fark edildi (rtl_margin, gate, timebase, battery, flight), 3'ü notlara ve ara",
    "      cevaba geçti. Ana ajan 10 alt ajanı aynı anda başlattı; kalan günlükteki 107 istekte süre: decode %63, istem %37",
    "      (disk yüklemesi 127 s). Kural metni sıralı çalışmayı ve `NOTES.md` işaretlemesini sağlamadı.",
])
replace_item("- [x] Inkling 80K masaüstü programları açıkken", [
    "- [x] Inkling karta sınırda sığıyor: taşınca ~40 t/s, taşmayınca 67-69 t/s. 64K aynı gün iki durumda da görüldü (paylaşımlı",
    "      bellek 4 MB ya da 250-500 MB); masaüstü programlarına bağlı olduğu tahmin, kanıtlanmadı. Sahibinin kararı: PC",
    "      kullanılırken olan taşmayla uğraşılmayacak. 57 dosyalık koşu ~39 t/s ile geçti.",
])
path.write_text("\n".join(lines), encoding="utf-8")


def git(*args):
    r = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True)
    if r.returncode:
        raise SystemExit(r.stdout + r.stderr)
    return r.stdout


git("add", "docs/PENDING_CHECKS.md")
print(git("diff", "--cached", "--stat"))
git("commit", "-q", "-m", "Docs: result of the 57-file agent run with little thinking; 64K speed claim corrected",
    "-m", "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
print(git("log", "--oneline", "-1"))
