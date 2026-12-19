"""PENDING_CHECKS + ARCHITECTURE 4.7.5: the results of 2026-12-12 afternoon."""

import re
import subprocess
from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/odana")


def edit(name, pairs):
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:80]!r}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


ceiling = Path("/mnt/e/odana_tmp/ceiling.log").read_text()
rows = re.findall(r"slots=(\d) decode together=([\d.]+) t/s \(([\d.]+)x\) per slot=([\d.]+)", ceiling)
if len(rows) != 4:
    raise SystemExit(f"ceiling not complete: {rows}")
table = "\n".join(f"  | {s} | {t.replace('.', ',')} t/s ({x.replace('.', ',')}x) | {p.replace('.', ',')} t/s |" for s, t, x, p in rows)
edit("docs/ARCHITECTURE.md", [(
    "- **Karar ölçütü:** önce tavan ölçülür (`scratch/parallel_ceiling.py`: llama-server, Qwen3.5-4B, 1/2/4/6 yuva).\n",
    "- **Ölçülen tavan (2026-12-12, `scratch/parallel_ceiling.py`: llama-server b12628, Qwen3.5-4B Q4_K_M, RX 6700 XT,\n"
    "  yuva başına ~2,5K istem + 300 token; tek koşu):**\n\n"
    "  | Yuva | Decode, hepsi birlikte | Yuva başına |\n  |---|---|---|\n" + table + "\n\n"
    "- **Orkestra için sonuç:** kazanç var ama küçük Qwen'ler hata bulma görevine yetmiyor (PENDING_CHECKS, dosya başına\n"
    "  inceleme tablosu). Paralel çalışma önce aynı anda soran ev halkı ve yan istekler (başlık, özet) için değerli.\n")])
edit("docs/PENDING_CHECKS.md", [
    ("| Qwen3.5-9B 128K | 20 dk | 2 |",
     "| Inkling 80K, 57 dosya, 8 ekili hata (düşünme 0,9) | 64 dk, durduruldu | 5 | cevap yok; alt ajanlar 8 hatanın 4'ünü fark etti, 2'sinin satırına gelmemişti |\n"
     "| Qwen3.5-9B 128K | 20 dk | 2 |"),
    ("- [ ] 57 dosyalık, 8 hata ekilmiş repo (`big_src`, anahtar `big_key.json`): koşu 2026-12-12 14:01'de başladı.\n",
     "- [x] Düşünme seviyesi (`scratch/review_probe.py`, 8 ekili dosya tek tek, araçsız; `review_score.py` ilk 5 satırı sayar):\n"
     "      Inkling low 7/8 ve 8/8 (9 ve 16 dk), medium 5/8 (19 dk, 3 dosyada 12.000 token'lık sınırda kaldı), Qwen3.5-9B\n"
     "      düşünmesiz 4/8 (36 yanlış satır), Qwen3.5-4B düşünmesiz satır olarak 3/8, gerekçesi doğru 1/8. OpenCode artık low.\n"
     "- [ ] 57 dosyalık görev low + 64K + alt ajan başına en çok 6 dosya ile: koşu 2026-12-12'de başladı (`stress_r5_inkling_big_low`).\n"
     "- [x] Inkling 80K masaüstü programları açıkken karta sığmıyor: paylaşımlı bellek 487 MB, 39,5 t/s; 64K 67,0, 48K 66,8,\n"
     "      32K 67,3 t/s (`scratch/ctx_speed_probe.py`). ocak 64K'ya çekildi. Sunucu taşmayı kendisi fark edip uyarmıyor.\n"
     "- [x] İstemci gidince üretim sürüyordu; düzeltildi, llama-swap üzerinden denendi: kesilen cevaptan sonraki istek 0,4 s.\n"),
    ("İşlemci kısmı 0,87 → 0,20 ms oldu\n      (WSL); Windows sunucusunda ölçülmedi.", "İşlemci kısmı 0,87 → 0,20 ms oldu\n      (WSL); Windows sunucusunda `sample_ms` 0,6 ms/token."),
])


def git(*args):
    r = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True)
    if r.returncode:
        raise SystemExit(r.stdout + r.stderr)
    return r.stdout


git("add", "docs/ARCHITECTURE.md", "docs/PENDING_CHECKS.md", "scratch/review_probe.py", "scratch/review_score.py", "scratch/ctx_speed_probe.py",
    "scratch/parallel_ceiling.py", "scratch/abort_live.py")
print(git("diff", "--cached", "--stat"))
git("commit", "-q", "-m", "Docs: little thinking finds more bugs, 80K spills, what parallel chats would give; the probes behind them",
    "-m", "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
print(git("log", "--oneline", "-1"), ceiling)
