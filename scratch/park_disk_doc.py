"""Architecture note: disk as a second tier for parked conversations (evaluated)."""

from pathlib import Path

path = Path("/home/aspendos/claude_zone/odana/docs/ARCHITECTURE.md")
text = path.read_text(encoding="utf-8")
EDITS = [
    (
        "  - Bir park, yeni parkın öneki ise (aynı sohbetin eski turu) atılır.\n",
        "  - Bir park, yeni parkın öneki ise (aynı sohbetin eski turu) atılır.\n"
        "- **Diske taşırma (2026-12-12, değerlendirildi, yapılmadı).** Ölçüm (`scratch/disk_swap_probe.ps1`, E: = Samsung\n"
        "  870 EVO SATA, 1,5 GB ≈ 75K token'lık Inkling sohbeti, Q8 KV ~20 KB/token tahmini):\n\n"
        "  | Yol | Süre |\n"
        "  |---|---|\n"
        "  | Baştan işleme (~550 tok/s) | ~136 s |\n"
        "  | RAM'den geri yükleme (park kopyası 89,9 MB / 28 ms'den) | ~0,5 s |\n"
        "  | Diskten okuma (498 MB/s, önbelleksiz) | 3,0 s |\n"
        "  | Diske yazma (341 MB/s, write-through) | 4,4 s |\n\n"
        "  Disk, baştan işlemeden ~45 kat, RAM disk'ten ~6 kat hızlı. Karar: RAM birinci kat, disk yalnız **RAM sınırından\n"
        "  atılan** sohbetler için ikinci kat (her parkta yazmak hem turu 4 s uzatır hem SSD'yi boşuna yıpratır).\n"
        "  4096 MB RAM iki tam 75K sohbet tutar; ana oturum + tek alt ajan sığar, birkaç uzun alt ajanda disk gerekir.\n"
        "  Yapılırsa: `--cache-disk DIR --cache-disk-mb N`; arka plan yazıcısı; dosya başlığında model + KV biçimi özeti\n"
        "  (başka modelin dosyası yüklenmesin); açılışta ve sınır aşılınca silme (dosyalar konuşma içeriğinden türer).\n"
        "  Ek kazanç: llama-swap modeli boşaltınca (`ttl: 120`) ya da Oyun Modu'ndan sonra oturum kaldığı yerden sürebilir;\n"
        "  bunun için süreç kapanırken de yazmak gerekir (llama-swap'ın süreci nasıl durdurduğuna bakılmadı).\n"
        "  İşletim sisteminin takas dosyasına bırakmak (sınırsız RAM ayırmak) seçilmedi: hangi sayfanın ne zaman yazıldığı\n"
        "  denetlenemez ve PC'deki öteki programları da takasa iter.\n",
    ),
    (
        "  `odana_context_tokens` (motorun tuttuğu dizi), `odana_parked_tokens`,",
        "  `odana_context_tokens` (motorun tuttuğu dizi), `odana_parked_sequences`, `odana_parked_tokens`,",
    ),
]
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"{text.count(old)} matches for {old[:60]!r}")
    text = text.replace(old, new)
path.write_text(text, encoding="utf-8")
print("ok")
