"""Architecture 4.7.2/4.7.4: names as in the code, measured figures."""

from pathlib import Path

path = Path("/home/aspendos/claude_zone/odana/docs/ARCHITECTURE.md")
text = path.read_text(encoding="utf-8")
PAIRS = [
    ("son istekten `kIdleSaveDelay` (2 s) sonra", "son istekten `kIdleDelayMs` (2 s) sonra"),
    ("satır ve\n  durum baytı (FNV-1a 64).", "satır ve\n  durum baytı (64 bit özet, `HashBytes`)."),
    ("satırın anlamı değişirse `kStoreVersion` artırılır.", "satırın anlamı değişirse `kMagic` sürümü artırılır."),
    (
        "- **Test:** `tests/test_server_cache_disk.py` (küçük model, CPU): öldürülen",
        "- **Ölçüm (2026-12-12, RX 6700 XT, Inkling UD-Q2_K_XL, 96K Q8 KV, `scratch/disk_resume_probe.py`):** 35,7K\n"
        "  token'lık sohbetten sonra süreç öldürüldü, yeni süreçte ikinci tur soruldu. Diskle 3,0 s (yükleme 766 MB /\n"
        "  0,89 s; dosyalar işletim sistemi önbelleğindeydi), disksiz 64,4 s. İki kolda da cevap doğru. İlk kayıt 3,1 s\n"
        "  sürdü (2 s bekleme dahil), ikinci turun kaydı yalnız yeni satırları ekledi.\n"
        "- **Bilinen sınır:** sohbet başına bir checkpoint saklanır. İstemci geçmişin sonunu yeniden yazarsa (ör. şablon yeni\n"
        "  kullanıcı mesajında eski düşünmeyi atarsa) o checkpoint önek olmaktan çıkar ve istem baştan işlenir.\n"
        "- **Test:** `tests/test_server_cache_disk.py` (küçük model, CPU): öldürülen",
    ),
    (
        "`odana_parked_tokens`, `odana_context_max`, `odana_cache_host_bytes`",
        "`odana_parked_tokens`,\n  `odana_disk_chats`, `odana_disk_bytes`, `odana_disk_loads_total`, `odana_context_max`, `odana_cache_host_bytes`",
    ),
    ("  - `cache=prefix|ckpt|none` ve `resumed=0|1`", "  - `cache=prefix|ckpt|disk|none` ve `resumed=0|1`"),
]
for old, new in PAIRS:
    if text.count(old) != 1:
        raise SystemExit(f"{text.count(old)} matches for {old[:60]!r}")
    text = text.replace(old, new)
path.write_text(text, encoding="utf-8")
print("ok")
