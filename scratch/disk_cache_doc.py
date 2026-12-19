"""Architecture 4.7.4: conversations kept on disk (design before code)."""

from pathlib import Path

path = Path("/home/aspendos/claude_zone/odana/docs/ARCHITECTURE.md")
text = path.read_text(encoding="utf-8")


def swap(old: str, new: str) -> None:
    global text
    if text.count(old) != 1:
        raise SystemExit(f"{text.count(old)} matches for {old[:70]!r}")
    text = text.replace(old, new)


swap("- **Diske taşırma (2026-12-12, değerlendirildi, yapılmadı).** Ölçüm", "- **Diske taşırma (2026-12-12; tasarım bölüm 4.7.4).** Ölçüm")
start = text.index("  Yapılırsa: `--cache-disk DIR --cache-disk-mb N`; arka plan yazıcısı;")
end = text.index("  İşletim sisteminin takas dosyasına bırakmak")
text = text[:start] + text[end:]

SECTION = """#### 4.7.4 Sohbetleri diskte tutmak (2026-12-12)

Amaç: (1) RAM sınırından taşan sohbet kaybolmasın; (2) model bellekten atılınca (llama-swap `ttl`, Oyun Modu, çökme,
PC'nin kapanması) ajan oturumu kaldığı yerden sürsün. Yalnız `--cache-disk DIR` verilirse açıktır.

**Kapanışa bağımlı değil.** llama-swap Windows'ta süreci `taskkill` ile durduruyor; kapanırken yazmaya zaman kalacağı
garanti değil. Bunun yerine sunucu **boşta kalınca** yazar: son istekten `kIdleSaveDelay` (2 s) sonra, parça parça.
Her parçadan sonra yeni bağlantı var mı diye bakılır; varsa yazma bırakılır, sonraki boşlukta sürer.

```mermaid
flowchart LR
  R[istek biter] --> I{2 s boşta?}
  I -- evet --> S[1024 satırlık parçayı diske yaz]
  S --> C{yeni bağlantı?}
  C -- yok, parça var --> S
  C -- yok, bitti --> M[meta dosyası: token'lar + durum<br/>tmp yaz, yeniden adlandır]
  C -- var --> P[isteği işle]
  N[yeni istem] --> U{RAM'deki parklar}
  U -- daha kısa --> D{diskte tam önek?}
  D -- evet --> L[satırları + durumu yükle, cache=disk]
```

- **Ne saklanır:** sohbetin en uzun geçmiş checkpoint'i: token'ları `T` (n tane), özyinelemeli durum ve KV satırları
  `[0, n)`. Checkpoint'ten sonraki satırlar saklanmaz: durum olmadan kullanılamazlar.
- **Artımlı:** yeni `T`, diskteki `T₀`'ın devamıysa yalnız `[n₀, n)` satırları yeni parça olarak eklenir. Bir ajan turu
  ~2K token = ~40 MB yazar, sohbetin tümünü değil.
- **Dosyalar** (`native/server/chat_store`): `<model özeti>-<sohbet>.meta` (başlık, parça listesi, token'lar, durum) ve
  `<model özeti>-<sohbet>-<ilk satır>.rows` (motorun `SaveKvRows` düzeni). Önce parçalar, en son meta `tmp` +
  yeniden adlandırma ile: yarım kalan kayıt hiç görünmez. Açılışta sahipsiz parçalar silinir.
- **Model özeti:** biçim sürümü, dosya boyu, GGUF başlığı ve dosyaya yayılmış örnek bloklar, arka uç bilgisi, satır ve
  durum baytı (FNV-1a 64). Başka model, başka KV biçimi ya da başka GPU'nun dosyası hiç yüklenmez. Durumun ya da
  satırın anlamı değişirse `kStoreVersion` artırılır.
- **RAM ile ilişki:** RAM sınırından atılan park diske yazılır (istek içinde, ~4 s; baştan işleme ~136 s). `--cache-ram 0`
  ile her park doğrudan diske gider.
- **Yükleme:** diskteki `T` yeni istemin tam öneki olmalı ve RAM'deki en iyi başlangıçtan en az `kMinParkTokens` uzun
  olmalı. Üzerine yazılacak satırlar önce `ProtectRows` ile korunur. Okuma hatasında kayıt silinir, istem baştan işlenir:
  cevap hiçbir zaman bozuk satırlarla üretilmez.
- **Sınır ve gizlilik:** dosyalar konuşma içeriğinden türer. Toplam `--cache-disk-mb` (varsayılan 8192) aşılınca en eski
  kullanılan sohbet silinir; 7 günden eskiler açılışta silinir. Görüntü içeren sohbetler saklanmaz (token yerine
  sürece özgü sahte kimlik taşırlar).
- **Test:** `tests/test_server_cache_disk.py` (küçük model, CPU): öldürülen sunucudan sonra sürdürme, artımlı ekleme,
  başka model, bozuk dosya, boyut sınırı, RAM'den taşma. Her cevap baştan işlenmiş çalıştırmayla aynı olmalı.

"""
anchor = "#### 4.7.3 Performans kaydı ve metrikler (2026-12-11)\n"
rest = text.index(anchor) + len(anchor)
next_heading = min(i for i in (text.find("\n### ", rest), text.find("\n#### ", rest)) if i > 0) + 1
text = text[:next_heading] + SECTION + text[next_heading:]
path.write_text(text, encoding="utf-8")
print("ok")
