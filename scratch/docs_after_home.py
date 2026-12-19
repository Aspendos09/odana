"""Docs after the home-setup round: odana PENDING_CHECKS (own section), ocak docs."""

from pathlib import Path

ODANA = Path("/home/aspendos/claude_zone/odana")
OCAK = Path("/home/aspendos/claude_zone/ocak")

# --- odana: replace this session's OpenCode section ---------------------------
path = ODANA / "docs/PENDING_CHECKS.md"
text = path.read_text(encoding="utf-8")
start = text.index("## OpenCode V2 + Inkling ajan ölçümü (2026-12-11/12 gece")
text = text[:start] + """## OpenCode V2 + yerel model: uzun görevler (2026-12-11/12)

Soru: "Bu repoda bir hata var mı?" Repo: ocak'ın dondurulmuş kopyası (2 bilinen `_forward` hatası). Veri `~/oc_bench/`,
betikler `scratch/oc_*.sh`, `scratch/oc_db_*.py`.

**Gece koşusu cevapsız kaldı.** Nedenleri OpenCode'un veritabanından çıkarıldı (o geceki "özetleme döngüsü yok" notu
yanlıştı): oturum başına 6-7 özetleme, arka plan özetini beklerken 75-190 s'lik duraklamalar, 8192 token'lık cevap
sınırı, tokenizer düzeltmesi olmayan ikili. Ayarlar `ocak/setup_opencode.sh`'de düzeltildi.

| Koşu (her biri tek kez) | Süre | Özetleme | Sonuç |
|---|---|---|---|
| Inkling 96K, tek oturum | 18 dk | 0 | cevap var; bilinen 2 hatadan 1'i |
| Inkling 96K, 2 alt ajan istenerek, 3 dosya | 42 dk | 0 | cevap var; `safe_search_proxy`'de 2 gerçek atlatma + günlük sızıntısı (doğrulandı, ocak'ta düzeltildi); `embed_failover`'daki bilinen 2 hata yok |
| Qwen3.5-9B 128K | 20 dk | 2 | cevap var ama "hatasız" diyor: bilinen hatalar yok |
| Qwen3.5-4B 128K | 1 dk | 0 | hangi hatayı kastettiğini sordu |

Açık kontroller:
- [ ] Zorla özetlemeli koşu (48K bildirilen) ve 57 dosyalık, 8 hata ekilmiş repo (`big_src`, anahtar `big_key.json`).
- [ ] Her koşu tek kez yapıldı; Inkling sonucu tekrar edilmeli.
- [ ] `--cache-disk`: RAM sınırından (4 GB) taşan uzun alt ajanlarla GPU ölçümü; ttl ile kapanıştan sonra ajan oturumu.
- [ ] `live_state` (park edilen sohbetin cevabından sonra sürmesi) GPU'da ayrıca ölçülmedi, yalnız CPU testinden geçti.
- [x] IQ4_NL (ggml 20) eklendi, GPU testleri geçti (2026-12-12). Inkling UD-IQ3_XXS yüklenip denenmedi; ağırlıklar 10,86 GiB,
      masaüstü açıkken KV'ye ~0,3 GiB kalır (hesap), ajan için uygun değil.

### Ev senaryosu: önce / sonra (2026-12-12, Qwen3.5-9B, `scratch/home_scenario.py`)

İki kişi sırayla ~8K token'lık belgeyle sohbet eder, Open WebUI birini özetler, sonra model bellekten boşaltılır.

| Adım | Önce (32b5c68, ayrı profiller) | Sonra |
|---|---|---|
| ilk sorular (A, B) | 9,8 / 8,5 s | 9,7 / 8,6 s |
| ikinci sorular (A, B) | 0,5 / 0,6 s | 0,6 / 0,7 s |
| arka plan özeti | 15,6 s | 1,2 s |
| özetten sonra B | 13,7 s | 0,7 s |
| boşaltmadan sonra A (model yükleme dahil), B | 14,4 / 9,0 s | 5,2 / 1,2 s |
| toplam | 72,0 s | 27,8 s |

Kazancın iki kaynağı var: odana'nın sohbetleri RAM'de ve diskte tutması, ve llama-swap'ta model başına tek süreç
(`setParamsByID`). Inkling 96K'da `bge-m3` ile birlikte 12 GB'ı aştı (cevap 2,9 → 4,9 s); 80K'da sığıyor (2,99 s).
"""
path.write_text(text, encoding="utf-8")


def edit(name: str, pairs: list[tuple[str, str]]) -> None:
    p = OCAK / name
    t = p.read_text(encoding="utf-8")
    for old, new in pairs:
        if t.count(old) != 1:
            raise SystemExit(f"{name}: {t.count(old)} matches for {old[:70]!r}")
        t = t.replace(old, new)
    p.write_text(t, encoding="utf-8")


edit(
    "ODANA_ENTEGRASYON.md",
    [
        (
            "| `qwen3.5-9b` (64K), `qwen3.5-9b-128k`, `qwen3.5-9b-fast` (32K, düşünmesiz) | `odana_server.exe` (`--vulkan --fast --kv-q8`) | ~60 t/s; DeltaNet durum önbelleği sayesinde çoklu turda önek yeniden işlenmez; yan istekte ana sohbet park edilir |\n"
            "| `inkling-2-mini` (64K), `inkling-2-mini-32k` | `odana_server.exe` (`--vulkan --fast --kv-q8`), UD-Q2_K_XL | ~73 t/s, 64K'da ~10,2 GB VRAM; odana'da `--reasoning-budget` yok, cevap `--max-tokens` ile sınırlı |\n"
            "\n"
            "**2026-12-10 notları:**",
            "| `qwen3.5-9b` (128K); öteki adları `qwen3.5-9b-128k` ve `qwen3.5-9b-fast` (düşünmesiz) | `odana_server.exe` (`--vulkan --fast --kv-q8`) | ~60 t/s; üç ad da aynı süreç |\n"
            "| `inkling-2-mini` (80K); öteki adı `inkling-2-mini-32k` | `odana_server.exe` (`--vulkan --fast --kv-q8`), UD-Q2_K_XL | ~73 t/s; 11,3 GB VRAM, `bge-m3` ile birlikte 11,6 GB; cevap `--max-tokens` ile sınırlı |\n",
        ),
        (
            "## 3. GPU Müsait Olunca Kurulum Adımları\n",
            "**2026-12-10 notları:** `odana_server` `--temp/--top-p/--top-k/--min-p/--no-thinking` bayraklarını kabul ediyor. PC'de `llama-swap-hidden.vbs` ve `start_llm.bat` bu dosyayı kullanıyor (eski hâlleri `.bak`). Pi'de Open WebUI web okuyucusu Playwright'a bağlı (`setup_rpi.sh --with-playwright`): JavaScript ile dolan sayfalar (ör. MGM) okunabiliyor.\n"
            "\n"
            "**2026-12-12: sohbetler kaldığı yerden sürüyor.**\n"
            "- **Model başına tek süreç.** Önceden `qwen3.5-9b-fast` ayrı profildi: Open WebUI'nin arka plan özeti modeli iki kez yeniden yükletiyor, sohbet önbelleğini de siliyordu. Şimdi aynı süreçte yalnız istek ayarı değişiyor (`setParamsByID`).\n"
            "- **RAM:** odana, sırayla yazan kişilerin ve ajanların en çok 4 sohbetini 4 GB içinde hazır tutar.\n"
            "- **Disk:** 2 sn boşta kalınca sohbet `E:\\local-llm\\chats` altına yazılır. Model 2 dakika sonra ya da Oyun Modu'nda boşaltılsa da sohbet baştan işlenmez. En çok 8 GB; 7 gün kullanılmayan silinir. **Dosyalar ev halkının sohbetlerinden türer;** istemiyorsan profilden `--cache-disk ... --cache-disk-mb 8192` kısmını çıkar, klasörü sil.\n"
            "- **Ölçüm** (iki kişi, özet, boşaltma): toplam 72,0 → 27,8 s. Özetten sonraki soru 13,7 → 0,7 s.\n"
            "\n"
            "## 3. GPU Müsait Olunca Kurulum Adımları\n"
            "\n"
            "Kısa yol: `bash deploy_odana.sh` (aşağıdaki 1-3. adımları yapar).\n",
        ),
    ],
)
readme = (OCAK / "README.md").read_text(encoding="utf-8")
a = readme.index("- **Kodlama ajanı (OpenCode, yerel Inkling 2 Mini, 64K):**")
b = readme.index("Ayrıntı: `EV_LLM_KURULUM_DOKUMANTASYONU.md` bölüm 7.", a)
readme = (
    readme[:a]
    + """- **Kodlama ajanı (OpenCode, yerel Inkling 2 Mini, 80K):**
  ```bash
  bash setup_opencode.sh                          # WSL'e
  bash setup_opencode.sh aspendos@192.168.1.193   # Pi'ye (model yine PC'de çalışır)
  ```
  Ajan isteği yönlendiriciden (`:8089`) geçer: Oyun Modu açıkken PC modeli istenirse
  yönlendirici 503 döner, GPU'ya dokunulmaz; Pi bu modeli sunmadığı için oraya da gitmez.
- **"Bu repoda hata var mı?" gibi uzun ve belirsiz işler:** tek oturumda sorulabilir (2026-12-12). Küçük repo
  ~20 dk, üç dosyaya alt ajanlarla bakmak ~40 dk sürdü. Bulgular yararlı ama eksik olabilir: aynı koşular
  bilinen iki hatayı birlikte bulamadı. Daha ayrıntılı tarama için dosya başına oturum:
  ```bash
  bash agent_review.sh /yol/repo            # her dosya ayrı oturum, sonra birleştirme (~3,5 saat / 13 dosya)
  cat /yol/repo/.review/ANSWER.md
  ```
  """
    + readme[b:]
)
(OCAK / "README.md").write_text(readme, encoding="utf-8")
edit(
    "EV_LLM_KURULUM_DOKUMANTASYONU.md",
    [
        (
            "odana `docs/PENDING_CHECKS.md`). Cline'daki bozuk argüman ve okuma döngüsü OpenCode'da görülmedi. Küçük modelle\n"
            "tek oturum ise cevapsız kalıyor; işe yarayan yöntem dosya başına ayrı oturum açmak.\n",
            "odana `docs/PENDING_CHECKS.md`). Cline'daki bozuk argüman ve okuma döngüsü OpenCode'da görülmedi. O gece tek\n"
            "oturum cevapsız kaldı; ayarlar ve odana düzeltildikten sonra (12 Aralık) tek oturum da, alt ajanlı oturum da\n"
            "işi bitirdi. Model ince mantık hatalarını yine kaçırabiliyor: \"hata yok\" demesi kanıt değildir.\n",
        ),
        (
            "- **IQ3 profili** (`inkling-2-mini-iq3`) henüz açılmıyor: dosyadaki IQ4_NL tensör tipini odana Vulkan desteklemiyor.\n",
            "- **IQ3 profili** (`inkling-2-mini-iq3`) ajan için uygun değil: ağırlıklar ekran kartını doldurur, uzun sohbete yer\n"
            "  kalmaz (hesap; yüklenip denenmedi).\n"
            "- **Alt ajanlar** açık: odana ana oturumu ve alt ajanları aynı anda önbellekte tutar. Uzun görev kuralları\n"
            "  `~/.config/opencode/AGENTS.md` (kaynağı `opencode_AGENTS.md`).\n",
        ),
    ],
)
print("ok")
