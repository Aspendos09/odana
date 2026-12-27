# Faz-2 Araştırma ve Doğrulama (V&V) Ana Planı (2026-12-26)

> **Amaç:** Faz-1’de (`Exp 1–9`) tezgâh prototipi (*proof-of-concept*) düzeyinde yakaladığımız 3 özgün adayı, **literatür öncelik denetiminin** zorunlu kıldığı ayırt edici kontrollerle birlikte **üretim kalitesinde (`odana_server` Go/No-Go) ve yayınlanabilir bilimsel kanıt düzeyine** taşımak.
>
> **İlgili Belgeler:** [overnight_bleeding_edge_20261226.md](file:///home/aspendos/claude_zone/odana/docs/research/overnight_bleeding_edge_20261226.md) (Faz-1 deney sonuçları, V&V protokolü ve *prior-art* tablosu).
>
> **Değişmez Kurallar:** C++ çekirdek değişikliklerinde TDD zorunlu (`tests/test_eval_session.py`), aynı anda yalnız tek ağır GPU işi (`docs/DEV_WORKFLOW.md` §5), **sıfır NVMe aşınması ve `0 B` swap** (yalnız VRAM + Host RAM; sıcak yolda disk KV spill, geçici logit dosyası ve kesintisiz NVMe weight streaming yasak — bkz. `CLAUDE.md` ve `docs/ARCHITECTURE.md` §17.6), hiçbir zaman onaysız `commit`/`push` yok, negatif sonuçlar ve konfundlar eksiksiz raporlanır.
>
> **Öncelik İlkesi (Evrenseller Önce):** Tek bir modele (Inkling 2 Mini) bağlı çözümler ürün olarak dar kalır. Bu yüzden **1. öncelik** tüm modellerde ve mimarilerde çalışan evrensel hatlardır (`Hat B`: Kör Maskeli Doğrulama + Evrensel `probe-p3`; `Hat A`: Çok-Modelli 2→3→4-bit Entropi Faz Geçişi + Stall-Gated Termostat). Yalnız döngülü mimari ailesine özgü `Hat C` (`Pass-1 + JSD` / `tail_cos`) **ikincil bonus** konumundadır; `Hat D` (Dense Modellerde Eğitimsiz Sönümlü Döngü) ise **opsiyonel `<1 günlük` yüksek-risk/yüksek-getiri spike** olarak ayrılmıştır.

---

## Bölüm 1 — Faz-1 Özeti, Özgünlük Konumu ve Yerel Varlık Envanteri

### 1.1 Faz-1’den Devralınan Güçlü Bazlar vs Kapanan Yollar

| Durum | Yöntem | Kanıtlanmış Faz-1 Sonucu |
|---|---|---|
| **Canlı Aday (1.)** | `pass1-jsd+loop` (`Pass-1 ≥ 0,90`, `JSD ≤ 0,04` ×2 + `lcd-0.5-0.9`) | Görülmemiş `aime25-0..14`: **`12/15 (%80,0)`** vs `full 9/15 (%60,0)`, **0 regresyon**, **`−%16,1` token** (`p = 0,2475`, `n=15`) |
| **Çapraz-Aile Baz** | `probe-p3` (erken durma) | **Qwen3.5-4B** `aime25-0..9`: **`4/10 (%40,0)`** vs `full 0/10 (%0,0)`, **`−%20,1` token**, **`−%18,6` süre** (`p = 0,1206`) |
| **Güçlü Mekanizma** | Kör Maskeli / Pre-First-Mention Doğrulama (`lp_mask_all`, `lp_trunc`) | `swap_probe`: Inkling `0,53 → 0,96–0,97` (~7 300–9 600×), Qwen3.5-4B `0,50 → 0,96` (~370×); doğal `aime24-89`: **1 350×** düşüş |
| **Kilitlenme Kurtarıcı** | `thermostat` (sürekli açık PID + itme) | Başarısız AIME 2024: **`3/9`** (`80, 85, 89`), ama kolay AIME 2025’te `17/30` (vs `lcd 19/30`) → **stall-gated** şart |
| **Hızlı Döngü Bazı** | `lcd-0.5-0.9` | Başarısız AIME 2024: `2/9` (`62, 80`); görülmemiş AIME 2025: `19/30` (`full` ile eşit, `−%3,2` token). `Exp 10` güvenlik kapısı sürüyor |
| **Kapalı (Elenenler)** | `hdamp-2.0`, `soft KV`, `aitken-0.5-0.9`, `fork-tournament` | `hdamp`: `0/9` (+`0%` ek katkı); `soft KV`: `0/100` vs `100/100`; `aitken`: `0/9`, +%18 yavaş; `fork-tournament`: `5/15` |

### 1.2 Literatür Öncelik (*Prior-Art*) Konumu ve Zorunlu Ayrıştırma Yükümlülükleri

1. **Aday 3 — Ters-İşaretli Çekici Entropisi + Stall-Gated PID Termostat** → **`Gerçekten Özgün` (En Özgün Bilimsel Katkı)**
   - Lotfi et al. (`arXiv:2606.00206`) 3/4-bit modellerde *yüksek entropi* tereddütü bildirirken biz 2-bit döngülü Inkling’de *düşük öz-entropi* (`0,60` vs `0,94`, `AUROC = 0,30`) ve dışarıdaki Qwen3.5-4B altında *ters işaretli yüksek entropi* (`AUROC = 0,8624`) ölçtük.
   - **Zorunlu kontroller:** Bit-genişliği faz geçişi (`2-bit → 3-bit → 4-bit`), koşulsuz ters-EDT (`arXiv:2403.14541`) ve **DRY + min-p** (`arXiv:2407.01082`) karşılaştırması.
2. **Aday 1 — Kör Maskeli / İlk-Geçiş Öncesi Budamalı Doğrulama** → **`Özgün Birleşim / Motor-İçi Uyarlama` (En Genel Ürün Katkısı)**
   - Lanham et al. (`arXiv:2307.13702`) ve Liu et al. (`arXiv:2602.13904`, `Necessity` / `Substantivity`) üzerine kurulur; **özgün fark** aday cevap `C`’nin `<think>` içindeki **ilk geçişine çapa atarak** yankı kanalını *örnek-bazlı pre-return kapı* olarak kesmektir.
   - **Zorunlu kontroller:** **`lp_prompt_only` (`Necessity`, tüm `<think>` silinmiş)** ablasyonu, `80–120` doğal yanlış cevap havuzu ve uçtan uca **`Best-of-K`** doğruluk kazancı.
3. **Aday 2 — `Pass-1 + JSD(P1‖P3)` Yatay `<think>` Erken Durma + `tail_cos`** → **`Özgün Birleşim / Motor-İçi Uyarlama` (Döngülü Motor Optimizasyonu)**
   - Dikey *per-token* LoopCD (`arXiv:2610.02185`), Ouro (`arXiv:2510.25741`), Huginn (`arXiv:2502.05171`) ve `arXiv:2607.14427` zaten yayınlıdır. **Özgün fark:** dikey geçiş sinyallerini yatay `<think>` dizisini durdurma sertifikası olarak kullanmak (Pass-1 marjı 5,3×) ve 2. derece `tail_cos = cos(z2−z1, z3−z2)` yön sensörüdür.
   - **Zorunlu kontroller:** **`probe-p3+lcd`** vs **`pass1-jsd+lcd`** (V1 bileşen ayırma) ve `tail_cos` vs `||z3−z2||_2` / 4-gram tekrar oranı.

### 1.3 Diskte Hazır Yerel Varlık Envanteri (Sıfır İndirme)

**Veri setleri** (`tools/thinking_notes/benchmarks/data/`):
- `aime24.jsonl` (144 KB — kalibrasyon ve zor kilitlenme kümesi)
- `aime25.jsonl` (20 KB — görülmemiş AIME 2025, 30 soru)
- `math500.jsonl` (437 KB — MATH-500, Level 4–5 ölçekleme kümesi)
- `mmlu_pro_stem.jsonl` (95 KB — çoktan seçmeli STEM transfer kümesi)
- Ek olarak: `tasks.humaneval(...)` kodlama görevleri ve `ulogdoctor` temiz/hatalı dosya çiftleri.

**GGUF Modelleri** (`/mnt/e/local-llm/models/`):
- **Çapraz-nicemleme (Inkling 2 Mini ailesi):**
  - `inkling-2-mini-mainline/Inkling-2-Mini-UD-IQ2_XXS.gguf` (8,0 GB)
  - `inkling-2-mini-mainline/Inkling-2-Mini-UD-Q2_K_XL.gguf` (8,6 GB — Faz-1 ana baz)
  - `inkling-2-mini-mainline/Inkling-2-Mini-UD-IQ3_XXS.gguf` (11 GB — 3-bit geçiş noktası)
  - `inkling-2-mini-unbound/Inkling-2-Mini-Unbound-v3.1-IQ2_M.gguf` (11 GB)
- **Çapraz-mimari:**
  - `qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf` (2,6 GB — DeltaNet/yoğun)
  - `qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf` (5,3 GB — daha büyük DeltaNet/yoğun)
  - `gemma-4-12B-it/gemma-4-12B-it-Q4_0.gguf` (6,8 GB — 3. bağımsız mimari aile)
  - `bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-Q2_0.gguf` (7,2 GB — 2-bit/ternary bağımsız model)

---

## Bölüm 2 — Hat A (`Aday 3`): Nicemleme Faz Geçişi + Stall-Gated PID Termostat

### Exp P2-1 — 2-bit → 3-bit → 4-bit Entropi Faz Geçişi Deneyi
- **Hipotez:** Lotfi et al. (`2606.00206`)’ın *yüksek entropi tereddütü* ile bizim 2-bit Inkling’deki *düşük entropi çekicisi* arasındaki terslik, ağırlık nicemleme bit genişliğiyle tetiklenen bir **faz geçişidir**.
- **Modeller:** `Inkling-2-Mini-UD-IQ2_XXS`, `Inkling-2-Mini-UD-Q2_K_XL`, `Inkling-2-Mini-UD-IQ3_XXS`, `Ternary-Bonsai-2.5-27B-Q2_0`, `Qwen3.5-4B-Q4_K_M`, `Qwen3.5-9B-Q4_K_M`, `gemma-4-12B-it-Q4_0`.
- **Protokol:**
  1. Her modelde `aime25` (15–30 soru) üzerinde takılan (`max`/`loop`) vs çözülen (`stop`, doğru) düşünme izleri toplanır (mevcut Inkling & Qwen3.5-4B izleri yeniden kullanılır!).
  2. Her izin son `192` düşünme token’ı hem **öz-model** (`self_tail_neg_ent`) hem **dış hakem modeller** (`Qwen3.5-4B` ve `gemma-4-12B-it`, `ext_tail_neg_ent`) altında puanlanır.
  3. **Çıktı:** `(model, bit-width)` ekseninde `self_tail_neg_ent AUROC` ve `ext_tail_neg_ent AUROC` eğrisi; işaret tersliğinin (`<0,50` → `>0,50`) kırıldığı bit genişliği tespit edilir.

### Exp P2-2 — C++ `odana_eval10.exe` Stall-Gated PID Termostat vs DRY+Min-P
- **C++ API genişletmesi (`native/eval_session.h` `Generate()` ve `tools/thinking_notes/session.py`):**
  - **Stall-gate parametreleri** *(kilitlenme yokken baz hatla **bit-birebir** aynı token çıktısı)*:
    - `gate_ent` *(vars. `0,0` = kapalı; öneri `0,45`)*: EMA entropi bu eşiğin altına düşerse sayaç artar.
    - `gate_streak` *(vars. `24`)*: ardışık düşük-entropi adımı sonrası kapı açılır.
    - `gate_cos` *(vars. `0,0`; döngülü modellerde opsiyonel `0,02`)*: `early_logits_`, `mid_logits_`, `logits_` üzerinden `cos(z2−z1, z3−z2) < gate_cos` olduğunda kapıyı doğrudan tetikler.
    - `cool_ent` *(vars. `0,75`)* ve `cool_after` *(vars. `16`)*: histerezis ile salınımsız kapama (normal üretime geri dönüş).
    - **Telemetri dönüş alanları:** `gate_trips`, `gated_steps` (mevcut `ent_mean`, `temp_mean`, `repel_steps`’e ek).
  - **Adil baz hat kontrolleri (aynı C++ ikilisinde):**
    - `min_p` (`arXiv:2407.01082`, vars. `0,0`)
    - `dry_mult`, `dry_base`, `dry_len` (n-gram DRY dizi tekrar cezası, vars. `0,0`)
- **TDD şartı (`tests/test_eval_session.py`):**
  1. Kapalı/uykuda kapı (`gate_ent=0,45`, yüksek entropili dizide) → baz hat ile **bit-birebir aynı token ID dizisi**.
  2. Düşük entropili yapay kilitlenme → `gate_trips >= 1`, `gated_steps > 0` ve sıcaklık yükseliyor.
  3. `min_p` ve `dry_mult` → NumPy oracle ile birebir eşleşme.
- **Deney matrisi:** `9` başarısız AIME 2024 + `30` görülmemiş AIME 2025 + `60` MATH-500 L5 üzerinde 6 kol:
  `full`, `lcd-0.5-0.9`, `thermostat` (sürekli açık / koşulsuz ters-EDT), `stall-gated-thermostat`, `stall-gated+lcd`, `dry+min_p`.
- **Geçiş kriteri:** AIME 2025’te **`≥19/30`** (`lcd`’ye karşı 0 kayıp), başarısız AIME 2024’te **`≥3/9`** kurtarma ve birebir tekrar içermeyen *anlamsal döngülerde* `dry+min-p`’den üstün çıkış.

---

## Bölüm 3 — Hat B (`Aday 1`): Kör Maskeli Doğrulama Doğal Hata & Canlı `Best-of-K` V&V

### Exp P2-3 — Doğal Yanlış Cevap Havuzu + `Necessity` Ablasyonu
- **Veri havuzu:** 3 model ailesinden (`Inkling-2-Mini Q2_K_XL`, `Qwen3.5-4B/9B-Q4_K_M`, `gemma-4-12B-it-Q4_0`) `aime25`, `math500` (Level 4–5) ve `mmlu_pro_stem` üzerinde tamamlanmış **`80–120` doğal yanlış** + eş sayıda doğal doğru iz toplanır.
- **6 skorun başa baş kıyası:**
  1. `lp_unmask` (maskesiz — eski kopyalama tuzağı)
  2. `lp_mask_tail` (yalnız son 1 200 karakter maskeli)
  3. **`lp_prompt_only` (`Necessity`, Liu et al. `arXiv:2602.13904` — tüm `<think>` silinmiş!)**
  4. `lp_mask_all` (tüm `C` kopyaları `[?]` ile maskeli)
  5. `lp_trunc` (`C`’nin **ilk** geçişinden hemen öncesi bırakılmış)
  6. `drop_all = lp_mask_all − lp_unmask`
- **Hata taksonomisi:** Her doğal yanlış cevap elle/kural-yardımlı iki sınıfa ayrılır:
  - *(i) Geç hesap / kopyalama / son adım kayması* (beklenen yakalama: yüksek)
  - *(ii) Erken kavramsal / yanlış denklem kurulumu* (beklenen yakalama: düşük — dürüst kapsam sınırı ölçülür!)
- **Geçiş kriteri:** `lp_trunc` / `lp_mask_all`, doğal yanlışlarda hem `lp_unmask` hem de **`lp_prompt_only` (`Necessity`)** skorunu anlamlı farkla geçmelidir (yalnız soruyu değil, ilk geçiş öncesi `<think>` önekini korumanın zorunluluğu).

### Exp P2-4 — Uçtan Uca Canlı `Best-of-K` Seçim + Tek-Koşu Watchdog Pareto Eğrisi
- **Kurulum:** Görülmemiş `aime25` (30 soru), `math500 L5` (60 soru) ve `mmlu_pro_stem` (60 soru) üzerinde **`K = 4` bağımsız tohum** üretilir (`seed = 0..3`).
- **Değerlendirilecek 6 seçim politikası (gerçek test doğruluğu):**
  - `(a)` `avg@1` (tek koşu ortalama)
  - `(b)` Çoğunluk oylaması (*majority vote*) + rastgele beraberlik bozma
  - `(c)` Maskesiz güven (`lp_unmask`) sıralayıcısı
  - `(d)` `Necessity` (`lp_prompt_only`) sıralayıcısı
  - `(e)` **Kör Maskeli (`lp_trunc` / `drop_all`) sıralayıcısı**
  - `(f)` **Uyarlamalı Tek-Koşu Watchdog:** 2. tohumu *yalnız* `drop_all < tau` olduğunda harca → `(ort. hesaplama maliyeti, doğruluk)` Pareto eğrisi çıkarılır.
- **Geçiş kriteri:** `Best-of-2` / `Best-of-4` Kör Maskeli seçimi, maskesiz güven ve rastgele beraberlik bozmayı eşleştirilmiş permütasyon testinde **`p < 0,05`** ile geçer.

---

## Bölüm 4 — Hat C (`Aday 2`): V1 Bileşen Ayırma, V2/V3 Ölçekleme ve `tail_cos`

### Exp P2-5 — V1 Bileşen Ayırma & Eşik Hassasiyet Taraması
- **Hedef:** Wave 4’teki `pass1-jsd+loop (12/15)` kazancının ne kadarının `Pass-1 + JSD`’den, ne kadarının `lcd`’den geldiğini kesin ayırmak.
- **5 kollu tam eşleştirilmiş tablo** (`aime25-0..29`, 30 soru):
  `full`, `lcd-0.5-0.9`, `probe-p3`, **`probe-p3+lcd`**, **`pass1-jsd+lcd`**.
- **Hassasiyet taraması (`±%20` plato testi):** AIME 2024’teki sabit eşiklerin çevresinde ızgara (`p1 ∈ {0,85, 0,90, 0,95}`, `jsd ∈ {0,02, 0,04, 0,08}`) — keskin uçurum yerine geniş plato aranır.

### Exp P2-6 — V2/V3 Çok Tohumlu İstatistiksel Güç & Sıfır-Ayar Transferi
- **Kural:** AIME 2024’te dondurulan eşikler (`p1 ≥ 0,90`, `jsd ≤ 0,04`) **tek bir parametre bile değiştirilmeden** taşınır:
  - `aime25`: **30 soru × 3 seed** (90 eşleştirilmiş koşu)
  - `math500` Level 5: **80 soru**
  - `mmlu_pro_stem`: **60 soru** (MCQ probe: `\\boxed{` / `[A-J]`)
- **Geçiş kriteri:** Doğrulukta eşleştirilmiş permütasyon **`p < 0,05`** VEYA eşit/daha yüksek doğrulukta (`≥ 0 pp`) **`≥ %20` token / duvar süresi tasarrufu**.

### Exp P2-7 — `tail_cos` vs 1. Derece Norm & N-gram Tekrar (Düşük/Sıfır GPU)
- **Veri:** Mevcut AIME 2024 ve AIME 2025 tam izleri.
- **Kıyaslanan sensörler (tamamı cevaba kör):**
  - **`tail_cos = cos(z2−z1, z3−z2)`** *(2. derece yön sensörü)*
  - `||z3−z2||_2` ve `||z2−z1||_2` *(1. derece adım normu — `arXiv:2607.14427` ailesi)*
  - `JSD(P2‖P3)` ve `JSD(P1‖P3)`
  - 4-gram tekrar oranı *(klasik metin tekrar dedektörü)*
- **Amaç:** `tail_cos`’un gerçekten 1. derece norm ve basit metin tekrarından daha erken / daha temiz kilitlenme sinyali verip vermediğini ölçmek.

---

## Bölüm 4.5 — Hat D (Opsiyonel `<1 Günlük` Yüksek-Risk Spike): Dense Modellerde Eğitimsiz Sönümlü Döngü (*Training-Free Damped Looping*)

> **Uyarı:** Bu hat ana üretim planı değildir; `odana`’nın C++ kontrol gücünü kullanarak **<30 dk’lık *fail-fast* eleme testleriyle** hızlıca denenip eşiği geçemezse çöpe atılacak bir keşif spike’ıdır.

### Literatür Dayanağı (Doğrulanmış)
- **RYS** (`dnhkng`, [rys](https://dnhkng.github.io/posts/rys/), [rys-ii](https://dnhkng.github.io/posts/rys-ii/)): 72B Qwen2’de orta katman tekrarı **MATH L5 +%8,16**, **MuSR +%17,72** (IFEval −%2,05); ancak küçük **4B–12B** modellerde saf tekrar residual taşmasıyla çöküyor.
- **Training-Free Looped Transformers** (UT Austin, Mayıs 2026, `arXiv:2605.23872`): Transformer katmanını Euler adımı olarak görüp **sönümlü alt-adım + cache snapshot/restore** uygulayarak hiç eğitim olmadan **`Qwen3-4B-Instruct`’ta MMLU-Pro +%2,64** aldı.
- **PoLar / CoLa** (ICML 2026 Spotlight, `arXiv:2606.06574`), **LoopKV / LoopCache** (`arXiv:2611.04137`, `2611.24301`), **LoopCD** (`arXiv:2610.02185`): LoopCD henüz hiçbir eğitimsiz sanal dense döngüde sınanmadı (açık boşluk!).

### Mimari Güvenlik Notları (`odana`)
- **`Gemma-4-12B` (48 katman — birincil test yatağı):** Dense softmax attention, ancak **sliding-1024/global** dönüşümü ve **katmanlar arası KV paylaşımı** (*cross-layer KV sharing*) var. Döngü bloğu `[L_a..L_b]` donör–alıcı çiftlerini bölmemeli ve Pass 2 **salt-okunur Pass-1 KV** modunda çalışmalıdır.
- **`Qwen3.5-4B` (32 katman — ikincil, yüksek risk):** `8 × (3×Gated DeltaNet + 1×Gated Attention)`. Blok **4’ün katı döngü-hizalı** seçilmeli ve Pass 2 kalıcı DeltaNet durumunu ($S_t$) iki kez yazmamak için **gölge (*read-only shadow*)** modunda çalıştırılmalıdır.

### 5 Radikal Fail-Fast Prototipi (<30 dk Kill-Test)

| Prototip | Model | Mekanizma (`odana` C++) | <30 dk Kill Eşiği (Çöpe Atma Kuralı) |
|---|---|---|---|
| **D1 — Sönümlü Euler + Salt-Okunur KV** | `Gemma-4-12B` | Pass 2’de `h += η · f(RMSNorm(h))`, `η ∈ {0,25, 0,5}`, anchor blend `α ∈ {0,25, 0,5}`; Pass-1 KV üzerine yazılmaz | 50 GSM8K/MATH sorusunda **`< +%1,5`** veya PPL **`> +%3`** bozulma |
| **D2 — Sıfır-Eğitimli `L_b → L_a` Residual Köprüsü** | `Gemma-4-12B` | Tek ~2K token geçişten kanal-bazlı mean/RMS eşitleme veya kapalı-form Ridge haritası `W = (H_bᵀH_b + λI)⁻¹H_bᵀH_a` | **`>%15`** entropi çökmesi / bozuk metin veya MMLU-Pro/GPQA **`< +%1,5`** |
| **D3 — Entropi / Marj Kapılı Seçici Token Döngüsü** | `Gemma-4-12B` | Kolay token’lar (%75–85) Pass 1’den %0 ek yükle çıkar; yalnız düşük marj / yüksek entropili token’larda sönümlü Pass 2 çalışır | Net dönüş `(W→R) − (R→W) ≤ 0` veya **`>1,5×`** yavaşlama |
| **D4 — Sanal Dense LoopCD** | `Gemma-4-12B` | `z_out = z2 + ω · clip(JSD, 0, 1) · (z2 − z1)` (döngülü modeller dışındaki ilk sanal LoopCD testi) | **`>%2`** tekrar/saçmalama veya hem `z1` hem `z2`’yi geçememe |
| **D5 — Döngü-Hizalı Gölge (*Shadow*) DeltaNet** | `Qwen3.5-4B` *(yalnız D1/D3/D4 tutarsa!)* | `[12..19]` gibi tam iki `3×DeltaNet + 1×Attn` bloğunda Pass 2 gölge `S_{t−1}` / `S_t^(1)` okuyup yazmadan döner | 8K bağlamda durum kayması / tekrar veya 50 soruda **`< +%1,5`** |

---

## Bölüm 4.6 — Hat S: Sıfır-NVMe Silikon ve Bellek Çarpanları (S1–S3, Yalnız VRAM + Host RAM)

> **Tasarım Kısıtı:** `softspace-local-ai` incelemesinden alınan fikirlerin yalnızca **sıfır disk I/O / sıfır NVMe aşınması** ile %100 VRAM + Host RAM içinde çalışan, gerçek ölçüme dayalı (pazarlama ve Lean totolojilerinden arındırılmış) olanları alınır.

| Deney | Yöntem | Ne Kazandırır / Hangi Deneylerin Önünü Açar? | Doğrulama & Geçiş Eşiği |
|---|---|---|---|
| **Exp S1** | **Çift Kabuklu $D_4$ Kafes 4-bit KV + FWHT-4** vs `Turbo4` (Lloyd-Max) ve `Q8_0` KV | Tamamen VRAM/shader işi (`0 B` disk). LUT’suz `4.0 bpw` ($D_4$ çift parite sayesinde bit-15 ince `0.5×` / kaba `1.0×` kabuk seçer). Başarılıysa 128K Inkling ve 9B/12B modellerde **2× bağlam + daha düşük VGPR/bant genişliği**. | `KL < 0,01` (exact/FP16’ya karşı), gerçek decode hızı (`tok/s`) ve VGPR sayısı. |
| **Exp S2** | **Tek-Launch Gruplu MoE + Fused Combine-and-Zero + VRAM↔Host-RAM Hot-Expert LRU** & **Kısa-Liste (`Shortlist`) VRAM Draft `lm_head`** | Önce `--profile` / lost-ms ölçümüyle darboğaz doğrulanır. `0 B` NVMe, `0 B` swap. Büyük MoE modellerde statik katman bölmeyi aşar; `Best-of-K` ve çok-tohumlu tüm deneyleri hızlandırır. | Alternating A/B perf matrix’te gürültü üstü hız kazancı, `0` fallback (`--plan`). |
| **Exp S3** | **2 Katmanlı (Yalnız VRAM + Host RAM, `0 B` Disk) 16 B/Sayfa L2 Min-Max Centroid Sayfalı KV** | `Exp S1` üzerine kurulur; soğuk 4-bit KV sayfalarını **yalnız Host RAM**’de tutarak 256K–1M+ seyrek bağlamı `0 B` NVMe ve sabit VRAM bütçesiyle test eder (dürüstçe *sayfalı seyrek attention* olarak ölçülür). | Sabit VRAM büyümesi (`0 B` ek VRAM), iğne-samanlık recall + `KL` / doğruluk raporu, `0 B` swap. |

---

## Bölüm 5 — Birleşik Motor Mimarisi ve `odana_server` Go/No-Go Kapısı

```mermaid
flowchart TD
    S["Gelen İstek\n(Soru / Kod / Görev)"] --> G["Döngü-Kontrollü Üretim\n(Gated LoopCD: lcd-0.5-0.9)"]
    G --> T{"Telemetri Kontrolü\n(ema_ent < gate_ent veya tail_cos < gate_cos)"}
    T -- "Evet (Kilitlenme!)" --> P["Stall-Gated PID Termostat\n+ Anti-Atraktör İtmesi\n(cool_ent'e dönene kadar)"]
    P --> G
    T -- "Hayır (Normal Akış)" --> E{"Döngülü Model Mi?"}
    E -- "Evet" --> J["Pass-1 ≥ 0,90 & JSD(P1‖P3) ≤ 0,04 ×2\nSertifikalı Erken Durma"]
    E -- "Hayır" --> D["Doğal Stop veya Probe-P3"]
    J --> C["Aday Cevap C Çıktı\n(Kullanıcıya Henüz Gönderme!)"]
    D --> C
    C --> V{"Kör Maskeli Doğrulama\n(Pre-First-Mention Prefill, ~0,2–0,5 s)"}
    V -- "Sağlam (drop_all ≥ tau)" --> O["Kullanıcıya Yanıt Dön"]
    V -- "Şüpheli (drop_all < tau)" --> R["Watchdog: 2. Tohum / Tie-Break\n(veya Düşük Güven Bayrağı)"]
    R --> O
```

### `odana_server` Üretim (Go/No-Go) Kapısı

| Ölçüt | Zorunlu Eşik | İlgili Deney |
|---|---|---|
| Görülmemiş doğruluk / hız kazancı | `p < 0,05` **veya** `≥0 pp` ile `≥%20` token tasarrufu | `P2-5`, `P2-6` |
| Normal koşularda gecikme ek yükü | **`≤ +%5`** *(stall-gated kapalıyken bit-birebir)* | `P2-2` |
| Kör Doğrulama doğal hata + `Best-of-K` | `Necessity`’yi ve maskesiz güveni geç (`p < 0,05`) | `P2-3`, `P2-4` |
| Temiz kod güvenliği (`ulogdoctor`) | **`0` yalancı bug uydurma** (eşit bütçe) | `Exp 10` |
| Kodlama & uzun bağlam regresyonu | **HumanEval+ `0` kayıp**, **`long-71` `100/100`** | `Exp 10`, regresyon |

---

## Bölüm 6 — Uygulama Dalgaları (Bileşik Kaldıraç Sırası), Tahmini Süre ve Erken İptal Kuralları

Sıralama **bileşik kaldıraç (*compounding flywheel*)** ilkesine göre kurulmuştur: önce sonraki tüm deneyleri hızlandıran, sıfır-disk yapan ve ortak doğrulama/ölçüm kâhini sağlayan adımlar çalıştırılır.

| Dalga | Öncelik / Kapsam | İş Paketleri | Tahmini GPU Süresi | Erken İptal (*Kill-Switch*) Kuralı |
|---|---|---|---:|---|
| **`P2-W0`** | **Altyapı Çarpanı (TDD)** | `eval_session.h` `topk_logits.probs` + `probes.py` **sıfır-disk IPC** + `DecodeController` **stall-gate** (`gate_ent`, `gate_streak`, `cool_ent`, `cool_after`, `gate_trips`, `gated_steps`) + `session.py` (`min_p`, `dry_*`, `gate_*`) + `tests/test_eval_session.py` & `tests/test_thinking_notes_probes.py` TDD | ~10 dk (derleme + test) | Dormant kapı baz hatla bit-birebir değilse veya `probes.py` diske yazıyorsa sonraki dalgalara geçilmez |
| **`P2-W1`** | **Hat S1 + S2** *(Saf VRAM/RAM Hız & Kapasite Çarpanı)* | **`Exp S1`** Çift kabuklu $D_4$ 4-bit KV + FWHT-4 vs `Turbo4`/`Q8_0` (`KL` + hız) ve `--profile` güdümlü **`Exp S2`** (gruplu MoE / shortlist VRAM draft `lm_head`). *0 B NVMe, 0 B swap.* | ~1,5–2,5 sa | $D_4$ `KL >= 0,01` ise veya `Turbo4`’ü hız/kalitede geçemezse varsayılan yapılmaz |
| **`P2-W2`** | **Hat B — Evrensel #1** *(Kâhin & Ürün Değeri)* | **`P2-3`** Doğal Hata Havuzu + `Necessity` (`lp_prompt_only`) ablasyonu (`Inkling` + `Qwen3.5-4B/9B` + `Gemma-4-12B`) + **`P2-4`** Canlı `Best-of-K` & Watchdog Pareto (`P2-W0` sıfır-disk IPC + `P2-W1` hızıyla çalışır) | ~2–3 sa | `lp_trunc`, `lp_prompt_only` (`Necessity`) skorunu geçemezse `Best-of-K` durdurulur |
| **`P2-W3`** | **Hat A — Evrensel #2** *(En Özgün Bilimsel Katkı)* | **`P2-1`** 2→3→4 bit Entropi Faz Geçişi (`IQ2_XXS`, `Q2_K_XL`, `IQ3_XXS`, `Ternary-Bonsai-27B Q2`, `Qwen3.5 Q4`, `Gemma-4 Q4`) + **`P2-2`** Stall-Gated PID Termostat vs `DRY+min_p` (`P2-W0` kapısı üzerinde) | ~2,5–3,5 sa | Yalnız Inkling’de çalışıyorsa veya `dry+min_p`’yi geçemiyorsa / AIME 2025’te `19/30` altına düşerse sunucu dışına alınır |
| **`P2-W4`** | **Hat S3 + Hat D** *(Kapasite Genişleme & Yüksek-Risk Spike)* | **`Exp S3`** 2-katmanlı (VRAM + Host RAM, `0 B` disk) 16 B/sayfa L2 min-max sayfalı KV (256K–1M+); **`Hat D`** `Gemma-4-12B` **D1 + D3 + D4** (<30 dk *kill-test*), tutarsa **D2** ve `Qwen3.5-4B` **D5** | ~2–3,5 sa | `S3` VRAM artışsız recall sağlayamıyorsa veya `Hat D` kill eşiğini geçemiyorsa anında kapatılır |
| **`P2-W5`** | **Hat C — Döngülü Aile Bonusu + Final Go/No-Go** | **`P2-5`** V1 (`probe-p3+lcd` vs `pass1-jsd+lcd` + `±%20` plato), **`P2-7`** `tail_cos` vs `\|\|z3−z2\|\|_2`/4-gram, **`P2-6`** (`aime25` 3-seed + `math500 L5` + `mmlu_pro_stem`) + final Go/No-Go güvenlik testi | ~4–5 sa | `pass1-jsd+lcd`, `probe-p3+lcd`’yi geçemezse ayrı iddia çıkarılır; tüm kapılar yeşilse `odana_server` RFC’sine geçilir |

**Not:** Yürütme sırası `P2-W0` ile başlayarak her dalganın kendinden sonraki dalgaları hızlandırması ve güçlendirmesi üzerine kurgulanmıştır; hiçbir dalga sıcak yolda NVMe yazımı veya swap kullanmaz.
