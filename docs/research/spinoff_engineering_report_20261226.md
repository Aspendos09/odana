# Odana Teknoloji Transferi Mühendislik Raporu
## “Askeri AR-GE → Tüketici GPS”: Gece Deneylerinin Yan Kazanımlarını `odana_server` ve Araştırma Platformuna Yedirme Planı

> **Kapsam:** Doğrudan mevcut `odana` kaynak kodu üzerinde doğrulanmış (salt-okunur denetim) analiz ve aşamalı uygulama planı (2026-12-26). Tüm dosya yolları, sınıf/fonksiyon adları, satır numaraları, tensör boyutları ve bayt hesapları gerçek koddan doğrulanmıştır.
>
> **İlgili Belgeler:** [overnight_bleeding_edge_20261226.md](file:///home/aspendos/claude_zone/odana/docs/research/overnight_bleeding_edge_20261226.md), [phase2_vv_frontier_plan_20261226.md](file:///home/aspendos/claude_zone/odana/docs/research/phase2_vv_frontier_plan_20261226.md), [ARCHITECTURE.md](file:///home/aspendos/claude_zone/odana/docs/ARCHITECTURE.md).

---

## 1. Yönetici Özeti ve Yan Kazanım (Spin-Off) Değer Matrisi

Gece yapılan deneylerin (`Exp 1–9`) en kritik mimari sonucu şudur: **`odana`, bu yan kazanımları üretime almak için beklenenden çok daha hazır.** `VkBackend` hâlihazırda tensör-bazlı `KvFormat` (`kF32`, `kF16`, `kQ8`, `kTurbo4`) destekliyor ve `kv_rows.h` farklı satır boyutlarını otomatik kopyalıyor; buna karşılık `eval_session.h` ile `chat_api.cpp` arasındaki tekrarlanan decode mantığı ve geçici dosya (disk) tabanlı logit IPC'si gereksiz darboğaz yaratıyor.

| AR-GE Bulgusu / Korkuluk | Doğrulanmış Kanıt | Tüketici / Mühendislik Kazancı | Risk | Hat |
|---|---|---|---|---|
| **Global KV Yuva Duyarlılığı (`Exp 4B`) + Kalite Kapısı (`policy.cpp`)** | Inkling 8 global yuva: `{1, 3, 7}` kritik (KL `10,36`'ya kadar, Slot 1 üretimi durduruyor); `{0, 2, 4, 5, 6}` yerel KL `≤ 0,0004`. `policy.cpp` düzeltildi (`Inkling Q8 KL=0,024442 ≥ 0,01` doğru biçimde reddediliyor). | **Yuva-bazlı karma hassasiyetli KV**: `3×F16 + 5×Q8` global KV'de **−%27,3** VRAM; `3×F16 + 5×Turbo4` **−%45,9** VRAM (**−2,57 ms/tok** @ 64K; **12 GB RX 6700 XT'de 128K bağlam sığar!**). | Orta (`long-71 100/100` + uzun KL kapısı şart!) | **Hat 1** |
| **Eşikli `LoopCD` (`lcd-0.5-0.9`) & `thermostat`** | `lcd-0.5-0.9`: AIME 2025 `19/30` (en hızlı `116,7 s`, `−%3,2` tok), başarısız AIME 2024 `2/9`. Sürekli açık `thermostat`: `3/9` ama AIME 2025 `17/30`. | Tek `DecodeController` hem `odana_eval` hem `odana_server` için; **kapalıyken bit-birebir sıfır ek yük**; Faz-2 stall-gated PID + `DRY`/`min_p` hazır. | Düşük (kapalıyken GPU greedy hızlı yolu korunur) | **Hat 2** |
| **`Pass-1 + JSD` Erken Durma & `tail_cos`** | `neg_jsd13_ans AUROC = 0,9735` (`probe_ok 1,0000`), `tail_cos = 0,7513`, `pass1-jsd+loop = 12/15` vs `full 9/15` (`0` reg, `−%16,1` tok); Qwen3.5-4B `probe-p3 = 4/10` vs `0/10` (`−%18,6` süre). | Kalıcı telemetri kancaları (`ema_ent`, `tail_cos`, `jsd`) + hızlı kör doğrulama yolu; boşa giden düşünme token'larını keser. | Orta (varsayılan öncesi V1/V2 `p < 0,05` şart) | **Hat 2 & 3** |
| **Beyaz-Kutu Kancalar & Build Hijyeni** | `early_logits`, `mid_logits`, `token_stats`, düzeltilmiş `Mark`/`Rewind`/`ForgetMarks`, geri açılan `KV Q8` log (`engine.cpp:526`), `prune_zig_cache.py` (`19/19`). | Geçici araştırma betiklerini kalıcı, hızlı platform altyapısına çevirir; dosya IPC kalkınca probe'lar **10×+** hızlanır. | Düşük | **Hat 3** |
| **Sertleştirilmiş Hakem / Anti-Konfund** | `qwen_ans_mean_lp = 1,0000` (`\\boxed{?}` totolojisi), `aime24-66/85` bitmemiş-doğru etiketleri, `_yes_with_mass` ortak önek hatası, `Probe.mean` ayırıcı şişmesi yakalandı. | Eşit bütçe, eşleştirilmiş kontrol, `tasks.right()`, bootstrap CI, permütasyon `p` ve otomatik konfund uyarısı zorlayan tek-girişli koşucu. | Düşük | **Hat 4** |
| **Temiz Negatifler (`soft KV`, `Aitken`, `hdamp`, `fork-tournament`, sürekli açık `thermostat`)** | `soft KV`: `0/100` vs `100/100`. `Aitken`: `0/9`, +%18 yavaş. `hdamp`: `0/9`, +`0%`. `fork-tournament`: `5/15` (−4). | **"Üretime Alma" (Do Not Ship)** korkulukları; ölü bayrakları ve sessiz uzun-ufuk regresyonlarını önler. | Sıfır | **Hat 5** |

---

## 2. Beş Yan Kazanım Hattının Derin Teknik Tasarımı

### Hat 1 — Yuva-Farkındalıklı / Karma Hassasiyetli KV Cache ve Kalite Kapılı Politika

#### Doğrulanmış Mevcut Altyapı (Zaten Kodda Var!)
- `native/vulkan/vk_backend.h:474-479` — `TensorRecord::KvFormat { kF32, kF16, kQ8, kTurbo4 }` (`Q8_0 = 144 B / 128 val`, `TurboQuant 4-bit = 68 B / 128 val`).
- `native/vulkan/vk_backend.h:806-809` — `kv_q8_`, `kv_q8_default_`, `kv_turbo_mode_` (`0=off, 1=mixed, 2=all`).
- `native/vulkan/vk_backend.cpp:1481-1518` — `VkBackend::AllocateKv(rows, cols)` tensör bazında `fmt` atıyor ve `kv_vram_bytes_` / `kv_host_bytes_` izliyor.
- `native/vulkan/vk_ops.cpp:618-632, 666-743, 771-823` — `ClipQKV` ve `RelAttention` (prefill FA ve decode split-KV) zaten `tensors_[keys.id].kv_fmt` üzerinden **tensör-bazlı dispatch** yapıyor.
- `core/models/kv_rows.h:43-118` — `KvTensorRowBytes`, `KvRowBytesOf`, `SaveKvRowsOf`, `SliceKvRowsOf`, `RestoreKvRowsOf` satır boyutunu `b.TensorBytes(t) / t.rows` ile hesapladığından **farklı hassasiyetteki yuvaların save/restore/slice işlemleri otomatik çalışıyor**.

#### Çözülmesi Gereken 2 Eksik
1. `core/backend/backend.h:202` — `AllocateKv(int64_t rows, int64_t cols)` şu an yuva numarası veya hassasiyet ipucu taşımıyor.
2. `native/vulkan/vk_backend.cpp:1506-1507` — `layer_idx = kv_alloc_index_ / 2;` tüm 48 Inkling slotunu (40 sliding + 8 global = 96 tensör) sayıyor; **global yuva sırası (`0..7`)** ayrılmıyor. Ayrıca `vk_ops.cpp` içinde `keys.kv_fmt == values.kv_fmt` doğrulaması eklenmeli.

#### Gerçek VRAM ve Bant Genişliği Hesabı (Inkling 2 Mini)
Doğrulanmış boyutlar (`core/models/inkling2.cpp:226-288`, `native/engine/engine.h:39`, `docs/ARCHITECTURE.md:204,619`):
- `kv_heads = 8`, `head_dim = 128` → `kv_cols = 1024` float / satır.
- `8` global full-attention yuvası (`16` tensör) + `40` sabit sliding yuvası (`1536` satır: FP16 `240,0 MiB`, Q8 `135,0 MiB`, Turbo4 `63,75 MiB`).
- **1 global yuva (K+V) / token:** `F32 = 8 192 B` | `F16 = 4 096 B` | `Q8 = 2 304 B` | `Turbo4 = 1 088 B`.

| Politika | Global B/tok | 32K ctx | 64K ctx | 128K ctx | vs All-FP16 | BW Tabanı @ 64K (`384 GB/s`) | BW Tabanı @ 128K |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All-FP16** (`8×F16`, mevcut vars.) | `32 768 B` | `1 024 MiB` | `2 048 MiB` | `4 096 MiB` | baz | `5,59 ms/tok` | `11,18 ms/tok` (**12 GB OOM**) |
| **All-Q8** (`8×Q8`, KL `0,0244` engelli) | `18 432 B` | `576 MiB` | `1 152 MiB` | `2 304 MiB` | −%43,75 | `3,15 ms/tok` (−2,44 ms) | `6,29 ms/tok` (−4,89 ms) |
| **Mix A: `{1,3,7}=F16`, diğer 5=`Q8`** | `23 808 B` | `744 MiB` | `1 488 MiB` | `2 976 MiB` | **−%27,34** | `4,06 ms/tok` (**−1,53 ms**) | `8,13 ms/tok` (−3,06 ms) |
| **Mix B: `{1,3,7}=F16`, diğer 5=`Turbo4`** | `17 728 B` | `554 MiB` | `1 108 MiB` | `2 216 MiB` | **−%45,90** | `3,03 ms/tok` (**−2,57 ms**) | `6,05 ms/tok` (**~10,86 GB sığar!**) |
| **Mix C: `{1,3,7}=Q8`, diğer 5=`Turbo4`** | `12 352 B` | `386 MiB` | `772 MiB` | `1 544 MiB` | **−%62,30** | `2,11 ms/tok` (**−3,48 ms**) | `4,22 ms/tok` (**~10,16 GB sığar!**) |
| **All-Turbo4** (`8×Turbo4`) | `8 704 B` | `272 MiB` | `544 MiB` | `1 088 MiB` | −%73,44 | `1,49 ms/tok` | `2,97 ms/tok` |

*(Not: RX 6700 XT bütçesi ~7,9 GB ağırlık + 0,5 GB aktivasyon + 0,14 GB Q8 sliding ≈ 8,54 GB sabit; `All-FP16` 128K'da ~12,84 GB ile taşarken **Mix B ~10,86 GB** ve **Mix C ~10,16 GB** ile 12 GB VRAM'e sığar! Gerçek duvar süresi kazancı dequant ALU yüküne bağlı olarak teorik GDDR6 tabanından daha düşük olacaktır.)*

#### Önerilen Minimal API ve Zorunlu Regresyon Kapısı
- `core/backend/backend.h`: geriye uyumlu `KvTier { kDefault, kHigh, kLow, kSliding }` + `KvSlotSpec { KvTier tier; int32_t global_slot; }` ve `AllocateKv(rows, cols, spec)`.
- `core/models/inkling2.cpp:270-288`: yalnız `!sliding` yuvalarda `global_idx++` sayılır; yüksek hassasiyet maskesi koda sabitlenmez (`ODANA_KV_MIX=high:1,3,7;low:q8|turbo4` veya doğrulanmış `QualityTable` formatı).
- `native/engine/policy.{h,cpp}`: `NormalizeFormat()` ve `EstimateContextBytes()` karma formatları (`kv_mix_f16_q8`, `kv_mix_f16_t4`) destekleyecek şekilde genişletilir.
- **Zorunlu Kapı (`Exp 4` dersi!):** Yerel 64-token KL `< 0,0004` tek başına **güvenilmez**. Varsayılan yapmadan önce: (1) **`long-71` `100/100`** (`seed=0` & `seed=3`, `ctx=32768`, `stop`), (2) `≥2 000` tokende `KL < 0,01`, (3) `docs/quality.md` ve `kDefaultQualityMd` kaydı.

---

### Hat 2 — Birleşik `DecodeController` (`eval_session.h` ↔ `native/server/`)

#### Mevcut Çiftleme / Sapma
- `native/eval_session.h`: `sampler.Sample()` çağrısında `history`, `top_k`, `top_p`, `min_p` yok (`:274, :281`); GPU greedy hızlı yolu hiç kullanılmıyor (`:256-261`); `LoopCD` ve `thermostat` yalnız burada var (`:302-354, :486-500`); `repel` içinde her adımda **`std::map<int32_t, int>`** tahsisi yapılıyor (`:341`); `EntropyOf` skaler `std::exp` (`:515-529`).
- `native/server/chat_api.cpp`: GPU greedy hızlı yolu var (`:1815-1820`) ve `Sampler` zaten `min_p` destekliyor (`sampler.h:27`), ama **`LoopCD`**, **`thermostat`**, **`DRY`** ve **`tail_cos`/`JSD`** telemetrisi hiç açık değil.

#### Önerilen Tek-Kaynak Tasarım: `native/server/decode_controller.{h,cpp}`
- GPU/Vulkan bağımlılığı olmayan saf C++20 sınıfı (`std::span<const float>`, `std::span<const int32_t>`).
- `DecodeControlParams`: `loop_omega`, `loop_sure`, `dry_mult`/`dry_base`/`dry_allowed_len`, `target_ent`/`ent_kp`/`temp_min`/`temp_max`, `repel_low`/`repel_after`/`repel_pen`, **`gate_ent`/`gate_streak`/`gate_cos`/`cool_ent`/`cool_after`** (stall-gate histerezis), `collect_telemetry`, `ban_ids`, `penalty_ids`, `fixed_penalty`.
- `DecodeTelemetry`: `ent_sum`, `temp_sum`, `ema_ent`, `tail_cos_last`, `jsd13_last`, `steps`, `gate_trips`, `gated_steps`, `repel_steps`.
- **Değişmez garantiler:**
  1. `!ctrl_.NeedsLogits()` iken `ChatApi::Generate` `engine_.Logits()` okumasını atlamaya devam eder (**sıfır ek yük, bit-birebir**).
  2. `gate_open_ == false` iken `scratch_logits_` değiştirilmez, baz hatla bit-birebir aynı token ID üretilir.
  3. `std::map` yerine önceden ayrılmış sıralı `std::vector<int32_t>` (`Sampler::ApplyPenalties`, `sampler.cpp:277-284` deseni) → döngü içi **0 heap allocation**.
  4. `EntropyOf`, `sampler.cpp:64-85` içindeki 16-şeritli `ExpNonPositive` ile vektörize edilir.
  5. `native/server/main.cpp`: `--loop-cd-omega` (vars. `0.0`) ve `--loop-cd-sure` (vars. `0.9`) eklenir (Faz-2 Go/No-Go geçene kadar varsayılan kapalı).

---

### Hat 3 — Yüksek Hızlı Beyaz-Kutu Araştırma Platformu (`odana_eval`)

#### Kalıcılaştırılacak Sağlam Parçalar
- `eval_session.h`: işlemsel `Mark`/`Rewind`/`ForgetMarks` (`:394-430`), `early_logits` (`:507`), `mid_logits` (`:513`), süreç-içi `token_stats` (`:609-646`), `test_eval_session.py` (`52/52`).
- `tools/prune_zig_cache.py:140-151` (`o/` budanınca `h/` temizleme → `19/19` `test_vk_quant_types.py`).
- `native/engine/engine.cpp:526` (`(KV Q8)` teşhis satırı → `11/11` `test_vk_qwen4.py`).

#### Kaldırılacak 5 Somut Darboğaz
1. **Geçici dosya tabanlı logit IPC (`/mnt/e/...`):** `probes.py:ask()` probe başına `16` kez `0,8–1,0 MB` float32 dosya yazıp okuyor (**~13 MB disk/9P I/O per probe**). → Yeni süreç-içi JSON op'lar: **`topk_logits`** (~500 B, **>1 000× küçük**), **`probe_answer`** (tüm greedy probe + `Mark`/`Rewind` tek round-trip'te C++ içinde), **`choice_probs`** (`_yes_with_mass` / MCQ doğrudan C++'ta).
2. **Koşulsuz `early_logits_` / `mid_logits_` kopyaları (`eval_session.h:256-261`):** Her `Advance()` `3 × ~800 KB = 2,4 MB` kopyalıyor → yalnız `contrast_` aktifken veya `fetch_early` istendiğinde kopyala (lazy).
3. **Skaler `ComputeRowStats` (`eval_session.h:532-607`) ve tek-tek `TokenStats` (`:631`):** 16-şeritli `ExpNonPositive` ile tek geçişe birleştir; ayrıca `score_from` parametresi ekleyerek önek `[0..score_from)` bölümünü hızlı toplu prefill ile besle (**kör doğrulama 5–15 s → `~0,2–0,5 s`!**).
4. **`fresh_look` tam KV `Save`/`Restore` (`probes.py:166-186`):** 10K tokende `320 MiB` yaz + `320 MiB` geri oku → kısa soneklerde `Mark`/`Rewind` (`≤512` tok) veya tek-atış watchdog'da geri yüklemesiz doğrudan değerlendirme.
5. **İsteğe bağlı ikili çerçeveleme:** Tam satır logit gerekiyorsa (offline PCA vb.) `stdout` üzerinde uzunluk-önekli ikili yanıt.

---

### Hat 4 — Sertleştirilmiş Değerlendirme ve Anti-Konfund Koşucusu (`tools/thinking_notes/`)

#### Denetimde Yakalanan 3 Gerçek Kalan Açık (HEMEN Düzeltilmeli!)
1. **`tools/thinking_notes/probes.py:194`** — `Rule.ends()` hâlâ `p.answer_mean` yerine **`p.mean`** kullanıyor! Kapanış ayırıcısı (`}` / `:`) şişmesi canlı durdurma kararlarında sürüyor.
2. **`tools/thinking_notes/benchmarks/loader.py:80-133`** — `load_math` ve `load_mcq` fonksiyonları `probe=` ve `values={"answer": expected}` alanlarını doldurmuyor (V3 sıfır-ayar transfer testlerini blokluyor).
3. **`tools/thinking_notes/benchmarks/judges.py:48-58`** — `\boxed{}` yokken `extract_aime_int` hâlâ `ANSWER:` / bağımsız 1–3 hane regex'ine düşüyor; sıkı benchmark modunda (`strict=True`) kapatılmalı.

#### Tek-Girişli Koşucu: `tools/thinking_notes/benchmarks/runner.py` + `confound_check.py`
- **Bildirimsel deney tanımı** (JSON/YAML: `eval_bin`, `model`, `context`, `limit`, `seeds[]`, `arms[]`, `dataset`, `baseline_arm`, `kill_switches`).
- **Otomatik `confound_check.py` denetçileri:**
  1. *Boş / sentinel hedef tuzağı:* `""`, `"?"`, `"\\boxed{?}"`, `"None"` veya regex dışı adayda anında hata ver (`Exp 3` totolojisini otomatik yakalar!).
  2. *Eşit-bütçe simetrisi:* eşleştirilmiş kollarda `(max_tokens, context, seed_set, task_set)` eşitliğini doğrula.
  3. *Bitmemiş-doğru ayrımı:* `right` (sıkı `stop`) ve `probe_ok` (`max`'ta ama doğru sayı `<think>` içinde) metriklerini her zaman ayrı raporla.
  4. *Yüksek-AUROC alarmı:* herhangi bir metrik `AUROC ≥ 0,95` çıkarsa otomatik manuel denetim uyarısı üret.
- **Standart çıktı:** JSONL + bootstrap %95 CI, eşleştirilmiş permütasyon `p`, win/loss/tie ve açık `PASS / FAIL / KILL` kararı.

---

### Hat 5 — “Üretime Alma” (Do Not Ship) Mimari Korkulukları

| Anti-Pattern | Kesin Deneysel Kanıt | Kalıcı Korkuluk |
|---|---|---|
| **1. Yumuşak KV zayıflatma (in-place scaling)** | `Exp 4` (`long-71`, `seed=3`): `full 100/100` vs tüm zayıflatılmış kollar **`0/100`** (yerelde sessiz `{0,2,4,5,6}` dahil!) | `odana_server`'da KV satırlarını asla ölçekleme; yerel 64-tok KL'ye tek başına güvenme (`long-71 100/100` zorunlu). |
| **2. 3-Geçiş Aitken Δ² (`LoopContrast::kAitken`)** | `Exp 6B`: zor AIME 2024 `0/9`, AIME 2025 `19/30` (`lcd` ile eşit ama **+%18 yavaş**) | `odana_eval` içinde yalnız tanılama (`mid_logits` / `tail_cos`) için kalsın; `odana_server` decode yoluna bağlama. |
| **3. Statik tereddüt token bastırma (`hdamp`)** | `Exp 2B` + `6B`: yalnız `0/9`; `hdamp+lcd` (`2/9`) == yalnız `lcd` (`2/9`) | `Wait`/`Actually`/`But` listelerini asla varsayılan `penalty_ids`/`ban_ids` yapma. |
| **4. Saf Çatallı Turnuva (`fork-tournament`)** | `Wave 4`: `5/15 (%33,3)` vs `full 9/15 (%60,0)` (−26,7 pp) | Tek isteğin token bütçesini kör kollara bölme; tek derin akış + ucuz pre-return kör doğrulama tercih et. |
| **5. 0. tokendan sürekli açık termostat** | `Exp 6B`: `3/9` kurtardı ama AIME 2025'te `17/30` (vs `lcd 19/30`, +%14,8 tok, +%30,2 süre); Qwen3.5-4B `0/10` | Sunucuya yalnız histerezisli **stall-gated** PID (`gate_ent`/`gate_cos`) alınabilir — o da `lcd` ve `DRY+min_p`'yi geçerse. |

---

## 3. Aşamalı Uygulama Planı (Faz A / B / C)

### Faz A — Hemen İndirilebilir Güvenli İyileştirmeler (<1 gün, sıfır üretim riski)
- **Dosyalar:** `tools/thinking_notes/probes.py` (`Rule.ends → answer_mean`), `tools/thinking_notes/benchmarks/loader.py` (`load_math`/`load_mcq` probe & values), `tools/thinking_notes/benchmarks/judges.py` (`strict=True`), `tools/thinking_notes/benchmarks/confound_check.py` (yeni), `runner.py` (yeni), `docs/ARCHITECTURE.md` (Hat 5 tablosu).
- **TDD:** `tests/test_thinking_notes_benchmarks.py` — `\\boxed{?}` reddi, `Rule.ends` kapanış ayırıcısına bağışıklık, `load_math`/`load_mcq` probe parse, `strict=True`.
- **Etki / Geri Alma:** `odana_server`'a `0 ms / 0 B` etki; saf Python/doküman, tek `git revert`.

### Faz B — Araştırma Hızı için Motor Refactoring (2–3 gün)
- **Dosyalar:** `native/server/decode_controller.{h,cpp}` (yeni), `native/eval_session.h` (`DecodeController` entegrasyonu, lazy `early`/`mid` kopya, `topk_logits`/`probe_answer`/`choice_probs`, `score_from` toplu prefill, vektörize `ComputeRowStats`), `native/server/chat_api.{h,cpp}` (varsayılan kapalı entegrasyon), `tools/thinking_notes/session.py`, `build.zig`.
- **TDD:** `tests/test_server_sampler.py` (`DRY`, `min_p`, vektörize entropi, histerezis oracle), `tests/test_eval_session.py` (uykuda kapı bit-birebir eşitlik, yapay kilitlenmede `gate_trips ≥ 1`, `topk_logits`/`probe_answer` dosya yoluyla eşitlik, `score_from` FP32 eşleşme).
- **Etki / Geri Alma:** `odana_server` kapalıyken `0 ms`, `<4 KB`, **bit-birebir**. `odana_eval` probe IPC'si **>10×** hafifler; kör doğrulama prefill **`~0,2–0,5 s`**.

### Faz C — V&V Sonrası Üretim Özellikleri (Faz-2 Go/No-Go Kapısına Bağlı)
- **Giriş Şartı:** `phase2_vv_frontier_plan_20261226.md` §5 kapıları (`p < 0,05` veya `≥%20` token tasarrufu @ `≥0 pp`, temiz kodda `0` uydurma, HumanEval+ `0` kayıp, **`long-71 100/100`**, `KL < 0,01`).
- **Dosyalar:** `core/backend/backend.h` (`KvSlotSpec`), `core/models/inkling2.cpp` (`global_idx`), `native/vulkan/vk_backend.cpp` (`kv_mix`), `native/vulkan/vk_ops.cpp` (`kv_fmt` assert), `native/engine/policy.{h,cpp}`, `native/server/main.cpp` (`--loop-cd-omega`, `--loop-cd-sure`, `--stall-gate`, `--kv-mix`, `--blind-verify`), `native/server/chat_api.cpp` (opsiyonel pre-return kör doğrulama kancası), `docs/quality.md`.
- **Beklenen Kazanç (Inkling 2 Mini @ 64K / 128K, RX 6700 XT):**
  - `Mix B (3×F16 + 5×Turbo4)`: **−940 MiB @ 64K** (**−%45,9** global KV), **−2,57 ms/tok** BW tabanı, **128K bağlam 12 GB VRAM'e sığar (~10,86 GB)**.
  - `Mix C (3×Q8 + 5×Turbo4)`: **−1 276 MiB @ 64K** (**−%62,3** global KV), **−3,48 ms/tok** BW tabanı (~10,16 GB @ 128K).
  - Pre-return kör doğrulama: yanıt başına tek sefer **`~0,2–0,5 s`**.
- **Geri Alma:** Her özellik env/CLI kill-switch'li (`ODANA_KV_MIX=off`, `--loop-cd-omega 0`, `--stall-gate 0`); `QualityTable` doğrulanmamış formatın varsayılan olmasını engeller.

---

## 4. Öncelik Özeti (En Yüksek Yatırım Getirisi Sırası)

1. **İlk yap (<1 gün, sıfır risk — Faz A):** `probes.py:194` `Rule.ends()` düzeltmesi, `loader.py` `probe=`/`values=`, `confound_check.py` + `runner.py` ve Hat 5 korkuluk tablosu.
2. **İkinci yap (en büyük hız çarpanı — Faz B):** `DecodeController` (`odana_eval` + `odana_server` tek kaynak) + süreç-içi `topk_logits`/`probe_answer` + `score_from` toplu prefill (`odana_eval10` Faz-2 `P2-W0` ile tek seferde!).
3. **Üçüncü yap (en büyük ürün getirisi, kapılı — Faz C):** Evrensel kör doğrulama (`P2-3/P2-4` sonrası) + **128K Inkling** açan yuva-bazlı karma KV (`Mix B`/`Mix C`, `long-71 100/100` sonrası).
4. **Asla yapma:** Yumuşak KV zayıflatma, sunucuda `Aitken`, statik tereddüt cezası, saf `fork-tournament`, sürekli açık termostat.
