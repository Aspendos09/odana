# `odana-ndbg` Mimari Planı — Co-Pilot Neural GDB-Server, Canlı Tarayıcı GUI ve Kayıpsız Bayt-Dilimli GGUF Kırpıcı

**Durum:** `BAŞLADI` (2026-12-27). Faz C ve Faz B yazıldı; Faz A bekliyor (aşağıda "Uygulama durumu"). Sözleşmeler: `docs/ARCHITECTURE.md` 19.
**Tarih:** 2026-12-27  
**Kapsam:** Yalnız dokümantasyon kaydı (izlenmeyen araştırma dosyası; commit edilmez).

---

## Uygulama durumu (2026-12-27)

| Faz | Durum |
|---|---|
| **C** kırpıcı | `tools/prune_gguf.py`, `tests/test_prune_gguf.py`. Küçük Inkling'de kırpılmış = maskelenmiş, logit'ler bit-özdeş (Lavapipe). Gerçek başlıkla boyut hesabı, 96/128 uzman: Inkling IQ3_XXS 11,66 → 9,08 GB, Cascade-3 Q4_0 18,27 → 14,11 GB. Gerçek model **kırpılmadı**. |
| **B** sunucu, istemci, arayüz | `tools/neural_debugger/`, `tests/test_neural_debugger.py`. Yapay motorla (`--demo`) tarayıcıda, gerçek `odana_eval` + küçük modelle Lavapipe'ta denendi. RX 6700 XT'de denenmedi. |
| **A** motor kancaları | **Yazılmadı.** Dokunacağı dosyalar (`dory2`, Vulkan, `eval_session.h`) aynı anda `nv/all` dalında değişiyordu; o dal birleşince başlanır. O zamana kadar arayüzde ölçüm, kural, A/B ve uzman panelleri gerçek modelde kapalıdır. |
| **D** taramalar | Faz A'yı bekliyor. |

Plandan sapmalar:
- **`--mode drop-layers` yazılmadı.** Qwen3.5 homojen değil: katman türü sıra numarasından çıkar (`full_attention_interval`), aradan katman silmek sonrakilerin türünü kaydırır.
- **`E:` sürücüsü artık yok**; sabit varsayılan yol konmadı. Öneri, modelin yanındaki `pruned` klasörü; `--out-dir` ve arayüzden değişir.
- **A/B KL'si bir alt sınırdır** (ilk 256 token + kalan), çünkü tam satır geçici dosya gerektirir.
- Ajanın kayıt isteği yazmaz; arayüzde onay bekler.

---

## 0. Kilitli Tasarım Kararları

| Karar | Seçim | Not |
|---|---|---|
| **Faz A model kapsamı** | **`Inkling2` + `Dory2` + `Qwen35` (hepsi birlikte)** | Üç modelin de debug kancaları ilk turda bağlanır. |
| **Kırpılmış GGUF kayıt klasörü** | **Çalışma zamanında değiştirilebilir** | CLI `--out-dir` / `--out` bayrağı + GUI'de düzenlenebilir yol alanı (varsayılan öneri: `E:\local-llm\models\pruned\`, kullanıcı dışa aktarmadan önce serbestçe değiştirebilir). Diskte otomatik kopya üretmez; yalnız kullanıcının açık tetiklemesi/onayıyla yazar. |
| **Zamanlama / Durum** | **`ONAYLANDI — BEKLEMEDE`** | Kullanıcının PC'deki diğer işi bitene kadar uygulamaya, derlemeye ve yeni GPU işlerine geçilmez. |

---

## 1. Sistem Mimarisi (Co-Pilot Paylaşımlı GDB-Server)

Temel ilke: **Tek GPU sahibi (`odana_eval --session`), iki istemci (Kullanıcının Tarayıcısı + Ajan / Deney Betikleri).** Ajan deney koşarken gizli bir süreç açmaz; tüm komutlarını tarayıcının da bağlı olduğu `server.py` üzerinden yollar. Kullanıcı her hamleyi canlı izler, tek tıkla **Takeover** yapıp araya girebilir.

```text
[Kullanıcının Tarayıcısı: http://127.0.0.1:8765] ◄── SSE canlı akış (SVG / Osiloskop / Not) ─┐
        │  (Jumper tıklama, Step, Pause/Takeover, Expert Slider, Export Path)                  │
        ▼                                                                                      │
[tools/neural_debugger/server.py]  ◄── HTTP/JSON ── [tools/neural_debugger/client.py]          │
  • Tek GPU Mutex + Komut Kuyruğu + Pause Kilidi    (Ajanın ve Python deney betiklerinin       │
  • StateStore (/api/state + RAM JSONL Replay)       kullandığı istemci)                       │
  • Her adımı SSE ile tarayıcıya yayınlar ─────────────────────────────────────────────────────┘
        │  stdin/stdout JSON-RPC (`dbg_*` + mevcut `feed`/`mark`/`rewind`)
        ▼
[odana_eval.exe --session --vulkan --fast]  (RX 6700 XT)
        │
        ▼
[core/models/debug_probe.h] → Inkling2 · Dory2 · Qwen35  (kapalıyken 0 overhead)
        │ (toplanan saliency.json — yalnız onay verildiğinde)
        ▼
[tools/prune_gguf.py]  →  Kayıpsız bayt-dilimli yeni .gguf (değiştirilebilir --out yolu)
```

### Temel Mühendislik İlkeleri (Odana Kurallarına %100 Uyum)
- **Kapalıyken sıfır maliyet:** `probe_ == nullptr` iken tek bir tahmin edilebilir dal (`if (probe_ != nullptr)`), sıfır ek tampon; mevcut hız ve KL bit-birebir korunur.
- **Freestanding `core/` & sıfır raw pointer:** `core/models/debug_probe.h` yalnız sabit diziler (`Span<T>`, POD `struct`) kullanır (`zig build web` ve `tests/test_build_hygiene.py` yeşil kalır).
- **Sıfır NVMe aşınması / `0 B` swap:** Tüm aktivasyon slotları, iz geçmişi ve expert sayaçları yalnız RAM'de yaşar.

---

## 2. Katman 1 — C++ Çekirdek Kancaları (`core/models/debug_probe.h`)

### 2.1 Sabit Boyutlu POD Veri Yapıları (Heap yok, `wasm32`-uyumlu)
- **`DebugSubOp`**: `kAll` (katman sonu), `kAttn`, `kFfn` (MoE/MLP), `kLoopCtrl`, `kLoopCtrlQkv`, `kLoopCtrlFfn`, `kGdp` (DeltaNet/GDP), `kAdapter` (Dory2 adaptörü).
- **`DebugRule` (`kMaxDebugRules = 32`)**:
  - `kScale(pass, layer, sub, alpha)`:
    - `alpha == 0.0f` → **0-ohm Jumper Bypass** (`MoeFfn` / `LoopControl` / `Adapter` gerçekten atlanır → gerçek hız kazancı da ölçülür).
    - `alpha != 1.0f` → `backend.Scale(...)` ile kısma (`0.5×`) veya güçlendirme (`1.5×`).
  - `kPatchAct(pass, layer, sub, slot_id, mix)`: RAM slotunda kayıtlı `[1, dim]` aktivasyonu `mix * patch + (1 - mix) * x` ile enjekte eder (*Causal Activation Patching*).
  - `kMaskExperts(pass, layer, uint64_t mask[4])`: `256`-bit maske; kapalı expert'in router logitine `-inf` basar.
- **`DebugWatchEntry` (`kMaxWatchEntries = 256`)**:
  - `norm_x` (`||x||_2`), `norm_dx` (`||x_after − x_before||_2`), **`block_influence = 1 − cos(x_in, x_out)`** (ShortGPT katman önemi), **`cos_pass_delta = cos(Δx_{pass-1}, Δx_pass)`** (katman bazlı `tail_cos`),
  - Opsiyonel **`logit_lens`**: ara `x_`'i `output_norm + output` (`lm_head`) üzerinden geçirip `top-5` `(id, prob)` + Shannon entropisi döndürür,
  - Opsiyonel **`experts`**: MoE router'ın seçtiği `top-k` expert ID ve ağırlıkları (son token için yalnız `64 B` okuma).
- **`core/models/model.h`** ekleri (yalnız 2 sanal metot):
  - `SetDebugProbe(DebugProbe* probe)`
  - `DescribeTopology()` → GUI'nin SVG devre şemasını model adına bakmadan gerçek katman/döngü yapısından dinamik çizmesi için.

### 2.2 Model & Shader Dokunuş Noktaları (Faz A: Üç Model Birlikte)

| Bileşen | Dosya | Cerrahi Kancalar & Kritik Güvenlik Detayı |
|---|---|---|
| **`Inkling2`** | [inkling2.cpp](file:///home/aspendos/claude_zone/odana/core/models/inkling2.cpp#L735-L855) | `messages` (`kLoopCtrl*`), `proj_` (`kAttn`), `moe_out_` (`kFfn` + `kMaskExperts` + `experts`), katman sonu `x_` (`watch` + `kPatchAct` + `logit_lens`). **Kritik güvenlik:** `visit.layer % block_size == 0` blok başlangıcında `PushBlock(n)` atlatılmaz (`proj_` sıfırlanır), böylece `DepthMix` yığını bozulmaz. `kFfn` `alpha==0` ise `MoeFfn` tamamen atlanır. |
| **`Dory2`** | [dory2.cpp](file:///home/aspendos/claude_zone/odana/core/models/dory2.cpp#L465-L530) | `adapter` (`kAdapter`), `tmp_` (`kFfn` / `kAttn` / `kGdp`), döngü çıkışı `state_` (`watch` + `logit_lens`). |
| **`Qwen35`** | [qwen35.cpp](file:///home/aspendos/claude_zone/odana/core/models/qwen35.cpp#L480-L535) | `GatedAttention` (`kAttn`), `DeltaNet` (`kGdp`), `FeedForward` (`kFfn`), katman sonu `x_`. |
| **`moe_route.comp`** | [moe_route.comp](file:///home/aspendos/claude_zone/odana/native/vulkan/shaders/moe_route.comp#L26-L75) | Push constant'a `uint mask[8]` (`32 B`, toplam `52 B << 128 B` Vulkan sınırı); maskeli expert için `s_select[e] = -1.0/0.0`. Maske sıfırken eski davranışla bit-birebir aynı. |

---

## 3. Katman 2 — `odana_eval --session` GDB Komut Seti ([eval_session.h](file:///home/aspendos/claude_zone/odana/native/eval_session.h))

Mevcut `feed`, `generate`, `mark`, `rewind`, `save`, `restore` komutlarına ek **7 `dbg_*` komutu**:
1. `dbg_topology` → katman türleri, döngü sınırları, `n_loops`, `experts`, `used`, `dim`.
2. `dbg_clear` → tüm kural ve watchpoint'leri kapatır.
3. `dbg_rule` → `scale` / `patch` / `mask_experts` kuralı ekler veya günceller.
4. `dbg_watch` → `(pass, layer, sub, logit_lens, experts)` izleme noktası açar.
5. `dbg_dump` → bir sonraki adımda `(pass, layer)` vektörünü RAM slota kaydeder.
6. `dbg_report` → son adımın tüm watch verilerini + decode edilmiş Logit Lens token'larını döner.
7. `dbg_saliency` → kümülatif `[n_layers × n_experts]` REAP aktivasyon/ağırlık tablosunu döner (doğrudan Kırpıcı panelini besler).

---

## 4. Katman 3 — Co-Pilot GDB-Server & Canlı Tarayıcı GUI (`tools/neural_debugger/`)

**Sıfır npm / React / dış Python paketi** — sadece Python stdlib + tek dosya HTML/CSS/SVG/Canvas.

### 4.1 Dosyalar & API
- **`tools/neural_debugger/server.py` (~260 satır):**
  - `GET /` → `index.html`, `GET /api/state` → tam anlık görüntü, `GET /events` → **SSE canlı akış**.
  - `POST /api/{feed,step,run,mark,rewind,rule,clear_rules,watch,dump,patch,ab_compare,takeover,note,export_pruned}`.
  - **`/api/ab_compare`:** Tek tıkla `mark` → temiz koşu **A** → `rewind` → aktif jumper/yama ile koşu **B** → `KL(A||B)`, `Δtop-10`, hız farkı ve token diff'ini döndürüp SSE'de yayınlar.
  - **`/api/takeover`:** Kullanıcı **"Ajanı Duraklat"** dediğinde ajanın komutları GPU mutex'inde nazikçe bekler; kullanıcının tıklamaları öncelikli çalışır.
  - **`/api/export_pruned`:** Kullanıcının GUI'de belirlediği çıktı dizini/dosya yolunu alır (CLI `--out-dir` ile de özelleştirilebilir) ve yalnız açık kullanıcı onayıyla `tools/prune_gguf.py` işlemini başlatır.
- **`tools/neural_debugger/client.py` (~90 satır):**
  - Ajanın ve deney betiklerinin kullanacağı ince istemci (`note("aime24-63 pass-2 L8 FFN bypass...")`, `set_rule(...)`, `ab_compare(...)`).
- **`tools/neural_debugger/index.html` (~500 satır, koyu osiloskop teması):**
  1. **SVG Devre Şeması & Jumper Haritası:** Modelin gerçek katman ve döngü blokları (`Prologue → Loop Pass 0/1/2 → Epilogue`). `Block Influence` ısı rengiyle boyanır; herhangi bir alt bloğa tıklayınca `1.0× → 0.0× (Kırmızı Bypass) → 0.5× → 1.5×` döner. Ajan kural değiştirdiğinde ekranda canlı yanıp söner.
  2. **Canvas Osiloskop:** Katman/geçiş boyunca `||Δx||`, `Block Influence (1−cos)`, `tail_cos` ve `Logit Lens Entropisi` dalga formları.
  3. **Canlı Logit Lens & A/B Diff Tablosu:** Her `(pass, layer)` için `top-5` token çubukları + A vs B `KL`/hız/çıktı farkı.
  4. **MoE Expert Logic Analyzer & Kırpma Paneli:** `128` expert ısı haritası, **`K expert tut` kaydırıcısı** (canlı boyut önizlemesi `10,0 GB → ~7,1 GB`), **"Canlı Maskele & Test Et"** tuşu, **düzenlenebilir çıktı klasörü/yolu alanı** (varsayılan öneri `E:\local-llm\models\pruned\`, değiştirilebilir) ve onaylı **"GGUF Kaydet"** düğmesi.
  5. **Canlı Ajan Günlüğü & Zaman Çubuğu (Replay):** Ajanın her hipotezi/komutu + kullanıcının müdahaleleri zaman damgalı listelenir; önceki adımlara tıklayıp o andaki osiloskop/devre görüntüsüne geri bakılabilir.

---

## 5. Katman 4 — Kayıpsız Bayt-Dilimli GGUF Kırpıcı (`tools/prune_gguf.py`)

**Yeniden eğitim yok, yeniden nicemleme yok (sıfır ek quant kaybı).**

- **Çıktı yolu yapılandırması:** `--out` / `--out-dir` bayraklarıyla her çağrıda değiştirilebilir (sabit kodlanmış yol yoktur; varsayılan öneri `E:\local-llm\models\pruned\`). Yalnız kullanıcı açıkça çalıştırdığında veya GUI'de onayladığında yazar.

1. **Birincil Mod — `--mode moe-reap` (`Inkling-2-Mini`, `Qwen4-35B-A3B`):**
   - `saliency.json` verisine göre her katmanda en yüksek puanlı `K` expert seçilir (`128 → 96` veya `80`, ~%25–35 boyut küçülmesi).
   - `ffn_gate_inp.weight` (router satırları), `exp_probs_b.bias`, `ffn_gate_up_exps.weight`, `ffn_down_exps.weight` (+ varsa `*_scale`) **ham nicemlenmiş bayt bloklarından doğrudan dilimlenerek** akışlı (düşük RAM) biçimde yeni `.gguf` dosyasına yazılır; `<arch>.expert_count = K` güncellenir.
   - Odana motorunda **tek satır değişiklik gerekmeden** doğrudan yüklenir.
2. **İkincil Mod — `--mode drop-layers` (Deneysel, `Qwen3.5` gibi homojen bloklu modeller):**
   - `Block Influence` en düşük 1–3 katmanı çıkarıp `blk.i.*` indekslerini ve `block_count`'ı günceller.
3. **3 Zorunlu Doğrulama Kapısı:**
   - **Matematiksel Eşdeğerlik:** `pruned.gguf` logitleri == `orig.gguf + kMaskExperts(silinenler)` logitleri (`KL < 1e-4`, `top-1 = %100`) → bayt dilimlemenin sıfır hata yaptığını kanıtlar.
   - **`--plan --fast`:** `unsupported = 0`.
   - **Gerçek Kıyas:** AIME 2025 (15 soru) + HumanEval+ + `tg128@d4096` hız/VRAM kıyası.

---

## 6. Aşamalı Uygulama Sırası

| Faz | İçerik | Doğrulama |
|---|---|---|
| **Faz A** | `debug_probe.h` + **`Inkling2` + `Dory2` + `Qwen35`** kancaları + `moe_route.comp` maske + `eval_session.h` `dbg_*` | 4 Zig hedefi yeşil + `tests/test_debug_probe.py` (`alpha=1` bit-özdeş, `alpha=0` gerçek bypass, `kMaskExperts` CPU=VK eşit) + `test_build_hygiene.py`. |
| **Faz B** | `tools/neural_debugger/{server.py,client.py,index.html}` | `tests/test_neural_debugger.py` (REST/SSE/Takeover kilidi + yapılandırılabilir çıktı yolu) + RX 6700 XT'de tarayıcı canlı doğrulaması. |
| **Faz C** | `tools/prune_gguf.py` (`--out` / `--out-dir` değiştirilebilir) | Sentetik küçük MoE GGUF'ta `pruned == masked(orig)` (`KL < 1e-5`), ardından gerçek `Inkling-2-Mini` kalibrasyonu. |
| **Faz D** | Canlı GUI'de İlk 3 Cerrahi Tarama (`Inkling` + `Dory2` + `Qwen35`) | Tekrar döngüsü otopsisi (`aime24-63`), `Block Influence` haritası, 128-expert saliency haritası. |
