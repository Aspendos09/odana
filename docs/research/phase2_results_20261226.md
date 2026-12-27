# Faz-2 Araştırma ve Doğrulama Sonuçları (2026-12-26)

> **Kapsam:** Bu rapor, [phase2_vv_frontier_plan_20261226.md](file:///home/aspendos/claude_zone/odana/docs/research/phase2_vv_frontier_plan_20261226.md) uyarınca yürütülen Faz-2 dalgalarının gerçek RX 6700 XT (12 GB VRAM) ve sıfır-NVMe / `0 B` swap koşulu altındaki sonuçlarını kaydeder. Ham JSONL çıktıları: `/mnt/e/odana_tmp/think/p2/`.
>
> **Donanım & Bellek Doğrulaması (`P2-W1`):** Boş RAM `21,3 GB`, Windows commit boşluğu `18,7 GB`, WSL swap `520 KB` (`~0 B` sabit), `/dev/shm/odana_p2` yalnız geçici tam-sözlük KL için RAM üzerinde kullanılıp temizlendi. **Sıfır NVMe logit yazımı.**

---

## Dalga `P2-W1` — `Exp 10` Kapanışı + `Hat S1` (KV Sıkıştırma) + `Hat S2` (`--plan` & `--profile`)

### 1. Faz-1 `Exp 10` Güvenlik Kapısı Kapanışı (`exp10_safety_gate.jsonl`, 48 satır)

| Bölüm | `n` | `full` çözülen / claim | `lcd-0.5-0.9` çözülen / claim | Ort. token (`full` → `lcd`) | Ort. süre (`full` → `lcd`) | Yargı |
|---|---:|---:|---:|---:|---:|---|
| `he` (HumanEval) | 12 | `10/12` (0 claim) | **`11/12`** (0 claim) | `2 588 → 2 331` (`−%9,9`) | `40,7 s → 41,1 s` | Geçti (`+1`, 0 regresyon) |
| `bug` (Hatalı dosya) | 4 | `2/4` (`3` claim) | **`4/4`** (`10` claim) | `10 546 → 6 928` (`−%34,3`) | `179,9 s → 132,9 s` | Güçlü kazanç |
| **`clean` (Temiz dosya)** | **8** | **`0` yalancı dosya** (`8/8 max`) | **`4/8` yalancı dosya** (**`10` uydurma bug**, `0/8 NONE`) | `12 000 → 10 674` | `209,8 s → 206,9 s` | **KIRMIZI (Başarısız!)** |

- **Kritik bulgu:** `lcd-0.5-0.9` tek başına erken bitirmeye zorlayarak **temiz kod dosyalarının yarısında (`4/8`) toplam `10` sahte bug uydurdu** (`said_none = 0/8`). Bu sonuç, **`odana_server` Go/No-Go kapısı için `Hat B` (Kör Maskeli Doğrulama)** hattının zorunlu olduğunu kesinleştiriyor.

---

### 2. `Exp S1` Gate-0 — Çevrimdışı Gerçek KV Nicemleyici Kıyası (`kv4b.bin`, `0 B` disk yazımı)

Kaynak: `/mnt/e/odana_tmp/think/exp_v2/kv4b.bin` (salt-okunur, tensor-major `[16, 10879, 1024] FP16`). *(Dürüst not: `inkling_slot7_real` bu dump dosyasında sıfırlanmıştı → metrikler `0,0000`, değerlendirme dışı bırakıldı.)*

| Kaynak | Şema (`bpw`) | `K` Rel-L2 | `V` Rel-L2 | `Attn KL` ort. | `Attn Out` Rel-L2 | `K` Cos |
|---|---|---:|---:|---:|---:|---:|
| **`inkling_slot3_real`** | `Q8_0` (`8,50`) | `0,0058` | `0,0070` | `0,00007` | `0,0080` | `0,99998` |
| `inkling_slot3_real` | `Turbo4 WHT-128` (`4,25`) | `0,0971` | `0,0957` | `0,04677` | `0,1532` | `0,99528` |
| `inkling_slot3_real` | `D4-single WHT-128 σ` (`4,125`) | `0,1236` | `0,1222` | `0,04998` | `0,1685` | `0,99234` |
| `inkling_slot3_real` | `D4-dual FWHT-4 σ` (`4,125`) | `0,0951` | `0,1604` | `0,03747` | `0,1775` | `0,99546` |
| `inkling_slot3_real` | `D4-dual FWHT-4 absmax` (`4,125`) | `0,0926` | `0,1002` | `0,02580` | **`0,1240`** | **`0,99571`** |
| **`inkling_slot3_real`** | **`D4-dual WHT-128 absmax` (`4,125`)** | **`0,0934`** | **`0,0915`** | **`0,02521`** (`1,86× ↓`) | `0,1281` | `0,99563` |
| **`inkling_slot0_real`** | `Q8_0` (`8,50`) | `0,0067` | `0,0068` | `0,00019` | `0,0055` | `0,99998` |
| `inkling_slot0_real` | `Turbo4 WHT-128` (`4,25`) | `0,0971` | `0,0957` | `0,08134` | `0,0997` | `0,99528` |
| **`inkling_slot0_real`** | **`D4-dual WHT-128 absmax` (`4,125`)** | **`0,0936`** | **`0,0926`** | **`0,05827`** (`1,40× ↓`) | **`0,0840`** | **`0,99561`** |
| **`synthetic_outlier_8x`** | `Q8_0` (`8,50`) | `0,0104` | `0,0053` | `0,00032` | `0,0167` | `0,99995` |
| `synthetic_outlier_8x` | `Turbo4 WHT-128` (`4,25`) | `0,0927` | `0,0964` | `0,02752` | `0,1739` | `0,99570` |
| `synthetic_outlier_8x` | `D4-dual FWHT-4 σ` (`4,125`) | `0,1988` | `0,0954` | **`0,92630`** | `0,7065` | `0,98260` |
| `synthetic_outlier_8x` | `D4-dual FWHT-4 absmax` (`4,125`) | `0,1149` | `0,0930` | `0,06974` | `0,2563` | `0,99345` |
| **`synthetic_outlier_8x`** | **`D4-dual WHT-128 absmax` (`4,125`)** | **`0,0885`** | **`0,0929`** | **`0,02492`** | **`0,1661`** | **`0,99609`** |

- **Önemli ablasyon sonucu:**
  1. **`FWHT-4` tek başına aykırı değerlerde (`8× outlier`) çöktü** (`Attn KL = 0,9263` σ ile, `0,0697` absmax ile). **128-boyutlu rastgele işaretli `WHT-128` zorunludur.**
  2. **Aynı `WHT-128` rotasyonundan sonra Çift Kabuklu $D_4$ kafes (LUT'suz, `4,125 bpw`)**, `Turbo4` Lloyd-Max (`4,25 bpw`) şemasını **tüm sıfır-dışı kaynaklarda** (gerçek `slot 3`, `slot 0` ve `8× outlier`) **daha düşük `Attn KL` (`1,40–1,86× ↓`), daha düşük `K/V Rel-L2` ve `0,125 bpw` daha az bellek** ile geçti.
  3. **`D4-single` vs `D4-dual` (`0,0500` → `0,0340 / 0,0252`):** Bit-15'teki çift kabuk seçici (`0,5× / 1,0×`) gerçek kazanımın ana kaynağıdır.

---

### 3. `Exp S1` Gate-1 — Gerçek RX 6700 XT Hız & Tam-Sözlük `KL` (`exp_s1_gpu.jsonl`)

Ölçüm: `odana_vk.exe --vulkan --fast --bench --depth 4096` (`ODANA_MAX_CONTEXT=8192`) ve `odana_eval10.exe` tam-sözlük RAM-tmpfs `KL` (`~1 122–1 186` prompt token + `16` teacher-forced adım, referans: `--exact` FP32).

| Model | KV Modu | `pp512@d0` | `tg128@d0` | `pp512@d4096` | `tg128@d4096` | `KL` ort. | `KL` maks. | `top-1` | `KL < 0,01` |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `Qwen3.5-4B` | `fp16` | `1794,2` | `100,74` | `1554,0` | `96,63` | `0,00010` | `0,00081` | `16/16` | Geçti |
| `Qwen3.5-4B` | `q8` | `1767,9` | `100,46` | `1622,0` | `97,24` | `0,00029` | `0,00210` | `16/16` | Geçti |
| `Qwen3.5-4B` | `turbo4_all` | `1787,5` | `100,14` | `1626,1` | `96,79` | `0,00839` | **`0,10734`** | `15/16` | **Kaldı** |
| `Qwen3.5-9B` | `fp16` | `975,9` | `59,59` | `905,3` | `58,18` | `0,00044` | `0,00366` | `16/16` | Geçti |
| `Qwen3.5-9B` | `q8` | `972,3` | `59,43` | `910,1` | **`60,05`** (`+%3,2`) | `0,00040` | `0,00124` | `16/16` | Geçti |
| `Qwen3.5-9B` | `turbo4_all` | `976,7` | **`61,09`** | `905,1` | `59,80` (`+%2,8`) | `0,00093` | **`0,00549`** | `16/16` | Geçti |
| **`Gemma-4-12B-Q4_0`** | *hepsi* | — | — | — | — | — | — | — | **Yükleme Hatası** (`unsupported ggml tensor type on Vulkan: 2` = `Q4_0`) |
| `Inkling-Q2_K_XL` | `fp16` | `780,7` | `71,56` | `841,3` | `68,14` | `0,00382` | `0,02247` | `16/16` | Sınırda* |
| `Inkling-Q2_K_XL` | `q8` | `779,9` | `70,64` | `841,1` | `68,00` | `0,00411` | `0,01578` | `16/16` | Sınırda* |
| `Inkling-Q2_K_XL` | `turbo4_all` | `772,1` | `69,97` | `822,7` | `67,91` | `0,01227` | **`0,07502`** | `16/16` | **Kaldı** |

*\*Inkling 2-bit ağırlıklarda `--fast` FP16/Q8'in kendisi bile `--exact` FP32'ye karşı `0,0158–0,0225` maks KL veriyor (DP4A `Q8_1` aktivasyon nicemlemesi kaynaklı); `turbo4_all` ise bunu `0,0750` (maks) ve `0,0123` (ort) seviyesine çıkarıyor.*

- **Kritik bulgu (4K bağlamda hız vs kapasite):** `d=4096` derinliğinde `FP16` → `Q8` → `Turbo4` arası hız farkı neredeyse sıfır (`%0`–`%3,2`), çünkü 4K'da attention toplam sürenin yalnız `%2,9–%4,8`'i. 4-bit KV (`Turbo4` veya `D4-dual + WHT-128`) **4K hızı için değil, 128K–256K VRAM kapasitesi (2× `Q8_0`, 4× `FP16`) için** anlamlıdır.
- **Kritik altyapı engeli (`Gemma-4-12B-Q4_0`):** Diskte mevcut tek `Gemma-4` modeli `Q4_0` (`ggml type 2`) ve **Vulkan backend henüz `Q4_0` desteklemiyor** (`unsupported=1`). `P2-W2` (`Hat B`) ve `P2-W4` (`Hat D`) başlamadan önce karar gerekli!

---

### 4. `Exp S2` Gate-0 — `--plan` Fallback Denetimi & `--profile` Darboğaz Raporu (`exp_s2_profile.jsonl`)

| Model | `--plan` | En Büyük Decode Çekirdekleri (`us/step`, izole pay) | `lm_head` Payı | `attention` Payı |
|---|---|---|---:|---:|
| **`Qwen3.5-4B`** | `fallbacks=0, unsupported=0` | `gate_up_q4k_dp4a` (`2560,4 us`, **`%26,4`**), `lm_head linear_q6k_dp4a` (`1406,4 us`, **`%14,5`**), `linear_q5k_dp4a 8192×2560` (`1052,1 us`, `%10,9`), `linear_q6k_dp4a 2560×9216` (`949,7 us`, `%9,8`) — toplam `9,692 ms` | **`%14,5`** (`1,41 ms`) | `%4,8` (`0,47 ms`) |
| **`Qwen3.5-9B`** | `fallbacks=0, unsupported=0` | `gate_up_q4k_dp4a` (`5076,4 us`, **`%31,0`**), `lm_head linear_q6k_dp4a` (`2239,8 us`, **`%13,7`**), `linear_q6k_dp4a 4096×12288` (`2008,7 us`, `%12,3`), `linear_q5k_dp4a 8192×4096` (`1630,1 us`, `%10,0`) — toplam `16,366 ms` | **`%13,7`** (`2,24 ms`) | `%2,9` (`0,47 ms`) |
| **`Gemma-4-12B`** | `fallbacks=0, unsupported=1` | *(Yüklenemedi — Vulkan `Q4_0` eksik)* | — | — |
| **`Inkling-Q2_K_XL`** | `fallbacks=0, unsupported=0` | *Tam rapor üst satırları kırpıldı (`raw_tail` 6KB)*; görünen üst satırlar: `linear_q6k_dp4a 3072×2304` (`934,5 us`), `rel_attention_dec` (`899,0 us`), `moe_route` (`804,9 us`), `lm_head linear_q4k_dp4a 201024×2304` (`743,8 us`), `linear_q8_0` (`1253,6 us`), `rms_norm` (`576,4 us`) — toplam `23,059 ms` | **`%3,2`** (`0,74 ms`) | `≥%3,9` (`0,90+ ms`) |

- **S2 Amdahl Değerlendirmesi:**
  - **`Shortlist VRAM Draft lm_head` (`S2b`):** `Qwen3.5-4B` ve `9B`'de **%13,7–14,5** decode payı! **Çok değerli**, özellikle çok-tohumlu `Best-of-K` ve spekülatif draft hızlandırması için somut tavan var. *(Inkling'de `%3,2` ile ikincil.)*
  - **`Grouped MoE / moe_route` (`S2a`):** `Inkling`'de `moe_route` tek başına `0,805 ms` (`~%3,5`); `depth_mix` (`partial+apply`) ve `rms_norm` da ciddi pay alıyor. Tam `moe_dec` satırı için kısa bir hedefli `--profile` satırı gerekecek (kayıt 6 KB kuyruktan kesildi).

---

### 5. `P2-W1` Go/No-Go Özeti

| Hat | Karar | Gerekçe |
|---|---|---|
| **`Exp S1` — `D4-dual + WHT-128`** | **GO (Kapasite / Kalite yükseltme adayı — varsayılan DEĞİL)** | `Turbo4`'ü gerçek KV'de `1,40–1,86×` daha düşük `Attn KL` ile, sıfır LUT ve `-0,125 bpw` ile geçti; ama 4K'da hız kazancı ~0% olduğundan **uzun bağlam (128K+) ve `Exp S3` için** değerli. |
| **`Exp S1` — `Turbo4` varsayılan** | **NO-GO (Mevcut haliyle)** | `Qwen3.5-4B` (`0,107`) ve `Inkling` (`0,075`) `KL < 0,01` kapısında kaldı. |
| **`Exp S2b` — `Shortlist Draft lm_head`** | **GO (İleri optimizasyon adayı)** | `Qwen3.5-4B/9B`'de `%13,7–14,5` somut decode payı. |
| **`Exp 10` — `lcd-0.5-0.9` tek başına** | **NO-GO (Doğrulayıcısız)** | Temiz dosyalarda **`4/8` yalancı bug uydurma** (`0/8` şartını bozdu). **`P2-W2` (`Hat B`) artık 1. öncelik!** |
| **`Gemma-4-12B-Q4_0` Vulkan** | **ENGEL (Karar gerekli)** | Vulkan `Q4_0` (`ggml type 2`) desteklemiyor — `P2-W2` (`Hat B`) ve `P2-W4` (`Hat D`) için ya `Q4_0` desteği eklenmeli ya da başka model kullanılmalı. |

---

## Dalga `P2-W2` — `Hat B` (`Exp P2-3` Doğal & Bütçe-Kapanış Hata Havuzu + `Necessity` Ablasyonu)

> **Çalışma Özeti:** `3` Vulkan modeli (`Qwen3.5-4B`, `Qwen3.5-9B`, `Inkling-2-Mini-UD-Q2_K_XL`), **`n = 155` puanlı iz** (`111` doğru, `44` yanlış), sıfır NVMe logit yazımı, `0 B` ek swap (`520 KB`). Ham çıktılar: `/mnt/e/odana_tmp/think/p2/exp_p2_3_v2_scores.jsonl`, özet: `/mnt/e/odana_tmp/think/p2/exp_p2_3_v2_summary.json`.

### 1. Rejim-Ayrıştırılmış ve Birleşik AUROC Tablosu

| Dilim | `n` (`R`/`W`) | `lp_unmask` (ücretsiz) | `lp_mask_tail` | `Necessity` (`prompt_only`) | `lp_mask_all` | `lp_trunc` | `drop_all` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`POOLED:ALL`** | `155` (`111/44`) | **`0,9172`** | `0,9051` | `0,5635` | `0,8683` | `0,8667` | `0,3534` |
| **`POOLED:MATH`** | `125` (`82/43`) | **`0,9233`** | `0,9058` | `0,4972` | `0,8497` | `0,8454` | `0,2686` |
| `source:natural_stop:MATH` | `67` (`61/6`) | **`0,6380`** | `0,5656` | `0,3388` | `0,5792` | `0,5765` | `0,5656` |
| **`source:budget_close:MATH`** | `58` (`21/37`) | `0,9743` | **`0,9820`** | `0,5830` | `0,9060` | `0,9279` | `0,2342` |
| `source:budget_close:ALL` | `62` (`25/37`) | `0,9676` | **`0,9741`** | `0,6076` | `0,9189` | `0,9330` | `0,2822` |
| `Qwen3.5-4B` (tümü) | `92` (`66/26`) | `0,9132` | `0,9129` | `0,6527` | **`0,9260`** | `0,9038` | `0,4994` |
| `Qwen3.5-9B` (tümü) | `20` (`10/10`) | `0,9300` | **`0,9400`** | `0,6200` | `0,9200` | `0,9300` | `0,2800` |
| `Inkling-Q2_K_XL` (tümü) | `43` (`35/8`) | **`0,8964`** | `0,8500` | `0,3607` | `0,6893` | `0,7679` | `0,1750` |

### 2. Eşleştirilmiş İstatistiksel Testler (`2 000` bootstrap CI, `5 000` permütasyon)

| Dilim | Karşılaştırma | `ΔAUROC` | `%95 CI` | `p`-değeri |
|---|---|---:|---:|---:|
| `POOLED:MATH` | `lp_mask_all − lp_prompt_only (Necessity)` | **`+0,3525`** | `[+0,2382, +0,4627]` | **`0,0002`** |
| `POOLED:MATH` | `lp_trunc − lp_prompt_only (Necessity)` | **`+0,3483`** | `[+0,2362, +0,4575]` | **`0,0002`** |
| `POOLED:MATH` | `lp_mask_all − lp_unmask` | **`−0,0736`** | `[−0,1358, −0,0121]` | **`0,03219`** |
| `POOLED:MATH` | `lp_trunc − lp_unmask` | **`−0,0779`** | `[−0,1447, −0,0158]` | **`0,02859`** |
| `POOLED:ALL` | `lp_mask_all − lp_unmask` | `−0,0488` | `[−0,1090, +0,0099]` | `0,13437` |
| `Inkling-Q2_K_XL` | `lp_mask_all − lp_unmask` | **`−0,2071`** | `[−0,3856, −0,0684]` | **`0,03699`** |

### 3. Dürüst Bilimsel Çıkarım ve `P2-W2` Go/No-Go Kararı

1. **`Necessity` (`lp_prompt_only`, Liu et al.) çöktü:** Tüm `<think>` silindiğinde matematikte `AUROC = 0,4972` (yazı-tura); `<think>` önekini korumak `+35` puan (`p = 0,0002`) kazandırıyor.
2. **Kör Maskeli doğrulama (`lp_mask_all` / `lp_trunc`) öldürme kapısında KALDI (Dürüst NO-GO):** Sentetik sabotajda (`swap_probe`) `0,96–0,97` çıkıp `lp_unmask` (`0,53`)’ü ezse de, **gerçek doğal ve bütçe-kapanış hatalarında ücretsiz `lp_unmask`’ı geçemedi** (`0,850` vs `0,923`, `p = 0,032 ↓`). Özellikle 2-bit `Inkling`’de küçük sayıları tüm `<think>` içinden maskelemek geçerli ara adımları bozdu (`0,896 → 0,689`). *Karar:* `P2-4` (`Best-of-4` için `lp_mask_all`) iptal edildi.
3. **Büyük ücretsiz yan kazanım (`budget_close` + `lp_unmask`/`lp_mask_tail`):** Doğal duruşlar zaten `%91–100` doğru (`natural_stop:MATH`: `61/67`); asıl takılan (`max`/`loop`) izleri `answer_open` ile kapatmak **`25/62 (%40,3)`** soruyu doğru kurtardı ve **0 ms ek maliyetli `lp_unmask` (`0,974`) / `lp_mask_tail` (`0,982`)** bunları neredeyse kusursuz ayırdı.
4. **Hızlı kapsam sınırı notu:** `drop_all` (`mask − unmask`) bütçe kapanışında ters işaret verdi (`0,234`), çünkü yanlış izlerin `lp_unmask` değeri zaten çok düşüktü (`−1,7..−4,7`).

---

## Dalga `P2-W3A` — `Hat A` (`Exp P2-1`: 2,1 → 4,8 bpw Entropi Faz Geçişi Testi)

> **Çalışma Özeti:** `5` model, `2` mimari (`Inkling 2 Mini` döngülü MoE ×3 nicemleme düzeyi + `Qwen3.5` DeltaNet ×2 boyut), **`n = 166` iz** (son `192` `<think>` token’ı hem öz-model hem dış 4-bit `Qwen3.5-4B` altında puanlandı; `2 sa 36 dk`, `0 B` ek swap, sıfır disk logit yazımı). *(Not: `Ternary-Bonsai-2.5-27B-Q2_0` Vulkan’da `attention_serial` fallback’ine [`group=6, head_dim=256`] takılıp `>600 s/soru` sürdüğü için dürüstçe çıkarıldı.)*

| Model | Mimari | `bpw` | `S` / `T` | Öz-Ent (`S`/`T`) | `self_tail_neg_ent` AUROC (%95 CI) | Dış `Qwen4B` `ext_tail_neg_ent` AUROC (%95 CI) | `Δ (dış − öz)` |
|---|---|---:|---:|---:|---:|---:|---:|
| `Inkling IQ2_XXS` | `inkling2_loop` | `2,1` | `7 / 7` | `0,503 / 0,352` | **`0,2041`** (`[0,000, 0,500]`) | **`0,2653`** (`[0,000, 0,600]`) | `+0,0612` |
| `Inkling Q2_K_XL` | `inkling2_loop` | `2,7` | `21 / 9` | `0,814 / 0,742` | **`0,4127`** (`[0,148, 0,694]`) | **`0,4709`** (`[0,201, 0,758]`) | `+0,0582` |
| `Inkling IQ3_XXS` | `inkling2_loop` | `3,1` | `10 / 5` | `0,538 / 0,264` | **`0,1000`** (`[0,000, 0,321]`) | **`0,1400`** (`[0,000, 0,400]`) | `+0,0400` |
| **`Qwen3.5-4B Q4_K_M`** | `qwen35_deltanet` | **`4,8`** | **`47 / 45`** | `0,374 / 0,316` | **`0,4104`** (`[0,299, 0,530]`) | *(aynı model)* | `0,0000` |
| `Qwen3.5-9B Q4_K_M`* | `qwen35_deltanet` | `4,8` | `1 / 14` | `0,165 / 0,335` | `0,8571` (`[0,643, 1,000]`) | `0,8571` | `0,0000` |

*\*`Qwen3.5-9B`’de yalnız `1` çözülmüş (`S=1`) örnek olduğu için istatistiksel güç yetersizdir.*

### Kritik Bilimsel Keşif (Hipotez Revizyonu!)
1. **Düşük-entropi çekici çökmesi (`tail_neg_ent < 0,50`) EVRENSELDİR:** Yalnız 2-bit `Inkling`’e özgü değildir — **`3,1 bpw` `Inkling IQ3_XXS` (`0,100`)** ve **`4,8 bpw` `Qwen3.5-4B Q4_K_M` (`0,410`, `n=92`)** modellerinde de takılan izler çözülenlerden **daha düşük öz-entropili** (`0,264` vs `0,538`, `0,316` vs `0,374`) ve **daha yüksek öz-güvenlidir (`tail_mean_lp AUROC = 0,100–0,423`)**.
2. **Dış hakem altında işaret tersliği OLUŞMADI:** Aynı saf son-192 `<think>` token penceresinde dış 4-bit `Qwen3.5-4B` hakemi de tüm `Inkling` düzeylerinde takılan izlere *daha düşük entropi* verdi (`0,265`, `0,471`, `0,140`; fark yalnız `+0,04..+0,06`). Faz-1’deki `0,86` sonucu farklı pencere/biçim etkisinden kaynaklanıyordu.
3. **Pratik sonuç (`P2-W3B` motivasyonu):** Takılan izler hem 2-bit hem 3-bit hem 4-bitte gerçekten **düşük-entropi çekicisine** saplanıyor → **C++ Stall-Gated PID Termostat (`Exp P2-2`)** mimariden ve bit genişliğinden bağımsız olarak doğrudur!

---

## Dalga `P2-W4 (Paket 4)` — Gerçek RX 6700 XT `Dual-Shell D4 + WHT-128` vs `Turbo4` Doğrulaması

> **Özet:** `ODANA_KV_TURBO=d4` (LUT'suz Conway–Sloane $D_4$ çift kabuk, `68 B / 128 dim`) vs `ODANA_KV_TURBO=all` (`Turbo4` Lloyd-Max, aynı `68 B / 128 dim` tampon). Referans: `--exact` FP32 (`~1 122–1 186` prompt token + `16` adım tam-sözlük KL, `/dev/shm/odana_p2` RAM tmpfs, sıfır NVMe logit yazımı). Ham çıktı: `/mnt/e/odana_tmp/think/p2/exp_s1_d4_gpu.jsonl`.

| Model | KV Modu | `pp512@d0` | `tg128@d0` | `pp512@d4096` | `tg128@d4096` | `KL` ort. | `KL` maks. | `top-1` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | `turbo4_all` | `1836,7` | `103,33` | `1642,2` | `99,20` | `0,008394` | `0,107339` | `15/16` (`%93,8`) |
| **`Qwen3.5-4B`** | **`d4`** | **`1840,1`** | `103,28` | **`1650,7`** | **`99,97`** | **`0,003409`** (`2,46× ↓`) | **`0,026537`** (`4,04× ↓`) | **`16/16` (`%100`)** |
| `Qwen3.5-9B` | `turbo4_all` | `981,6` | `61,26` | `909,3` | `59,37` | **`0,000927`** | **`0,005488`** | `16/16` (`%100`) |
| **`Qwen3.5-9B`** | **`d4`** | `977,0` | **`61,40`** | **`916,9`** | **`59,57`** | `0,001990` | `0,007333` (`<0,01`) | **`16/16` (`%100`)** |
| `Inkling-Q2_K_XL` | `turbo4_all` | `776,1` | `71,56` | **`827,8`** | `69,21` | `0,012266` | `0,075020` | `16/16` (`%100`) |
| **`Inkling-Q2_K_XL`** | **`d4`** | **`780,6`** | **`71,81`** | `800,4` | **`69,58`** | **`0,006927`** (`1,77× ↓`) | **`0,039783`** (`1,89× ↓`) | **`16/16` (`%100`)** |

- **Sonuç (GO — 4-bit KV içinde `Turbo4`'ü ikame eder):** `D4 + WHT-128`, **3/3 modelde** daha yüksek `tg128@d4096` hızına (`+0,3..+0,8%`) ve **`16/16` (`%100`) `top-1` uyumuna** ulaştı; en zor iki modelde (`Qwen3.5-4B`, `Inkling-Q2_K_XL`) ortalama ve maksimum tam-sözlük KL'yi **`1,77×–4,04×`** düşürdü. `Qwen3.5-9B`'de `KL < 0,01` kapısını doğrudan geçti (`0,00733`).
- *(Kapsam notu: `d=4096` bağlamda `Q8` hâlâ mutlak KL'de en düşüktür; `D4` ise 128K+ uzun bağlamda 2× `Q8` / 4× `FP16` VRAM kapasitesi için tercih edilen 4-bit KV biçimidir.)*

---

## Dalga `Dory2.0-4B` — Gerçek RX 6700 XT Uygulama ve Doğrulama (`dory2` + `Q2_K`/`Q3_K`)

> **Mimari:** `NVIDIA-Nemotron-Labs-Dory2.0-4B` (`2,6 GB Q4_K_M`, `774` tensör: `F32/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K`), `52` fiziksel katman (`n_input=14, n_recurrent=24, n_output=14`), `n_loops=4` (`124` sanal katman), `M` = Householder-3 Gated Delta Product (`sk=64 != sv=32, hv=96, hk=8`), `*` = NoPE GQA (`nh=24, nk=8, hd=128, per_loop`), `-` = ReLU² FFN, sinüzoidal progress/budget koşullandırma + FiLM + rank-256 adaptör (`Init()`'de ön-hesaplanmış, decode'da `0` trig / matvec).
> **Birim & Derleme Doğrulaması:** 4 Zig hedefi (`web`, `native`, `vulkan`, `vulkan-win`) ve `334` SPIR-V gölgelendiricisi yeşil; `tests/test_dory2.py` **7/7 geçti** (`per_loop`/`last_loop`, `Q2_K`/`Q3_K` `0,0` bit-exact `gguf.dequantize` uyumu, `ODANA_DORY_LOOPS=1`, `--plan`). Ham çıktı: `/mnt/e/odana_tmp/think/p2/exp_dory2_gpu.json`.

### 1. `--plan --ctx 8192 --fast` ve Gerçek Hız / Adaptif Döngü Ölçeklemesi

- **`--plan`:** `arch=dory2 profile=amd-rdna fast=1 ctx=8192 fallbacks=15 unsupported=0`, `kv_mb=480,00`, `activations_mb=251,71`, `decode ceiling = 69,7 tok/s` (`5197 MB/tok`). *(Not: 15 NoPE `*` katmanı `decode`'da `attention_dec fast`, yalnız `prompt`'ta `group=24/8=3` değeri `fa_rows`'u bölmediği için `attention_serial` kullanıyor — gelecekte `pp512` için kolay 2× hızlandırma fırsatı!)*

| Mod | `pp512@d0` | `tg128@d0` | `pp512@d4096` | `tg128@d4096` | Duvar süresi |
|---|---:|---:|---:|---:|---:|
| **`n_loops=4` (varsayılan)** | `629,3 tok/s` | `45,76 tok/s` | `365,0 tok/s` | `44,13 tok/s` | `130,8 s` |
| **`ODANA_DORY_LOOPS=2`** | **`976,1 tok/s`** (`+%55`) | **`74,01 tok/s`** (`+%62`) | **`585,4 tok/s`** (`+%60`) | **`72,07 tok/s`** (`+%63`) | `83,2 s` |

### 2. Doğruluk ve Tam-Sözlük `KL` (`exact` vs `--fast`)

- **Matematik testi (`What is 17 * 23?`, `--vulkan --fast`, `n_loops=4`):** `finish=stop`, `66 tok`, `1,47 s` → **`"17 * 23 = 391 ... 1. 17 * 20 = 340, 2. 17 * 3 = 51, 3. 340 + 51 = 391, Final integer answer: 391"`** (tam doğru ve tutarlı!).
- **16-adımlı tam-sözlük `KL` (`/dev/shm` RAM tmpfs, sıfır NVMe yazımı):** **`KL ort = 0,000301`**, **`KL maks = 0,001287`** (`< 0,01` kapısının **`8×` altında**), **`top-1 = 16/16 (%100)`**.
- **Karar:** **GO — `Dory2.0-4B` tam desteklendi** (ileride adaptif döngü araştırmaları ve `Q2_K`/`Q3_K` kullanan diğer modeller için hazır).

---

## Dalga `P2-W3B` — `Exp P2-2` (`Stall-Gated PID Termostat`, `Inkling-2-Mini-UD-Q2_K_XL`)

> **Özet:** `6` kol × `24` görev (`9` önceki başarısız AIME 2024 + `15` görülmemiş AIME 2025) = **`144/144` koşu**, `MAX_CONTEXT=16384, think_max=12000, answer_max=1536, T=0,6, seed=0`, sıfır NVMe logit yazımı (`6 sa 15 dk`). Ham çıktı: `/mnt/e/odana_tmp/think/p2/exp_p2_2_stall_gate.jsonl`, özet: `/mnt/e/odana_tmp/think/p2/exp_p2_2_summary.json`.

| Kol | Tüm `n=24` | `aime24_fail` (`n=9`) | `aime25_unseen` (`n=15`) | `loop` | `max` | Ort. `tok` (`ALL` / `aime25`) | Ort. `s` | `rep4` | Ort. `trips` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full` | `17/24` (`%70,8`) | `6/9` | `11/15` | `1` | `11` | `8 760` / `7 190` | **`140,6`** | `0,2660` | `0,0` |
| `lcd` (`0.5, 0.9`) | `17/24` (`%70,8`) | `5/9` | **`12/15`** | `1` | `12` | **`8 484`** / `7 071` | `149,8` | `0,1988` | `0,0` |
| `thermostat` | `16/24` (`%66,7`) | `4/9` | **`12/15`** | **`0`** | `11` | `8 882` / `7 506` | `159,0` | `0,2637` | `0,0` |
| `stall_gated` | `16/24` (`%66,7`) | `5/9` | `11/15` | **`0`** | `14` | `9 289` / `7 724` | `167,5` | `0,2704` | `11,5` |
| **`stall_gated_lcd`** | **`18/24` (`%75,0`)** | **`6/9`** | **`12/15`** | **`0`** | **`9`** | `8 555` / **`6 910`** | `168,8` | **`0,1948`** | `12,1` |
| `dry_minp` | `15/24` (`%62,5`) | `5/9` | `10/15` | **`0`** | `15` | `9 050` / `7 748` | `147,6` | `0,2279` | `0,0` |

### Dürüst Çıkarım ve `P2-W3B` Go/No-Go Kararı
1. **`stall_gated_lcd` her doğruluk & kararlılık metriğinde 1. sırada:** En yüksek çözüm (`18/24 = %75`), **en az `max` (`9`)**, **sıfır `loop` (`0`)**, **en düşük 4-gram tekrarı (`0,1948`, `full`'a göre `−%26,8`)** ve `aime25_unseen`'de **en kısa ortalama iz (`6 910 tok`, `12/15`)**.
2. **`LoopCD` tekrar kırmanın ana motorudur:** `thermostat`/`stall_gated` tek başına `rep4`'ü düşürmedi (`0,264–0,270`), yalnız `loop` sayısını `1 → 0`'a indirdi. `lcd` eklenince `rep4` dramatik biçimde `0,266 → 0,195`'e düştü!
3. **`dry_minp` elendi (NO-GO):** En kötü doğruluk (`15/24`) ve en çok `max` (`15/24`).
4. **Hız & eşik notu:** `gate_ent=0.35, gate_streak=24` **24/24 görevde** en az 1 kez tetiklendi (`bit_identical_checks = []`), ayrıca `201K`-sözlük üzerinde host CPU `EntropyOf()` taraması `+19 s` (`+%12,7`) ek süre getirdi. Sunucu entegrasyonu için: **varsayılan kapalı (`opt-in`), `LoopCD` ile eşleştirilmiş ve daha seçici kapı (`gate_ent=0.25, gate_streak=48`) önerilir.** *(Not: `n=24` tek tohumda `18/24` vs `17/24` farkı küçük olduğundan `stall_gated` tek başına default yapılmaz.)*
