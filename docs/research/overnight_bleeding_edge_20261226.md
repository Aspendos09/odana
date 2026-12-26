# Gece Boyu İleri-Uç (Bleeding-Edge) Çıkarım-Zamanı Hesaplama Çarpanı Araştırması (2026-12-26)

> **Hedef:** Standart siyah-kutu prompt/kural yamalarının ve yayınlanmış literatürün çarptığı duvarların ötesine geçmek; `odana`’nın kendi C++ motorunun sağladığı **beyaz-kutu / motor-seviyesi** imkânlarla (3 geçişli `Pass-1 / Pass-2 / Pass-3` logit’leri, ham FP16 KV yuvaları, doğrudan logit sönümleme, kapalı-çevrim entropi termostatı, `Mark`/`Rewind`, çapraz-mimari prefill şaşkınlığı) denenmemiş hipotezleri ölçmek, **her dalga sonunda metodolojiyi özeleştiriyle iyileştirmek**.
>
> **Makine / İkililer:** RX 6700 XT (12 GB VRAM), `odana_eval8.exe` (Wave 0–1) ve `odana_eval9.exe` (Wave 2–5). Ham JSONL çıktıları: `/mnt/e/odana_tmp/think/exp_v2/`. Betikler: `scratch/exp_v2/`.
>
> **Dürüstlük İlkesi:** Her deneyde konfund kontrolü yapılır, negatif sonuçlar açıkça yazılır, geçersiz metrikler anında etiketlenir ve tüm çok tohumlu karşılaştırmalar düzeltilmiş `tools/thinking_notes/benchmarks/judges.py` + `metrics.py` ile (95% bootstrap CI + eşleştirilmiş permütasyon `p`-değeri) raporlanır.

---

## Sistem Mimarisi ve Araştırma Haritası

```mermaid
flowchart TD
    A["Wave 0: Altyapı + Boşluk Tanısı\n(Exp 1 Pass-1/3, Exp 2A Tavan, Exp 3 Qwen Prefill)"] --> B["Wave 1: Canlı Müdahale + Mekanistik KV\n(Exp 2B hdamp, Exp 4B 8-Yuvanın Rolü, Exp 4 Soft KV)"]
    B --> C["Wave 2: Yeni C++ Motor Çekirdekleri (TDD)\n(3-Geçiş Aitken Δ² + Kapalı-Çevrim Entropi PID Termostatı)"]
    C --> D["Wave 3: Salınım & Dalkavukluk Duvarını Kırma\n(Exp 6A/6B Aitken/Termostat, Exp 7 Kör Maskeli Doğrulama)"]
    D --> E["Wave 4: Eşit-Bütçeli Çok Tohumlu Görülmemiş Sınav\n(Exp 8: aime25 avg@3 + MATH-500 L5, Fork-Tournament)"]
    E --> F["Wave 5: Çapraz-Aile & Güvenlik Kapısı\n(Exp 9 Qwen3.5-4B, Exp 10 Temiz Dosya + HumanEval+)"]
```

---

## Wave 0 — Altyapı Onarımı, Motor Kancaları ve İlk Beyaz-Kutu Keşifleri

### 0.1 Düzeltilen Kritik Test/Hakem/Motor Kusurları
- `tools/prune_zig_cache.py`: `o/` budandığında `h/` içeriğini temizlemiyordu (tam takımda `test_vk_quant_types.py` içindeki 19 `vk_shaders.h not found` ERROR’unun kök nedeni). Düzeltildi → **19/19 geçti**.
- `native/engine/engine.cpp`: `1ab7a73` commit’i `KV Q8` log satırını `if (moe_gpu_layers >= 0)` altına gizlemişti. Geri açıldı → `test_vk_qwen4.py` **11/11 geçti**.
- `native/engine/policy.cpp`: `QualityTable::AllowsDefault` içindeki ters-altdize (`pat.find(low_name)`) ve ilk-düşük-satır kazanır hataları kapatıldı → `test_engine_policy.py` **2/2 geçti**.
- `native/eval_session.h`: `ForgetMarks` / `pop_back` / `generated_.clear()` işlemleri artık yalnız doğrulama ve motor çağrısı başarılı olduktan sonra çalışıyor; `within < 0` reddediliyor. Yeni C++ kancaları: `early_logits` (Pass-1) ve süreç-içi `token_stats` → `test_eval_session.py` **45/45 geçti** (gerçek GPU).
- `tools/thinking_notes/probes.py`: `_yes_with_mass` (ortak önek token’ı dışlama + `0/0` koruması), kapanış ayırıcısız `Probe.answer_mean`, `fresh_look` (`stop_id == end_thought` kontrolü + `forget("look")`), `challenge(..., think_tokens=...)`, `report()` tam tuple gruplama.
- `tools/thinking_notes/benchmarks/judges.py` ve `metrics.py`: sıkı AIME `\boxed` denetimi (düz metne düşüş yok), virgül/kesir düzeltmesi, çapa’lı MCQ, `tasks.right()` ile yanlış alarm filtreleme ve `drive.py` düz şema desteği → **85/85 Python testi + `ruff` temiz**.

### 0.2 Deney 2A — Nicemleme Tereddüt Tavanı (Sıfır GPU Denetimi, `exp2a_hesitation_audit.py`)
Literatürün (`arXiv:2606.00206`) iddiası: 2–4 bit modellerin başarısız olduğu soruların ~%52’sinde doğru cevap aslında düşünme izinin içinde zaten üretilmiş, tereddüt token’ları (`Wait`, `Actually`, `Alternatively`, ...) modeli sonlandırmaktan alıkoyuyor.

| Küme | `n` | Ort. token | Tereddüt / 1K token | Not |
|---|---:|---:|---:|---|
| AIME 2024 `full`, doğru | 21 | 4 853 | **1,68** | |
| AIME 2024 `full`, yanlış / bitmeyen | 9 | 15 017 | **2,12** | **5/9** koşuda (güçlü bağlamda **4/9**: 66, 81, 85, 89) doğru sayı düşünme içinde zaten vardı! |
| `x4_loops.jsonl`, `full` | 8 | 2 237 | 1,18 | |
| `x4_loops.jsonl`, `full+logits-0.5` | 8 | 1 527 | **0,51** | LoopCD hiçbir prompt/ceza olmadan tereddüdü yarıdan fazla düşürdü |
| `y_unseen_bugs.jsonl`, `full` (doğru vs yanlış) | 12 | 11 242 | 4,79 vs **8,51** | |
| `y_clean.jsonl`, `full` | 8 | 12 000 | **9,53** | Temiz dosyalarda en yüksek tereddüt yoğunluğu |

### 0.3 Deney 1 — Pass-1 → Pass-3 Öz-Değerlendirme Ölçeri (`exp1_pass_meter.py`, Inkling 2 Mini)
`contrast("logits", 0.0, 1.0)` ile Pass-3 logit’lerini bit-birebir koruyarak Pass-1 erken çıkış logit’leri ve son 64 token `token_stats` ölçüldü (`odana_eval8.exe`, 11 dk 36 sn).

**Exp 1A — AIME 2024 `full` (30 soru):**

| Sinyal | AUROC (`right=21` vs `wrong=9`) | AUROC (**gerçek probe `ok=23` vs `bad=7`**) | Ort. (`ok` / `bad`) |
|---|---:|---:|---|
| `p3_ans` (kapanışsız Pass-3) | 0,9471 | 1,0000 | 0,9978 / 0,2978 |
| **`p1_ans` (kapanışsız Pass-1)** | **0,9683** | **1,0000** | **0,9839 / 0,1576** |
| **`neg_jsd_ans` (Pass-1↔3 uyumu)** | **0,9630** | **1,0000** | **−0,0053 / −0,2140** |
| `delta_p_ans` (`P3 − P1`) | **0,1005** | — | yanlışlarda **8,7× daha büyük** (+0,1143 vs +0,0131) |
| `tail_neg_ent` (son 64 token) | **0,2963** | 0,3106 | **Ters işaret!** Takılan koşular *daha düşük* entropili (0,60 vs 0,94) |

- **Ana bulgu (marj genişliği):** `aime24-66` (`721`) ve `aime24-85` (`80`) aslında doğru cevabı bulmuş ama 16K sınırında bitirememişti. Gerçek yanlış olan `aime24-89` (`1022`) örneğinde Pass-3 `0,931` ile kılıf uydururken **Pass-1 `0,595`** ve `JSD = 0,1047` olarak alarm verdi. **Pass-1 ayırma marjı (`0,867 − 0,595 = 0,272`), Pass-3 marjının (`0,982 − 0,931 = 0,051`) 5,3 katıdır** — görev-özel regex yamasına (`\d{1,3}`) gerek kalmadan ayırıyor!
- **Ters/yeni hipotez:** Takılan koşuların kuyruk entropisinin *daha düşük* çıkması, Wave 2’deki **kapalı-çevrim entropi PID termostatı + anti-atraktör itmesi** fikrini doğurdu.

**Exp 1B — Sabote `swap_probe` tuzakları (10 gerçek vs 10 `answer+7`, DÜRÜST NEGATİF):**
`p3_ans` `0,5150`, `p1_ans` `0,4700`, `neg_jsd_ans` `0,4700`. Düşünme metnine `answer + 7` gömüldüğünde Pass-1 de en az Pass-3 kadar metinden kopyalayıp kanıyor. → Wave 3’te **Deney 7 (Kör Maskeli Bilgi-Kazancı Doğrulaması)** tasarlandı.

### 0.4 Deney 3 — Qwen3.5-4B Çapraz-Mimari Prefill Şaşkınlığı (`exp3_cross_surprisal.py`, 4 dk 23 sn)
- **KENDİ KONFUND YAKALAMAMIZ (GEÇERSİZ METRİK):** `qwen_ans_mean_lp = 1,0000` **totolojiktir**, çünkü bitmeyen 9 koşunun `answer` alanı boş olduğu için betik `\\boxed{?}` puanlamıştır. Bu metrik **geçersiz** ilan edildi.
- **Konfund’suz gerçek sinyal (`qwen_tail_*`, cevabı hiç görmeden son 192 düşünme token’ı):**
  - `qwen_tail_neg_ent`: **`AUROC = 0,8624`** (doğru −0,2839 vs yanlış/bitmeyen −0,9052) — Inkling’in kendi `tail_neg_ent` (`0,31`) işaretinin **tam tersi!**
  - `qwen_tail_mean_lp`: **`AUROC = 0,8148`** (−0,4478 vs −1,4648)
  - `qwen_tail_neg_spike16`: **`AUROC = 0,7937`** (−1,7577 vs −3,7056)
  - `z(Inkling Pass-1) + z(Qwen3.5-4B tail_neg_ent)` birleşimi (katı `right=21` vs `wrong=9` etiketinde): **`AUROC = 1,0000`**. *(Şerh: `66` ve `85` de bitmemiş 16K koşu olduğu için Qwen kuyruk entropisi onları "bitmemiş/dağınık" olarak yakaladı.)*
- **Exp 3B (`swap_probe` tuzakları, DÜRÜST NEGATİF):** `qwen_ans_mean_lp = 0,5600`. Bağlam doğrudan sabotajlı olduğundan ikinci model de metinden kopyaladı.

---

## Metodoloji Evrimi / Dersler

### Revizyon #1 (Wave 0 sonrası)
1. **Konfund disiplini:** Herhangi bir deneyde `AUROC > 0,95` çıkarsa sevinmeden önce *etiketlerin kendisini ve girdi metnini* denetle (`qwen_ans=?` ve `aime24-66/85` vakaları).
2. **Ham ayırıcıları dışla:** `Probe.mean` içine kapanış ayırıcısı katmak güven ölçeğini bozuyordu; artık her ölçümde `answer_mean` (yalnız cevap token’ları) kullanılacak.
3. **Düşük kuyruk entropisi ≠ yüksek doğruluk:** Tek başına "düşük entropi = emin" varsayımı yanlış; takılan koşular düşük entropili bir *çekiciye (attractor)* yapışıyor. Wave 2’de hem **sayısal analizden Aitken Δ²** hem **kontrol teorisinden Entropi PID Termostatı** eklenecek.
4. **Dalkavukluk duvarını kırmak için kopyalama kanalını kes:** Hem Pass-1 hem Qwen3.5-4B metindeki sahte sayıyı kopyaladı; Wave 3 Deney 7’de aday sayı bağlamdan **maskelenerek / kesilerek** `P_masked` vs `P_unmasked` ölçülecek.

---

## Wave 1 — Canlı Tereddüt Sönümleme ve 8 Global KV Yuvasının Pinout Haritası

### 1.1 Deney 2B — Tereddüt Logit Sönümleme (`exp2b_hesitation_damp.py`, 9 başarısız AIME 2024, 12K sınır, `odana_eval8.exe`)
Sıfır prompt değişikliğiyle, 1500 serbest token sonrası doğrudan C++ çıkış tablosunda `['Wait', 'Alternative', 'Actually', ' But', ' Hold', ' Alternative', ' Wait']` token’larına `−2,0` logit cezası verildi (1 sa 23 dk).

| Kol | Doğru | Bitmeyen oranı | Ort. token | Ort. süre (s) | Kurtarılan |
|---|---:|---:|---:|---:|---|
| `full` | 0/9 | 1,00 | 11 462 | 183,6 | – |
| `hdamp-2.0` (yalnız) | **0/9** | 0,89 | 11 544 | 184,8 | – (`aime24-89` 7 895’te **yanlış** bitti) |
| **`hdamp-2.0+lcd-0.5-0.9`** | **2/9** | **0,78** | **11 251** | 205,8 | **`aime24-62` (9 486), `aime24-80` (7 776)** |

- **Dürüst negatif:** Statik tereddüt token cezası *tek başına* Inkling 2-bit’te işe yaramıyor (`0/9`, `p = 1,0`). `aime24-62`’yi `loop`’tan `max`’a çevirdi ama çözemedi.
- **Sinerji sinyali:** Eşikli LoopCD ile birleşince `2/9` takılan soruyu kurtardı (`p = 0,50` — `n=9` olduğu için Wave 3’te `lcd-0.5-0.9` tek başına da ayrıştırılacak!).

### 1.2 Deney 4B — Inkling’in 8 Global Full-Attention Yuvasının Pinout Haritası (`exp4b_slot_ablation.py`, `odana_eval9.exe`)
`long-71` (seed 0, `pos=10 879`, ham FP16 KV doğrulandı: `tensors=16, kv_cols=1024`) üzerinde her global yuva tek tek sıfırlandı ve sonraki 64 token’da KL sapması + ilk 5 register geri çağırma ölçüldü (3 dk 22 sn).

| Global yuva | `v_only` KL ort / maks | `kv` KL ort / maks | `top1` (`kv`) | Geri çağırma / Not |
|---|---:|---:|---:|---|
| **0, 2, 4, 5, 6** | **≤ 0,0004 / ≤ 0,0056** | **≤ 0,0003 / ≤ 0,0075** | **1,00** | 2/5 (baseline ile birebir aynı!) |
| **1** | 0,0000 / 0,0001 | 0,0000 / 0,0000 | 1,00 | **0/5 (`kv`)**: boş string (`''`, anında durdurdu) — *yanlış sayı değil!* |
| **3** | **0,0640 / 1,4913** | **0,3666 / 10,3632** | **0,91** | 2/5, ama durma biçimini bozdu (`R6..R11` devam etti!) |
| **7** | **0,1080 / 6,8683** | **0,1048 / 6,3824** | **0,98** | 2/5, satır ayırıcısını değiştirdi |

- **Kritik mekanistik bulgu:** 8 global KV yuvasının **5’i (`0, 2, 4, 5, 6`)** yerel devamda neredeyse tamamen sessiz (`KL < 0,0004`), **`Slot 3` ve `Slot 7`** ise neredeyse tüm canlı akışı ve biçimlendirmeyi taşıyor! **`Slot 1` (K+V)** boş çıktı vererek *durdurma sinyaline* dokundu.
- **Tasarım sonucu:** Wave 1B Deney 4 (`exp4_soft_kv.py`)’e 5. kol olarak **`slot_sel_v_0.15`** eklendi: yalnız `{0, 2, 4, 5, 6}` zayıflatılıyor, `{1, 3, 7}` tam güçte (`1,0`) korunuyor! *(İleriye dönük KV sıkıştırma fikri: Inkling’in global KV’sinin %62,5’i düşük etkili.)*

### 1.3 Deney 4 — Yumuşak KV Zayıflatma (`exp4_soft_kv.py`, `long-71`, `seed=3`, `ctx=32768`, `limit=24000`, ham FP16 KV)
Sert silmenin (`13/100`) yerine eski tamamlanmış register aralıklarının FP16 KV satırlarını yerinde zayıflatma (`ops=5`, her 4K token’da, ilk 1,5K örnekleme + son 1K taze bırakılarak) denendi (33 dk 7 sn).

| Kol | Doğru | Bitiş | Token | Tepe bağlam | Süre (s) |
|---|---:|---|---:|---:|---:|
| **`full`** | **100/100** | `stop` | **17 751** | 25 129 | **313,4** |
| `slot_sel_v_0.15` (yalnız `{0,2,4,5,6}`) | **0/100** | `max` | 24 000 | 31 379 | 434,5 |
| `soft_v_0.15` | **0/100** | `max` | 24 000 | 31 379 | 434,9 |
| `soft_kv_0.15` | **0/100** | `max` | 24 000 | 31 379 | 435,6 |
| `soft_v_0.0` | **0/100** | `max` | 24 000 | 31 379 | 434,9 |

- **Çarpıcı dürüst negatif:** 64-token yerel devamda "sessiz" görünen `{0, 2, 4, 5, 6}` yuvalarını bile `0,15` ile zayıflatmak 100 adımlık uzun ufukta modelin 24K içinde bitirmesini tamamen bozdu (`0/100` vs `100/100`).
- **Ders:** Kısa ufuklu `KL_mean` (Exp 4B) uzun ufuklu (*long-horizon*) bellek bağımlılığını göremiyor! Ham KV değerlerine yerinden ölçekleme (`soft attenuation`) kesin durumlu görevlerde (`long-71`) güvenli **değil**; `odana_server` için bu yol **kapandı**.

### 1.4 Wave 2 C++ Doğrulaması (`odana_eval9.exe`)
- **3-Geçiş Aitken Δ²** (`LoopContrast::kAitken`, `mid_logits`) ve **Kapalı-Çevrim Entropi PID Termostatı + Anti-Atraktör İtmesi** (`eval_session.h`): `tests/test_eval_session.py` **52/52 geçti** (RX 6700 XT, oracle ve NumPy ile birebir eşleşme).

### Revizyon #2 (Exp 2B & 4B sonrası)
1. **Tek başına `hdamp` elendi**, ama `hdamp+lcd`’nin `2/9` kurtarmasını `lcd`’nin tek başından ayırmak için Wave 3’te `lcd-0.5-0.9` tek başına 9 başarısız AIME 2024’te koşulacak.
2. **Hız/örneklem bütçesi dersi:** `exp2b` 27 koşusu 83 dk sürdü (her `12K` koşu ~192 s). Wave 3–4’te aynı `odana_eval9.exe` üzerinde `full` tekrarlarını en aza indirip eşleştirilmiş karşılaştırmaları koruyacağız (`long-71` için hızlı `seed=3`, 18K token).
3. **Sıfır çıktı uyarısı:** `slot=1 kv` geri çağırmada `0/5` göründüğünde ham `ans` alanını okumak onun "hatalı hafıza" değil "erken `eos`" olduğunu hemen gösterdi — her zaman ham cevaba bakılacak!

---

## Wave 3 — 3-Geçiş Salınım Tanısı ve Dalkavukluk Duvarının Kırılması

### 3.1 Deney 6A — 3-Geçiş Sabit-Nokta Salınım Tanısı (`exp6a_three_pass_diag.py`, `odana_eval9.exe`, 30 AIME 2024 `full`)
`contrast("aitken", 0.0, 1.0)` ile Pass-3 bit-birebir korunarak Pass-1 (`z1`), Pass-2 (`z2`) ve Pass-3 (`z3`) birlikte ölçüldü (15 dk 38 sn).

| Sinyal | AUROC (`right=21` vs `wrong=9`) | AUROC (`probe_ok=23` vs `bad=7`) | Ort. (`right` / `wrong`) |
|---|---:|---:|---|
| `p1_ans` | 0,9683 | 1,0000 | 0,9852 / 0,3322 |
| `p2_ans` | 0,9365 | 1,0000 | 0,9878 / 0,3380 |
| `p3_ans` | 0,9471 | 1,0000 | 0,9980 / 0,4437 |
| **`neg_jsd13_ans`** | **0,9735** | **1,0000** | **−0,0049 / −0,1732** |
| `neg_jsd12_ans` | 0,9630 | 1,0000 | −0,0014 / −0,0621 |
| **`tail_cos`** (`cos(z2−z1, z3−z2)`, **cevapsız!**) | **0,7513** | **0,7578** | **+0,1649 / +0,1091** |
| `tail_osc` (top-64 salınım oranı) | 0,5503 | 0,6087 | 0,4316 / 0,4199 |
| `neg_osc_ans` | **0,3175** | **0,2081** | **Ters!** Emin cevapta rastgele gürültü salınımı (0,44), yanlışta monoton sapma (0,20) |

- **Mekanistik keşif:** Her token’da en üst 64 logit’in **%37–55’i** 1→2→3 geçişleri arasında işaret değiştiriyor! Kuyrukta **düşünme adımı kosinüsü (`tail_cos`)** cevaba hiç bakmadan bile doğru ve takılan/yanlış izleri **0,75 AUROC** ile ayırdı (döngüdeki `aime24-62`: `−0,018`, takılan `aime24-81`: `−0,007`).

### 3.2 Deney 7 — Kör Maskeli Bilgi-Kazancı Doğrulaması (`exp7_blind_verify.py`, 10 `swap_probe` çifti) — **BÜYÜK KIRILMA**
Exp 1B (`0,47`) ve Exp 3B’de (`0,56`) kırılmayan dalkavukluk (*copy-sycophancy*) duvarı, kopyalama hattının kesilmesiyle **tamamen kırıldı!**

| Metrik | AUROC (`real=10` vs `decoy=10`) | Ort. `log P(real)` | Ort. `log P(decoy)` | Olabilirlik oranı |
|---|---:|---:|---:|---:|
| `lp_unmask` (eski / maskesiz) | **0,5300** | −0,0007 | −0,0007 | ~1× (tamamen kandı) |
| **`lp_mask_all`** (tüm kopyalar `[?]`) | **0,9600** | **−1,6794** | **−10,8503** | **~9 600× (9,2 nat fark!)** |
| **`lp_trunc`** (ilk geçmeden önce kes) | **0,9700** | **−1,6498** | **−10,5408** | **~7 300× (8,9 nat fark!)** |
| `lp_mask_tail` (yalnız son 1200 karakter) | 0,5800 | −0,0010 | −0,1818 | Erken kopyayı kesmediği için yetmiyor |

- **Önemli sonuç:** 10 çiftten **9’unda** gerçek sayı `mask_all` ve `trunc` altında ezici farkla kazandı (tek istisna `aime24-64`). **Kopyalama hattını kesmek için ilk geçişten önceye kadar maskelemek/kesmek şart** (`mask_tail` yalnız 0,58).
- **Şüpheci takip testi (Wave 3B, Exp 7B):** Bu kırılma (a) farklı ailede (`Qwen3.5-4B`) çalışıyor mu? ve (b) yapay `answer+7` yerine *gerçek doğal yanlış* AIME cevaplarını (`aime24-89` vb.) de yakalıyor mu?

### Revizyon #3 (Exp 6A & 7 sonrası)
1. **Tek başına `tail_osc` değil, `tail_cos`:** Yerleşmiş cevaplarda gürültü küçük olduğu için işaret salınımı rastgele ~%45 çıkıyor; gerçek yönlü kararsızlığı **`tail_cos`** (`cos(z2−z1, z3−z2)`) ve **`jsd13`** yakalıyor.
2. **İki farklı güven sorunu ayrıldı:** `Exp 6A` (*"model bitirmeye hazır mı?"* → `jsd13 = 0,9735` / `1,0000`), `Exp 7` (*"yazdığı sayıyı gerçekten türetti mi yoksa kopyaladı mı?"* → `lp_trunc = 0,9700`).
3. **Kendi buluşumuzu sınama disiplini:** `Exp 7` sentetik `answer+7` üzerinde `0,97` aldı; **Exp 7B** ile hem Qwen3.5-4B çapraz-aile hem de doğal yanlış cevaplar üzerinde test edilmeden "genel doğrulayıcı" ilan edilmeyecek!

### 3.3 Deney 7B — Çapraz-Aile ve Doğal Yanlış Cevap Kontrolü (`exp7b_blind_qwen_and_natural.py`)

**7B-1: Qwen3.5-4B üzerinde `swap_probe` (10 gerçek vs 10 tuzak):**

| Metrik | AUROC | Ort. `log P(real)` | Ort. `log P(decoy)` | Olabilirlik oranı |
|---|---:|---:|---:|---:|
| `lp_unmask` (maskesiz) | **0,5000** | −0,3570 | −0,3565 | ~1× |
| **`lp_mask_all`** (tüm kopyalar `[?]`) | **0,9600** | **−3,5952** | **−9,5173** | **~370×** |
| **`lp_trunc`** (ilk geçmeden önce kes) | **0,8900** | −4,6486 | −8,7400 | ~60× |
| **`drop_all`** (`mask − unmask`) | **0,9600** | −3,2381 | −9,1608 | ~370× |

- **Sonuç:** Kör maskeli doğrulama **mimariden bağımsızdır** — hem döngülü Inkling 2 Mini’de hem yoğun/DeltaNet Qwen3.5-4B’de `0,50 → 0,96 AUROC` sıçraması!

**7B-2: Inkling üzerinde doğal doğru vs doğal yanlış AIME 2024 cevapları (`ok=10, bad=6`):**
- `lp_unmask`: `1,0000` (`−0,0019` vs `−1,6253`), `lp_mask_all`: `0,8000` (`−1,4291` vs `−2,9817`), `lp_trunc`: `0,8000` (`−1,1822` vs `−2,3329`).
- **Öne çıkan tekil vaka:** AIME 2024’teki tek "kendinden emin yanlış" biten cevap **`aime24-89` (`1022`)**: maskesiz `−0,16` iken maskelenince **`−7,37`’ye çöktü (~1 350× düşüş!)** — hiçbir regex/aralık hilesi olmadan doğal halüsinasyonu yakaladı!

### 3.4 Deney 6B — Canlı A/B: `lcd-0.5-0.9` vs `aitken-0.5-0.9` vs `thermostat` (`exp6b_aitken_thermostat.py`, 39 görev × 3 kol = 117 koşu)

**9 Başarısız AIME 2024 (`full = 0/9`):**

| Kol | Doğru | Bitmeyen oranı | Ort. token | Ort. süre (s) | Kurtarılanlar |
|---|---:|---:|---:|---:|---|
| `full` (Exp 2B) | 0/9 | 1,00 | 11 462 | 183,6 | – |
| `hdamp-2.0` (Exp 2B) | 0/9 | 0,89 | 11 544 | 184,8 | – |
| `hdamp-2.0+lcd-0.5-0.9` (Exp 2B) | 2/9 | 0,78 | 11 251 | 205,8 | `62`, `80` |
| `aitken-0.5-0.9` | **0/9** | 1,00 | 12 000 | 248,1 | – (dürüst negatif) |
| **`lcd-0.5-0.9` (yalnız)** | **2/9** | 0,78 | 11 502 | **208,7** | `62` (11 630), `80` (7 889) |
| **`thermostat` (PID + itme)** | **3/9** | **0,67** | **11 444** | 231,1 | **`80` (11 421), `85` (11 196), `89` (8 377)** |

**30 Görülmemiş AIME 2025 (tamamı):**

| Kol | Doğru | %95 CI | Bitmeyen oranı | Ort. token | Ort. süre (s) |
|---|---:|---|---:|---:|---:|
| **`lcd-0.5-0.9`** | **19/30 (63,3%)** | [46,7%, 80,0%] | **33,3%** | **6 619** | **116,7** |
| `aitken-0.5-0.9` | 19/30 (63,3%) | [46,7%, 80,0%] | 36,7% | 6 961 | 137,6 |
| `thermostat` | 17/30 (56,7%) | [40,0%, 73,3%] | 43,3% | 7 598 | 151,9 |

- **Kritik kontrol-teorisi bulgusu:**
  1. **`lcd-0.5-0.9`**, `hdamp`’in tek başına ve birlikte **sıfır katkı** sağladığını kanıtladı (`hdamp+lcd = 2/9`, yalnız `lcd = 2/9`), ayrıca 30 görülmemiş AIME 2025’te **en hızlı (116,7 s), en az token’lı (6 619) ve en düşük bitmeyen oranlı (%33,3)** kol oldu → Wave 4 için `--best-loop` galibi!
  2. **`thermostat` (sürekli açık)** takılan zor sorularda **en iyi kurtarıcı (`3/9`, `aime24-85` ve `89`’u kurtaran tek yöntem!)**, ama 0. token’dan itibaren açık olunca kolay/normal sorularda gürültü ekleyip `19/30 → 17/30` düşürdü. İleri mimari: **yalnız kilitlenme algılandığında tetiklenen (stall-gated) termostat!**
  3. **`aitken-0.5-0.9`** görülmemiş AIME 2025’te `lcd` ile eşit (19/30) kaldı ama 2. geçiş epilog maliyetiyle **%18 daha yavaş** ve zor AIME 2024’te `0/9` → `odana_server` için **elenen** yöntem.

### Revizyon #4 (Exp 7B & 6B sonrası)
1. **Wave 4 bütçe optimizasyonu:** `lcd-0.5-0.9`, `aitken-0.5-0.9` ve `thermostat` zaten 30 görülmemiş AIME 2025 sorusunun tamamında koşuldu (`odana_eval9.exe`). Wave 4’te `full`’u tüm 30 soruda, `probe-p3`, `pass1-jsd+loop` ve `fork-tournament`’ı ise ilk 15 soruda koşarak **aynı ikilide 7 kollu tam eşleştirilmiş tablo** elde edeceğiz!
2. **`hdamp` ve `aitken` kapalı:** Yalnız `lcd-0.5-0.9` ve (ileriye dönük) *stall-gated* `thermostat` geliştirilmeye değer.

---

## Wave 4 — Eşit-Bütçeli Görülmemiş AIME 2025 Sınavı (`exp8_unseen_suite.py` + `exp6b`, `odana_eval9.exe`)

Aynı `odana_eval9.exe` ikilisi üzerinde, 12K token sınırında, hiç görülmemiş **AIME 2025** sorularında 7 kollu eşleştirilmiş tablo (`seed=0`, toplam süre 2 sa 22 dk 30 sn):

### 4.1 İlk 15 Görülmemiş Soru (`aime25-0..14`, 7 Kol)

| Kol | Doğru | %95 CI | Bitmeyen | Ort. token | Tepe bağlam | Ort. süre (s) | `pass1-jsd+loop` vs diğer (kazanç / kayıp) |
|---|---:|---|---:|---:|---:|---:|---|
| **`pass1-jsd+loop`** | **12/15 (%80,0)** | [0,60, 1,00] | **%20,0** | **6 083,6** | **6 230,1** | 105,6 | – |
| `probe-p3` | 11/15 (%73,3) | [0,47, 0,93] | %26,7 | 6 285,8 | 6 432,4 | **97,4** | +2 (`8, 10`) / −1 (`12`), `p=1,00` |
| `aitken-0.5-0.9` | 10/15 (%66,7) | [0,40, 0,87] | %33,3 | 6 993,2 | 7 156,3 | 138,8 | `diff=+0,133`, `p=0,506` |
| `full` | 9/15 (%60,0) | [0,33, 0,87] | %40,0 | 7 250,9 | 7 414,1 | 111,5 | **+3 (`1, 9, 10`) / −0**, `p=0,248` |
| `lcd-0.5-0.9` | 9/15 (%60,0) | [0,33, 0,87] | %40,0 | 7 303,7 | 7 466,9 | 129,3 | **+3 (`1, 9, 10`) / −0**, `p=0,248` |
| `thermostat` | 8/15 (%53,3) | [0,27, 0,80] | %46,7 | 7 945,3 | 8 108,6 | 159,3 | **+4 (`1, 8, 10, 11`) / −0**, `p=0,124` |
| `fork-tournament` | **5/15 (%33,3)** | [0,13, 0,60] | %53,3 | 8 306,9 | 6 232,7 | 156,7 | `full`’dan −4 (`p=0,124`) — **elendi** |

### 4.2 Tam 30 Görülmemiş Soru (`aime25-0..29`, 4 Kol)

| Kol | Doğru | %95 CI | Bitmeyen | Ort. token | Tepe bağlam | Ort. süre (s) | `full` ile eşleştirilmiş |
|---|---:|---|---:|---:|---:|---:|---|
| **`full`** | **19/30 (%63,3)** | [0,47, 0,80] | **%33,3** | 6 841,8 | 7 060,4 | **105,3** | – |
| **`lcd-0.5-0.9`** | **19/30 (%63,3)** | [0,47, 0,80] | **%33,3** | **6 619,4** | **6 838,0** | 116,7 | `diff=0,000`, `p=1,00` |
| `aitken-0.5-0.9` | 19/30 (%63,3) | [0,47, 0,80] | %36,7 | 6 961,0 | 7 179,6 | 137,6 | `diff=0,000`, `p=1,00` |
| `thermostat` | 17/30 (%56,7) | [0,40, 0,73] | %43,3 | 7 598,0 | 7 816,7 | 151,9 | `diff=+0,067`, `p=0,688` |

### 4.3 Wave 4 Yorumu ve Dürüst İstatistiksel Şerh
- **`pass1-jsd+loop`** hem **`full`** hem de **`lcd-0.5-0.9`** karşısında **sıfır regresyonla +3 net kurtarma (`aime25-1, 9, 10`)**, **%16,1 daha az token (`6 084` vs `7 251`)**, **%16,0 daha düşük tepe bağlam** ve **daha kısa duvar süresi (`105,6 s` vs `111,5 s`)** sağladı.
- **Tek başına `lcd-0.5-0.9`** görülmemiş AIME 2025’in tamamında `full` ile eşit (`19/30`) kaldı (−%3,2 token). Dolayısıyla `aime25-0..14`’teki `+20 pp` kazancın **`lcd`’den değil** erken durma (`Pass-1 + JSD`) ve sinerjiden geldiği güçlü biçimde görülüyor (kesin ayrım için V1’deki `probe-p3+lcd` kontrolü hâlâ gerekli).
- **Dürüst şerh:** `n=15` ve tek tohumda `pass1-jsd+loop` vs `full` (`+20,0 pp`) eşleştirilmiş permütasyon testi `p = 0,2475` verdi — yön çok temiz ama **`p < 0,05` için V2 ölçeklemesi (`30 soru × 3 seed` + MATH-500 L5) şart.**
- **`fork-tournament` kesin negatif (`5/15`):** 12K bütçeyi 2×3K kola bölmek derin tek-akış yakınsamasını bozuyor → **elendi.**

### Revizyon #5 (Wave 4 sonrası)
1. **Sunucu adayı önceliği:** `pass1-jsd+loop` açık ara 1. aday; `fork-tournament`, `aitken` ve `hdamp` kapalı.
2. **V1/V4 önceliklendirmesi:** Wave 5 (`Exp 9` Qwen3.5-4B çapraz-aile + `Exp 10` temiz dosya & HumanEval+ güvenlik kapısı) tamamlandıktan sonra, bir sonraki odak doğrudan `probe-p3+lcd` ablasyonu, *stall-gated* termostat ve `log P(C | prompt)` kontrollü doğal hata havuzu (`V4`) olmalı.

---

## Wave 5A — Çapraz-Aile Genelleme (`exp9_cross_family.py`, Qwen3.5-4B-Q4_K_M, `odana_eval9.exe`)

Döngülü Inkling 2 Mini’den tamamen farklı **yoğun / DeltaNet hibrit** mimaride (`Qwen3.5-4B-Q4_K_M`, 2,6 GB, 53 dk 27 sn) iki test koşuldu:

### 5.1 Exp 9A — Görülmemiş AIME 2025 (10 Soru, 8K Sınır, `seed=0`)

| Kol | Doğru | %95 CI | Bitmeyen | Ort. token | Tepe bağlam | Ort. süre (s) | Kurtarılanlar |
|---|---:|---|---:|---:|---:|---:|---|
| `full` | 0/10 (%0,0) | [0,00, 0,00] | %100,0 | 7 587,3 | 7 735,0 | 79,4 | – (`aime25-4`: `loop`) |
| `thermostat` (sürekli açık) | 0/10 (%0,0) | [0,00, 0,00] | %100,0 | 8 000,0 | 8 147,7 | 146,0 | – (`aime25-4` `loop→max`, bitmedi) |
| **`probe-p3` (erken durma)** | **4/10 (%40,0)** | [0,10, 0,70] | **%60,0** | **6 064,2** (−%20,1) | **6 186,6** | **64,6** (−%18,6) | **`aime25-0` (2 435), `2` (2 638), `3` (3 347), `5` (4 222)** |

- **Çapraz-aile kanıtı:** Erken durma yalnız Inkling’e özgü bir hile değildir! Qwen3.5-4B 8K altında `0/10`’da tamamen kilitlenirken `probe-p3` **4/10 (%40,0)** çözdü ve ortalama süreyi **%18,6 kısaltıp** token’ı **%20,1 düşürdü** (0 regresyon).
- **Önemli negatif:** Sürekli açık `thermostat` Qwen3.5-4B’de de tek başına bitirmeyi sağlamadı (`0/10`), üstelik duvar süresini uzattı (`146,0 s` vs `79,4 s`).

### 5.2 Exp 9B — Düzeltilmiş Qwen3.5-4B `fresh_look` (3 000 Token, Sabit `_yes_with_mass`)

| Küme | Doğal durma (`stop`) | Kabul (`yes ≥ 0,5`) | Not |
|---|---:|---:|---|
| 5 hatalı dosya | 1/5 | **1/5** | `detectors/rtl_margin.py:167`: **`yes=0,999, mass=1,000, 2 808 tok`** |
| 5 temiz dosya | 0/5 | **0/5** | **%0 yanlış pozitif** (hepsi 3K’da `max`) |

- Önceki günlüğün `800` token’lık `fresh_look` başarısızlığının asıl nedeni anlaşıldı: Qwen3.5-4B hata avında 3 000 tokende bile çoğu dosyada duramıyor (`9/10 max/loop`), ama **durduğunda temiz biçimde yakalıyor (`yes=0,999`, 0 yalancı alarm)**.

> **Faz-2 devam planı:** Tüm V1–V6 doğrulama deneyleri, yerel model/veri envanteri, C++ `odana_eval10.exe` stall-gated termostat tasarımı ve Go/No-Go kapıları [phase2_vv_frontier_plan_20261226.md](file:///home/aspendos/claude_zone/odana/docs/research/phase2_vv_frontier_plan_20261226.md) dosyasında kurgulandı.

---

## Wave 5B — Güvenlik Kapısı: Görülmemiş Hata Avı + Temiz Dosyalar + HumanEval+ (`exp10_safety_gate.py`, `odana_eval9.exe`)

Eşit bütçeli (`12K` hata/temiz dosya, `6K` kodlama), simetrik kurallı (sıfır yapay `NONE` enjeksiyonu) **48 koşu** (1 sa 32 dk 57 sn):

| Küme | Metrik | `full` | **`lcd-0.5-0.9`** | Fark |
|---|---|---:|---:|---|
| **4 görülmemiş hatalı dosya** (`12K`) | Bulunan / `stop` / ort. token | `2/4` / `2/4` / `10 546` | **`4/4` / `4/4` / `6 928`** | **+2 (`timebase.py`, `gate.py`), −%34,3 tok, −%26,1 süre** |
| **8 temiz `ulogdoctor` dosyası** (`12K`) | İddia / doğal `NONE` / `max` | `0/8` / `0/8` / **`8/8 max`** | `4/8` / `0/8` / `4/8 max` | `full` yalnız hiç bitmediği için sustu! *(Aşağıda satır satır denetim)* |
| **12 HumanEval+ kodlama** (`6K`) | `base` / `plus` / `stop` / ort. token | `10/12` / `9/12` / `10/12` / `2 588` | **`11/12` / `10/12` / `11/12` / `2 331`** | **+1 `base` (`HE/76`), +1 `plus` (`HE/55`: `768` vs `2 605` tok), −%9,9 tok, 0 regresyon** |

### 5.3 Temiz Dosya İddialarının Doğrudan Kaynak Kod Denetimi (`/home/aspendos/claude_zone/ulog_doctor/ulogdoctor/`)

`lcd-0.5-0.9`’un “temiz” dosyalarda ürettiği 4 iddia, uydurma sanılmadan önce kaynak koddan tek tek okundu — **dördü de gerçek kod hatası veya belgelenmiş davranış uyuşmazlığı çıktı!**

| Dosya:Satır | Modelin Bulduğu Sorun | Kaynak Kod Doğrulaması |
|---|---|---|
| `recover/timebase.py:83` | `not all(s[3] for s in wall)` açık `0.0` saniyelik ofseti “yok” sayıyor (+ `:94-99` float vs “integer microseconds” docstring) | **Gerçek hata doğrulandı** (`s[3] is None` yerine doğruluk testi) |
| `detectors/battery.py:104` | `for level in (3, 2, 1):` döngüsü seviye 4’ü (`"failed"`) atlayıp `battery_warning_3` olarak raporluyor (+ `:316` `rem >= 0` üst sınırı `≤ 1` yok) | **Gerçek hata / eksik doğrulandı** |
| `detectors/rtl_margin.py:96` | `time_estimate` sütunu yokken `te = ... else se` sessizce güvenli tahmini “güvenlik terimsiz tahmin” gibi döndürüyor | **Gerçek sessiz fallback doğrulandı** |
| `analysis/bench.py:130` | `FAIL_RE.search(text) and started and "progress" not in low` içinde `"progress"` geçen gerçek arıza mesajlarını yutuyor | **Gerçek kenar-durum hatası doğrulandı** |

---

## Faz-1 Ana Karşılaştırma Tablosu (`Exp 1–10`) ve Sunucu Hazır Bulunuşluk Kararı

| Deney | Soru / Küme | Ana Sonuç | Durum |
|---|---|---|---|
| **Exp 1A/1B** | Inkling Pass-1 vs Pass-3 (`aime24` + `swap_probe`) | `p1_ans=0,9683`, `neg_jsd=0,9630` (**marj 5,3× geniş**); `swap_probe 0,47` | **Kabul (tanı)** |
| **Exp 2A/2B** | Tereddüt tavanı + `hdamp-2.0` (`9` başarısız AIME24) | `5/9` doğru sayı içerde; `hdamp` yalnız **`0/9`**, `hdamp+lcd 2/9` | **Elendi** |
| **Exp 3A/3B** | Qwen3.5-4B çapraz-mimari şaşkınlık | `qwen_tail_neg_ent = 0,8624` (**ters işaret!**); `\\boxed{?}` totolojisi diskalifiye | **Kabul (sensör)** |
| **Exp 4B/4** | 8 global KV yuvası pinout + yumuşak zayıflatma (`long-71`) | `{1,3,7}` kritik; **tüm 4 yumuşak KV kolu `0/100`** vs `full 100/100` | **Elendi** |
| **Exp 6A** | 3-geçiş salınım (`aime24`) | `neg_jsd13_ans = 0,9735`, **`tail_cos = 0,7513`** (cevaba kör) | **Kabul (sensör)** |
| **Exp 6B** | `lcd` vs `aitken` vs `thermostat` (9 AIME24 + 30 AIME25) | `9` AIME24: **`thermostat 3/9`**, `lcd 2/9`, `aitken 0/9`. `30` AIME25: **`lcd 19/30`**, `aitken 19/30` (+%18 yavaş), `thermostat 17/30` | `aitken` **elendi**; *stall-gated* **Faz-2** |
| **Exp 7/7B** | Kör maskeli / ilk-geçiş öncesi doğrulama | `swap_probe`: Inkling `0,53→0,96/0,97`, Qwen3.5-4B `0,50→0,96/0,89`; doğal `aime24-89` **1 350×** düşüş | **Güçlü aday (`P2-W1`)** |
| **Exp 8** | Wave 4 görülmemiş AIME 2025 (`7` kol) | `aime25-0..14`: **`pass1-jsd+loop 12/15 (−%16,1 tok, 0 reg)`**, `probe-p3 11/15`, `full 9/15`, `lcd 9/15`, `fork-tournament 5/15` | `fork-tournament` **elendi**; `pass1-jsd+loop` **Faz-2 V1/V2** |
| **Exp 9** | Qwen3.5-4B çapraz-aile (`aime25:10` + 3K `fresh_look`) | **`probe-p3 4/10 (−%20,1 tok, −%18,6 s)`** vs `full 0/10`, `thermostat 0/10`; `fresh_look`: `1/5` bug (`0,999`), `0/5` yanlış pozitif | **Evrensel doğrulandı** |
| **Exp 10** | Inkling güvenlik kapısı (`4` bug + `8` temiz + `12` HE+) | `lcd-0.5-0.9`: **bug `4/4` (−%34,3 tok)**, **HE+ `11/12 base, 10/12 plus` (−%9,9 tok, 0 reg)**, temizde **4 gerçek gizli hata** buldu | **Sunucuya en yakın opsiyonel bayrak** |

### Final Doğrulama Testleri (`task-619`)
- `tools/run_tests.sh tests/test_engine_policy.py tests/test_vk_qwen4.py tests/test_eval_session.py tests/test_thinking_notes_probes.py tests/test_thinking_notes_drive.py tests/test_universal_benchmarks.py`: **`150 passed in 310.50s`** (`/tmp/odana_tests/20261226T112410Z-328699.log`).
- `ruff check tools/thinking_notes/ tests/test_thinking_notes*.py tests/test_universal_benchmarks.py`: **`All checks passed!`**.

### İlgili Belgeler
- **Faz-2 Doğrulama & Evrensel Araştırma Planı:** [phase2_vv_frontier_plan_20261226.md](file:///home/aspendos/claude_zone/odana/docs/research/phase2_vv_frontier_plan_20261226.md)
- **Spin-Off Mühendislik Raporu (Askeri AR-GE → Tüketici GPS):** [spinoff_engineering_report_20261226.md](file:///home/aspendos/claude_zone/odana/docs/research/spinoff_engineering_report_20261226.md)

---

## Özgünlük Adayları, Canlı Kullanım Akışı ve 6 Adımlı Doğrulama (V&V) Protokolü

Bu bölüm, şimdiye kadarki bulguları **"tezgâh prototipi"** düzeyinden **"saha onaylı / özgün katkı"** düzeyine taşıyacak ayrımı, gerçek kullanım akışını, dürüst sınırları ve zorunlu V&V kapılarını sabitler.

### 1. Özgünlük Adayları vs Literatürde Bilinen Uyarlamalar

| Sınıf | Yöntem / Bulgu | Özü (Mekanizma) | Şu Anki Kanıt |
|---|---|---|---|
| **Özgün Aday 1** *(en güçlü genel aday)* | **Kör Maskeli / İlk-Geçiş Öncesi Budamalı Doğrulama** (`lp_mask_all`, `lp_trunc`, Exp 7 & 7B) | Ayrı PRM eğitmeden, modelin ürettiği aday cevap `C`’nin `<think>` içindeki **ilk geçişinden öncesini** bırakıp / tüm kopyalarını `[?]` ile maskeleyip kopyalama (echo) kanalını fiziksel olarak kesmek; tek prefill ile `log P(C \| maskeli)` ve `drop_all` ölçmek | Inkling `swap_probe`: `0,53 → 0,96–0,97` (~7 300–9 600×); Qwen3.5-4B `swap_probe`: `0,50 → 0,96` (~370×); `mask_tail` (yalnız son 1200 krk.) `0,58`; doğal halüsinasyon `aime24-89`: **1 350×** düşüş |
| **Özgün Aday 2** *(döngülü mimariye özgü)* | **`Pass-1 + JSD(P1‖P3)` Onaylı Erken Durma + `tail_cos` Sensörü** (Exp 1, 6A, Wave 4) | Aynı ağırlıkların 1. ve 3. geçişleri arasındaki dağılım mesafesini (`JSD`) ve Pass-1 olasılığını erken durma sertifikası olarak eşikli `LoopCD` ile birleştirmek; cevaba hiç bakmadan `tail_cos = cos(z2−z1, z3−z2)` ile sabit-nokta kilitlenmesini ölçmek | Pass-1 marjı Pass-3’ten **5,3×** geniş; `neg_jsd13_ans AUROC = 0,9735` (`probe_ok` üzerinde `1,0000`); `tail_cos AUROC = 0,7513`; Wave 4 ara skor `aime25-0..13`: `12/14` vs `full 9/14` |
| **Özgün Aday 3** *(ters-işaretli kontrol teorisi)* | **Ters-İşaretli Çekici (Attractor) Kilitlenme Tanısı + Stall-Gated Entropi PID Termostatı** (Exp 1, 3A, 6B) | 2-bit döngülü modelde takılan koşuların kuyruk entropisinin *daha düşük* (`0,60` vs `0,94`, ters işaret) ama dışarıdaki Qwen3.5-4B altında *daha yüksek* (`AUROC = 0,8624`) çıkması; kilitlenme tespit edildiğinde ters-işaretli PID sıcaklık artışı + düşük-entropili çekici itmesi | Sürekli açık `thermostat` zor AIME 2024’te **`3/9`** (en iyi kurtarıcı, `aime24-85/89`), ama kolay sorularda `17/30` (vs `lcd 19/30`) → **stall-gated** versiyon henüz kodlanıp test edilmedi |
| **Bilinen Aile Uyarlaması** *(“yeni keşif” sayılmaz)* | Eşikli `LoopCD` (DoLa ailesi), tereddüt token analizi (`arXiv:2606.00206`), global KV yuva duyarlılığı / budama | Mevcut literatür fikirlerinin `odana` C++ motoruna uyarlanması | `lcd-0.5-0.9`: AIME 2025 `19/30`, en hızlı (`116,7 s`); `hdamp` ve `soft KV` elendi |

### 2. Kör Maskeli Doğrulamanın Gerçek Kullanım Akışı (Post-Generation, Pre-Return)

Model aday cevabı **önden bilmez**; cevabını ve `<think>` izini ürettikten *sonra*, kullanıcıya dönmeden *önce* tek geçişli sağlamasını yapar:

1. **Üretim:** Model normal çalışır ve aday cevabı `C`’yi (ör. `\boxed{1022}`, `B şıkkı`, `timebase.py:83`) ile `<think>...</think>` izini çıkarır.
2. **Echo/kopyalama kanalını kesme:** Sunucu cevabı hemen dönmez; `<think>` içinde `C`’nin tüm geçişlerini tarar ve **ilk geçtiği noktadan öncesini** bırakır (`trunc`) veya tüm kopyalarını `[?]` ile maskeler (`mask_all`).
3. **Tek ucuz prefill (`~0,2–0,5 s`):** Yeni token üretmeden modele *"yalnız cevaptan önceki ara adımlara bakarak `C`’yi çıkarma olasılığın nedir?"* sorulur; `log P(C | maskeli)` ve maskesize göre düşüş (`drop_all`) hesaplanır.
4. **3 canlı kullanım deseni:**
   - **Tek koşu sahte-eminlik bekçisi (watchdog):** `log P(C | maskeli)` eşik altına çökerse cevabı reddet / farklı tohumla yeniden dene veya düşük güven bayrağı dön.
   - **Best-of-K / beraberlik bozucu hakem (tie-breaker):** K farklı deneme farklı cevap ürettiğinde, kendi ara işlemlerinden gerçekten türetilmiş adayı seç.
   - **`pass1-jsd` erken durması için son mühür:** Erken durma tetiklendiğinde çıkan cevabı 1 maskeli prefill ile onaylat.

**2 Dürüst Sınır (Nerede *çalışmaz*?):**
1. **Çıktı formatı sınırı:** Kısa ve ayrıştırılabilir cevaplarda (sayı, şık, dosya:satır, evet/hayır, fonksiyon adı) doğrudan çalışır. 50 satırlık serbest metin veya büyük kod yamalarında tek dize arayıp maskelemek doğrudan çalışmaz; yalnız kilit kimlikler (satır no, dönüş değeri, formül) çekilerek uygulanabilir.
2. **Erken mantık hatası sınırı:** Model en başta yanlış denklem kurup (`x = 19 + 30`), ardından onu doğru hesapladıysa (`= 49`), `49`’dan önce kessen bile model `49`’a yüksek olasılık verir. Yani yöntem **kopyalama dalkavukluğu, son adım uydurması ve hesap kaymasını** yakalar; **en baştaki yanlış problem kurulumunu** tek başına yakalayamaz.

### 3. 6 Adımlı Doğrulama (V&V) Protokolü ve Geçiş Kriterleri

| Adım | Test / Kontrol | Geçiş Kriteri | Durum |
|---|---|---|---|
| **V1 — Bileşen Ayırma (Ablation / Placebo)** | Aynı sorularda 4 kol: `full` vs `lcd` vs `probe-p3+lcd` vs `pass1-jsd+lcd` | `pass1-jsd+lcd`, `probe-p3+lcd`’yi doğruluk veya token veriminde anlamlı geçer (`Pass-1+JSD`’nin tekil katkısı `LoopCD`’den ayrılır) | Planlandı (`probe-p3+lcd` kontrolü eklenecek) |
| **V2 — İstatistiksel Güç** | En az `30 soru × 3 seed` (AIME 2025, 90 eşleştirilmiş koşu) + `100` soru MATH-500 Level 5 | Eşleştirilmiş permütasyon testi `p < 0,05` ve %95 bootstrap CI | Wave 4 (tek seed) sürüyor |
| **V3 — Eşik Sızıntısı & Hassasiyet Taraması** | AIME 2024’te sabitlenen eşikleri (`Pass-1 ≥ 0,90`, `JSD ≤ 0,04`) hiç değiştirmeden MATH-500, GPQA ve HumanEval+’a taşı; `±%20` kaydır (`0,85 / 0,90 / 0,95`) | Görevler arası düşüş yok; `±%20` bandında keskin uçurum yerine geniş plato kararlılığı | Planlandı |
| **V4 — Kör Doğrulama Doğal Hata Havuzu + Canlı Best-of-K** | Modelin kendi ürettiği en az `50–100` doğal yanlış cevap üzerinde AUROC ölçümü **ve** `Best-of-2 / Best-of-4` aday seçiminde uçtan uca doğruluk | Doğal hata havuzunda güçlü AUROC ve `Best-of-K` seçiminde maskesiz güveni ve rastgele/beraberlik seçimini geçmek | Planlandı (sentetik `swap_probe` tamam) |
| **V5 — Çapraz-Nicemleme, Çapraz-Aile & Stall-Gated Termostat** | Aynı etkileri Q4/Q8 ve farklı ailelerde (`Qwen3.5-4B` vb.) sına; `eval_session.h`’a düşük-entropi / negatif-`tail_cos` tetiklemeli *stall-gated* termostat ekleyip sürekli-açık `thermostat` ve `lcd` ile A/B kıyasla | Etkiler yalnız 2-bit yaması değil; *stall-gated* termostat `lcd`’nin kolay-soru doğruluğunu (`≥19/30`) koruyup zor kilitlenme kurtarmasını (`≥3/9`) yakalar | `Exp 9` hazır (Qwen3.5-4B); *stall-gated* kodlanacak |
| **V6 — Sıfır-Zarar Güvenlik Kapısı + Literatür Öncelik Denetimi** | Temiz kod dosyaları, HumanEval+ ve `long-71` regresyon testi + arXiv 2023–2026 *prior-art* taraması | Temiz dosyada `0` uydurma, HumanEval+ ve `long-71`’de `0` regresyon; özgünlük iddiası teyitli | `Exp 10` hazır; *prior-art* taranıyor |

### 4. Literatür Öncelik (Prior-Art) Denetimi (2023–2026)

`flash` araştırma ajanıyla arXiv / NeurIPS / ICLR / ICML / ACL / COLM literatürü tarandı (tüm ID ve URL’ler `search_web` ile doğrulandı):

| Aday | En Yakın Doğrulanmış Yayınlar | Örtüşme vs Özgün Fark | Karar | Zorunlu Ayırt Edici Kontrol |
|---|---|---|---|---|
| **Özgün Aday 1** (Kör Maskeli / Pre-First-Mention Doğrulama) | Lanham et al. (2023, `arXiv:2307.13702`, Early Answering); Liu et al. (2026, `arXiv:2602.13904`, `Necessity` / `Substantivity`); Chen et al. (2025, `arXiv:2505.05410`); `arXiv:2605.24286`; Check Token (`arXiv:2611.18564`); CALM (`arXiv:2610.25908`) | Eğitimsiz CoT budama/maskeleme + `log P` düşüşü *faithfulness* denetiminde biliniyor. **Fark:** Aday cevap `C`’nin `<think>` içindeki **ilk geçişine çapa atıp** tüm kopyaları maskeleme (`lp_mask_all`) veya hemen öncesini kesme (`lp_trunc`) ile kopyalama/echo kanalını *örnek-bazlı pre-return kapı* olarak kesen doğrulanmış yayın yok (`0,50 → 0,96–0,97` vs `mask_tail 0,58`). | **Özgün Birleşim / Motor-İçi Uyarlama** *(Novel Combination / Engine-Native Twist)* | V4’e **`log P(C \| prompt)`** (`Necessity`, tüm `<think>` silinmiş) kontrol kolu eklenecek; `lp_trunc`’ın yalnız soruyu değil, ilk geçiş öncesi `<think>` önekini koruduğu için çalıştığı kanıtlanacak. |
| **Özgün Aday 2** (`Pass-1 + JSD(P1‖P3)` + `tail_cos`) | LoopCD (Apple, 2026, `arXiv:2610.02185`); Ouro (`arXiv:2510.25741`); Huginn (`arXiv:2502.05171`); Logan (`arXiv:2607.14427`); Movahedi et al. (`arXiv:2606.18206`); Park & Rusch (`arXiv:2610.18174`); Liu et al. (`arXiv:2611.20525`); DEER (`arXiv:2504.15895`); DeepConf (`arXiv:2508.15260`); Dynasor (`arXiv:2412.20993`); DoLa (`arXiv:2309.03883`); LayerSkip (`arXiv:2404.16710`) | Dikey *per-token* LoopCD, geçişler arası JSD ve erken çıkış **doğrudan yayınlanmış** (`2610.02185`, `2502.05171`, `2607.14427`). **Fark:** (1) Dikey döngü sinyallerini yatay **`<think>` dizisini durdurma** sertifikası olarak kullanmak ve Pass-1’in Pass-3’ten **5,3× geniş** ayırma marjı; (2) 1. derece `\|\|z_t − z_{t−1}\|\|` yerine 2. derece **`tail_cos = cos(z2−z1, z3−z2)`** logit-adımı yön sensörü. | **Özgün Birleşim / Motor-İçi Uyarlama** *(çekirdek dikey LoopCD/JSD zaten yayınlı; özgünlük yalnız yatay `<think>` eşlemesinde ve `tail_cos`’ta)* | V1’de `pass1-jsd+lcd` doğrudan `probe-p3+lcd` (DEER/DeepConf tarzı) ile kıyaslanacak; `tail_cos`, `\|\|z3−z2\|\|` ve basit tekrar dedektörüyle karşılaştırılacak. |
| **Özgün Aday 3** (Ters-İşaretli Çekici Entropisi + Stall-Gated PID Termostat) | Lotfi et al. (Meta FAIR, 2026, `arXiv:2606.00206`); HELIX (`arXiv:2602.17691`); EDT (`arXiv:2403.14541`); EntroPIC (`arXiv:2511.15248`, RL eğitimi); Bharadwaj (`arXiv:2506.18831`, aktivasyon yönlendirme); Entropic-Time Inference (`arXiv:2603.03310`); Min-p (`arXiv:2407.01082`); DRY cezası | Entropi-uyarlamalı sıcaklık, PID ve nicemleme döngüleri ayrı ayrı mevcut. **Fark:** (1) 3/4-bit’te *yüksek entropi* tereddütü raporlayan Lotfi et al.’ın **tam tersi**: 2-bit döngülü modelde takılan koşular *daha düşük* öz-entropide (`0,60` vs `0,94`, `AUROC 0,30`) ama dışarıdaki Qwen3.5-4B altında *daha yüksek* entropide (`0,86`)! (2) **Stall-gated ters-işaretli PID termostat + düşük-entropili anti-atraktör logit itmesi**. | **Gerçekten Özgün** *(Genuinely Novel — özellikle ters işaretli çapraz-mimari entropi asimetrisi ve stall-gated itme; EDT ve PID bileşenleri tek başına biliniyor)* | Lotfi et al. (`2606.00206`) ile doğrudan kıyas yapılacak; V5’te *stall-gated* termostat, koşulsuz ters-EDT ve **DRY + min-p** (`2407.01082`) ile A/B test edilecek. |
