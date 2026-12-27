# Derinlemesine Araştırma: Tam Metin Makale Otopsisi, Gece Kayıtlarının Adli Analizi, Döngülü İç-Durum ve Bütçe Simülasyonu

> Tarih: 2026-12-23 · İlgili belgeler: [reasoning_context_log.md](reasoning_context_log.md) · [field_and_interdisciplinary_findings.md](field_and_interdisciplinary_findings.md) · [universal_benchmark_plan.md](universal_benchmark_plan.md)
>
> **Kapsam:** 6 temel arXiv makalesinin tam metin (HTML) incelemesi, gece koşularının ham JSONL izleri (`a1_bugs.jsonl`, `aime.jsonl`, `a1_humaneval.jsonl`, `e2_long256.jsonl`) üzerinde adli otopsi, Inkling 2 Mini 3× döngü mekaniğinin iç-durum analizi ve AIME 2024+2025 (60 soru) / MATH-500 Level 5 (134 soru) bütçe simülasyonu.

---

## 1. En Kritik 6 Makalenin Tam Metin, Denklem ve `odana` Kod Eşlemesi

| Makale (Tam Metin İncelendi) | Çekirdek Denklem / Mekanizma | `odana` Kod Karşılığı | Uygulanabilirlik ve Sınır |
|---|---|---|---|
| **DEER** (`arXiv:2504.15895`, 67K kr.) | Geçiş noktalarında (`Wait`, paragraf) ara-cevap indükle: $\mathbf{A} = \text{LRLM}(\mathbf{P}, \mathbf{T}, \mathbf{I})$. Güven skoru: $\mathcal{C} = \frac{1}{n}\sum_{t=1}^{n}\max_{a_t \in \mathcal{V}} p(a_t)$. $\mathcal{C} > \lambda$ ($\lambda \approx 0,95$) ise düşünmeyi bitir, yoksa geri dön. | `session.save("pt")` → `feed(inducer)` → `logits()` ile $\mathcal{C}$ hesapla → geçmezse `restore("pt")`. (`chat_api.cpp` veya `experiment.py` içinde ~30 satır). | **Doğrudan uygulanabilir (eğitimsiz).** En yüksek etki: çözüm sonrası gereksiz yeniden kontrolü (`sensor_health`, `rtl_margin`, `AIME Q64`) kesmeden durdurur. |
| **Circular Reasoning** (`arXiv:2601.05693`, 133K kr.) | Döngü başlangıcında (1) **max logit ani sıçraması + entropi → 0** (*determinism surge*), (2) tekrarlanan belirteçlerde (`"\n\nBut"`) aktivasyonların **kosinüs benzerliği → 1,0** ve $L_2$ farkı → 0 (*state collapse*). Lineer sınıflandırıcı AUC = **0,998–1,000** (DS-Qwen-14B, Qwen3-8B). Anlamsal döngü metin tekrarından önce başlıyor. | `native/server/sampler.cpp` (`DetectRepetitionLoop` yalnız birebir metin tekrarı yakalar) + `Logits()` max-logit/entropi penceresi. | **Doğrudan uygulanabilir.** Birebir metin tekrarından önce `max_logit` sıçraması + entropi çöküşü erken uyarı verir; uyarı düşünmeyi kesmez, `splice` uyku-katlamasını tetikler. |
| **ReFold** (`arXiv:2610.07863`, 94K kr.) | İki eğitimsiz, geri alınabilir turlar-arası operatör: (1) **Deduplication**: yinelenen dosya/komut çıktısını `stub` + fonksiyon imzalarına indirger, (2) **Folding**: ajan yanıtına `progress_t ⊕ <stale_t>` ekler, $S_t = S_{t-1} \cup (\text{stale}_t \cap \{t-k,\dots,t-1\})$, biten adımları tek satır + `restore i-j` ile değiştirir. | `native/server/chat_api.cpp` çok turlu geçmiş işleme (Aşama 4). | **Turlar-arası ajan oturumlarında doğrudan uygulanabilir.** Tek düşünme içi (*intra-thought*) değildir; mevcut `odana` sunucusunun çok turlu geçmişini 2,5× küçültmek için temiz şablon. |
| **MEMENTO Multi-Turn** (`arXiv:2612.10360`, 132K kr.) | Tamamlanan $B$ token'lık bloğu modelin arkasına bir kez daha besler (*reread*), ama KV'ye eklemez. Her geçmiş KV satırı $x$ için kredi: $\text{credit}_x = \max_{1 \le r \le B} a_{r,x}$ (GQA başlıkları üzerinden max). Decode bellek-bant-genişliğine bağlı olduğundan okuma maliyeti $1+\varepsilon$. | `core/backend/backend.h` `RelAttention` dikkat ağırlığı döndürmediği için doğrudan uygulanamaz. | **Mevcut çekirdekte bloklu** (birleşik Vulkan/CPU dikkat çekirdekleri $a_{r,x}$ dışarı vermiyor; ancak ayrı bir skor çekirdeği yazılırsa açılır). |
| **CoverText / Last-Loop** (`arXiv:2612.32448`, 72K kr.) | Döngülü transformer'da iki bellek kuralı: **`last_loop`** (tüm geçişler önceki token'ın son geçiş KV'sini okur → derinlik $\propto t \cdot L$) vs **`per_loop`** (geçiş $l$, önceki token'ın geçiş $l$'ini okur → derinlik sabit). Ayrıca her döngüde girdi yeniden enjekte edilirse ($h \leftarrow \text{l2n}(h) + x_{\text{in}}$) durum 1. geçişten sonra hareket etmeyi bırakıyor. | `core/models/inkling2.cpp:530-549` (bkz. Bölüm 3). | **Mimari analiz / teşhis kaynağı** (Inkling 2 Mini'nin neden `per_loop` + cross-pass controller kullandığını ve iç-durum sinyalinin nereden okunacağını açıklar). |
| **PerfCodeBench / EDFS** (`arXiv:2605.15222`, 71K kr.) | Çok-dallı iyileştirme + **canlı yürütme doğrulayıcısı** + roller arası katı bağlam izolasyonu (eleştiri / çözüm havuzu / düzeltme ayrı bağlamlarda). | `tools/thinking_notes/benchmarks/judges.py` (`judge_code`) ile kod görevlerinde paralel dalları LLM hakemi yerine doğrudan birim testle elemek. | **Kod görevlerinde doğrudan uygulanabilir.** Gece E4'te LLM birleştiricinin HumanEval/46'daki 3 doğruyu kaybetmesi, programatik doğrulayıcının şart olduğunu doğruladı. |

---

## 2. Gece Başarısız Olan Gerçek Kayıtların Adli Hata Otopsisi

Ham JSONL dosyaları (`/mnt/e/odana_tmp/think/a1_bugs.jsonl`, `aime.jsonl`, `a1_humaneval.jsonl`, `e2_long256.jsonl`) Python ile satır satır taranarak **gerçek sayımlar** çıkarıldı.

### 2.1 Hata Avı (`a1_bugs.jsonl` + `key.json`): İki Tamamen Farklı Arıza Tipi

| Dosya | `full` sonucu | Hata satırı / anahtar kelime ilk nerede geçti? | Tereddüt yoğunluğu (`/10K kr.`) | Adli teşhis |
|---|---|---|---|---|
| `detectors/sensor_health.py` | 0/1 (`max` 12K) | **%0,2 (~25. token!)** — *"Line 130-132: bias row... inverted condition!"* | **34,2** | **%99,8 saf çözüm-sonrası yeniden kontrol!** Model hatayı ilk 25 token'da eksiksiz buldu, kalan 11.975 token'ı boşa harcayıp zaman aşımına uğradı. |
| `detectors/rtl_margin.py` | 0/1 (`max` 12K) | **%3,0 (~360. token!)** — *"i = int(np.argmax(margin)) — should be MINIMUM margin!"* | **34,0** | **%97,0 saf çözüm-sonrası yeniden kontrol!** Hatayı 360. token'da buldu, 11.640 token boşa dönüp 0/1 aldı. |
| `analysis/gnss.py` | 0/1 (`max` 12K) | **%43,4–%50,2** (59 kez geçti; `sleep-hunt`'ta %25,0) | **34,9** | **Kabiliyet körlüğü (rasyonalizasyon):** Model tam hatalı satırı okudu ve *"raw_lat * 1e-7 converts 1e-7 degrees to degrees. Correct"* diye açıkça doğru ilan etti. |
| `flight.py` | 0/1 (`max` 12K) | **%40,8** (`_us / 1e3` satırını bizzat okudu) | **44,5** *(en yüksek)* | **Kabiliyet körlüğü (rasyonalizasyon):** `duration = (_data_end_us(raw) - t0_us) / 1e3` satırını okuyup **"Duration in seconds. OK."** diyerek geçti (mikrosaniye `/1e3` milisaniyedir, saniye değil!). |

- **Kesin sonuç:** `gnss.py` ve `flight.py` **bağlam/hafıza sorunu değil**, modelin kendi fizik/birim körlüğüdür — hiçbir katlama yöntemi modelin `"OK"` diye geçtiği hatayı tek başına düzeltemez. Buna karşılık `sensor_health` ve `rtl_margin` **%97–99,8 saf erken-çıkış (DEER) sorunudur**.

### 2.2 AIME 2024 (`aime.jsonl`): Doğru Cevap Kaçıncı Yüzdede Bulundu?

| Soru | Gerçek cevap | `full` (token / ilk geçiş %) | `scaffold-method` (token / ilk geçiş %) | Adli teşhis |
|---|---:|---|---|---|
| `aime24-60` | `204` | 1.484 tok · **%54,2** (hes=0,0) | 1.484 tok · %54,2 (katlama yok) | Temiz, hızlı. |
| `aime24-61` | `113` | 7.281 tok · **%53,0** (hes=5,8) | 7.504 tok · %64,0 (hes=8,6) | Çözüm ~3.850. token'da bulundu; ~3.400 token yeniden kontrol. |
| `aime24-64` | `110` | 7.632 tok · **%15,9 (~1.210. tok!)**, 44 kez geçti | **13.977 tok** · **%9,1 (~1.270. tok!)**, 74 kez geçti, hes `5,3→11,2` | **Sabit 4K katlama zarar verdi:** Doğru cevap 1.210. token'da bulunmuştu; 4K'da gereksiz katlama tereddütü 2× artırıp süreyi 116s → 276s'ye patlattı. |
| `aime24-62` | `371` | 16.000 (`max`), **0 geçiş** | 16.000 (`max`), **0 geçiş** | Model 16K boyunca doğru sayıya hiç ulaşamadı (kabiliyet sınırı). |
| `aime24-63` | `385` | 16.000 (`max`), **0 geçiş** | 16.000 (`max`), **0 geçiş** | Model 16K boyunca doğru sayıya hiç ulaşamadı (kabiliyet sınırı). |

### 2.3 HumanEval+ (`a1_humaneval.jsonl`, $n = 84$ koşu): İki Ayrı Arıza Rejimi
- **Çözülen koşular ortalama tereddüt yoğunluğu:** **2,9 / 10K kr.**
- **Takılan (`max`/`loop`) koşular ortalama tereddüt yoğunluğu:** **6,7 / 10K kr.** (**2,3× yüksek**)
- **İki ayrı mekanizma (`2601.05693` ile birebir uyumlu):**
  1. **Sayısal/Token Tekrar Döngüsü (`HumanEval/31`, `40`):** Tereddüt **düşük** (`0,0` ve `1,3 / 10K`), entropi aniden 0'a çöküyor → `DetectRepetitionLoop` + `splice` uyku katlaması **2/2 kurtardı**.
  2. **Doğrulama Sürüklenmesi (`HumanEval/32`, `sensor_health`, `rtl_margin`, `AIME Q64`):** Tereddüt **yüksek** (`10,3–44,5 / 10K`), model bitiremeden dönüp duruyor → **DEER güven yoklaması ($\mathcal{C} > 0,95$)** ile erken çıkış gerektiriyor.

---

## 3. Döngülü Mimari İç-Durum Analizi (Inkling 2 Mini 3× Geçiş)

[inkling2.cpp](file:///home/aspendos/claude_zone/odana/core/models/inkling2.cpp#L522-L553) ve `2612.32448` (*CoverText*) + `2601.05693` (*Circular Reasoning*) birlikte okunduğunda ortaya çıkan mimari gerçekler:

1. **Inkling 2 Mini'nin bellek kuralı:**
   - `core/models/inkling2.cpp:532-549`'da her döngü geçişi (`pass = 0, 1, 2`) **`prelude_x_`'ten yeniden başlar** (`b.CopyRows(prelude_x_, n, {x_})`), **geçiş başına ayrı KV yuvası** (`per_loop`, 48 ayrı slot) kullanır ve önceki geçişin çıktısını öğrenilmiş çapraz-geçiş denetleyicisiyle (`LoopControlMany`: $x_{\text{out}} = x - \tanh(f \cdot g) \odot x + \tanh(k \cdot g) \odot m$) harmanlar.
   - `2612.32448`'in kanıtladığı gibi `per_loop` kuralı derinliği sınırlı tutar (48 katman) ve gizli sınırsız zincir kurmaz — bu yüzden Inkling uzun hesaplarda **sözlü düşünmeye (CoT) mecburdur**; döngüleme bağlam katlamasının yerini tutamaz.
2. **Metin tekrarından önce iç-durum erken uyarı sinyali (test edilebilir hipotez):**
   - `2601.05693` (Bölüm 3.1) döngü başlangıcında iki sıfır-eğitimli iç sinyal gösterdi:
     1. **Logit determinizm sıçraması:** Son $W=32$ token'da $\max_v \ell_t(v)$ yükselirken $H_t \to 0$ (zaten `Logits()` host'ta mevcut, **0 ek GPU hesabı**).
     2. **Geçişler-arası durum çöküşü (Inkling'e özel):** `pass 0 → pass 2` arasında `LoopControlMany` güncelleme normu $\|\mathbf{x}^{(2)}_t - \mathbf{x}^{(0)}_t\|_2$ veya ardışık aynı-belirteç adımlarında `x_` kosinüs benzerliği $\to 1,0$.
   - **Önerilen deney (0 çekirdek değişikliğiyle ilk aşama):** Önce yalnız host'taki `Logits()` üzerinden son 32 token ortalama entropisi $\bar{H}_{32}$ + tereddüt yoğunluğu birleşiminin `a1_humaneval` (84 koşu) ve `a1_bugs` (19 koşu) üzerinde `loop` ve `max` koşularını kaç token önceden ayırdığını ölç.

---

## 4. GPU Yakmadan Önce Bütçe & Protokol Simülasyonu (AIME 60 & MATH-500 L5 134)

Gece `odana` ölçümlerine (RX 6700 XT, ~62 tok/s, AIME 5.14, HumanEval 5.5 & 5.13) kalibre edilen Monte-Carlo simülasyonu:

### AIME 2024+2025 ($N = 60$ soru, `max_tok = 16.000`, tek tohum)
| Protokol | Beklenen çözülen | Bitmeyen | Tahmini GPU süresi | Süre farkı | Ort. tepe KV | Max tepe KV |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_high` | 32,0 / 60 | 28,0 | 2,77 saat | %0,0 | 10.290 | 16.000 |
| `fixed_4k_fold` | 32,0 / 60 | 28,0 | 3,10 saat | +%11,9 | 5.070 | 5.800 |
| `b2_cascade` (`low 2K → high`) | 33,5 / 60 | 26,5 | **3,17 saat** | **+%14,6** | 10.135 | 16.000 |
| **`unified` (B2 + DEER + Olay-Güdümlü 8K/Döngü)** | **35,0 / 60** | **25,0** | **2,80 saat** | **+%1,3** | **5.301** | **8.700** |

### MATH-500 Level 5 ($N = 134$ soru, `max_tok = 12.000`, tek tohum)
| Protokol | Beklenen çözülen | Bitmeyen | Tahmini GPU süresi | Süre farkı | Ort. tepe KV | Max tepe KV |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_high` | 105,0 / 134 | 29,0 | 3,68 saat | %0,0 | 6.123 | 12.000 |
| `fixed_4k_fold` | 105,0 / 134 | 29,0 | 4,21 saat | +%14,4 | 4.129 | 5.800 |
| `b2_cascade` (`low 2K → high`) | 108,0 / 134 | 26,0 | 4,02 saat | +%9,5 | 5.620 | 12.000 |
| **`unified` (B2 + DEER + Olay-Güdümlü 8K/Döngü)** | **111,0 / 134** | **23,0** | **3,17 saat** | **−%13,7** | **3.429** | **8.700** |

### Simülasyonun Ortaya Çıkardığı Kritik Tuzak
- **Tek başına `B2` (`low 2K → high`) zor setlerde yavaşlatır:** HumanEval+'ta (çoğu kolay) %47 hız kazandıran `B2`, AIME gibi soruların %85'inin zor olduğu sette her soruda önce 2K token boşa yakıp sonra `high`'a çıktığı için **+%14,6 daha yavaş** kalıyor!
- **Kilitlenen en yüksek getirili protokol:**
  1. **DEER erken-çıkış yoklaması** ($\mathcal{C} > 0,95$, 3K'dan sonra geçiş noktalarında — AIME Q64'teki 1.210 → 7.632 ve `sensor_health`'teki 25 → 12.000 israfını keser).
  2. **Olay-güdümlü katlama** (yalnız gerçek döngüde `splice` veya `KV > 8192` olunca `scaffold-method` + dal-kapsamlı ≤2 örnek).
  3. **`B2` (`low 2K → high`)** yalnız kolay/karışık iş yüklerinde (HumanEval+, genel sohbet, MATH-500) açık; saf zor matematikte (AIME) kapalı.
