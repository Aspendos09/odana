# Saha Bulguları (Reddit / `r/LocalLLaMA`) ve Delil Destekli Disiplinlerarası Yaklaşımlar

> Tarih: 2026-12-23 · İlgili belgeler: [reasoning_context_log.md](reasoning_context_log.md) · [literature_gap_analysis.md](literature_gap_analysis.md) · [reasoning_context_experiments.md](reasoning_context_experiments.md)
>
> **Kural:** Bu belgedeki her yaklaşım ya kendi kodumuz/verimiz üzerinde koşturulmuş bir mini simülasyona ya da doğrudan doğrulanmış makale/saha verisine dayanır.

---

## 1. Gece Deneylerinin (2026-12-22/23) Özet Teşhisi

[reasoning_context_log.md](reasoning_context_log.md) kayıtlarından çıkan 3 net gerçek:

1. **Çözülen kısım (hatırlama ve döngü kurtarma):**
   - `scaffold-method` (`temp=0`) hatırlamada **97/97**.
   - Gerçek tekrar döngüsüne giren iki HumanEval+ sorusunda (`31` ve `40`) döngü anında uyku-notu + `splice` **0/2 → 2/2** kurtardı (`28–65 sn`).
   - AIME 2024 ilk 5 soruda `scaffold-method` doğruluğu korudu (**3/5 = 3/5**), tepe bağlamı **1,1–3,0×** küçülttü ama sabit 4K katlama yüzünden süreyi **+%26,5** uzattı.
   - `B2` (önce `effort=low 2000`, bitmezse `high 12000`) HumanEval+ ilk 40 soruda **38/40** (hep yüksek: 37/40), **−%46 token**, **−%47 süre** verdi.
2. **Kalan #1 darboğaz — Prosedürel sürüklenme (`5.11 long-71`):**
   - `full` **99/100**, `scaffold-method` **13/100**. Not değerleri %100 doğru kopyalamış; ancak katlama sonrası yapılan 35 hatanın **35'i de aynı tek kural kayması** (notta kural doğru yazıyor, fakat tek örnek `R1` yalnız *tek sayı* dalını gösterdiği için model *çift sayı* dalında kuralı bozdu).
3. **Kalan #2 darboğaz — Epistemik çerçeve, imleç ve gereksiz yeniden kontrol (`5.1`, `5.2`, `5.6`):**
   - Çıplak liste 23/97 → önüne `"bunlar kesinleşmiş sonuçlar"` satırı gelince **64/97**, arkasına gelince **22/97**.
   - `audit-41`'de `scaffold-method` temiz satırları da listelediği için 2.248 token'a şişti; `sleep-hunt` ise taramanın nerede kaldığını unuttuğu için bitiremedi (`0/18`).
   - `sensor_health` ve `rtl_margin` dosyalarında `full` 12K'da bitiremezken `close:3000` ikisini de ~60 sn'de buldu; `HumanEval/46`'da dallar ~1K token'da doğru cevaba ulaşırken `full` 8.816 token sürdü.

---

## 2. Delil Destekli Disiplinlerarası Yaklaşımlar

### 2.1 Sinirbilim + Bilgisayar Bilimi — Deklaratif Tablo + *Dal-Kapsamlı Prosedürel Çekirdek*
- **Bilimsel temel:** *In-context Learning and Induction Heads* (Olsson et al., `arXiv:2209.11895`) + deklaratif/prosedürel bellek ayrımı. Kural metinde yazsa bile *induction head* devreleri bağlamda canlı uygulama örnekleri görmeden sürükleniyor.
- **Mini simülasyon delili** (`tools/thinking_notes/tasks.py` `_steps`, $N = 2.000$ görev, her zincirde 3. ve 7. adım `çiftse yarıla / tekse K ekle` dallanması):

| Prosedürel örnek seçimi | Dallardan birini (`çift` / `tek`) kaçırma oranı | Ortalama örnek sayısı |
|---|---:|---:|
| Tek örnek (`R1`, mevcut `scaffold-method`) | **%50,8** (1017 / 2000) | 1,00 |
| Son 2 ham adım (*working-edge buffer*) | **%11,1** (221 / 2000) | 2,00 |
| **Dal-kapsamlı çekirdek (≤2 örnek)** | **%0,00** (0 / 2000) | **1,51** |

- **Uygulama:** Nota rastgele `R1` değil, ham düşünmeden kuralın tüm dallarını en az 1 kez çalıştırmış ≤2 canlı örnek (~120–150 token) eklenir.

### 2.2 Bilgisayar Bilimi — *Derleyici Yığın Çerçevesi* (`PC` İmleci + Yalnız-İstisna Dönüşü)
- **Bilimsel temel:** Derleyici yığın çerçevesi (*Program Counter* + *Return Values* + *Calling Convention*) + *ReFold* (`arXiv:2610.07863`) + gece `5.6` epistemik başlık bulgusu (`23 → 64/97`).
- **Mini simülasyon delili** (`tools/thinking_notes/tasks.py` `audit`, $N = 1.000$ görev, `E45` kesimi):
  - Kontrol edilen tüm 45 kaydı listelemek: ortalama **810 token** (gerçek `audit-41`'de 2.248 token).
  - **`PC` imleci (`checked_up_to: E45`) + yalnız hatalı kayıtlar:** ortalama **84 token** (**9,7× daha küçük not**, sıfır imleç kaybı).
- **Uygulama:** `sleep-hunt` şablonunun başına zorunlu tek satırlık `Cursor: checked_up_to = E<n>, next = E<n+1>` eklenir.

### 2.3 Fizik — *Yarı-Kararlı Havza & Olay-Güdümlü Tünelleme* (`Event-Driven Folding`)
- **Bilimsel temel:** *Metastable Dynamics of Chain-of-Thought Reasoning* (Kim et al., `arXiv:2502.01694`). Uzun CoT yarı-kararlı enerji havzaları arasında geçen bir Markov sürecidir; sağlıklı akan yolda sabit aralıkla müdahale etmek fazı bozar ve süreyi uzatır. Müdahale yalnız havzaya saplanınca (döngü) veya bellek eşiği aşılınca yapılmalıdır.
- **Mini simülasyon delili** (gece `5.14` gerçek AIME Q60–Q64 kayıtları üzerinde, eşik `T_mem = 8192`):

| Strateji | Toplam süre (Q60–Q64) | Süre farkı | Max tepe KV |
|---|---:|---:|---:|
| `full` | 741 sn | %0,0 | 16.151 |
| Sabit 4K katlama (`scaffold-method`) | 937 sn | +%26,5 | 7.002 |
| **Olay-güdümlü (döngüde veya KV > 8192)** | **~750 sn** | **+%1,3** | **~8.792** |

- Ek olarak HumanEval+ 76 soruda 72 normal soruda 0 gereksiz katlama + Q31 ve Q40'ta 2/2 döngü kurtarma sağlar.

### 2.4 Biyoloji — *Hücre Döngüsü G2 Kontrol Noktası* + Güven-Eşikli Çıkış (*DEER*)
- **Bilimsel temel:** Hücre döngüsündeki G2 kontrol noktası + *DEER: Dynamic Early Exit in Reasoning Models* (Yang et al., `arXiv:2504.15895` — geçiş noktalarında ara-cevap güveni > 0,95 olunca erken çıkış; sert kesme değil).
- **Mini simülasyon delili** (gece `5.2` + `5.5` gerçek 4 kayıt: `sensor_health`, `rtl_margin`, `gnss`, `HE/46`):
  - `full`: toplam **782 sn** (**1/4** çözüldü).
  - **3K'da G2 Kontrol Noktası** (ara-cevap güveni yüksekse bitir, `gnss` gibi düşükse devam et; ~5 sn kontrol maliyeti): tahmini **419 sn (−%46,4 süre, 3/4 çözüldü)**.

---

## 3. Saha Bulguları: `r/LocalLLaMA` (Tarayıcıyla Doğrudan Doğrulandı)

`r/LocalLLaMA` üzerinde `"context folding"`, `"Memento"` veya `"Delethink"` başlıklarında yüksek etkileşimli tartışma **bulunamadı** — topluluk şu an uzun düşünme/döngü sorununu neredeyse tamamen **RL LoRA / damıtma** veya **KV nicemleme** ile çözmeye çalışıyor. İncelenen 4 ana teknik başlık:

1. **[Inkling-2-Mini-Unbound v3 & Prime](https://www.reddit.com/r/LocalLLaMA/comments/1y6tjly/inkling2miniunbound_v3_no_more_thinking_loops/)** *(385 oy, 117 yorum · 27 Kas 2026)*
   - Taban Inkling 2 Mini, 15 görevlik çok adımlı debugging setinde turların **%86,2'sini kod yazmadan yalnız düşünmeyle** geçirmiş.
   - Küçük bir RL LoRA ("Prime") ile debugging başarısı **%80 → %100**, görev başı token **~24K → ~2,8K**, süre **2,5×–3×** kısalmış (`IQ2_M`/`IQ3_M`'de korunuyor).
   - **Kritik saha notu:** Test edenler (`FinBenton`, `Ok-Lawfulness-1088`, `cosmicnag`) **RL LoRA'lı v3'te bile** açık uçlu kod/mimari sorularında hâlâ sonsuz döngüye girdiklerini bildirmiş; yazar eğitimsiz decode/döngü kontrollerinin Prime'ın üstüne eklenebileceğini belirtmiş. Yani `odana`'daki **döngüde uyku-katlama** mekanizması RL-düzeltilmiş modellerle tamamlayıcıdır.

2. **[UkisAI Swift Inkling 2 Mini](https://www.reddit.com/r/LocalLLaMA/comments/1yb7r6w/ukisai_swift_inkling_2_mini_586_thinking_x24/)** *(217 oy, 90 yorum · 2 Ara 2026)*
   - Doğrudan "kısa cevap" yerine `"wait"`, `"let me think"` gibi **patolojik fazla düşünme kalıplarını cezalandırma** + *contextual self-on-policy distillation* ile **−%58,6 düşünme, 2,4× hız**.
   - `reasoning_effort = max` ile DeepSWE v1.1 **%28,3 → %36,6** (**−%41 token**), Terminal-Bench 2.1 **%58,0 → %57,8** (**−%57 token**). Apache 2.0 GGUF (`Q2–Q8`, `GSQ-RCO`) mevcut.

3. **[UkisAI Swift Qwen 4 35BA3B](https://www.reddit.com/r/LocalLLaMA/comments/1yik39x/ukisai_swift_qwen_4_35ba3b_54_thinking_tokens_25x/)** *(543 oy, 338 yorum · 11 Ara 2026)*
   - *Module-decoupled on-policy distillation*: dikkat katmanlarını temel KL ile sabitleyip sıkıştırmayı yalnız MoE/MLP bloklarına uygulamışlar.
   - **Saha yorumları:** `u/spazmochad` `GSQ-RCO IQ3_XXS` ile bellek açıldığını ama **düşünme token'larının ~%20 arttığını** bildirmiş. `u/tsangberg` 16 GB GPU'da **NVFP4 model + NVFP4 KV cache** ile 393K bağlamda gün boyu yazılım işi yürüttüğünü yazmış.

4. **[DKV: Open-source KV-cache compression framework](https://www.reddit.com/r/LocalLLaMA/comments/1v5wviz/dkv_opensource_kvcache_compression_framework_for/)** *(61 oy, 38 yorum · 25 Tem 2026)*
   - 256-token'lık mikro-bloklarda **1,4×–3,8×** KV sıkıştırma.
   - Çok turlu araç çağrısı bozulmasın diye **token başı artık yakalama ($R=128$)** ile JSON parantezi/anahtar/argüman token'larını sıkıştırmadan koruyor; `reasoning_content` dolu ama `content` boşken oturum kopmasın diye KV takibini decode edilmiş metin yerine **ham token ID'leri** üzerinden yapıyor.

---

## 4. Çıkarım-Zamanı Ölçekleme & Küçük Modellerde Doğruluk Artışı (Reddit 2. Tur — `r/LocalLLaMA` & `r/MachineLearning`)

Her iki subreddit'te de `"pre-training data at test time"` üzerine yüksek etkileşimli 2025–2026 başlığı yok; topluluktaki asıl teknik ağırlık **programatik doğrulayıcılı çok-dallı arama** ve **döngülü / gizli-uzay (*latent*) akıl yürütme** üzerinde toplanıyor. İncelenen 4 ana başlık:

1. **[Qwen-3.6-27B ve Gemma-4-31B ile çıkarım-zamanı ölçekleme (`r/LocalLLaMA`)](https://www.reddit.com/r/LocalLLaMA/comments/1u47cvc/i_scaled_testtime_compute_for_qwen3627b_and/)** *(324 oy, 48 yorum · 12 Haz 2026)*
   - **Yöntem:** Çok-dallı iyileştirme çatısı (*EDFS*, `arXiv:2605.15222`: genişlik 5, derinlik 10, 2 turda bir güncellenen 6 dal-farkındalı hipotez) + **canlı Python yürütme doğrulayıcısı** (~25–40× çıkarım hesabı).
   - **Sonuç:** Yerel 27B–31B modeller (`Qwen-3.6-27B`, `Gemma-4-31B`) PerfCodeBench'te sınır sınıfı `Claude Mythos`'u geçmiş.
   - **Sahadaki kritik arızalar (bizimle birebir örtüşen):**
     - Küçük yerel modellerde bağlam biriktikçe **4–5. ve 9–10. turlarda belirgin akıl yürütme düşüşü** yaşanıyor (sınır modeller 250K'ya kadar dengeli kalırken yerel modeller bozuluyor).
     - RL ile eğitilmiş küçük modeller hatalı sonuçlarında **inatla ısrar ediyor** (yerel minimum). Çözüm olarak **çözüm havuzundan yapılandırılmış gürültü enjeksiyonu** ve roller arasında **katı bağlam izolasyonu** (eleştiri vs. çözüm havuzu vs. düzeltme) kullanılmış.

2. **[LoopRes: Ön-eğitimli LLM'lere döngü artıkları eklemek (`r/LocalLLaMA`)](https://www.reddit.com/r/LocalLLaMA/comments/1y53dpq/unlocking_the_power_of_loops_in_pretrained_llms/)** *(139 oy, 18 yorum · 25 Kas 2026)*
   - **Sonuç:** Sıfırdan ön-eğitim olmadan 2× hesapla `Qwen3-1.7B-Base` SFT'ye göre **+%29,1** artmış; **döngülü 4B dense model, 8B SFT modelini yakalamış** (aynı bellek bant genişliği 4,5 GB/token, **yarı VRAM**).
   - **Kısıt (yorumlar):** Kazanç esas olarak **dense 4B–8B** modellerde; MoE (`Qwen3-30B-A3B`) eşit TFLOP'ta standart SFT'nin gerisinde kalmış ve eğitilen döngü ağırlıkları nicemlemeye duyarlı.

3. **[2026 Gizli-Uzay Akıl Yürütme Haritası: BDH-CQ, HRM/TRM, Coconut (`r/MachineLearning`)](https://www.reddit.com/r/MachineLearning/comments/1w4evwo/latent_reasoning_landscape_in_2026_mapping_bdhcq/)** *(37 oy, 14 yorum · 1 Eyl 2026)*
   - **Saha gerçeklik kontrolü:**
     - Pratik döngülü modeller (örn. `Ouro`) **her döngü geçişi için ayrı KV önbelleği** tutuyor — yani döngüleme bellek/VRAM değil yalnız bağlam uzunluğu tasarrufu sağlıyor.
     - `Think-at-Hard` (`arXiv:2511.08577`) gibi hibrit yöntemler bile zor token'larda doğruluğu artırırken **sözlü CoT uzunluğunu kısaltamıyor** — yani döngülü modellerde bile açık bağlam katlaması hâlâ zorunlu.
     - Test tasarım uyarısı (`u/currentscurrents`): ara adım olmadan çözülebilen oyuncak görevlerle CoT testi yapılmamalı (bizim `none ≈ 0` kuralımızla birebir).

4. **[Döngülü bir transformer döngü içinde gerçekte ne yapar? (`r/MachineLearning`)](https://www.reddit.com/r/MachineLearning/comments/1y64ykg/what_a_looped_transformer_actually_does_inside/)** *(39 oy, 10 yorum · 26 Kas 2026)*
   - İki **26,4B** açık ağırlıklı döngülü modeli adım adım karşılaştırıyor: **Inkling 2 Mini** (*restart-and-message* döngüsü) vs. **Z.ai GLM-5.4** (*chain-and-write-gate* döngüsü).
   - Yorumlardaki ortak görüş: döngüleme aynı derinlikteki paylaşımsız modele göre küçük bir başarım kaybı taşır, ama yerel donanımda **daha küçük ağırlık belleğine daha yüksek etkin derinlik sığdırmanın** pratik yoludur.

---

## 5. Saha Bulguları — 3. Tur (`LoopCD`, `GSQ-RCO`, `TurboQuant` / Hadamard KV)

Tarayıcıda 3. turda incelenen 4 teknik `r/LocalLLaMA` başlığı, özellikle **Inkling 2 Mini + 12–16 GB GPU** için doğrudan uygulanabilir 3 somut kaldıraç çıkardı:

1. **[Testing Inkling: LoRA adapters, LoopCD and thinking](https://www.reddit.com/r/LocalLLaMA/comments/1y8afab/testing_inkling_lora_adapters_loopcd_and_thinking/)** *(70 oy, 36 yorum · 29 Kas 2026)* & **[capy-flash v0.16.5: LoopCD on Inkling 2 Mini](https://www.reddit.com/r/LocalLLaMA/comments/1y593ze/capyflash_v0165_loopcd_on_inkling_2_mini_one_flag/)** *(38 oy, 38 yorum · 25 Kas 2026)*
   - **Mekanizma (`LoopCD`, Apple `arXiv:2610.02185`):** Eğitimsiz, döngü geçişleri arası karşıt kod çözme (*contrastive decoding*). Inkling'in 1. geçiş logit'i ile son geçiş logit'i arasındaki farkı, **yalnız model ilk-2 token arasında kararsızken** (`--loopcd adaptive --loopcd-omega 0.5`) büyütüyor; emin token'lara dokunmuyor.
   - **Gerçek C++/CUDA hata-düzeltme kıyaslaması (9 hata × 3 koşu = 27 koşu, Inkling 2 Mini NVFP4):**
     - `LoopCD` olmadan: **12/27** koşu hiç dosya değiştirmedi, **8/27** koşu 32K token'lık döngüde öldü.
     - **`LoopCD` ile (sıfır eğitim, tek bayrak):** Döngüler **tamamen kayboldu**, **24/27** koşu yama üretti; ajan skoru **0,22 → 0,38** (**+0,16**), orta zorlukta **0,11 → 0,50** sıçradı.
     - `Prime` (+0,10) ve `pi` (+0,04) RL LoRA'ları `LoopCD` üstüne **ek skor artışı getirmedi**, yalnız toplam token'ı ~1/3 kısalttı.
   - **Çaba ayarı tatlı noktası:** `medium (0.7)` çabada skor **0,44** (`Qwen3.8-27B` ile eşit, yarıdan az token); `max (0.99)` çabada skor **0,31'e çöktü** (−0,12, token 2× arttı, %31 yamasız bitti).
   - **Bedel ve sınır:** Decode hızı ~%16–30 düşüyor (daha az token yüzünden uçtan uca süre ~+%4); normal sohbette perplexity kötüleşiyor — yalnız ajan/karar anlarında açılmalı.
   - **`odana` uyumu:** `core/models/inkling2.cpp` zaten 3 geçişi ve `Head()` fonksiyonunu doğrudan kontrol ediyor; `LoopCD` yeni eğitim gerektirmeden doğrudan motora eklenebilir.

2. **[Muse Glimmer 1.5 30B GSQ-RCO (12–16 GB GPU)](https://www.reddit.com/r/LocalLLaMA/comments/1yqkuco/release_muse_glimmer_15_30b_gsqrco/)** *(404 oy, 79 yorum · 21 Ara 2026 · ISTA-DASLab, `arXiv:2604.18556` & `2605.00649`)*
   - 313 projeksiyon matrisine karma quant (`IQ1_S–Q6_K`) atarken **K/V projeksiyonlarını `Q8_0` tutarak** 29,6B dense modeli 9,94 GB (`IQ3_XXS`) ile BF16'nın **%99,7**'sinde (AIME25, GPQA-Diamond, LiveCodeBench v6) koruyor.
   - 16 GB RX 9060 XT (Windows Vulkan `llama.cpp`) üzerinde `IQ3_XXS` + `q8_0` KV + 256K bağlam + DFlash ile **27 tok/s decode, 417 tok/s prefill** raporlandı.

3. **[Whatever happened to TurboQuant?](https://www.reddit.com/r/LocalLLaMA/comments/1xcqm0z/whatever_happened_to_turboquant/)** *(174 oy, 67 yorum · 22 Eki 2026)*
   - `llama.cpp` TurboQuant'ın yalnız ucuz **Walsh-Hadamard dikkat döndürmesini** ana kola aldı, geri kalanını bıraktı.
   - **KV nicemleme + Hadamard döndürme sert kıyaslaması (`gpt-oss-20b`, AIME25 ×8):**
     - `F16` KV: **%37,9**
     - `Q8_0` KV döndürmesiz: **%31,7** → **Hadamard döndürmeli: %37,1** (neredeyse kayıpsız, +5,4 puan!)
     - `Q4_0` KV döndürmesiz: **%2,0** (tam çöküş) → **Hadamard döndürmeli: %21,7** (+19,7 puan, ama hâlâ `Q8_0`'ın gerisinde).
   - **Pratik sonuç:** `K` önbelleği `V`'den daha hassas (`K=Q8, V=Q5` ayrımı öneriliyor); `turbo3`/`turbo4` çatalı standart Hadamard'lı `q8`/`q4` KV'ye yenildiği için topluluk tarafından terk edilmiş.

---

## 6. Tüm Bulgulardan `odana` İçin Çıkan Net Yol Özeti

1. **Hemen sınanacak 5 delil-destekli iyileştirme:**
   - **`LoopCD` (Inkling'e özel, sıfır eğitim):** `core/models/inkling2.cpp`'de pass-1 vs pass-3 logit karşılaştırması (`adaptive, omega=0.5`) — 9 gerçek C++/CUDA hatasında döngüleri sıfırlayıp skoru 0,22 → 0,38'e çıkardığı sahada doğrulandı.
   - **Olay-güdümlü katlama** (yalnız döngüde `splice` veya `KV > 8192`) + **DEER güven yoklaması ($\mathcal{C} > 0,95$)** — AIME'deki +%26,5 süre cezasını ~+%1,3'e indirir, `sensor_health`/`rtl_margin`'deki %97–99,8 yeniden kontrol israfını keser, HumanEval+ döngülerini (2/2) kurtarır.
   - **Dal-kapsamlı prosedürel çekirdek (≤2 örnek)** — `long-71`'deki %50,8 dal kaçırma oranını %0,00'a düşürür.
   - **`PC` imleçli `sleep-hunt`** — `audit`'te notu 9,7× küçültüp imleç kaybını bitirir.
   - **`B2` (`low → high`)** — yalnız kolay/karışık iş yüklerinde açık (MATH-500 L5'te −%13,7 süre), saf zor matematikte (AIME) kapalı.
2. **Çok-dallı arama (Hat B / E4) için saha dersi:** `r/LocalLLaMA`'daki PerfCodeBench başarısı gösterdi ki, yerel 27B–31B modellerde çok-dallı aramanın sınır modelleri geçebilmesi için **LLM hakemi yerine programatik yürütme doğrulayıcısı (test/benchmark çalıştırma)** ve **roller arası katı bağlam izolasyonu** şart. Bizim E4'te LLM birleştiricinin HumanEval/46'da 3 doğruyu kaybetmesi bununla birebir örtüşüyor.

---

## 7. Saha Kurulumları: `odana` (12 GB AMD Vulkan + Pi 5) ve `ocak` (OpenCode / Yerel Ajan)

Tarayıcıda 4. turda incelenen 4 gerçek kurulum başlığı (`r/LocalLLaMA`):

1. **[What do you run on 12GB of VRAM on AMD?](https://www.reddit.com/r/LocalLLaMA/comments/1ycfqm3/what_do_you_run_on_12gb_of_vram_on_amd/)** *(8 oy, 24 yorum · 4 Ara 2026)*
   - **Birebir RX 6700 XT 12 GB (`gfx1031`) kurulumu (`u/WmHerrin`):** Vision katmanı çıkarılmış model + `llama.cpp` Vulkan, aktif uzmanlar VRAM'de, uç bloklar sistem RAM'inde → `pi.dev` ajanı ile **32K bağlamda 14–17 tok/s** (`github.com/6700xtdude-gif/Inkling-6700XT`).
   - **AMD Vulkan vs. ROCm:** ROCm prefill'de, **Vulkan decode'da** biraz daha avantajlı. 12 GB'de dense için `Gemma 4 12B QAT` / `9B Q4`, 32+ GB RAM varsa 35B MoE sınıfı öneriliyor.

2. **[Real local agentic coding on a 12GB VRAM budget](https://www.reddit.com/r/LocalLLaMA/comments/1vx2pk7/real_local_agentic_coding_on_a_12gb_vram_budget/)** *(26 oy, 43 yorum · 24 Ağu 2026)*
   - **Kurulum:** 12 GB VRAM + 32 GB DDR5; FFN ağırlıkları CPU'da, dikkat + `q8_0` KV cache VRAM'de (`-fa on -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2`) → `Qwen 3.8 27B (UD_Q4_K_XL)` ile **~100K bağlamda 9–11 tok/s decode, 400–550 tok/s prefill**.
   - **OpenCode & ayar dersleri:** OpenCode'un yerleşik *compaction*'ı uzun planlamada detay kaybediyor. Yorumcular kodlamada `xhigh` yerine **`medium`** ve `temp=1.0` yerine **`temp=0.6–0.8`** öneriyor.

3. **[Running Qwen3.5-27B locally as the primary model in OpenCode](https://www.reddit.com/r/LocalLLaMA/comments/1s7p0u9/running_qwen3527b_locally_as_the_primary_model_in/)** *(225 oy, 81 yorum · 30 Mar 2026)*
   - **Kurulum:** Uzak GPU sunucusuna **Tailscale** üzerinden bağlı **OpenCode** + agent skills + **Context7 MCP**.
   - **Saha uyarısı:** OpenCode araç-çağrısı döngülerinde `Qwen3.5-27B` (dense) birçok kullanıcıya göre `35B-A3B` (MoE)'den belirgin daha kararlı; alternatif hafif ajan olarak **pi**, **Nanocoder** ve **Swival** (`swival.dev`) öne çıkıyor.

4. **[A 30B Qwen Model Walks Into a Raspberry Pi… and Runs in Real Time](https://www.reddit.com/r/LocalLLaMA/comments/1q5m2n6/a_30b_qwen_model_walks_into_a_raspberry_pi_and/)** *(505 oy, 81 yorum · 6 Oca 2026)*
   - **Pi 5 (16 GB RAM, ARM64):** `2.70 bpw` karma nicemlemeli `Qwen3-30B-A3B` ile **~7–8 tok/s decode**, **10–11 tok/s prefill** (Jeff Geerling doğrulaması: `-t 4 --no-mmap -c 4096` ile kararlı).
   - Mamba2-hibrit MoE (`nemotron-3-nano-30b-a3b`) CPU'da standart transformer'a göre ~2× tok/s potansiyeli sunuyor.
