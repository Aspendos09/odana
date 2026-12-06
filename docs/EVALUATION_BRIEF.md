# Odana: Kısa Teknik Değerlendirme Özeti (Kemancı için)

**Tarih / Sürüm:** 2026-12-06, `main` (`329fecc`)
**Hedef donanım:** AMD Radeon RX 6700 XT (12 GB VRAM, 384 GB/s, RDNA2 / GFX10.3, ReBAR açık, Windows + Vulkan)
**Hedef kullanım:** Tek kullanıcılı (`-np 1`) yerel kodlama ajanı sunucusu (`32K / 64K / 128K` bağlam basamakları)

---

## 1. Proje Nedir, Ne İnşa Edildi?

**odana**, harici tensor/runtime kütüphanesi (`llama.cpp` / `ggml` / CUDA / ROCm) kullanmadan sıfırdan C++20 ve el yazımı GLSL Vulkan hesaplama çekirdekleriyle yazılmış bağımsız bir GGUF çıkarım motoru ve OpenAI-uyumlu yerel HTTP sunucusudur (`odana_server`, `odana_vk`).

Bugün çalışan mimari ve özellikler:
- **Modeller ve nicemleme:**
  - **Qwen3** ve **Qwen3.5** (hibrit **Gated DeltaNet** + `head_dim = 256` tam dikkat; `Q4_K_M`, `Q5_K`, `Q6_K`, `Q8_0`).
  - **Inkling-2-Mini** (`inkling2_loop`: döngülü katmanlar, dinamik kısa konvolüsyon, DepthMix, LoopControl, `IQ2_XXS` / `IQ2_XS` / `IQ1_S` / `IQ3_XXS` / `IQ2_S` / `IQ4_XS` / `BF16` MoE + `Q8_0`/`Q6_K` dikkat projeksiyonları, `16`-boyutlu bağıl pozisyon bias'lı kayan pencere + global dikkat ve sıfır logitli sink).
- **RDNA2 (`GFX10.3`) Vulkan çekirdekleri:**
  - Prompt GEMM: Q4_K / Q5_K / Q6_K / Q8_0 için `mul_mmq_*` (`Q8_1` aktivasyon + `v_dot4_i32_i8` / DP4A) ve Inkling MoE için tokenleri uzmana göre gruplayan `moe_mm_*_f16` (`v_dot2_f32_f16` + FP32 akümülatör).
  - Prompt dikkati: `attention_fa_f16` (`d=128` ve `d=256`) ve Inkling'in `group=3` (`bq=10`), kayan pencere halka tamponu, bağıl bias + sink yapısına göre uyarlanmış `rel_attention_fa.comp` (`-DKV16` ve `-DKV8`).
  - Decode dikkati: `attention_dec_*` ve `rel_attention_dec*` (KV kafası × bağlam dilimi; `KV8` için Pass 1'de `dotPacked4x8EXT` DP4A).
- **Q8_0 KV önbelleği (`--kv-q8`, `KvFormat::kQ8`):**
  - 128 boyutluk her blok 9 `uvec4` (**144 B = 1,125 B/öğe**, FP16 KV'ye kıyasla **%44 daha az KV VRAM**). Bu sayede FP16 KV ile 12 GB'a sığmayan Inkling-2-Mini 128K bağlamla (`--ctx 131072`) açılıyor.
- **`odana_server` kodlama ajanı desteği:**
  - GGUF içi Jinja şablonlarıyla birim testte bayt bayt eşleşen C++ şablon motoru (`RenderQwen35`, `RenderInkling2`) ve tool ayrıştırıcılar (`ParseQwen35Reply`, `ParseInkling2Reply`).
  - **Durum kontrol noktaları (`sticky_cp_` + `rolling_cps_`):** İstemciler (ör. kodlama ajanları) eski mesajlardan `<think>` bloklarını çıkarsa bile GPU/CPU üzerindeki DeltaNet (`Qwen35`) ve döngü + kayan pencere (`Inkling2`) durumlarını geri yükleyerek sabit `system + tools` önekini baştan işlemeyi engeller.

---

## 2. Güncel Ölçülen Performans (`RX 6700 XT`, `odana` vs `llama.cpp b12628`)

### A. Inkling-2-Mini-UD-IQ2_XXS (`--fast`)
| Test | `odana` (`e61ce73` / `329fecc`) | `llama.cpp b12628` (`fa1`) | Not |
|---|---:|---:|---|
| `pp512 @ d0` | **723,2 t/s** (`712–719` `--kv-q8`) | 418 t/s | `+%73` |
| `tg128 @ d0` | **43,6 t/s** (`41,9–43,6` `--kv-q8`) | 42,2 t/s | Başa baş / hafif önde |
| `pp512 @ d8192` | **730,7 t/s** (`725,9` `--kv-q8`) | **69,7 t/s** | **10,5×** (`rel_attention_fa` %8,2–8,3 pay; eskiden %46,6) |
| `tg128 @ d8192` | **40,6 t/s** (`40,6` `--kv-q8`) | **23,7 t/s** | **1,71×** (`rel_attention_dec_kv8` `182–194 GB/s`) |
| `128K` (`--ctx 131072`) | **`--kv-q8` ile açılır** (`36K` TTFT `72,52 s` = `497,4 t/s`) | FP16 KV ile 12 GB'a sığmaz | Eskiden `--ctx 65536`'da `36K` TTFT `118,88 s` (`303,1 t/s`) idi |

### B. Qwen3.5-9B-Q4_K_M (`--fast`)
| Test | `odana` (`--fast` / `--kv-q8`) | `llama.cpp b12628` (en iyi `fa0/fa1`) | Not |
|---|---:|---:|---|
| `pp512 @ d0` | **969–984 t/s** (`967` `--kv-q8`) | 751 t/s | `+%29–31` |
| `tg128 @ d0` | **57,7–60,0 t/s** (`57,4` `--kv-q8`) | 59,6 t/s | Başa baş |
| `pp512 @ d16384` | **730 t/s** (`d8192`: `848,1` `--kv-q8`) | 577 t/s (`fa0`) | `+%27` |
| `tg128 @ d16384` | **53,4 t/s** (`d8192`: `54,0` `--kv-q8`) | 52,15 t/s (`fa1`) | `+%2,4` |
| `pp512 @ d32256` | **570,6 t/s** | 86,6 t/s (`fa1`) | **6,6×** |
| `tg128 @ d32256` | **49,3 t/s** | 46,1 t/s (`fa1`) | `+%7` |
| `pp512 @ d65536` | **395,5 t/s** | 43,1 (`fa1`) / 19,6 (`fa0`) | **9,2×** |
| `tg128 @ d65536` | **42,6 t/s** | 38,5 (`fa1`) / 23,1 (`fa0`) | `+%11` |
| `64K` (`--kv-q8`, `64 986` tok) | **`TTFT 107,33 s` (`605,5 t/s`), decode `33,64 t/s`** | — | — |
| `102K` (`--kv-q8`, `102 366` tok) | **`TTFT 207,18 s` (`494,1 t/s`), decode `30,24 t/s`** | — | `~8,5 GB` VRAM kullanımı (12 GB'da rahat) |

### C. Çoklu Tur Kodlama Sunucusu TTFT (`odana_server`, RX 6700 XT)
- **Qwen3.5-9B (`18 370` token `system+tools`, 2. turda `<think>` soyulmuş):** 1. tur `22,880 s` → 2. tur **`0,507 s`** (**45×** hızlanma), farklı kullanıcı sorusuyla sticky dalda **`0,497 s`** (**46×**).
- **Inkling-2-Mini (`5 405` token + tool çağrısı):** 1. tur `15,073 s` → 2. tur **`2,050 s`** (temiz baştan çalıştırma `15,253 s`, 7,4×; 256 token çıktısı `fresh` ile bit-bit aynı).

---

## 3. Dürüst Sınırlar, Eksikler ve Metodolojik Şerhler

Değerlendirirken gözden kaçmaması gereken gerçek açıklar şunlardır:

1. **Uzun bağlam kalite/perplexity ölçümü eksik:**
   - `--kv-q8` doğruluğu önce çekirdek birim testleriyle (`rel_attention` 12/12 `<= 3,06e-2`, Qwen3.5 tiny `<= 3e-2`), şimdi de gerçek GGUF modelleri üzerinde KL ıraksaması ve uzun bağlamlı kod içi NIAH testleriyle doğrulandı:
     - **KL(`FP16 KV || --kv-q8`)** (`odana_eval.exe`, ~2K Python kodu + 16 adım): `Qwen3.5-9B-Q4_K_M` (`1 914` token) için `greedy_match = 17/17`, `mean KL = 0,000209`, `max KL = 0,001497`; `Inkling-2-Mini-UD-IQ2_XXS` (`2 235` token) için `greedy_match = 16/17`, `mean KL = 0,002537`, `max KL = 0,024442`.
     - **Kod içi NIAH (`--kv-q8 --ctx 131072`, %50 derinlik):** `Qwen3.5-9B` `38K` (`38 042` tok, `721,2 t/s` prompt / `24,6 t/s` decode), `76K` (`76 729` tok, `564,8 t/s` / `22,6 t/s`) ve `119K` (`119 648` tok, `454,4 t/s` / `20,5 t/s`) hedeflerinin **tamamını** geçti; `Inkling-2-Mini` `43K` (`42 948` tok, `489,4 t/s` / `30,2 t/s`), `64K` (`64 785` tok, `456,8 t/s` / `28,3 t/s`) ve `86K` (`86 624` tok, `429,6 t/s` / `27,5 t/s`) hedeflerinin **tamamını** geçti (not: `Thinking effort level: 0` ayarında bile Inkling ~`180–249` düşünme tokenı üretti).
     - **Hâlâ eksik olanlar:** Tam PPL taraması ve çok adımlı kodlama benchmarkları (LiveCodeBench / Aider vb.) henüz koşulmadı; `IQ2_XXS` nicemlemesinin kendi kod kalitesi sınırı da model boyutu/nicemleme tercihiyle ilişkili (yerel diskte yalnızca `IQ2_XXS` 8,0 GB mevcut).
2. **Decode KV8 bant genişliği hâlâ tavanın altında:**
   - `attention_dec_kv8` Pass 1'i DP4A'ya geçirdikten sonra `d8192`'de `134,9 → 172,3 GB/s`'ye çıktı (`102K` decode `27,4 → 30,24 t/s`), ama FP16 muadili `attention_dec_f16` **`277 GB/s`** görüyor. Kalan darboğaz Pass 2 (`p·v`) içindeki `unpackSnorm4x8` + FP32 biriktirmede.
3. **Kıyaslama kapsamı (`llama.cpp`):**
   - Tablodaki `llama.cpp` sayıları aynı kartta **Vulkan `b12628` (FP16 KV)** ile alınmış kıyaslardır; aynı oturumda güncel `llama.cpp -ctk q8_0 -ctv q8_0` veya ROCm/HIP ile taze `d65536`/`d102400` A/B çalıştırması henüz yenilenmedi. Ayrıca `llama-bench`'te `fa1` prompt çekirdeği uzun bağlamda (`32K–64K`) bilinen bir şekilde çok yavaş kalıyor (`fa0` da aynı şekilde düşüyor), yani prompt farkının bir kısmı `llama.cpp`'nin RDNA2/Vulkan prompt yolundaki zayıflığından geliyor.
4. **Kapsam ve mimari sınırları:**
   - **VLM / görsel kodlayıcı yok:** Şablon `<|content_image|>` token yer tutucusunu tanıyor ama görüntü işleme boru hattı yok (yalnız metin).
   - **Yalnız tek istek (`-np 1`):** Sürekli batching (continuous batching), paralel slotlar veya ağ dağıtık çalıştırma yok; tek geliştirici makinesi için tasarlandı.
   - **Test durumu (çözüldü):** `tests/qwen35_reference.py` (`Q8_0` prompt MMQ >= 4 token) ve `tests/test_vulkan_qwen35.py` güncellendi; şu an `tests/test_vulkan_qwen35.py` **`20/20` geçiyor**.
   - **Tam 48/48 Inkling profili (`vk_backend` 4096-stamp havuzu sonrası):** `pp512 @ d0 = 724,85 ± 13,22 t/s`, `pp512 @ d8192 = 724,48 ± 4,63 t/s`, `tg128 @ d8192 = 41,17 ± 0,49 t/s`. Önemli kalan darboğazlar: promptta `moe_mm_*_f16` (%44,1), F32 GEMM yerine matvec koşan `linear_f32` loop controller katmanları (`140,9 ms` = **%20,4**) ve 3 `attn_q` çağrısında matvec'e düşen `linear_iq3_xxs` (`24,05 ms` = **%3,5**); decode'da ise dağınık `moe` (%37,2), `depth_mix` (%10,4) ve adım başına ~`1 600+` küçük dispatch yükü.
   - **Donanım bağımlılığı:** Çekirdeklerin önemli kısmı (Wave32, 32 KB LDS sığdırması, `v_dot4_i32_i8` / `v_dot2_f32_f16`) RX 6700 XT / RDNA2 üzerinde RGP ve mikro-kıyaslarla ince ayarlandı; NVIDIA veya RDNA3/4 üzerinde performans/doğruluk ölçümü yapılmadı.

---

## 4. İnsan–Ajan İş Bölümü (Ben Ne İstedim, Süreci Nasıl Yönettim?)

Bu proje "yapay zekaya tek komutla her şeyi yazdır" yaklaşımıyla değil, sıkı mühendislik kısıtlarıyla yönlendirildi:
- **Hedefi ve önceliği kullanıcı belirledi:** Başlangıçtaki genel çıkarım hedefini daraltıp doğrudan **"yerel kodlama ajanı + 32K/64K/128K pratik kullanım"** önceliğini koydu.
- **Ölçüm ve profil zorunluluğu:** Her değişiklikten önce ve sonra **RGP yakalaması** ve çekirdek bazlı `--profile` çıktısı istendi; hızlanmayan veya yanıltıcı görünen adımlar (`docs/NEGATIVE_RESULTS.md` içinde **27 başarısız/negatif deney** olarak kayıtlı) geri alınıp belgelendi.
- **Test disiplini ve şüpheci doğrulama:** Kullanıcının *"GPU kullanımı göremiyorum, test çalışmıyor gibi"* uyarısıyla WSL2/Windows `.exe` PTY kilitlenmesi ve sahte/sessiz hata veren test düzenekleri yakalanıp düzeltildi.
- **Performans sorgulaması:** `102K` bağlamda `27,8 t/s` hız görüldüğünde neden yavaş kaldığı sorgulandı; profildeki `135 GB/s` darboğazı (`attention_dec_kv8`) bulunup `DP4A` ile `172 GB/s`'ye (`30,24 t/s`) çekildi.
- **Yapay zekanın rolü:** Kullanıcı mimari yönlendirmeyi, doğrulama baskısını ve öncelik kararlarını verirken; C++20/GLSL çekirdek kodlaması, SPIR-V optimizasyonları, HTTP sunucu/şablon paritesi ve test/benchmark koşumları ajan tarafından uygulandı.

### Kemancı'dan özellikle duymak istediğimiz değerlendirme soruları
1. `Q8_0 KV` (`144 B / 128` blok, sub-block `max_abs`) şemamızın özellikle **kodlama + uzun bağlamda (64K–128K)** PPL/NIAH düşüş riski sence kabul edilebilir mi, yoksa K vektörleri için kanal/baş bazlı ölçek veya dönüşüm (`Hadamard`/smoothing) şart mı?
2. Hibrit **Gated DeltaNet + Seyrek Tam Dikkat** (`Qwen3.5`) ve **döngülü katmanlı MoE** (`Inkling-2`) gibi mimarilerde çoklu tur **durum checkpoint (`sticky_cp_` + `rolling_cps_`)** yaklaşımında gözden kaçırdığımız ince bir kenar durum var mı?
3. `attention_dec_kv8` Pass 2 (`p·v`) tarafında bant genişliğini `172 GB/s`'den FP16 seviyesine (`277+ GB/s`) taşımak için `P`'yi de `Q8` yapıp `dotPacked4x8EXT` ile yatay/dikey biriktirme denemeye değer mi?
4. Bu projede sıfırdan Vulkan motoruna devam etmeye karşı `llama.cpp` / `vLLM` / `SGLang` üzerinde kalmaya kıyasla teknik açıdan **en güçlü** ve **en zayıf** gördüğün yer neresi?
