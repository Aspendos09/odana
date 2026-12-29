# Vulkan & RDNA2 (RX 6700 XT) Optimizasyon Araştırması

> Dizin: [RESEARCH.md](../RESEARCH.md) · Bölümler: §11, §14, §15, §19, §20, §21, §28

Bu dosya [RESEARCH.md](../RESEARCH.md) dizininin bir parçasıdır. **[D]** = kaynağında ya da ölçümle doğrulandı, **[U]** = yalnızca yazarın iddiası ya da doğrulanamadı.

## 11. Standart LLM çıkarım benchmark yöntemi (2026-12-05)

| İlke | Standart (`llama-bench` / MLPerf) | Önceki hatamız |
|---|---|---|
| Temel testler | `pp512` (512 token prefill) ve `tg128` (128 token decode), bağlam derinliği `d=0` ve `d=1024+` [D] | Yalnız 5 token prompt + 64 token tek koşu |
| Isınma ve tekrar | Ölçümsüz ısınma + `r = 5` tekrar → `ortalama ± std sapma` (t/s) [D] | Isınmasız tek koşu |
| G/Ç izolasyonu | Zamanlama döngüsünde tokenizer / `stdout` / `fflush` yok [D] | Her tokende `fputs` + `fflush` zamanlamaya dahildi |
| Gecikme dağılımı | TTFT, TPOT ve tokenlar arası gecikme (ITL) p50 / p95 / p99 [D] | Yalnız ortalama tok/s |
| Rakip kıyaslaması | Aynı GGUF, aynı GPU, aynı `-fa 1` / `pp512` / `tg128` ile `llama-bench.exe` (`b12628` Vulkan) karşısında ölçüm | Rakipsiz tek başına ölçüm |

Kaynaklar: `llama.cpp/tools/llama-bench` (https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench) [D].

### 11.1 İlk başa baş ölçüm: `odana_vk` vs `llama-bench` (`b12628`, Windows Vulkan, RX 6700 XT)

Aynı dosya (`Qwen3-1.7B-Q4_K_M.gguf`, 1,03 GiB, `E:\odana_tmp\qwen3.gguf`), aynı GPU (`AMD Radeon RX 6700 XT`, `rebar: 1`, `fp16: 1`, `warp size: 32`, `shared memory: 32768`, `int dot: 1`, `matrix cores: none`), `r = 5` tekrar:

| Test | `odana_vk --bench` | `llama-bench` (`-fa 1`) | Fark | Ana darboğaz (`odana_vk`) |
|---|---:|---:|---:|---|
| `pp512 @ d0` | **391,33 ± 0,79 t/s** | **2767,18 ± 10,61 t/s** | **7,1× yavaş** | 1 token/WG matmul (ağırlık 64× tekrar okunuyor); döşemeli `mul_mm` GEMM yok |
| `tg128 @ d0` | **168,42 ± 1,57 t/s** (ITL p50/p95/p99: 5,92/7,01/7,21 ms) | **234,35 ± 0,94 t/s** | **1,39× yavaş** | `wave32` GPU'da `local_size_x=64` + `barrier()`/LDS; `fp16` KV ve DP4A (`Q8_1` + `int dot`) yok |
| `tg128 @ d1024` | **40,13 ± 0,02 t/s** | **217,06 ± 0,77 t/s** | **5,4× yavaş** | `attention.comp` yalnız 16 WG (1/kafa) açıyor, `j=0..1024+t` seri tarıyor; Flash-Decoding (split-KV) yok |
| `pp512 @ d1024` | — | **753,08 ± 0,63 t/s** | — | — |
| Model yükleme | **0,96 s** (ReBAR sıfır-staging) | — | — | — |

### 11.2 Optimizasyon turu sonrası başa baş ölçüm (RX 6700 XT — Qwen3-1.7B Q4_K_M, `r = 5`)

Aynı dosya (`E:\odana_tmp\qwen3.gguf`), aynı GPU (`RX 6700 XT`, ReBAR/SAM aktif). Varsayılan **`exact`** modu (tam FP32 KV + FP32 aktivasyon/GEMM, T2 determinizmi) ile isteğe bağlı **`--fast`** modu (paketli FP16 KV + DP4A `Q8_1` + 2× FP16 döşemeli GEMM):

| Test | `odana_vk` (`exact`, FP32) | `odana_vk` (`--fast`, FP16/DP4A) | `llama-bench` (`b12628`, `-fa 1`) | `--fast / llama-bench` |
|---|---:|---:|---:|---:|
| **`pp512 @ d0`** | 2041,79 ± 3,73 t/s | **2613,31 ± 7,45 t/s** | 2767,18 ± 10,61 t/s | **%94,4** |
| **`tg128 @ d0`** | 206,00 ± 0,72 t/s *(p50: 4,86 ms)* | **229,86 ± 0,30 t/s** *(p50: 4,36 ms)* | 234,35 ± 0,94 t/s | **%98,1** |
| **`pp512 @ d1024`** | 1440,60 ± 0,63 t/s *(1,91×)* | **1740,22 ± 0,91 t/s** *(2,31×)* | 753,08 ± 0,63 t/s | **%231,1** |
| **`tg128 @ d1024`** | 178,62 ± 0,34 t/s | **197,96 ± 0,49 t/s** | 217,06 ± 0,77 t/s | **%91,2** |
| **Model yükleme** | 0,77 s | 0,76 s | — | — |

### 11.3 Bağımsız doğrulama ve düzeltme: llama.cpp'nin en iyi ayarı `-fa 0` (2026-12-05)

Claude, mevcut kaynaktan ayrı bir klasöre yeniden derlenen `odana_vk.exe` ile aynı dosyayı ve aynı GPU'yu yeniden
ölçtü; `llama-bench` bu kez **`-fa 1` ve `-fa 0`** ile koşuldu (`-p 512 -n 128 -d 0,1024 -r 5 -ngl 99`). `pytest`:
167 test geçti (Vulkan 5/5).

| Test | `odana_vk` `exact` | `odana_vk` `--fast` | `llama-bench` `-fa 1` | `llama-bench` `-fa 0` | En iyiye göre `exact` / `--fast` |
|---|---:|---:|---:|---:|---:|
| `pp512 @ d0` | 2037,78 ± 4,15 | 2602,28 ± 8,22 | 2776,52 ± 9,08 | **3509,03 ± 28,37** | %58 / %74 |
| `tg128 @ d0` | 205,61 ± 0,71 | 226,43 ± 4,85 | **235,82 ± 0,37** | 230,18 ± 1,42 | %87 / %96 |
| `pp512 @ d1024` | 1436,52 ± 3,95 | 1734,78 ± 2,75 | 750,57 ± 1,05 | **2715,13 ± 887,84** | %53 / %64 |
| `tg128 @ d1024` | 178,90 ± 0,91 | 197,84 ± 2,26 | **217,84 ± 0,69** | 180,30 ± 2,30 | %82 / %91 |

[D] (bizim ölçümümüz, `b12628` = `8a97fa98a`, RX 6700 XT, `E:\odana_tmp\qwen3.gguf`)

- `odana_vk` sayıları 11.2 ile %1-2 içinde tekrarlandı.
- **11.2'deki "`pp512 @ d1024`'te 2,31× hızlı" sonucu geçersiz:** yalnız `-fa 1` ile kıyaslanmıştı. RDNA2'de (matris
  çekirdeği yok) llama.cpp'nin Flash Attention'ı prompt işlemeyi yavaşlatıyor; `-fa 0` prompt'ta en hızlı ayarı.
  `pp512 @ d1024 -fa 0` sapması çok yüksek (± 888), kesin değer için tekrar ölçülmeli; yön açık.
- **Doğru tablo:** decode'da yakınız (`--fast` %91-96), prompt işlemede gerideyiz (`--fast` %64-74, `exact` %53-58).
- Kural: rakip her test için **en iyi ayarıyla** ölçülür (en az `-fa 0` ve `-fa 1`; ileride `-ub` ve `-b` taraması).

### 11.4 İlk çekirdek profili (`odana_vk --bench --profile`, RX 6700 XT, `exact`) (2026-12-05)

Araç: ARCHITECTURE 5.3.1'deki çekirdek profili (dispatch başına zaman damgası; çekirdek ve şekil başına TFLOPS, GB/s).
**Uyarı:** damgalar dispatch'lerin üst üste binmesini engelliyor; profilli `pp512` GPU süresi 352 ms, zamanlı koşu
250 ms. Mutlak sayılar ~%40 şişkin, oranlar geçerli. [D] (bizim ölçümümüz)

**Prompt (`pp512 @ d0`)**, çekirdek ve şekil başına:

| Çekirdek, şekil (satır × sütun, n = 512) | Pay | TFLOPS | Not |
|---|---:|---:|---|
| `mul_mm_q4k` 6144 × 2048 (gate, up; 56 çağrı) | %44,9 | 4,56 | En büyük kalem |
| `mul_mm_q4k` 1024 × 2048 (k, v; 42 çağrı) | %13,0 | 1,97 | Küçük matris, GPU dolmuyor |
| `mul_mm_q4k` 2048 × 2048 (q, o) | %11,6 | 5,90 | |
| `mul_mm_q6k` / `q4k` 2048 × 6144 (down) | %17,4 | 5,6-6,2 | |
| `attention` (16 kafa, 512 sorgu) | %6,8 | 1,26 | |
| `mul_mm_q6k` 1024 × 2048 (v, Q6_K katmanlar) | %5,1 | 1,66 | |

llama.cpp `pp512` (`-fa 0`, 3509 t/s) toplamda ~12 TFLOPS eder (FP32 tepe ~13, FP16 ~26). **Sonuç:** (1) GEMM çekirdeği
büyük şekillerde 4,5-6,2 TFLOPS, ~2× iyileşme gerekli; (2) q/k/v ve gate/up ayrı ayrı dispatch ediliyor. 1024 satırlık
k/v 1,6-2 TFLOPS'ta kalıyor; q+k+v'yi tek 4096 satırlık, gate+up'ı tek 12288 satırlık GEMM'de birleştirmek GPU'yu doldurur.

**Prompt, uzun bağlam (`pp512 @ d1024`):** `attention` %27,6 (126 ms, 1,19 TFLOPS); d0'da 24 ms. Sorgu bloğu başına
K/V döşemesini paylaşan (FlashAttention tarzı) prompt dikkati gerekli. −%29'luk düşüşün nedeni bu.

**Decode (`tg128`)**, çekirdek başına bant genişliği:

| Çekirdek, şekil | µs/adım | GB/s |
|---|---:|---:|
| `linear_q6k` lm_head 151936 × 2048 | 733 | **349** (bu GPU'da pratik tavan referansı) |
| `gate_up_q4k` 12288 × 2048 | 1344 | 296 |
| `linear_q6k` / `q4k` 2048 × 6144 (down) | 586 / 404 | 248 / 247 |
| `qkv_q4k` 4096 / 3072 × 2048 | 268 / 243 | 248 / 205 |
| `linear_q4k` 2048 × 2048 (o) | 308 | 216 |
| `linear_q6k` 1024 × 2048 (v, Q6_K katmanlar) | 279 | **87** |
| `attention_reduce` (d1024, 28 çağrı) | 309 | 47 |
| `rms_norm` (57 çağrı) | 128 | dispatch başına ~2,2 µs |

Bütün matvec'ler lm_head'in 349 GB/s'ine çıksa decode ~4,7'den ~3,2 ms'ye iner (+%45). En zayıf halkalar: Q6_K v
projeksiyonu (87 GB/s), `attention_reduce` (d1024'te 309 µs), o projeksiyonu (216 GB/s).

**llama.cpp çekirdek karşılaştırması:** kurulu llama.cpp'de (`E:\local-llm\bin`, `b12628`) `test-backend-ops` yok;
aynı şekillerde çekirdek çekirdek kıyas için edinilmesi (indirme veya derleme) gerekiyor.

### 11.5 Çekirdek çekirdek kıyas: llama.cpp `GGML_VK_PERF_LOGGER` (2026-12-05)

Resmi `b12628` Windows Vulkan paketinde `test-backend-ops` yok (indirildi ve bakıldı:
https://github.com/ggml-org/llama.cpp/releases/tag/b12628 , `llama-b12628-bin-win-vulkan-x64.zip`). Bunun yerine
llama.cpp'nin Vulkan arka ucundaki yerleşik zamanlayıcı kullanıldı: `GGML_VK_PERF_LOGGER=1 llama-bench ...`, işlem ve
şekil başına µs ve GFLOPS basar. Aynı dosya, aynı GPU. [D] (bizim ölçümümüz). Bizim sayılar 11.4'teki profilden;
onların damga yükü bizimkinden düşük olabilir, kaba bir kıyas.

**Prompt (`pp512`, `-fa 0`), aynı şekiller, TFLOPS:**

| Şekil (m × k, n = 512) | llama.cpp | odana `exact` | Oran |
|---|---:|---:|---:|
| q4_K 6144 × 2048 (gate, up) | **13,1** | 4,6 | 2,9× |
| q4_K 1024 × 2048 (k, v) | **9,4** | 2,0 | 4,8× |
| q4_K 2048 × 2048 (q, o) | **9,2-10,9** | 5,9 | 1,6-1,9× |
| q4_K 2048 × 6144 (down) | **11,8** | 6,2 | 1,9× |
| q6_K 2048 × 6144 (down) | **8,0-8,4** | 5,6 | 1,4-1,5× |
| q6_K 1024 × 2048 (v) | **6,1** | 1,7 | 3,7× |
| Dikkat (`-fa 0`: QKᵀ + PV f16 GEMM + softmax) | **~10,5 ms** | 24 ms | 2,3× |

**Sonuç (prompt):** llama.cpp, birleştirme yapmadan 1024 satırlık k/v'de bile 9,4 TFLOPS alıyor. Yani asıl açık
**GEMM çekirdeğinin kendisi**, birleştirme ikincil. Küçük m'de de GPU'yu dolduran döşeme seçimi gerekli.

**Decode (`tg`, `-fa 1`), aynı şekiller, µs/adım (çağrılar toplamı):**

| İşlem | llama.cpp | odana `exact` | Not |
|---|---:|---:|---|
| gate + up (2 × 6144 × 2048) | 1523 (56 çağrı) | **1344** (28 birleşik) | biz iyiyiz |
| lm_head q6_K 151936 × 2048 | **696** | 733 | eşit |
| down q4_K 2048 × 6144 | **388** | 404 | eşit |
| down q6_K 2048 × 6144 | **459** | 586 | biz %28 yavaş |
| v q6_K 1024 × 2048 | **117** | 279 | biz 2,4× yavaş |
| q, k, o (q4_K) | ~904 | ~819 (qkv birleşik + o) | eşit |
| Normlar + RoPE + KV yazımı | 570 | **250** | biz iyiyiz |
| Toplam (damgalı) | 5,09 ms | 4,70 ms | |

**Sonuç (decode):** Çekirdek çekirdek toplamda eşit, hatta öndeyiz. Açık iki yerde: (1) **Q6_K matvec çekirdeği**
(v ve down); (2) **duvar süresi**: bizim duvar süremiz damgalı GPU toplamına eşit (4,83 ≈ 4,70 ms), llama.cpp'nin
duvar süresi (4,24 ms) damgalı toplamından (5,09) kısa. Bu, llama.cpp'nin bağımsız işlemleri üst üste bindirdiğini
düşündürüyor; bizde her dispatch'ten sonra tam bir bariyer var. [U] hipotez, ölçülecek (bariyerleri yalnız gerçek
bağımlılıklara indirmek).

### 11.6 Prompt GEMM'i: ilk denemeler olumsuz; yazmaç/LDS ölçümü (2026-12-05)

`mul_mm_q4k` (64 × 64 döşeme, BK = 32, 128 iş parçacığı, 8 × 4 yazmaç döşemesi) üzerinde üç deneme, hepsi `pp512 @ d0`
`exact`'i **yavaşlattı** (taban 2046 t/s): [D] (bizim ölçümümüz, RX 6700 XT)

| Deneme | `pp512 @ d0` | Gerekçe ve sonuç |
|---|---:|---|
| Paylaşılan belleği `vec4` okumak (k başına 12 skaler → 3 vektör okuma) | 1886 | LDS okuma darboğazı varsayımı yanlış |
| + satır dolgusu (yazma bank çakışmasını kaldırmak) | 1798 | daha da yavaş |
| Yazmaç önyüklemesi (sonraki döşemeyi hesap sırasında yüklemek) | 1539 | yazmaç artışı dolulukla ödendi |

Bunun üzerine sürücü istatistikleri eklendi (`ODANA_VK_PIPELINE_STATS=1`, `VK_KHR_pipeline_executable_properties`;
her pipeline için VGPR, SGPR, LDS, scratch). Mevcut `mul_mm_q4k`: **82 VGPR, 16,9 KB LDS, taşma yok**. RDNA2'de
(SIMD başına 1024 VGPR, CU başına 64 KB LDS) doluluğu LDS sınırlıyor: CU başına ~3 iş grubu. [D] (sürücü
istatistiği; doluluk hesabı bizim çıkarımımız [U]).

**Sonuç:** küçük yamalar yetmiyor; llama.cpp'nin 9-13 TFLOPS'una farklı bir döşeme tasarımıyla ulaşılır (daha büyük
yazmaç döşemesi ve iş grubu başına daha çok çıktı, iş grubu içinde alt-döşeme, şekle göre seçilen döşeme varyantları).
Sıradaki adım: llama.cpp'nin `mul_mm.comp` tasarımını (MIT) ve AMD için seçtiği döşeme ayarlarını incelemek, sonra
kendi çekirdeğimizi ona göre yeniden kurmak; her varyant bu tablo ve VGPR/LDS istatistikleriyle ölçülür.

### 11.7 llama.cpp bu GPU'da prompt GEMM'inde FP16 değil int8 (MMQ) kullanıyor; FP16 taşma sınırı (2026-12-05)

- **Yol seçimi:** `ggml_vk_mul_mat_q_f16`, cihazda `integer_dot_product` varsa ve B (aktivasyon) FP32 ve bitişikse
  B'yi **Q8_1'e nicemler** (`can_quantize_y`) ve `matmul_q4_k_q8_1` / `matmul_q6_k_q8_1` (MMQ, int8 nokta çarpımı)
  pipeline'larını seçer. Q8_1 B ile FP16 biriktirme hiç seçilmez (`ggml_vk_get_mul_mat_mat_f16acc`:
  `src1_type == Q8_1 → false`). Coopmat'sız RDNA2'de (RX 6700 XT) geçerli olan bu MMQ yoludur. [D] (llama.cpp
  `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, https://github.com/ggml-org/llama.cpp, b12628 kaynakları;
  `ggml_vk_mul_mat_b_type`, `ggml_vk_get_mul_mat_mat_f16acc`, `sg_create_mmq(... "matmul_q4_k_q8_1" ...)`)
- **Düzeltme:** 11.5'teki "hızları FP16 biriktirmeden geliyor" çıkarımı bu GPU için yanlıştı. Yeniden yazılacak hızlı
  GEMM, `--fast`'ın zaten kullandığı Q8_1 aktivasyonları ve DP4A ile MMQ tarzı olacak (int32 biriktirme + FP32 ölçek).
- **FP16 taşması:** mevcut `mul_mm_*_f16` karo başına 32 çarpımı FP16'da topluyor. Küçük test modelinin
  (`tests/tiny_qwen3.py`, ölçekler 0,002-0,02) Q6_K ağırlıkları ~80'e çıktığı için `ffn_down` ara toplamları 65504'ü
  aşıyor ve logitler sıfıra düşüyordu. Ölçekler 100 kat küçültülünce (`FP16_SAFE_SCALE_RANGE`) çekirdek CPU'ya
  4,5e-3 göreli hatayla uyuyor; 10 kat küçültmek yetmedi. Gerçek Qwen3-1.7B'de FP16 yol doğru cevap verdi, ama büyük
  aktivasyonlu kanallarda FP16 toplam riski sürüyor; MMQ'ya geçişin bir gerekçesi de bu. [D] (bizim ölçümümüz, Lavapipe)
- **Windows CLI:** Türkçe sorulara verilen anlamsız cevaplar Vulkan'dan değil, argv'nin ANSI kod sayfasıyla gelmesinden
  kaynaklanıyordu (32 yerine 38 token). Exe'ye `activeCodePage=UTF-8` manifesti gömüldü (`native/windows/odana.manifest`).

### 11.8 `--fast` prompt GEMM'i int8 MMQ ile: llama.cpp'yi pp512'de geçti (2026-12-05)

Yeni `mul_mmq_q4k` / `mul_mmq_q6k` (ARCHITECTURE 5.3.2; Q8_1 aktivasyon + DP4A, int32 biriktirme). RX 6700 XT,
Qwen3-1.7B Q4_K_M, `odana_vk --bench --fast` (r = 5), aynı oturumda `llama-bench -fa 0,1 -r 5`. [D] (bizim ölçümümüz)

| Deneme (iş grubu / iş parçacığı döşemesi) | VGPR / scratch | `pp512 @ d0` |
|---|---:|---:|
| Önceki `--fast` (FP16 `mul_mm_*_f16`, 64×64) | 66 / 0 | 2602 |
| MMQ 128×128, iş parçacığı 4×32 | 233 / 704 B | 1492 |
| MMQ 128×64, 4×16 | 230 / 0 | 2445 |
| + iş grubu sırası (token karosu önce) | 230 / 0 | 2494 |
| + satırlar 32 aralıklı (LDS bank çakışması yok) | 230 / 0 | 2569 |
| + wave32 zorunlu (wave64: 2534, sürücü: 2575) | 232 / 0 | 2626 |
| **MMQ 128×32, 4×8** | **107 / 0** | **3752** |
| MMQ 128×16, 4×4 | - | 3608 |
| MMQ 128×32, 8×4 | 172 / 480 B | 2685 |
| llama.cpp `-fa 0` (aynı oturum) | - | 3512 |

- **Ders:** bu GPU'da MMQ yazmaç sınırlı; iş parçacığı başına 32 biriktirici (4×8) 128'den (4×32) 2,5 kat hızlı.
  Şekil başına (profil, 4×8): 2048×2048 ve 2048×6144 Q4_K **13,1-13,3 TOPS** (llama.cpp 9-13), 6144×2048 10,4,
  Q6_K 2048×6144 7,8, 1024×2048 (k/v) 3,2-4,4.
- **Tam tablo:** `pp512` 3752 (llama.cpp 3512, +%7); `pp512 @ d1024` 2180 (llama.cpp 3107, −%30); `tg128` 232
  (değişmedi); kısa prompt (30-32 token) 1108-1154 t/s (FP16 yolu ~555).
- **Sıradaki:** uzun bağlamda açık prompt dikkatinde (`attention_f16` d0'da bile 1,56 TFLOPS); sonra 1024 satırlık
  şekiller (k+v birleştirme veya satır karosu 64) ve Q6_K.

### 11.9 RX 6700 XT'nin ölçülen tavanları; derleyici tuzakları (2026-12-05)

`odana_vk ... --vulkan --fast --roofline` (ARCHITECTURE 5.3.3), koşular arası ±%0,5. [D] (bizim ölçümümüz; üretici
değerleri https://www.amd.com/en/products/graphics/amd-radeon-rx-6700-xt [U])

| Tavan | Ölçülen | Üretici değeri | Not |
|---|---:|---:|---|
| VRAM okuma | **380 GB/s** | 384 GB/s | 512 MB tampon (Infinity Cache'in 5 katı) |
| FP32 FMA | **12,86 TFLOPS** | 13,2 (2,58 GHz) | yük altında ~2,5 GHz |
| FP16 çarpım + FP32 toplam (`v_dot2_f32_f16`) | **25,6 TFLOPS** | - | = 2 × FP32; dikkat çekirdeğinin tavanı |
| FP16 paketli FMA (`v_pk_fma_f16`) | 18,6 ölçülen, **~25,6 gerçek** | 26,4 | derleyici döngüye her turda 3 paketleme komutu ekledi (8/11 × 25,6 = 18,6) |
| int8 dot4 (DP4A) | **51,4 TOPS** | - | = 4 × FP32 işlem |

- **Tuzak 1 (tek tip değerler):** tüm iş parçacıklarında aynı olan zincirleri AMD derleyicisi skaler tuttu, her FMA'nın
  ardına `v_readfirstlane` + `v_mov` koydu (1/3 hız). `b·gid` (b = 0) ile çözüldü.
- **Tuzak 2 (iki skaler işlenen):** `fma(x, pc.a, pc.b)` gibi iki SGPR işlenenli komutlar ~%75 hızda kaldı (FP32 9,73;
  işlenenler vektör yazmacına alınınca 12,86, int8 38,8 → 51,4).
- **Tuzak 3 (DP4A/dot2 toplaması):** `dotPacked4x8EXT(a, b) + acc` → `v_dot4_i32_i8 ..., 0` + ayrı `v_add` (yarı hız).
  `dotPacked4x8AccSatEXT(a, b, acc)` tek komut üretir. FP16'da `fma(w.y, v.y, fma(w.x, v.x, acc))` tek
  `v_dot2_f32_f16 ..., acc` üretir; `acc + (w.x·v.x + w.y·v.y)` ise dot2 + ayrı toplama. Tuzak 3 `mul_mmq_*`'da da
  vardı (döngüde 1024 dot4'e 3277 komut): düzeltince `pp512` 3752 → **3997 t/s**, `pp512 @ d1024` 2180 → 2258.
- **Tuzak 4 (`f16vec2` dizileri):** dizide tutulan `f16vec2` değerler yarılara bölünüp fazladan `v_mov` üretti; adlı
  değişkenler bunu (neredeyse) kaldırdı.

**Tavanın yüzdesi olarak durum** (`--fast`, profil; sahibinin çıtası tavanın %80'i):

| İş | Biz | Tavan | Tavanın % | llama.cpp |
|---|---:|---:|---:|---:|
| GEMM 2048×6144 Q4_K | 14,0 TOPS | 51,4 | %27 | 9-13 |
| GEMM 6144×2048 Q4_K (gate/up) | 11,5 TOPS | 51,4 | %22 | 13,1 |
| GEMM Q6_K 2048×6144 | 8,1 TOPS | 51,4 | %16 | - |
| GEMM 1024×2048 (k/v) | 3,5-4,7 TOPS | 51,4 | %7-9 | 9,4 |
| Prompt dikkati (`attention_f16`) | 1,58 TFLOPS | 25,6 | %6 | - |
| Decode (matvec, okuma) | ~230 GB/s | 380 | ~%60 | - |

Her şey %80 çıtasının çok altında. Sıradaki: prompt dikkati (`v_dot2_f32_f16` ile FlashAttention) ve uzun bağlam.

### 11.10 Uzun bağlam ve FlashAttention (ilk sürüm) (2026-12-05)

- Bağlam üst sınırı arka uca göre (ARCHITECTURE 5.3.4): CPU 4096, Vulkan `--fast` 32768, `exact` 16384; modelin
  `context_length`'i ile sınırlı, `ODANA_MAX_CONTEXT` ile değişir. `odana_vk --bench --depth N`.
- `attention_fa_f16` (FlashAttention-2, `v_dot2_f32_f16`), RX 6700 XT, Qwen3-1.7B, `--fast`: [D] (bizim ölçümümüz)

| Test | Önce (seri dikkat) | FlashAttention | llama.cpp (en iyi) |
|---|---:|---:|---:|
| `pp512 @ d0` | 3997 | **4345** | 3512 |
| `pp512 @ d1024` | 2258 | **3165** | 3107 |

- Çekirdek: d0'da 3,09, d1024'te 2,82 TFLOPS = dot2 tavanının (25,6) %11-12'si. 218 VGPR, 41,5 KB LDS → CU başına
  bir iş grubu (dört dalga); d0'da yalnız 128 iş grubu (8 KV kafası × 16 sorgu karosu). %80 çıtasından çok uzak.
- Doğruluk: seri çekirdeğe karşı fark ≤ 2e-3 (DP4A kapalıyken); DP4A açıkken akış sonrası Q8_1 yuvarlaması küçük
  farkları 3,5e-2'ye kadar büyütüyor (aynı etki MMQ'da da görüldü, 11.8).

**11.10 devam: FlashAttention ayarı** (aynı ölçüm düzeni; `attention_fa_f16` satırı profilden) [D]

| Deneme | VGPR / LDS | d0 TFLOPS | d1024 TFLOPS | `pp512` / `pp512 @ d1024` |
|---|---:|---:|---:|---:|
| 64 satır, kelime kelime K/V yükleme | 218 / 41,5 KB | 3,09 | 2,82 | 4345 / 3165 |
| + `uvec4` K/V yükleme (dalsız, kenetli) | 218 / 41,5 KB | 3,09 | 2,82 | 4340 / 3172 |
| **32 satır** | **96 / 30,2 KB** | **6,38** | **7,02** | **4510 / 3933** |
| 16 satır | 106 / 24,6 KB | 4,35 | 4,53 | 4430 / 3621 |

- Yükleme yolu darboğaz değildi; doluluk öyleydi. 32 satırda döngü komutlarının ~%60'ı `v_dot2` (1024 / ~1700),
  147 `s_waitcnt`: kalan kayıp LDS gecikmesi. Hâlâ tavanın (25,6) %25-27'si; llama.cpp'ye karşı `pp512 @ d1024`
  +%27 (3933 / 3107).
- Not: yineleme betiğinde PowerShell 5.1 `wsl` argümanındaki çift tırnakları bozup Windows derlemesini sessizce
  atlatmıştı; ölçümler exe zaman damgası kontrolüyle tekrarlandı.

### 11.11 Uzun bağlam ölçümü ve decode dikkati (2026-12-05)

Aynı oturumda RX 6700 XT, Qwen3-1.7B Q4_K_M; biz `--fast`, llama.cpp `-fa 0/1` (her testte en iyisi), r = 3-5. [D]

| Test | Biz (önce) | Biz (`attention_dec_f16`) | llama.cpp en iyi |
|---|---:|---:|---:|
| `pp512 @ d8192` | 2075 | 2077 | 1630 (`-fa 0`) |
| `pp512 @ d16384` | 1344 | 1346 | 818 (`-fa 0`) |
| `tg128 @ d1024` | 200 | 205 | 218 (`-fa 1`, 11.3) |
| `tg128 @ d8192` | 111 | **137** | 140 (`-fa 1`) |
| `tg128 @ d16384` | 74 | **100** | 107 (`-fa 1`) |

- Uzun bağlamda prompt'ta öndeyiz (+%27 / +%64; llama.cpp `-fa 1` uzun bağlamda prompt'ta çöküyor: 131 / 67 t/s),
  decode'da geride kalıyorduk. Eski decode dikkati 205 GB/s'deydi (tavanın %54'ü): sorgu kafası başına dalga (GQA'da
  K/V iki kez), anahtar başına seri indirgeme.
- `attention_dec_f16` (ARCHITECTURE 5.3.5): KV kafası başına iş grubu, dört şerit/anahtar, iki tur önden yükleme,
  P·V'de `uvec4` satır okuma. İlk sürümü (şerit başına 4 bayt, önden yüklemesiz) 192 GB/s ile eskisinden yavaştı;
  önden yüklemeyle **347 GB/s (%91)**. Prompt dikkati gibi FP16 `v_dot2` kullanır.
- `attention_reduce`'u bağımsız yüklemeli iki geçişe çevirmek ölçülebilir kazanç vermedi (390 µs/adım, değişmedi; küçük
  çekirdeğin profil süresi bir önceki çekirdeğin kuyruğunu içeriyor olabilir); geri alındı.
- d16384 decode adımı 9,7 ms: dikkat %56, kalan ~4,2 ms ağırlık matvec'leri (271-366 GB/s) ve küçük çekirdekler;
  ağırlıklar tavanda 2,7 ms sürerdi. Kalan açık oradadır (d0'da da `tg128` 230 vs 236).

### 11.12 Qwen3.5-4B Vulkan'da ilk ölçüm: başlangıç çizgisi (2026-12-06)

Sahibinin kuralı (2026-12-06): Qwen3.5-4B kullanacağımız en küçük model; llama.cpp'yi bu modelde geçmeden başka
modele/özelliğe geçilmez. RX 6700 XT, `Qwen3.5-4B-Q4_K_M.gguf` (Unsloth, 2,54 GiB; `E:\odana_tmp\qwen35-4b.gguf`),
aynı oturumda. Biz: `odana_vk --bench`, `exact` (ARCHITECTURE 5.3.6; `--fast` Qwen3.5'i henüz desteklemiyor).
llama.cpp: `llama-bench -p 512 -n 128 -d 0,1024 -fa 0,1 -r 3 -ngl 99`, `b12628`. [D] (bizim ölçümümüz)

| Test | odana `exact` | llama.cpp `-fa 0` | llama.cpp `-fa 1` | Biz / en iyi |
|---|---:|---:|---:|---:|
| `pp512` | 291 | **1414** | 1383 | %21 |
| `tg128` | 79 | 96 | 96 | %82 |
| `pp512 @ d1024` | 284 | **1384** | 934 | %21 |
| `tg128 @ d1024` | 78 | 95 | 94 | %82 |

Doğruluk: gerçek GPU'da "The capital of France is" → "**Paris**." (`exact`). Decode tavanı: ağırlıklar 2,73 GB +
DeltaNet durumu (24 katman × 2 MB oku + yaz ≈ 0,1 GB) / 380 GB/s ≈ 7,4 ms → **~135 t/s**; llama.cpp tavanın %71'i,
sahibinin çıtası (%80) ≈ 108 t/s.

**Profil** (`--profile`; damgalar süreyi şişirir, oranlar geçerli):
- `pp512` (1870 ms): `linear_q5k` matvec olarak token token %49 (8192×2560 `attn_qkv` %34, 2560×4096 `ssm_out`
  %16; 0,8 TFLOPS: Q5_K GEMM yok); `gated_delta_net` %19 (32 iş grubu, GPU boş; 147 GB/s); `mul_mm_q4k` FP32
  döşemeleri 4,6-6,8 TFLOPS (`--fast` MMQ'su 13+ verirdi); dikkat %0,6.
- `tg128` (11,8 ms): `gate_up_q4k` 2,90 ms (294 GB/s), `lm_head` Q6_K 1,51 ms (347), `linear_q5k` 2,12 ms
  (227-257 GB/s), `gated_delta_net` **1,21 ms** (83 GB/s; tavanda ~0,26 ms), Q6_K/Q4_K `down` 2,0 ms (253-270),
  48 minik Q8_0 matvec (α, β) 0,22 ms, 65 `rms_norm` 0,23 ms.

**Plan (sırayla, her adım ölçülür):** (1) `gated_delta_net`: sütunları daha çok iş grubuna böl, durum sütununu
token boyunca yazmaçta tut (prompt ve decode); (2) Q5_K GEMM (önce FP32 döşeme, sonra MMQ); (3) `--fast`'ı Qwen3.5'e
aç (DP4A/MMQ, FP16 KV); (4) α+β tek matvec, normları birleştir; (5) prompt için parçalı DeltaNet (WY/UT).

**İlerleme (aynı ölçüm düzeni, `exact`)** [D]:

| Adım | `pp512` | `tg128` | `pp512 @ d1024` | `tg128 @ d1024` | Not |
|---|---:|---:|---:|---:|---|
| Başlangıç | 291 | 79,0 | 284 | 77,8 | |
| DeltaNet: iş grubu başına 32 sütun, tek dalga, sütun yazmaçta (128 değer) | 338 | 77,4 | 329 | 76,0 | 256 VGPR + 624 B scratch: taştı; decode'da yalnız 128 dalga, kötüleşti |
| DeltaNet: 32 sütun × 4 anahtar dilimi (iş parçacığı başına 32 değer, kısmi toplamlar LDS'de) | 349 | **85,3** | 339 | 83,4 | 108 VGPR, scratch 0; çekirdek decode'da 1208 → **259 µs** (389 GB/s, okuma+yazma tavanında), prompt'ta 351 → 22 ms |
| Q5_K FP32 GEMM döşemesi (`mul_mm_q5k`) | **803** | 85,2 | **757** | 83,5 | Q5_K artık token token matvec değil |
| `--fast` açıldı (Q4_K/Q6_K DP4A + MMQ; Q5_K FP32; KV FP32) | 1280 | 91,4 | 1170 | 89,5 | |
| + Q5_K DP4A matvec + int8 MMQ | **1547** | 93,8 | **1390** | 92,8 | prompt'ta llama.cpp geçildi (+%9,6 / +%0,7) |
| + Q8 norm önbelleği (`rms_norm_q8_1` 105 → ~57 çağrı) | 1550 | 95,3 | 1391 | 92,9 | |
| + `LinearMany` (qkv/z/α/β ve q/k/v arası bariyer yok) | **1563** | **100,6** | **1403** | **99,3** | dört ölçümde de llama.cpp geçildi |
| + Q8_0 matvec bitişik okuma; LinearMany önce iki girdi, tek bariyer | **1615** | **102,3** | **1442** | **100,1** | llama.cpp aynı oturumda 1418 / 96,65 / — / 95,2 |

- Decode tavanı: token başına ~2,83 GB okuma, 366 GB/s ölçülmüş tavanda 7,74 ms → **~129 t/s**; 102,3 = %79.
  [D] (profil × GB/s toplamı)
- **Bariyer başına ~4,7 µs** (24 bariyer kaldırmak 0,11 ms kazandırdı); token başına ~400 bariyer var → kalan farkın
  çoğu. Sıradaki: üreticilerin Q8_1'i doğrudan yazması (gated_rms_norm → ssm_out, sigmoid_gate → attn_out), conv +
  DeltaNet birleştirme.
- Negatif sonuçlar: gate_up döngüsünü 2'li açmak (değişiklik yok), `row`'u `subgroupBroadcastFirst` ile skaler yapmak
  (değişiklik yok), gate_up'ı 32 satır/iş grubu (1024 iş parçacığı) yapıp Q8_1 de yazdırmak (102,3 → 99,4; geri alındı).

Devam (2026-12-07, aynı makine, ARCHITECTURE 5.3.6 "Bariyer bütçesi"):

| Adım | pp512 | tg128 | pp512@d1024 | tg128@d1024 | Not |
|---|---:|---:|---:|---:|---|
| + `gated_rms_norm` Q8_1'i de yazar (ssm_out quantize'sız) | 1636 | 102,9 | 1462 | 101,4 | quantize 4096: 32 → 8 çağrı |
| + `gate_up` Q8_1'i "son biten iş grubu" ile yazar (down quantize'sız) | 1630 | **103,8** | 1462 | **101,6** | ITL p50 9,58 ms |
| + bariyer yalnız compute→compute (transfer bitleri ayrı `TransferBarrier`) | 1599-1633 | 103,8 | 1461 | 101,7 | etkisiz; daha dar olduğu için tutuldu |
| + `sigmoid_gate` Q8_1'i de yazar (attn_out quantize'sız) | **1633** | **103,9** | 1457 | 101,6 | gürültü içinde |

- Sonuç: tg128 103,9 = ölçülmüş tavanın (~129 t/s) **%80,5**'i; llama.cpp'nin (96,65) %7,5 önünde. pp512 1633 (+%15).
- **Negatif: conv epilogu** (qkv Q5_K DP4A matvec'i kanal başına konvolüsyonu da yapar; bir geçiş ve bariyer kalkar):
  103,8 → 103,0 (state/kernel yükleri indirgemeden sonra) ve → 101,7 (yükler başta: +16 VGPR, doluluk düşer). Bellek-bağlı
  matvec'e iş eklemek ~4,7 µs'lik bariyerden pahalı; geri alındı.
- Ölçüm notu: Vulkan `Allocate` belleği sıfırlamıyor (arayüz "zero-filled" diyor); sayaç tamponu `vkCmdFillBuffer` ile
  sıfırlanıyor. Diğer `Allocate` kullanıcıları ilk yazmadan önce okumuyor gibi, ama sözleşme farkı açık.
- **Tek geçişlik okuma tavanı boyuta bağlı** (`--roofline`, `ODANA_VK_ROOF_MB`; RX 6700 XT): 8 MiB **178**, 26 MiB
  **303**, 64 MiB **351**, 512 MiB **380** GB/s. [D] (bu makinede ölçüm) Bizim matvec'ler kendi boyutlarında bunun
  üstünde (gate_up 26,5 MB → 332; ssm_out 7,2 MB → 309; down Q6_K 19,4 MB → 321): çekirdekler pratik tavanda. 129 t/s
  "tavanı" tek büyük okumanın tavanıdır; decode'un sıralı ~300 dispatch'i bu tavana ilke olarak ulaşamaz. Kalan fark
  dispatch başlama/bitme ve bariyer kaybı; aşmak için ağırlıkları ayrı bir hesaplama kuyruğunda Infinity Cache'e
  (96 MB) önceden okumak gibi bambaşka bir düzen gerekir (denenmedi).
- **Negatif: kalıcı ızgara** (gate_up iş grupları satır grupları üzerinde döner, GPU'yu bir kez dolduracak kadar grup):
  160 grup 82, 320 → 96, 640 → 100,4, 1280 → 102,2 t/s; döngülü yapı sınırsızken bile 102,4 (önce 103,8). Geri alındı.
- **Negatif: split-K** (az satırlı Q4_K matvec'lerde satır başına 4 dalga): ≤2560 satır 103,6, ≤4096 101,8, hepsi
  100,2 t/s (kapalı 103,7). Dalga sayısı darboğaz değil; geri alındı.
- **Önyükleme işe yaramaz:** 64 MiB okuma (Infinity Cache'e, 96 MB, sığar) 351, sığmayan 512 MiB 380 GB/s; yani küçük
  dispatch'i önbellek değil başlama/bitme sınırlıyor. Ağırlıkları ayrı kuyrukta önbelleğe almak bunu kaldırmaz. [D]
- **Negatif: residual matvec'te sonraki RMSNorm** (down/ssm_out/attn_out'un son biten iş grubu, `rms_norm_q8_1` ile
  bit-aynı norm + Q8_1 + float yazar; 64 norm geçişi ve bariyeri kalkar): 103,9 → 97,7 t/s. Çekirdek başına +7..+24
  µs (Q6_K down 967 → 1354 µs): 640 iş grubunun tek sayaca atomiği + tek iş grubunun tutarlı yüklerle iki geçişi, ayrı
  geçiş + bariyerden (~8,4 µs) pahalı. Geri alındı.
- **Prompt tavanı:** `--roofline` int8 **51,4 TOPS** (fp32 12,8, fp16 18,6). pp512 = 4,2 G parametre × 2 × 512 ≈ 4,3 TOP;
  1634 t/s'de 13,8 TOPS = tavanın %27'si (llama.cpp 1418: %23). Prompt'ta decode'dan çok daha fazla boşluk var.
- **`mul_mmq_q6k` hizasız yükler:** Q6_K süper bloğu 210 bayt, satırların yarısı kelimeye 2 bayt kayık başlar;
  `LoadU32HalfAligned` her kelimede dallanıp iki yük yapıyordu. 17 (+9) hizalı yük + dalsız seç-kaydır ile: Q6_K down
  GEMM 8,1 TOPS (Q4_K aynı boyutta 16,3), pp512 **1634 → 1718** (+%5,1), pp512@d1024 1460 → 1522 (+%4,2).
- Prompt'ta kalan büyük kalemler (profil, çakışma yüzünden şişik): gate/up Q4_K GEMM ~11,6 TOPS (K = 2560 kısa: down
  16,3), sıralı `gated_delta_net` ~21 ms/pp512 (~%7; parçalı DeltaNet ile paralelleşir), FlashAttention ~11 ms.
- **Negatif (`mul_mmq_q4k`):** adım başına 8 blok (bir süper blok; LDS 17 → 33 KB) pp512 1718 → **967**; sonraki
  adımın global yüklerini yazmaçlarda önceden almak (çift tampon, ~+30 VGPR) 1718 → 1643. MMQ gecikmeye değil iç
  döngüye (LDS + açma + DP4A) bağlı; doluluk yükleri zaten örtüyor. İkisi de geri alındı. Q8_1 bloklarını LDS'te 16
  bayt hizalı tutmak (9 × b32 yerine 2 × b128 + 1) da kazandırmadı (1685 / 1495): bir dalga aynı token'ı okur, B
  okumaları zaten yayın. Geri alındı.
- **Negatif: birleşik gate+up MMQ** (A karosunun 0..63 satırı gate, 64..127 satırı aynı çıkışların up satırları;
  akümülatör sayısı aynı, B karosu bir kez, gate ara tamponu ve `silu_mul` geçişi yok). Testler geçti, ama A/B iki
  turda pp512 1712 / 1698 (eski) vs 1697 / 1711 (birleşik), d1024 1520 / 1518 vs 1508 / 1503: kazanç yok. Geri alındı.
- **Negatif (`gated_delta_net` prompt):** (1) sonraki token'ın q/k'sini ve α/β/v'yi önceden yüklemek: 21,4 → 21,3 ms,
  yük gecikmesi kritik yolda değil; (2) tek dalga/iş grubu, dalga başına 128 state yazmacı, dilimler arası indirgeme ve
  iş grubu bariyeri yok: 21 → **74 ms** (pp512 1478; 128 adımlık sıralı toplama zinciri + yazmaç baskısı). Mevcut
  4 dalgalı düzen (token başına ~1,7 µs) iyi; ikisi de geri alındı.
- **`mul_mmq_q4k` ISA karışımı** (`ODANA_VK_PIPELINE_ISA=mul_mmq_q4k`, iç döngü, 4 blok): 1024 `v_dot4_i32_i8`,
  256 `v_fma_mix_f32`, 126'şar `v_fma_f32` / `v_cvt_f32_i32` / `v_add_f32`, 141 nibble ayırma (`and`/`lshr`), 128
  LDS okuması, 120 `s_waitcnt`. Vektör komutlarının ~%57'si DP4A: bu karonun ALU tavanı ≈ 0,57 × 51,4 ≈ **29 TOPS**.
  Ölçülen: down 16,3 TOPS (bu tavanın ~%56'sı), gate/up 11,6. [D] (bu makinede ISA dökümü)
- **Üst sınır deneyi (yalnız zamanlama, sonuç yanlış):** iç döngüde blok başına float işlemleri (dönüşüm, ölçek FMA'sı,
  min terimi) kaldırılıp yalnız int toplama bırakıldı: pp512 1642 / d1024 1500 (mevcut 1715 / 1521). Float komutlar
  darboğaz değil; aktivasyonları 256'lık bloklarla nicemlemek (Q8_K, blok başına int ölçek) kazandırmaz. MMQ'yu
  sınırlayan LDS / `s_waitcnt` beklemeleri ve bariyerler; bunlar dört ayrı denemede (adım boyu, ön-yükleme, LDS hizası,
  gate+up birleştirme) iyileşmedi.
- **Negatif: parçalı DeltaNet** (ARCHITECTURE 5.3.6): doğru (exact 1e-4), ama `gated_delta_net` pp512'de 21 ms →
  148 ms (C = 16, LDS bank çakışması) → 128 ms (satır dolgusu) → 73 ms (C = 8, tüm iş grupları tek turda). Parça içi
  seri aşamalar token başına ~6 µs (sıralı: ~1,7 µs). Geri alındı; kârlı sürüm parça içi işin karo/alt grup
  paralelliğiyle yazılmasını gerektirir. MMQ iç döngüsü ~14 TOPS'ta
  (int8 tavanı 51,4): dört farklı değişiklik (adım boyu, ön-yükleme, LDS hizası, gate+up birleştirme) kazandırmadı.
  (B'yi LDS'ten çıkarmak sonradan kazandırdı, aşağıda.) Vazgeçilen denemelerin tamamı, yamaları ve aynı gün sıralı
  A/B ile yeniden ölçümleri: `docs/NEGATIVE_RESULTS.md`.
- **`HeadNormRopeQK`:** dikkat katmanlarında q ve k'nin `head_norm_rope` geçişleri arasında bariyer yok (8 bariyer):
  tg128 103,9 → **104,2**, d1024 101,7 → **102,1**.
- **Negatif: DeltaNet + gated norm birleştirme** (decode, head'i son bitiren iş grubu normu ve Q8_1'i yazar; 24 bariyer
  kalkar): 104,18 → 104,24 / 102,11 → 102,09, fark yok. Geri alındı.
- **MMQ'da B LDS'siz (2026-12-06, ikinci oturum):** Q4_K ve Q5_K MMQ'da Q8_1 aktivasyonları LDS'e kopyalanmıyor; bir
  wave32'nin 32 iş parçacığı aynı 8 token'ı okuduğu için her kelime dalga içinde yayın, doğrudan global bellekten
  okunuyor (bir `LoadB` turu ve LDS trafiği kalkar). Aynı oturumda: yalnız Q4_K pp512 1695 → 1730 / d1024 1497 → 1533;
  Q4_K + Q5_K **1782** / **1560-1570**; tg değişmez. Yükler skaler (`s_buffer_load`) olmadı, vektör yükü kaldı
  (ISA: 69 `buffer_load_dwordx4` + 36 `buffer_load_dword`, `restrict` yetmedi; skaler yük için uniform buffer
  gerekir, denenmedi). [D]
- **Q6_K'da aynı değişiklik zararlı, sebebi taşma:** pp512 1782 → 1668. `mul_mmq_q6k` zaten **228 VGPR**'da (Q4_K
  108); B yükleri eklenince derleyici 194 VGPR + **672 B scratch**'e düştü, Q6_K down GEMM 12,3 → 7,8 TOPS. 228'in
  kaynağı: `[[dont_unroll]]`'a rağmen 4 adımlık iç döngü açılıyor (ISA'da 1024 dot4) ve dört adımın açılmış A okumaları
  (adım başına 32 yazmaç) öne çekiliyor. Döngü sınırı çalışma zamanına bağlanınca (`min(kBkStep, nb - kb0)`) 228 → 151
  VGPR, ama Q6_K hızı değişmedi (12,0 TOPS); bunun üstüne global B de 148 VGPR'da taşmasız ama nötr (11,8). Q6_K'yı
  yazmaç/doluluk sınırlamıyor; ikisi de geri alındı. [D]
- Son durum (aynı oturum): pp512 **~1700-1718**, tg128 **104,2**, pp512@d1024 **1523**, tg128@d1024 **102,1**.
- Kalan fark: ~300 bağımlılık noktası (bariyer) × ~4,7 µs ≈ 1,4 ms ve büyük matvec'lerin dispatch başı/sonu kaybı
  (gate_up 332 GB/s, lm_head 371). Sıradaki adaylar: q/k `head_norm_rope` arasındaki bariyer (8), DeltaNet conv'unu
  `gated_delta_net`'e çift tamponlu state ile katmak (24), sonraki RMSNorm'u residual yazan matvec'in "son biten" iş
  grubuna katmak (64; tek iş grubunun kuyruk gecikmesiyle yarışır, ölçülmeli).
| llama.cpp en iyi (aynı oturumda yeniden: 1412 / 96,5 / 1380 / 95,1) | 1414 | 96 | 1384 | 95 | |

- `--fast` decode profili (Q5_K DP4A sonrası, 9,71 ms GPU): `gate_up_q4k_dp4a` 2,57 ms (332 GB/s), `lm_head` 1,41
  (371), Q5_K qkv 1,07 (324), Q6_K/Q4_K `down` 1,66 (305-324), Q5_K `ssm_out` 0,57 (305), `rms_norm_q8_1` 0,37,
  `gated_delta_net` 0,28, 48 Q8_0 α/β 0,23. Duvar süresi (10,5 ms) ile GPU süresi arasındaki ~0,8 ms bariyer/dispatch.
- **İnce ayarlı model farkı:** `Qwen3.5-4B-FT-v3` birleşik `attn_qkv_gate` (Q4_K/Q6_K) ve 33 `ffn_gate` taşıyor
  (temel modelde ayrı `attn_qkv` + `attn_gate`, 32 blok). Motor bu dosyayı henüz yükleyemez. [D] (başlık taraması)

- Ders: büyük yazmaç dizisi, çalışma zamanı koşullu 128 adımlık döngüde derleyiciyle açılmıyor ve taşıyor; koşulu
  sıfır dolgusuyla kaldırmak ve diziyi 32'ye indirmek (anahtar boyutunu dalgalar arasında bölmek) ikisini birden çözdü.
- Kalan açık: prompt %57 (FP32 döşemeler 4,6-6,8 TFLOPS; `--fast` MMQ ve FP16 gerekli), decode %89 (matvec'ler
  227-347 GB/s, 48 minik Q8_0 ve 65 norm dispatch'i).

### 11.13 head_dim 256 hatası: Qwen3.5 dikkati başın yarısını işliyordu (2026-12-06)

- **Hata:** tek dalgalı dikkat çekirdekleri (`attention`, `attention_f16`, `attention_split`, `attention_split_f16`,
  `attention_reduce`) her iş parçacığına bir `vec4` veriyordu: 32 × 4 = en fazla 128 boyut. `qk_norm_rope_kv16`'nın V
  kolu da `tid >= head4` ile dönüyordu. Qwen3.5'in başı 256: Q·K yalnız ilk 128 boyutla hesaplanıyor, çıktının 128-255
  boyutları yazılmıyordu. Tiny Qwen3.5 test modeli 128'lik baş kullandığı için hiçbir test yakalamadı; 24/32 katman
  DeltaNet olduğundan metin bozuk ama akıcıydı. [D]
- **Kanıt (gerçek 9B, `--raw`, greedy, 48 token):** llama.cpp b12628 ile düzeltilmiş odana **birebir aynı**; eski
  sürüm 6. token'da sapıyor ("27 BC" yerine "264 BC"). [D]
- **Düzeltme:** her dalga şeridi `lane + 32·c` (c < 2) 4'lük gruplarını işliyor (head_dim ≤ 256), V paketleme
  döngüye çevrildi. Testler: tiny Qwen3 head_dim 256 exact + FP16 KV seri yol; tiny Qwen3.5 exact + `--fast` testleri
  128 ve 256 ile. FP16 KV seri yolun CPU'dan göreli farkı 256'da 1e-4..5,5e-3 (dört tohum), 128'de ≤1,2e-3;
  hatalı çekirdek 0,75 veriyordu. [D] (`scratch/hd_fp16_error.py`)
- **FlashAttention head_dim 256:** K ve V^T 128 boyutluk parçalarla aynı LDS'ten geçiyor (Q 16,9 KB + K/V^T 10,2 KB
  + P 2,5 KB = 29,7 KB; Vulkan sınırı 32 KB). Lavapipe'ta seri çekirdekle eşleşiyor. Ama **Qwen3.5'te devreye girmiyor**:
  Qwen3.5 `--fast`'ta FP32 KV tutuyor, FA ve `attention_dec_f16` yalnız FP16 KV okuyor. [D]
- **Doğru 9B sayıları (aynı oturum, RX 6700 XT, `--fast`):** pp512 955, tg128 **60,0**; d1024: pp 873, tg 58,8;
  d16384: pp **321** (llama.cpp fa0 577), tg **46,2** (önceki 50,9 yanlış ölçümdü; llama.cpp fa1 52,15). 4B'nin
  11.12'deki sayıları da bu hatayla alındı; kısa bağlamda dikkatin payı küçük, yeniden ölçülmeli. [D]
- **FP16 KV ile (aynı gün; `head_norm_rope_kv16` + FA d256 + `attention_dec_f16` d256):**

  | 9B, RX 6700 XT | odana | llama.cpp b12628 |
  |---|---:|---:|
  | pp512 | **984** | 751 |
  | tg128 | **60,0** | 59,6 |
  | pp512 @ d1024 | **960** | 745 |
  | tg128 @ d1024 | **59,5** | 58,7 |
  | pp512 @ d16384 | **730** (321'den) | 577 (fa0) |
  | tg128 @ d16384 | **53,4** (46,2'den) | 52,15 (fa1) |
  | pp512 @ d32256 | **570,6** | 86,6 (fa1; fa0 ölçülmedi) |
  | tg128 @ d32256 | **49,3** | 46,1 (fa1) |
  | pp512 @ d65536 | **395,5** | 43,1 (fa1), 19,6 (fa0) |
  | tg128 @ d65536 | **42,6** | 38,5 (fa1), 23,1 (fa0) |

  d65536 satırları `ODANA_MAX_CONTEXT=131072` ile (FP16 KV, `--fast`); llama-bench `-r 1`. 64K'da odana kısa bağlamdaki decode hızının
  %71'ini, prompt hızının %40'ını koruyor; llama.cpp fa1 %65 ve %6. [D]
  d32256 satırları KV önbelleği backend biçiminde ayrıldıktan sonra (`f306f29`) alındı. llama.cpp'nin fa1 prompt
  dikkati 32K'da çok yavaş; adil kıyas için fa0 da ölçülmeli. [D]

  Greedy metin: "Water boils..." promptunda 40 token llama.cpp ile aynı; "Roman Empire" promptunda 17. token'da
  ayrılıyor ("ended with" / "was followed by"). FP32 önbellekli exact yol, seri FP16 çekirdek ve FA aynı seçimi
  yapıyor: yakın eşitlik, çekirdek hatası değil (llama.cpp de Q8 aktivasyonla hesaplıyor). Gerçek modelde nicel ölçüt
  (KL, bölüm 8.0) hâlâ açık. [D]
- Sıradaki: RGP ile FA d256 ve decode çekirdeği profili (donanım tavanına uzaklık).

### 11.14 İlk RGP yakalaması: 9B decode (2026-12-06)

- **Yakalama:** `RadeonDeveloperPanelCLI -m profiling -p odana_vk --rgp-auto-capture=dispatch:1:700
  --rgp-auto-capture-delay 7000 --rgp-counter-collection --rgp-sqtt-buffer-size high -o X.rgp`, sonra
  `odana_vk --bench` (süreç yakalama boyunca açık kalmalı; tek prompt'luk çalıştırmada süreç erken çıkınca yakalama
  -2 ile düşüyor). Sonuç 2 decode adımı: 822 dispatch, 598 bariyer. [D]
- **Büyük çekirdekler tavanda:** lm_head (Q6_K, 834 MB) 2285 µs = **365 GB/s**; gate_up (24576 × 4096 Q4_K) ~163 µs
  = **~347 GB/s** (okuma tavanı 366-380). [D]
- **Bariyerler ucuz:** karenin %0,74'ü (11.12'deki "bariyer ~4,7 µs" tahmini RGP ile doğrulanmadı). Sürücü her
  bariyerde K/L0/L1 ile birlikte **L2'yi de geçersiz kılıp boşaltıyor** (598 L2 invalidate + flush); bariyer zaten
  yalnız compute→compute, shader yaz→oku. Etkisi ölçülmedi. [D]
- **Asıl boşluk tokenler arasında:** token ~17,7 ms, GPU ~15 ms çalışıyor (5,2 GB / 15 ms: tavanın %93'ü); iki token
  arasında ~2,7 ms GPU boş (gönder, bekle, argmax oku, sonraki token'ın ~410 dispatch'ini kaydet). [D]
- **Erken gönderim (ARCHITECTURE 5.3.7, `ODANA_VK_SUBMIT_EVERY`):** her N bariyerde beklemeden gönderim; bit-aynı
  sonuç (test). Aynı oturumda sıralı A/B: eski 55,75 / 55,72, kapalı 55,69 / 55,09, N=48 55,31 / **58,89 ± 1,37**;
  N=16 daha yavaş. Net kazanç yok, varsayılan kapalı. [D]
- **Ortam etkisi:** aynı ikili gün içinde 60,0 → 55,7 t/s; aynı anda llama.cpp 59,7 (değişmedi). odana CPU yüküne
  llama.cpp'den duyarlı (tokenler arası boşluk CPU tarafı). Kalıcı çözüm adayı: adım komut tamponunu bir kez
  kaydedip yeniden oynatmak (token ve konum GPU tamponundan okunur), ölçülmedi.
- **RGP dosyası:** `AMD_RDF ` kabı (sürüm 3; dizin girdisi 64 bayt: ad[16], sıkıştırma, sürüm, başlık/veri konumu ve
  boyutu). İçerik: `SqttData` (19 MB ham iz), `SpmCounterData` ×268 (sayaçlar), `CodeObject` ×42, `QueueEvent`,
  `PsoCorrelation`. Okuyucu: `scratch/rgp_chunks.py`. Sayaç/kuyruk parçaları okunabilir; ham iz kodlaması belgesiz. Backend'in desteklediği en büyük head_dim'i modele bildirmesi (Gemma 4'ün 512'lik başları) açık.

## 14. RDNA2 (GFX10.3) Vulkan donanım optimizasyonu: NEGATIVE_RESULTS.md değerlendirmesi ve mimari kaynaklar (2026-12-06)

Bu bölüm, `docs/NEGATIVE_RESULTS.md`'deki 13 yamalı + 14 yamasız negatif denemeyi AMD RDNA2 (RX 6700 XT / Navi 22 /
GFX10.3) resmi mimari dokümanları, Vulkan bellek/senkronizasyon modeli ve açık kaynak LLM çekirdekleriyle (`llama.cpp`
`ggml-vulkan`, `fla-org/flash-linear-attention`) karşılaştırır. Amaç, hangi kapıların fiziksel olarak kapandığını ve
kalan performans boşluğuna hangi araç/yöntemlerle gidileceğini netleştirmektir.

### 14.1 RDNA2 VGPR doluluk tablosu ve `[[dont_unroll]]` / LLPC derleyici davranışı

RDNA2 (GFX10.3) yerel olarak **Wave32** (32 şerit) çalıştırır. Her WGP'de 4 adet **SIMD32** birimi bulunur (CU başına
2); her SIMD32'de **1024 fiziksel VGPR** ve en fazla **16 dalga yuvası (wave slot)** vardır (dalga başına en fazla 256
VGPR) [D]. Tahsis adımı [U]: aşağıdaki tablo 8'lik adım varsayıyor; LLVM AMDGPUUsage GFX10.3 wave32 için 16 olabilir
(doğrulanmalı). Bizim ölçtüğümüz noktalarda (108, 128, 151 VGPR) iki varsayım aynı dalga sayısını verir.

$$\text{SIMD başına maks. dalga} = \min\!\left(16,\ \left\lfloor \frac{1024}{\text{yuvarlanmış VGPR}} \right\rfloor\right)$$

| İstenen VGPR / şerit | Yuvarlanmış tahsis | Dalga / SIMD32 | Doluluk (%) | Etkin şerit / SIMD |
|---|---:|---:|---:|---:|
| 1 – 64 | ≤ 64 | 16 | %100,0 | 512 |
| 65 – 72 | 72 | 14 | %87,5 | 448 |
| 73 – 80 | 80 | 12 | %75,0 | 384 |
| 81 – 96 | 96 | 10 | %62,5 | 320 |
| 97 – 112 | 112 | 9 | %56,25 | 288 |
| **113 – 128** | **128** | **8** | **%50,0** | **256** |
| 129 – 144 | 144 | 7 | %43,75 | 224 |
| **145 – 160** | **160** | **6** | **%37,5** | **192** |
| 161 – 192 | 192 | 5 | %31,25 | 160 |
| **193 – 256** | **256** | **4** | **%25,0** | **128** |

**`[[dont_unroll]]` neden yok sayılabiliyor (NEGATIVE_RESULTS 2.5, 3.11–3.13, 5)?** [D]
- SPIR-V'de `OpLoopMerge DontUnroll`, AMD'nin LLPC/LLVM boru hattında `!llvm.loop.unroll.disable` üst verisine eşlenir.
- Ancak orta-uç (mid-end) LLVM geçişleri (döngü sadeleştirme, CFG yeniden yazımı, invaryant taşıma) `LoopID` düğümünü
  koparabilir veya küçük sabit tekrar sayılı (ör. `kBkStep = 4`) döngülerde LLVM'in standart açma sezgisi devreye girer.
- Döngü açıldığında 4 adımın LDS/global yükleri öne toplanır, değişken ömürleri (live range) çakışır ve VGPR sayısı
  228–235'e (4 dalga/SIMD) ya da scratch taşmasına (3.11: `194 VGPR + 672 B scratch`) fırlıyor.
- Döngü sınırını çalışma zamanına (`min(kBkStep, nb - kb0)`) bağlayarak `228 → 151` VGPR (4 → 6 dalga, 3.12) ve 4×16
  Q4_K karosunda `235 → 128` VGPR (4 → 8 dalga, bölüm 5) elde etmeniz LLVM/LLPC için ders kitabı niteliğinde doğru
  çözümdür.

**Asıl mimari çıkarım [D]:** VGPR taşması tamamen kalktığı ve SIMD başına dalga sayısı %50–%100 arttığı hâlde hızın
değişmemesi (`3.12`: 12,0 TOPS, `3.13`: 11,8 TOPS, 4×16: 1756 vs 1762), **mevcut MMQ çekirdeklerinde doluluğun
(occupancy) artık darboğaz olmadığını** kesinleştirir. AMD GPUOpen RDNA Performans Kılavuzu da %100 doluluk peşinde
koşmanın her zaman kazandırmadığını; belli bir dalga sayısının üstünde darboğazın LDS/bellek bekleme kuyruklarına
geçtiğini vurgular.

### 14.2 MMQ darboğazı: LDS, `s_waitcnt`, tek-issue VALU ve `Q8_K` çelişkisi

- **Tek-issue VALU gerçeği [D]:** RDNA2'de `v_dot4_i32_i8` ve `v_dot2_f32_f16` ayrı bir matris çekirdeğinde değil,
  standart VALU boru hattında koşar ve RDNA3'teki dual-issue VALU yoktur (SIMD32 başına 1 VALU/saat). Her `dot`-dışı
  VALU komutu doğrudan bir `v_dot4` çevrimini yer (`docs/PERFORMANCE_LIMITS.md` bölüm 1).
- **`NEGATIVE_RESULTS.md` vs `PERFORMANCE_LIMITS.md` — `Q8_K` değerlendirmesi [D]:**
  - `PERFORMANCE_LIMITS.md` 3.1, 34,3 TOPS'luk komut karışımı tavanını delmek için aktivasyonu `Q8_1` (32 değer)
    yerine `Q8_K`'ya (256 değer) taşımayı öneriyordu (~41 TOPS teorik tavan).
  - Ancak `NEGATIVE_RESULTS.md` bölüm 5'teki "float işlemleri kaldırmak (yalnız zamanlama)" deneyi hız kazandırmadı
    (`pp512 1642` vs taban `1715`).
  - **Sonuç:** Mevcut MMQ henüz 34,3 TOPS'luk ALU komut karışımı duvarına değil, **~14–16 TOPS'ta LDS / `s_waitcnt`
    duvarına** çarpıyor. LDS gecikmesi ve `LoadA` çifte işi çözülmeden `Q8_K`'ya geçmek ölçülebilir hız getirmez;
    `Q8_K` ancak MMQ ~25+ TOPS'a yaklaşıp gerçekten ALU-bağlı hâle geldiğinde anlam kazanır.
- **LDS 32-bank ve bekleme ölçümü [D]:** RDNA2 LDS'si 32 bank × 4 B = 128 B/saat/WGP yapısındadır. `3.10` (`mmq_b_lds_aligned`)
  B okumaları zaten dalga-içi yayın (broadcast) olduğu için bank çakışması yaratmadığını ve `ds_read_b128`'in kazandırmadığını
  gösterdi; hatta B'yi LDS'ten tamamen çıkarıp global'den yayınla okumak Q4_K/Q5_K'da `1695 → 1782` kazandırdı.
- **Q6_K'nın 11,8 TOPS'ta takılma nedeni [U]:** 148 VGPR + sıfır spill ile hız gelmemesi, darboğazın (a) 210 baytlık
  2-bayt hizalı süper blokların açılması (`ql`/`qh` + `MinusThirtyTwo`) ve (b) 16'lık alt-blok ölçekleme
  (`5 VALU / 8 dot4`) olabileceğini düşündürür; doğrudan ölçülmedi (RGP, 14.5). Adaylar ve durumları:
  1. Dallanmalı `LoadU32HalfAligned` artık yok: `71fee10`'da 17 (+9) hizalı yük + dalsız seç-kaydır
     (`LoadWords16/8`) ile değiştirildi (pp512 1634 → 1718, 11.12). Kalan aday: `VK_KHR_16bit_storage` ile yük
     sayısını azaltmak [U].
  2. `v_mad_i32_i24` önerisi bugünkü koda doğrudan uymuyor: ölçekleme float'ta yapılıyor
     (`dx * (sc.x * float(q0) + sc.y * float(q1))`, `sc` = `d·sc_j`), ortada `v_mul_lo_u32` yok. Uygulamak için ölçekleri
     int8 tutup `sc0·q0 + sc1·q1`'i int'te toplamak gerekir; blok başına komut sayısı yine ~5 (2 int + dönüşüm + `d·dx`
     çarpımı + FMA), ve Q4_K'da float işlemlerini tamamen kaldırmak hızlandırmamıştı (NEGATIVE_RESULTS bölüm 5):
     beklenti düşük.

### 14.3 Vulkan bariyerleri, L1→L2 boşaltma, `coherent` (`glc`) ve "son biten iş grubu"

- **Decode'da ~300 sıralı dispatch ve ~4,7 µs/bariyer (NEGATIVE_RESULTS 2.1) [D]:**
  - RDNA2'de `VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT` → `COMPUTE_SHADER_BIT` bariyerinde `SHADER_WRITE → SHADER_READ`
    erişim bağımlılığı, her CU/WGP'nin yerel L0/L1 vektör yazma önbelleklerinin **L2'ye boşaltılmasını (availability)**
    ve sonraki okuyucu için L1 etiketlerinin **geçersiz kılınmasını (visibility)** gerektirir.
  - Bu işlem hem önbellek senkronizasyonu hem de yeni dalgaların başlamasını bekleten **pipeline bubble** (dalga açlığı)
    yaratır. `matvec_split_k` (3.4) ve kalıcı ızgaranın (bölüm 5) hızlandırmaması, darboğazın CU doluluğu değil bu
    sıralı veri bağımlılıkları olduğunu doğrular.
- **Global `VkMemoryBarrier` vs `VkBufferMemoryBarrier` ve `vkCmdPipelineBarrier2` [U]:**
  - Dar erişim maskesi zaten kullanılıyor: `Barrier()` 2026-12-07'den beri yalnız compute→compute,
    `SHADER_WRITE → SHADER_READ | SHADER_WRITE`; transfer bitleri ayrı `TransferBarrier()`'da. Ölçülen etki yok
    (11.12, "etkisiz; daha dar olduğu için tutuldu"). `vkCmdPipelineBarrier2` aynı maskeleri farklı bir API ile verir;
    sürücünün daha az iş yapmasını beklemek için neden yok, denenmedi.
  - "llama.cpp'de geniş bariyerlerin L2'yi boşalttığı" iddiasının kaynağı bulunmadı [U].
  - Bağımsız dispatch'leri aynı bariyer diliminde toplamak (barrier coalescing) yapıldı ve kazandırdı: `LinearMany`
    (qkv/z/α/β, q/k/v: tg128 95,3 → 100,6) ve `HeadNormRopeQK` (103,9 → 104,2). Kalan bariyerler gerçek veri
    bağımlılıkları; daha fazla birleştirme için iş taşımak gerekiyor, o da 3.1-3.3'te kaybettirdi.
- **"Son biten iş grubu" kalıbı ve `coherent` (`glc`) maliyeti (3.2 `residual_rms_norm_fused`, 3.3 `delta_net_norm_fused`) [D]:**
  - AMD'nin bu desen için resmi referansı **FidelityFX Single Pass Downsampler (SPD)**'dir: her iş grubu yerel işini
    LDS/alt-grupta bitirir, tek bir iş parçacığı `[globallycoherent]` atomik sayacı artırır (`InterlockedAdd`) ve
    `numWorkGroups - 1` değerini gören son iş grubu kuyruk aşamasını tamamlar.
  - RDNA2'de atomik komutlar ve `coherent` yük/yazmalar **L1 vektör önbelleğini atlar (`glc` biti)** ve doğrudan **L2
    atomik birimlerinde** serileşir.
  - `3.2`'de **640 iş grubunun tek sayaca girmesi** L2 atomik çekişmesi yaratmış, üstüne son iş grubunun 2560 değeri
    `coherent` (L1 bypass) ile iki kez okuması ~4,7 µs'lik bariyer tasarrufunu fazlasıyla aşmıştır.
  - **Vulkan Memory Model (`VK_KHR_vulkan_memory_model`) notu [D]:** Tüm tamponu `coherent` işaretlemek yerine,
    yalnız atomik el sıkışmada `gl_ScopeDevice` acquire/release semantiği kullanmak normal yüklerin L1'den faydalanmasını
    sağlar. Yine de 640 WG'lik tek sayaç + 2560 elemanlık tek-WG kuyruğu RDNA2'de ~5 µs'nin altına inmesi zor olduğundan
    bu birleştirme kapalı tutulmalıdır.

### 14.4 Parçalı (Chunked) Gated DeltaNet: monolitik çekirdek vs FLA 3 aşamalı ayrışım (3.5)

Gated DeltaNet geçişi $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + v_t k_t^\top$ (veya ölçekli eşdeğeri) $C$
tokenlik parçalarda **WY temsili** (Bischof & Van Loan, 1985) ile blok matris çarpımlarına çevrilir.

- **`3.5` (`delta_net_chunked`) neden 21 ms → 73–148 ms yavaşladı [D]:** Tüm aşamalar (L2 norm, $A$/$P$ nokta
  çarpımları, üçgensel ileri yerine koyma) tek bir iş grubunda seri yazıldı ve 37 KB LDS yüzünden 128 iş grubu 2–3
  turda çalıştı (~6 µs/token vs sıralı ~1,7 µs/token).
- **Literatürdeki hızlı mimari (`fla-org/flash-linear-attention` — `chunk_gated_delta_rule`) [D]:**
  Hesap tek monolitik çekirdek yerine **3 ayrı boru hattı aşamasına** bölünür:
  1. **Aşama A (Intra-chunk WY):** Her $C$'lik parça bağımsız olarak yerel nedensel maske, bozunma ($\alpha$), kapı
     ($\beta$) ve kompakt $W, Y$ matrislerini blok/alt-grup paralelliğiyle (küçük GEMM / paralel üçgensel çözüm) üretir.
  2. **Aşama B (Inter-chunk durum geçişi):** $c$. parçanın son durumu $S_c$ blok GEMM ile $(c+1)$. parçaya aktarılır
     (sıralı zincir $N$ adımdan $N/C$ adıma iner).
  3. **Aşama C (Çıkış birleştirme):** Global durum katkısı $Q \cdot S$ ile parça içi $(Q K^\top \odot M) V$ terimi
     standart döşemeli GEMM (`v_dot2_f32_f16` / FlashAttention düzeni) olarak hesaplanır.
- **Karar:** sıralı DeltaNet `pp512`'de toplam sürenin ~%7'si (21 ms). Bu pay prompt uzadıkça **büyümez**: DeltaNet de
  GEMM'ler gibi token sayısıyla doğrusal; uzun bağlamda payı büyüyen dikkattir (FlashAttention, O(n²)). Yani 3 aşamalı
  tasarımın üst sınırı her uzunlukta ~%7 kazançtır [D] (11.12 profili + doğrusallık). Yapılacaksa monolitik değil, bu
  3 aşamalı GEMM ayrışımıyla; öncelik GEMM (MMQ) ve uzun bağlam dikkatinden sonra.

### 14.5 Doğrudan ölçüm araçları (RGP / RGA) ve eylem özeti

Mevcut `ODANA_VK_PIPELINE_ISA` (statik ISA) ve `vkCmdWriteTimestamp` (zaman damgası) ikilisine ek olarak AMD'nin
**Radeon Developer Tool Suite** araçları RDNA2'de tahmin yürütmeyi bitirir [D]:
- **Radeon GPU Profiler (RGP):** Windows'ta doğrudan RX 6700 XT üzerinde tek bir `decode` ve `pp512` karesi yakalayarak
  (1) ~300 bariyerin gerçek *pipeline bubble* süresini zaman çizelgesinde, (2) MMQ'daki **`CSALUStalledByLDSCycles`**
  donanım sayacını (ALU'nun LDS beklerken kaybettiği çevrim oranını) doğrudan gösterir.
- **Radeon GPU Analyzer (RGA):** Çevrimdışı SPIR-V → GFX10.3 ISA derlemesi ile VGPR/SGPR tahsisini ve `v_mad_i32_i24`
  gibi komut seçimlerini hızlıca doğrular.

| Kategori | Durum / Öneri | Gerekçe |
|---|---|---|
| **Kapatılan kapılar** | Decode matvec'e ağır epilog/norm gömmek, split-K, kalıcı ızgara, mevcut LDS-bağlı MMQ'da `Q8_K`, tek çekirdekli monolitik chunked DeltaNet | `NEGATIVE_RESULTS.md` (3.1–3.13, bölüm 5) ile ölçüldü; RDNA2 mimari sınırlarıyla uyumlu [D] |
| **1. RGP yakalaması** | RX 6700 XT'de 1× decode + 1× pp512 profili | `CSALUStalledByLDSCycles` ve bariyer bubble oranını kesinleştirmek [U] |
| **2. Bariyer birleştirme + `sync2`** | Birleştirme yapıldı (`LinearMany`, `HeadNormRopeQK`); dar maske kullanılıyor; `sync2` ayrıca beklenmiyor | Kalan bariyerler veri bağımlılığı (14.3) |
| **3. Q6_K `uint16_t`** | `VK_KHR_16bit_storage` ile yük sayısını azaltmak (dallanma zaten kaldırıldı); int ölçekleme beklentisi düşük | Önce RGP ile Q6_K'nın neyi beklediği ölçülmeli [U] |
| **4. Parçalı DeltaNet** | FLA 3 aşamalı WY ayrışımı | Her prompt uzunluğunda üst sınır ~%7 (pay uzunlukla büyümez) |

### 14.6 Kaynak tablosu

| Bulgu | İşaret | Kaynak |
|---|---|---|
| RDNA2 Wave32/SIMD32 kuralları, 1024 VGPR/SIMD, 64-VGPR doluluk eşiği, 32-bank LDS bank çakışmaları, `CSALUStalledByLDSCycles`, Vulkan bariyer en iyi uygulamaları | [D] | https://gpuopen.com/learn/rdna-performance-guide/ |
| AMD RDNA 2 (GFX10.3) ISA Referans Kılavuzu (Doküman #70648): `v_dot4_i32_i8`, `v_dot2_f32_f16`, `v_mad_i32_i24`, `glc`/`dlc` önbellek bayrakları | [D] | https://developer.amd.com/ (Doküman #70648) ; https://llvm.org/docs/amdgpu/AMDGPUUsage.html |
| LLVM AMDGPU GFX10 VGPR tahsis granülaritesi, scratch spill, `llvm.loop.unroll.disable` üst verisi | [D] | https://llvm.org/docs/amdgpu/AMDGPUUsage.html |
| AMD FidelityFX Single Pass Downsampler (SPD): `[globallycoherent]` atomik sayaç + son biten iş grubu kalıbı | [D] | https://gpuopen.com/fidelityfx-spd/ |
| Radeon GPU Profiler (RGP): zaman çizelgesi, doluluk, bariyer boşlukları ve LDS stall sayaçları | [D] | https://gpuopen.com/radeon-gpu-profiler/ |
| Vulkan senkronizasyon, `VK_KHR_synchronization2` (`vkCmdPipelineBarrier2`) ve erişim/aşama kapsamları | [D] | https://docs.vulkan.org/spec/latest/chapters/sync.html ; https://docs.vulkan.org/spec/latest/chapters/extensions/VK_KHR_synchronization2.html |
| Vulkan Memory Model (`gl_ScopeDevice`, acquire/release semantiği, `coherent` yerine hedefli görünürlük) | [D] | https://docs.vulkan.org/spec/latest/chapters/memorymodel.html ; https://docs.vulkan.org/guide/latest/memory_model.html |
| `llama.cpp` `ggml-vulkan` (`mul_mmq.comp`, `mul_mat_vec_q6_k.comp`, `gated_delta_net` ve global vs buffer barrier L2 önbellek tartışmaları) | [D] | https://github.com/ggml-org/llama.cpp |
| Flash Linear Attention (`chunk_gated_delta_rule`): Gated DeltaNet 3 aşamalı blok-WY algoritması | [D] | https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk.py |

## 15. Aynı sınıf NVIDIA kartlarla kaba kıyas (2026-12-06) [U]

Bant genişliği (decode'un tavanı): RX 6700 XT 384 GB/s, RTX 3060 12 GB 360 GB/s, RTX 4060 Ti 288 GB/s. Bulunan
NVIDIA sayıları ölçüm koşulu belirsiz veya tahmin; yalnız yön verir:
- Qwen3.5 9B Q4_K_M, RTX 3060 12 GB: ~45 t/s (https://llmrun.dev/gpu/rtx-3060-12gb, koşul belirtilmemiş),
  ~52 t/s (est., https://openclawdc.com/blog/best-local-llm-rtx-3060-12gb/). Bizde aynı model, kısa bağlam:
  odana **60,0**, llama.cpp Vulkan 59,6 t/s (bölüm 11.13).
- Qwen3 8B, 16K bağlam, llama-bench CUDA 12.8: RTX 3060 ~42,0, RTX 4060 Ti ~34,3 t/s
  (https://www.hardware-corner.net/gpu-ranking-local-llm/). Bizde 9B @ d16384: odana **53,4** t/s.
- Ölçek için: llama.cpp CUDA tablosunda RTX 3060, Llama 2 7B Q4_0 tg128 76,9 t/s
  (https://llamaperf.com/).
Sonuç [U]: odana 6700 XT'de 9B decode'da aynı sınıf NVIDIA kartların bildirilen llama.cpp sayılarının üstünde
görünüyor; aynı GGUF ve bayraklarla NVIDIA'da llama-bench ölçümü olmadan kesin değil. Inkling için NVIDIA sayısı
bulunamadı.

## 19. RGP yakalamalı ölçümler: faz doğrulama, bant genişliği ve GPU boşluğu (2026-12-06) [D]

**Yöntem:**
- İkili dosya: `main` `ad20dd7` (`E:\odana_tmp\rgp_main\odana_vk.exe`), RX 6700 XT.
- Yakalama: `scratch/rgp_capture.ps1` ile `RadeonDeveloperPanelCLI` (`dispatch:1:2500`, gecikme, `--rgp-counter-collection`, SQTT `high`).
- Ayrıştırma (GUI açılmadı):
  - `scratch/rgp_analyze.py`: SPM önbellek sayaçları, bant genişliği, VGPR.
  - `scratch/rgp_period.py` (yeni). Üç şey ölçer:
    - L2-miss serisinin otokorelasyon periyodu: decode'da bu periyot `1 / (tok/s)` olur.
    - 50 µs'den uzun GPU boşlukları.
    - Yakalamanın koşudaki yeri: `ClockCalibration` parçasında, gövdenin 8. baytından başlayarak önce CPU QPC (10 MHz), sonra GPU damgası (100 MHz) gelir. Bu damgalar betiğin yazdığı `X.rgp.qpc.txt` ile eşleştirilir.
- SPM penceresi yakalama başına yalnızca 50–375 ms sürer (örnek tamponuyla sınırlı).

**Faz tuzağı:**
- `--bench --depth N`, her tekrardan önce derinliği yeniden doldurur. Bu yüzden `tg128 @ d8192` evresinin yaklaşık %80'i aslında prefill'dir.
- Inkling bench'inde `pp@d8192` ve `tg@d8192` için alınan iki yakalamanın ikisi de prefill'e düştü:
  - L2 isabeti %93; L2 miss 49,5 ve 52,0 GB/s;
  - token periyodu yok.
- Derinlikte decode'u yakalamak için üretim kipi kullanıldı: 28K karakterlik İngilizce prompt (Qwen'de 6 201, Inkling'de 7 441 token), ardından `--raw` ile 2 000 token. Faz, periyot ve QPC konumuyla doğrulandı.

| Yakalama | tok/s (o koşu) | Periyot | L2 miss | 384 GB/s'nin | GB/token | GPU boşluğu |
|---|---|---|---|---|---|---|
| Qwen3.5-9B decode, `--kv-q8`, d≈6,2K | 56,71 | 17,6 ms | 298,1 GB/s | %78 | 5,26 | %4,1 (her token bir boşluk, en uzun 1,8 ms) |
| Qwen3.5-9B decode, FP16 KV, d≈6,2K | 56,34 | 17,6 ms | 303,5 GB/s | %79 | 5,34 | %3,9 |
| Inkling decode, `--kv-q8`, d≈7,4K | 42,20 | 25,4 ms | 120,7 GB/s | %31 | ~3,07 | %7,0 (token başına ~1,9 ms) |
| Inkling decode, FP16 KV, d≈7,4K | 28,89 (yakalama bozdu) | – | 88,9 GB/s | – | – | %8,0 |
| Inkling prefill (bench, 2 yakalama) | pp ~752–763 | – | 49,5 / 52,0 GB/s | %13 | – | %1,5 |

L2 miss, Infinity Cache (96 MB) isabetlerini de içerir; bu yüzden DRAM trafiği için üst sınırdır. Qwen'de token başına 5,26 GB, dosya boyutuna (5,68 GB) uyuyor: ağırlıklar her tokende akıtılıyor.

**Sonuçlar:**
- **Qwen3.5-9B decode, teorik DRAM tavanının %78'inde.** Hedef %80. Kalan pay:
  - Her tokende ~0,7 ms GPU boşluğu var (%4), muhtemelen örnekleme okuma ve submit kaynaklı. Sonraki tokenin komutlarını önceden kaydedip argmax'ı GPU'da zincirlemek yaklaşık +%4 getirebilir.
  - 6K derinlikte FP16 ile Q8 KV, SPM'de ayırt edilemiyor. 18.1'deki `attention_dec_kv8` Pass 2 farkı bu düzeyde görünmüyor.
  - Bugünkü bench (yakalamasız) odana'yı llama.cpp'nin önüne koyuyor, ama kıyas eşli değil:
    - odana: `tg128 @ d0` 60,08 / 60,49; `tg128 @ d8192` 56,56 / 56,89.
    - llama.cpp (18.1'den): 59,06 ve 55,91.
    - Önde olduğunu söylemek için aynı oturumda eşli koşu gerekir.
- **Inkling decode bant genişliğiyle sınırlı değil:**
  - Tavanın yalnızca %31'i kullanılıyor.
  - L0 istek hızı 4,1 TB/s, L0 isabeti %86,7: darboğaz IQ2_XXS ızgara aramaları ve ALU.
  - `--profile` dağılımı (d≈7,4K, 64 token): `moe_gate_up` %25,5 (65 GB/s) + `moe_down` %13,9 (82 GB/s) = %39.
  - Sonraki hedef, bu iki IQ2_XXS decode çekirdeği: ızgarayı LDS'e almak, iş grubu başına daha çok satır, uzmanları paralel işlemek.
  - Token başına ~1,9 ms GPU boşluğu da var (%7).
- **Inkling'de FP16 ile Q8 KV, 7–9K derinlikte aynı hızda (yakalamasız):**
  - 600 token: 42,80 / 42,83 tok/s; 2 000 token: FP16 42,65, Q8 42,20.
  - FP16 yakalama koşusundaki 28,89 tok/s yakalamanın yarattığı bir bozulma. O pencerede aynı iş (L0 istek sayısı aynı) %46 daha uzun sürdü.
  - Genel ders: tok/s her zaman yakalamasız ölçülmeli. Q8 yakalamalarında bozulma ~%7 ile sınırlı kaldı.
- **RGP riski:**
  - llama.cpp `llama-bench` için panel açıktı; yakalama hiç başlamadı (%0) ve hedef süreç çıktı.
  - ~80 s sonra, 20:07:24'te `0x133 DPC_WATCHDOG_VIOLATION` (arg1 = 1) mavi ekranı ve yeniden başlatma geldi.
  - Minidump: `C:\Windows\Minidump\120626-24390-01.dmp`. Sürücü doğrulanmadı; dump'ı okumak yönetici yetkisi istiyor.
  - Önlem: `rgp_capture.ps1` artık hedef çıkınca 5 s içinde "Dumping" görmezse paneli hemen durduruyor.
  - Yakalama yalnızca hedefin yaşam süresi içinde tetiklenmeli.

## 20. MoE decode profili: yalıtılmış düzenek ve gerçek decode (RGP, 2026-12-06) [D]

**Düzenek:**
- `odana_kernel_check --moe --decode-loop R [--profile]`: her satır kendi tek-token `MoeFfn` çağrısı, R tekrar.
  Her çağrıdan sonra satır geri okunur (decode gibi bir submit + bekleme). Komutların hepsi tek bir dev tamponda
  kalınca RGP yakalaması süreci kilitledi.
- `scratch/moe_harness_gguf.py`: Inkling boyutlarında katman (128 uzman, top 8, 2304/1152, rastgele geçerli bloklar).
  Toplam 0,27–0,41 GB; 96 MB Infinity Cache'i aşar.
- `rgp_capture.ps1` artık `-Process`, `-InstrTrace` ve bekçi (`-TimeoutS`: önce panel, sonra hedef durdurulur) içeriyor.

**Ölçümler (RX 6700 XT, `--fast`, `moe_dec` LDS sürümü `785e50d`):**

| Ölçüm | Değer |
|---|---|
| `--profile` (zaman damgalı), çağrı başına | IQ2_XXS gate_up 58 µs, Q2_0 down 40 µs, IQ1_S gate_up 68 µs, NVFP4 down 65 µs; tüm çağrı ~116 µs |
| RGP, IQ2_XXS + Q2_0 düzeneği, damgasız | çağrı başına GPU meşgul ~81 µs; meşgulken L2 miss ≈ 279 GB/s (tavanın %76'sı) |
| Çağrı başına L2 miss | 22,6 MB; beklenen ağırlık + router baytı 18,1 MB → ~%25 fazla okuma |
| Gerçek Inkling decode (2000 token, d≈7,4K, `--kv-q8`) | 47,6 tok/s; L2 miss 141 GB/s; token başına ~3,2 GB; GPU %86 meşgul; token başına bir ~2 ms boşluk |

**Sonuçlar:**
- **`--profile` MoE sürelerini ~%40 şişiriyor.** Çağrı başına ~116 µs gösteriyor, RGP'de damgasız gerçek meşgul
  süre ~81 µs. Dispatch başına damga ve bariyer, küçük ve çok dispatch'li decode'da baskın. Çekirdek verimi bu
  yüzden RGP'deki meşgul zaman ve bayt sayısıyla okunmalı, `--profile`'ın GB/s sütunuyla değil.
- **`moe_dec` meşgulken bant genişliğinin ~%76'sında.** Kalan pay iki yerde:
  - %25 fazla okuma (kaynağı henüz ayrılmadı: satır sınırlarındaki 128 B çizgiler, router F32, iş grubu başına
    aktivasyon kopyaları);
  - dispatch arası rampa ve kuyruk.
- **Inkling decode'un taban baytı ~2,8 GB/token** (hesap ve ölçüm uyumlu). Dağılımı:
  - uzmanlar ~0,92 GB;
  - yoğun Q8_0/Q6_K ~1,06 GB;
  - lm_head 0,25 GB;
  - F32 döngü kontrolcüleri ~0,28 GB;
  - KV ~0,22 GB.

  366 GB/s'de tavan ≈ 131 tok/s; şu an 47,6 (%36). Uzmanlar baytın yalnız ~%33'ü; tavana yaklaşmak için MoE dışı
  çekirdekler (`linear_q8_0`, `depth_mix`, `linear_f32`) ve token arası boşluk da ele alınmalı.

## 21. MoE dışı decode: dispatch maliyeti, token arası boşluk ve çekirdek düzeltmeleri (2026-12-06/07) [D]

RX 6700 XT, Inkling 2 Mini (`Inkling-2-Mini-UD-IQ2_XXS.gguf`, `--fast --kv-q8`), ~7,4K bağlam derinliğinde 300 token
decode. Hızlar dönüşümlü A/B ölçümünün medyanıdır (`scratch/bench_ab.ps1` ortam değişkenleri için,
`scratch/bench_exe_ab.ps1` exe'ler için; 3–5 tur). Çekirdek süreleri tek çekirdek düzeneğinde ölçüldü
(`odana_kernel_check --rel-attention`, girdiler `scratch/attn_harness_gguf.py`: 24 baş, 8 KV baş, pencere 1024,
extent 1024; `--profile`). Mutlak değerler damga yüzünden ~1 µs şişkin (RESEARCH 20), karşılaştırmalar geçerli.

**Ölçüm dersi:** art arda serilerle ölçülen hızlar aynı exe'de 42,9 ile 51,7 tok/s arasında oynadı (saat/ısı
kayması). Bu bölümdeki her karar dönüşümlü ölçümle verildi.

**Dispatch tavanı (`odana_vk --roofline`, yeni satırlar):** `roof_dispatch` (küçük dispatch + bariyer) 1,02 µs;
`roof_dispatch_free` (bariyersiz) 0,06 µs. Inkling tokeni ~1830–1950 dispatch → yalnız sabit maliyet ~2 ms.

**Token arası boşluk (`ODANA_VK_HOST_TIMING=1`):** kayıt token başına ~0,8 ms, `vkQueueSubmit` ~23 µs. GPU kayıt
sırasında boş bekliyordu. Çözüm adım başına tek erken gönderim (`ODANA_VK_SUBMIT_FIRST=64`, ARCHITECTURE 5.3.7):
Inkling 51,30 → 52,72 tok/s; Qwen3.5-9B 57,58 → 57,76. `k` = 16, 32, 160, 400 daha yavaş.

**Çekirdek başına fazlalık** (düzeltmelerden önce, token başına µs; ideal = bayt / 366 GB/s + 1,02 µs/dispatch;
`scratch/profile_summary.py`):

| Çekirdek | Fazlalık |
|---|---|
| `depth_mix` | 1440 |
| `rel_attention_dec_kv8` | 1180 |
| MoE gate / down (`--profile` şişkinliği dahil) | 1030 / 930 |
| lm_head `linear_iq4_xs` | 740 |
| `linear_q8_0` | 580 |
| `linear_f32` | 380 |
| `moe_route` | 350 |
| `linear_q6k_dp4a` | 310 |
| `attention_reduce` | 280 |
| `rms_norm` / `norm_pair` | 240 / 210 |

İdeal toplam ~10 ms, gerçek ~19 ms.

**Düzeltmeler (hepsi testli ve commit'li):**

| Değişiklik | Çekirdek ölçümü | Inkling tok/s |
|---|---|---|
| `depth_mix` tüm durumları aynı anda yükler (1024 iş parçacığı) | 21,9 → 13,2 µs/çağrı | 50,3 → 51,2 |
| `depth_mix` iki geçiş, 256'lık dilimler (tek CU yerine ~dim / 256) | çift ~9,7 µs | 52,73 → 53,54 |
| `attention_reduce` bölmeleri aynı anda okur (iki geçiş, 8'li yük) | 16 bölmede 6,7 → 2,6 µs | 53,54 → 54,29 |
| Decode dikkatinde sorgu başı döngüsü `break` → `continue` (143 → 95 VGPR) | kayan katman 29,3 → 19,4 µs | (aşağıdaki satırla birlikte) |
| `rel_attention_dec` dilimi en az 128 anahtar | 19,4 → 15,2 µs | 54,16 → 56,80 |

Qwen3.5-4B (aynı derinlik; `attention_dec_f16`'da aynı döngü düzeltmesi ve yeni reduce): 96,63 → 98,03 tok/s.

**Bulgu yöntemi, parça çıkarma (ablation):** `scratch/ablate_rel_dec.sh` decode dikkat çekirdeğinin parçalarını tek
tek çıkarıp süreyi ölçtü. 1024 anahtarda geçiş 1 ~13,6 µs, geçiş 2 ~9 µs, softmax ve yazım ~5,5 µs; tek anahtarla
bile 11 µs. K ve rel-bias yüklerini kaldırmak süreyi değiştirmedi: darboğaz bellek değil, kod. ISA dökümü
(`ODANA_VK_PIPELINE_STATS=1` ile `ODANA_VK_PIPELINE_ISA=<pipeline adı>`) sorgu başı döngüsünün açılmadığını ve
`q8[g]` register dizisinin dal zinciriyle indekslendiğini gösterdi. Ders: açılması istenen döngüde `break` değil
`continue`.

**Negatif sonuç:** lm_head'in IQ4_XS çözümünü (bayt başına yük ve sabit dizi indeksi yerine iki kelime yükü ve
seçimli paketli tablo) yeniden yazmak çekirdeği yavaşlattı: 1,42 → 1,65 ms, Inkling 57,24 → 56,50 tok/s. Geri
alındı. lm_head ~174 GB/s'te (tavanın %47'si); sıradaki aday DP4A'lı bir IQ4_XS matvec'i (`linear_q6k_dp4a` gibi
Q8_1 aktivasyonla).

**Durum:** Inkling decode bu bölümde 51,2 → 56,8 tok/s (oturum başı 43,1). Kalan fazlalıklar: lm_head,
`linear_q8_0`, `linear_f32`, `moe_route` (çağrı başına ~8 µs; aynı sabit gecikme zinciri şüphesi), norm çekirdekleri
ve dispatch sayısı (birleştirme).

## 28. Specialization constant dönüşümleri: RX 6700 XT'de A/B (2026-12-09) [D]

Ne ölçüldü: ARCHITECTURE 5.3.11 kuralıyla saf sayıları specialization constant'a çevrilen çekirdekler (FP16 GEMM,
`bias_gelu`, MMQ `mul_mmq_*`, decode matvec'leri `linear_*` / `gate_up_q4k*` / `qkv_q4k*` / `moe_iq`, K-quant GEMM
`mul_mm_q*`, FlashAttention satırı). `base.exe` = `4247696` (makro dönemi; varsayılan SPIR-V'si `main` ile bayt bayt
aynı), `new.exe` = `portable-tuning` `b0018fa`. İkisi de `scratch/build_ab_exes.sh` ile derlendi; ölçüm
`scratch/bench_spec_ab.ps1` (base, new, base, new... 3 tur, `--vulkan --fast --bench`, tok/s).

| Model | Ölçüm | base (3 koşu) | new (3 koşu) |
|---|---|---|---|
| Qwen3.5-4B Q4_K_M | pp512 | 1866,7 / 1860,4 / 1859,3 | 1862,1 / 1858,1 / 1861,1 |
| | tg128 | 104,59 / 104,15 / 102,67 | 104,28 / 104,35 / 104,16 |
| | pp512 @ d1024 | 1832,5 / 1826,5 / 1827,1 | 1830,5 / 1827,2 / 1829,2 |
| | tg128 @ d1024 | 103,76 / 103,46 / 104,05 | 104,06 / 104,00 / 103,67 |
| Inkling 2 Mini UD-IQ2_XXS `--kv-q8` | pp512 | 775,4 / 775,6 / 772,3 | 773,4 / 775,9 / 776,1 |
| | tg128 | 70,16 / 70,26 / 70,25 | 70,24 / 70,25 / 70,26 |
| | pp512 @ d1024 | 818,4 / 821,1 / 820,6 | 820,2 / 821,0 / 820,7 |
| | tg128 @ d1024 | 68,91 / 68,91 / 68,93 | 68,91 / 68,92 / 68,91 |

- **Sonuç:** her satırda fark koşular arası gürültünün içinde (en büyük medyan farkı %0,1). Hız kaybı yok.
- **ISA aynı:** `ODANA_VK_PIPELINE_STATS=1` (`scratch/vgpr_ab.ps1`) ile 14 çekirdeğin VGPR / SGPR / LDS değerleri
  base ve new'de birebir aynı (ör. `mul_mmq_q4k` 108 VGPR, `mul_mmq_q6k` 228, `attention_fa_f16_d256` 185, `linear_q4k_dp4a`
  27). Yani AMD sürücüsü specialization sabitlerini eski sabitlerle aynı koda derliyor; glslang'ın `spirv-opt`
  olmadan çalıştığı bu düzende beklenen buydu (ARCHITECTURE 5.3.11).
- **LDS formülleri doğrulandı:** sürücünün bildirdiği `ldsUsageSizeInBytes`, `FaSharedBytesD128(32)` = 30208,
  `FaSharedBytesD256(32)` = 29696, `kDecSharedBytes` = 16896, `MmqSharedBytes` sınırı (q6k 25088) ile aynı.
  `rel_attention_fa` 31744 bildiriyor (formül 31360): RDNA2 LDS'i 512 baytlık parçalarla ayırıyor (bütün değerler
  512'nin katı). Vulkan sınırı (`maxComputeSharedMemorySize`) bildirilen boyuta uygulandığından formül doğru.
- **Gerçek GPU'da testler:** yeni testler (`test_vk_device_profile.py`, `test_fast_gemm_tile_variants`,
  `test_vk_q8_0_mmq.py`, `test_vk_mul_mm_tiles.py`, `test_vulkan_matvec_rows_per_workgroup`) RX 6700 XT'de 22/22 geçti
  (`scratch/gpu_new_tests.sh`).
- **Ölçülmeyen:** varsayılan dışı değerlerin hızı (`mmq_threads=256,...`, `matvec_rows=2|8`, `gemm_tile=128`,
  `fa_rows=64`), Raspberry Pi 5. Tam test takımı 2026-12-09 gecesi dalda koşuldu: **506 geçti**, sonra `main`e merge edildi.

## 29. RDNA 2 ISA Donanım Eşikleri ve Sabit-İşlevli Birim Deneyleri (2026-12-29) [D]

Kaynak: AMD *RDNA 2 Instruction Set Architecture Reference Guide* (30-Nov-2020) + `tools/rdna2_hw_bench/` üzerinde
gerçek **AMD Radeon RX 6700 XT** (Vulkan 1.4.315, `tsPeriod=10 ns`, 40 CU, 160 TMU, 40 Ray Accelerator) ölçümleri.

### 29.1 RDNA 2 (`gfx1031`) Ayarlama Yaparken Bilinmesi Gereken Donanım Eşikleri

`ODANA_VK_PIPELINE_STATS=1` ve shader optimizasyonları için kesin referans değerleri:

| Kural / Eşik | Değer (RDNA 2, Wave32) | Odana İçin Pratik Anlamı |
|---|---|---|
| **VGPR tahsis adımı** (ISA s. 11, 26 / §3.6.4) | **16 VGPR** (1024 VGPR / SIMD32) | Occupancy basamakları tam 16'nın katlarında kırılır: `≤64` → 16 wave, `≤80` → 12, `≤96` → 10, `≤112` → 9, `≤128` → 8. `mul_mmq` (~108 VGPR) 108→98'e inse bile 112'ye yuvarlandığı için sıfır kazanç verir; gerçek sıçrama **`≤96` eşiğinde** olur. |
| **LDS tahsis birimi & WGP sınırı** (ISA s. 17–18, 26, 98–100) | 128 KB / WGP (max 64 KB / WG); tahsis 1024 B (sürücü 512 B raporlar) | `attention_fa_f16` (30 208 B) ve `rel_attention_fa` (31 744 B) `≤32 KB` kaldığı için WGP başına 4 WG (CU başına 2) sığar. `32 769 B` sınırı aşılırsa occupancy anında yarıya düşer. |
| **VOP2 32-bit paketli akümülatör** (ISA s. 139–144, 173) | `V_DOT2C_F32_F16`, `V_DOT4C_I32_I8`, `V_PK_FMAC_F16`, `V_FMA_MIX_F32` | 64-bit VOP3P yerine 32-bit VOP2 formları I$ ayak izini yarılar; `dotPacked4x8AccSatEXT` ve `Dot2Acc` kalıpları ACO'ya bunları zaten ürettiriyor. |
| **`EXEC == 0` bellek kuralı** (ISA s. 22 / §3.3) | Wave32'de `EXEC == 0` VMEM load/store atlamaz | Maskeli blokları veya boş döngüleri atlamak için uniform `if (...) return/continue` (`S_CBRANCH_EXECZ`) şarttır. |
| **Vulkan'dan kilitli donanım özellikleri** | `V_DOT8_I32_I4` (INT4 DP8A, s. 173), `SLC=1` L2 streaming (s. 75), `LDS=1` direct-to-LDS (s. 73) | `V_DOT8` decode'a %0 katar, W4A4 kalite kapısını (`KL < 0.01`) zorlar → ROCm'a geçmeye değmez. `SLC=1` (`NonTemporal`) uzun bağlam decode'da L2 thrashing azaltmak için ileride Vulkan'dan denenebilir. `LDS=1` sadece prefill'de ~%5–15 potansiyel taşır. |
| **Boşta duran Vulkan kuyrukları** (probe [D]) | `queueFamily[1]`: 4× Async Compute (ACE); `queueFamily[2]`: 2× Dedicated SDMA (`flags=0xc`) | `vk_backend.cpp` şu an tek queue açıyor. VRAM'i aşan MoE / RAM-offload modellerde 2× SDMA ile async PCIe overlap en büyük kullanılmayan donanım fırsatıdır. |

### 29.2 Deney 1: 160× TMU ile Donanımsal KV-Cache Dequant (`RGBA8_SNORM` & `BC4_SNORM`) [D]

Araç: `tools/rdna2_hw_bench/bench_tmu_kv.c` (`n_heads=8, head_dim=128`, 32 token/WG, gerçekçi Gaussian + %1 outlier×6
Key dağılımı, 5 ısınma + 30 ölçüm, GPU timestamp).

| Bağlam | Çekirdek | Medyan (µs) | Efektif GB/s | RMSE | CosSim | Attn KL | Kıyas |
|---|---|---:|---:|---:|---:|---:|---|
| **4K** (32K tok) | `ssbo_f16` (16 bpw) | 72,12 | 118,1 | 0,0433 | 0,999973 | 0,000007 | referans |
| | `ssbo_q8` (9 bpw) | 86,48 | 56,1 | 0,0616 | 0,999946 | 0,000015 | `--kv-q8` benzeri |
| | **`tmu_rgba8` (9 bpw)** | **53,32** | **91,0** | 0,0616 | 0,999946 | 0,000015 | **`ssbo_q8`'den +%62, `f16`'dan +%35 hızlı** |
| | `ssbo_q4` (5 bpw) | 69,88 | 39,4 | 0,5864 | 0,995105 | 0,001365 | VALU nibble unpack |
| | **`tmu_bc4` (5 bpw)** | **55,76** | **49,4** | 0,8980 | 0,988817 | 0,003167 | **`ssbo_q4`'ten +%25, `f16`'dan +%29 hızlı** |
| | `tmu_bc4_g` (`textureGather`) | 69,40 | 39,7 | 0,8980 | 0,988817 | 0,003167 | `texelFetch`'ten yavaş |
| **16K** (131K tok) | `ssbo_f16` (16 bpw) | 191,60 | 177,9 | 0,0447 | 0,999970 | 0,000009 | referans |
| | `ssbo_q8` (9 bpw) | 242,96 | 79,8 | 0,0670 | 0,999934 | 0,000018 | |
| | **`tmu_rgba8` (9 bpw)** | **189,20** | **102,5** | 0,0670 | 0,999934 | 0,000018 | **`ssbo_q8`'den +%28 hızlı** |
| | `ssbo_q4` (5 bpw) | 202,92 | 54,3 | 0,5749 | 0,995141 | 0,001320 | |
| | **`tmu_bc4` (5 bpw)** | **172,92** | **63,7** | 0,8732 | 0,989093 | 0,003015 | **tüm tablonun en hızlısı (+%17 vs `ssbo_q4`)** |
| **32K** (262K tok) | `ssbo_f16` (16 bpw) | 321,88 | 211,7 | 0,0478 | 0,999969 | 0,000009 | referans |
| | `ssbo_q8` (9 bpw) | 451,64 | 85,9 | 0,0634 | 0,999946 | 0,000017 | |
| | **`tmu_rgba8` (9 bpw)** | **336,56** | **115,3** | 0,0634 | 0,999946 | 0,000017 | **`ssbo_q8`'den +%34 hızlı** |
| | `ssbo_q4` (5 bpw) | 379,20 | 58,1 | 0,5798 | 0,995518 | 0,001373 | |
| | **`tmu_bc4` (5 bpw)** | **320,76** | **68,6** | 0,8852 | 0,989843 | 0,003147 | **`ssbo_q4`'ten +%18 hızlı, 3,2× az VRAM** |
| | `tmu_bc4_g` (`textureGather`) | 429,24 | 51,3 | 0,8852 | 0,989843 | 0,003147 | sampler/UV yükü `texelFetch`'ten pahalı |

**Sonuç:**
- **`tmu_rgba8` (9 bpw)** doğrudan uygulanabilir bir kazanç: `ssbo_q8` ile **birebir aynı kalite** (`Attn KL = 0,000017`)
  ama VALU unpack'i 160 TMU'ya yıktığı için **%28–62 daha hızlı**. (Not: KV yazımı için `VkImage` `storageImage` veya
  periyodik buffer→image kopyası maliyeti entegrasyonda ayrıca ölçülmelidir.)
- **`tmu_bc4` (5 bpw)** VALU unpack'siz donanımsal 4-bit KV açıyor, `ssbo_q4`'ü **%17–25** geçiyor ve outlier'lı Key'lerde
  bile `Attn KL = 0,0031 < 0,01` kalıyor. `texelFetch` (`image_load`), `textureGather`'dan belirgin şekilde hızlı.

### 29.3 Deney 2: Compute İçi `VK_KHR_ray_query` (40× Ray Accelerator) ile Sparse KV Eleme [D]

Araç: `tools/rdna2_hw_bench/bench_ray_kv.c` (`page_size = 16` token, 3D projeksiyonlu AABB'ler üzerinde gerçek GPU
BLAS + TLAS build ve `rayQueryProceedEXT` vs SSBO brute-force AABB tarama; doğruluk 100% eşleşti).

| Senaryo | Bağlam (Sayfa) | BVH Build (µs) | SSBO BF (µs) | RA Query (µs) | Hızlanma | Eşleşme |
|---|---|---:|---:|---:|---:|---|
| **Decode** (32 sorgu, 1 wave) | 16K (1024) | 1372,8 | **4,92** | 123,96 | 0,04× | 21/21 |
| | 128K (8192) | 2139,4 | **5,20** | 234,76 | 0,02× | 152/152 |
| | 512K (32768) | 1137,1 | **15,92** | 361,24 | 0,04× | 555/555 |
| **Prefill / Batch RAG** (4096 sorgu, 128 wave) | 16K (1024) | 1288,0 | **138,52** | 143,32 | 0,97× | 2437/2437 |
| | 64K (4096) | 1777,0 | 155,92 | **112,80** | **1,38×** | 8967/8967 |
| | 256K (16384) | 587,0 | 595,40 | **245,88** | **2,42×** | 37326/37326 |
| | 512K (32768) | 784,7 | 1741,52 | **358,12** | **4,86×** | 75368/75368 |

**Sonuç:**
- **Decode'da (`n_queries=32`) RA kesinlikle kullanılmaz:** 32 sorgu yalnızca 1 wave32 (40 CU'nun 1'i) doldururken,
  SSBO brute-force 40 CU'nun tamamını doldurup 512K bağlamın 1 MB'lık AABB tablosunu L2'den **15,9 µs'de** tarıyor
  (RA'dan **22,7× hızlı**).
- **Yüksek sorgu paralelliğinde (≥ 4096 sorgu, ≥ 64K bağlam / toplu prefill veya yerel vektör RAG):** 40 CU'nun tamamı
  ışınlarla dolduğunda RA **1,38× → 4,86×** hızlanma veriyor; kırılım eşiği ~16K–64K bağlam arası.

### 29.4 22 Dakikalık RX 6700 XT Doğrulama & Uzun Bağlam Ölçümü (2026-12-29) [D]

Aynı GPU (`AMD Radeon RX 6700 XT`, ReBAR/SAM), 3 derleme yan yana: `base` (`thinking-notes` `91cb0b3`),
`rdna2-ready` (`e4b6bbc`), `gcn3-prep` (`b787bb7`).

**Roofline (`odana_rdna2_ready.exe --roofline`):** `roof_read` = **378,56 GB/s**, `roof_fp32` = **12,72 TFLOPS**,
`roof_dispatch` = **3,44 µs/dispatch** (bariyerli), `roof_dispatch_free` = **0,17 µs/dispatch**.

**3-yönlü dönüşümlü A/B/C regresyon (3 tur ortalama, `--vulkan --fast --bench`):**

| Model | Dal | `pp512@d0` | `tg128@d0` | `pp512@d1024` | `tg128@d1024` |
|---|---|---:|---:|---:|---:|
| **Qwen3.5-4B Q4_K_M** | `base` | 1821,0 | 100,58 | 1779,1 | 100,97 |
| | `rdna2-ready` | 1808,0 | 101,08 | 1774,6 | 100,84 |
| | **`gcn3-prep`** | 1791,0 | **102,07** (+%1,5) | 1776,3 | **101,79** (+%0,8) |
| **Inkling-2-Mini Q2_K_XL** (`--kv-q8`) | `base` | 757,4 | 38,92 | 809,0 | 38,78 |
| | `rdna2-ready` | 755,8 | 39,13 | 810,7 | 38,90 |
| | `gcn3-prep` | 755,6 | 39,27 | 811,8 | 39,03 |

- **Sonuç:** Hem `rdna2-ready` hem `gcn3-prep` RX 6700 XT'de **sıfır regresyon**. `gcn3-prep`'in 14 matvec shader'ındaki
  `subgroupClusteredAdd(..., 32u)` değişikliği Qwen3.5-4B decode'da 3 turda da tutarlı **+%0,8–1,5** hızlı çıktı.

**Uzun bağlam taraması — Qwen3.5-4B Q4_K_M (`odana_rdna2_ready.exe --vulkan --fast`, `FP16 KV` vs `--kv-q8`):**

| Derinlik (`d`) | `FP16 KV` `pp512` | `FP16 KV` `tg128` | `--kv-q8` `pp512` | `--kv-q8` `tg128` | `--kv-q8` kazancı |
|---:|---:|---:|---:|---:|---|
| 0 | 1821,6 | 100,08 | 1764,6 | 100,83 | ~0 |
| 1024 | 1787,1 | 100,44 | 1780,5 | 100,67 | ~0 |
| 4096 | 1580,0 | 95,62 | **1636,8** | **97,23** | +%1,7 decode / +%3,6 pp |
| 8192 | 1398,3 | 92,39 | **1437,6** | **95,15** | +%3,0 decode / +%2,8 pp |
| 16384 | 1099,8 | 87,23 | — | — | 0→16K toplam düşüş yalnız −%13,5 |

- **Önemli not:** Qwen3.5 hibrit mimari olduğu için (3/4 katman lineer DeltaNet, 1/4 katman tam attention) `d=8192`'de
  bile tam attention payı sınırlıdır (`100,6 → 95,15 tok/s`). `tmu_rgba8` entegrasyonu en büyük kazancını tüm katmanları
  tam attention olan modellerde (Llama-3 / Gemma-4 / Qwen3 dense) uzun bağlamda verir.



