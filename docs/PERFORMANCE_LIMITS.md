# Performans Limitleri ve Kaçış Yolları (RDNA2 / RX 6700 XT)

Bu doküman, `odana` yerel Vulkan (`--fast`) arka ucundaki her çekirdek sınıfı ve sistem düzeyi darboğaz için:
1. **Ham donanım tavanını** (`--roofline` ile ölçülen),
2. **Komut karışımı ve algoritma gereği gerçekçi fiziksel tavanı**,
3. **Mevcut ölçülen durumu** (`RESEARCH.md` bölüm 11.4–11.11, Qwen3-1.7B Q4_K_M, RX 6700 XT),
4. **Bu sınırlardan çıkış (kaçış) yollarını**

tek yerde derler. İşaretler `RESEARCH.md` ile aynıdır: **[D]** = bizim ölçümümüz / ISA dökümü / RDNA2 mimari verisiyle doğrulandı, **[U]** = analitik tahmin / henüz ölçülmedi.

> **Durum (2026-12-05):** İlk taslak Gemini tarafından yazıldı, Claude tarafından `RESEARCH.md` ve shader kaynağıyla
> karşılaştırılıp düzeltildi: decode matvec sayıları `--fast` ölçümüyle (11.11) güncellendi, kaynakta yalnız "beklenen"
> olan çarpanlar [U]'ya çekildi, ölçülmemiş öneriler (Q6_K tamsayı ölçek, açık LDS) bedelleriyle birlikte yazıldı.
> Komut karışımı tavanları **formata bağlı** tavanlardır; sahibinin çıtası (ölçülen ham tavanın %80'i) değişmez, bu
> tavanlar yalnız o çıtaya hangi format değişikliğiyle (ör. `Q8_K`) ulaşılacağını gösterir.

---

## 1. Donanım Temeli (AMD Radeon RX 6700 XT — Navi 22 / RDNA2)

| Kaynak | Ölçülen / Mimari Değer | İşaret | Not |
|---|---:|---|---|
| Hesaplama birimi | 40 CU = 80 SIMD32 (2560 şerit) | [D] | Wave32 yerel genişlik |
| VALU çıkarma oranı | **1 VALU / saat / SIMD32** | [D] | RDNA2’de dual-issue VALU yok (RDNA3’te geldi) |
| Transandantal / `v_mul_lo_u32` | **1/4 oranlı** (4 çevrim) | [D] | `v_exp_f32`, `v_rcp_f32`, 32-bit tam sayı çarpma |
| LDS bant genişliği | 32 bank × 4 B = 128 B/saat/WGP (64 KB/CU) | [D] | Bank çakışması erişimi serileştirir |
| VRAM okuma tavanı (`roof_read`) | **380 GB/s** (üretici: 384 GB/s) | [D] | 512 MB tampon (Infinity Cache dışı) |
| FP32 FMA (`roof_fp32`) | **12,86 TFLOPS** | [D] | Yük altında ~2,51 GHz |
| FP16→FP32 dot2 (`roof_mix`, `v_dot2_f32_f16`) | **25,6 TFLOPS** | [D] | `2 × FP32`; dikkat çekirdeklerinin tavanı |
| int8 DP4A (`roof_int8`, `v_dot4_i32_i8`) | **51,4 TOPS** | [D] | `4 × FP32`; MMQ çekirdeklerinin tavanı |

**Temel ilke:** RDNA2’de `v_dot4_i32_i8` ve `v_dot2_f32_f16` ayrı bir matris çekirdeğinde değil, standart VALU boru hattında koşar. Bu nedenle çekirdek içindeki **her tek `dot`-dışı VALU komutu** (tip dönüşümü, ölçek çarpımı, bit kaydırma, maskeleme) doğrudan bir `v_dot4` veya `v_dot2` çevrimini çalar. Dolayısıyla "ham ALU tavanının %80’i" çıtası bellek-sınırlı çekirdeklerde geçerliyken, yoğun ölçekleme/açma içeren nicemlenmiş GEMM ve FlashAttention çekirdeklerinde **komut karışımı düzeltmeli efektif tavan** esas alınmalıdır.

---

## 2. Özet Tablo: Tüm Limitler

| Alan / Çekirdek | Ham Tavan | Fiziksel / Komut Tavanı | Ölçülen | Ana Darboğaz | Pratik Hedef [U] |
|---|---:|---:|---:|---|---:|
| **Q4_K MMQ** (`mul_mmq_q4k.comp`) | 51,4 TOPS | **34,3 TOPS** (%66,7) *(mevcut ISA: ~23,3 [U])* | **14,0 TOPS** *(k/v: 4,7)* | Tek-issue VALU + 32’lik blok ölçeği + paketle/aç + 2× bariyer + küçük `m` | 20–24 TOPS *(Q8_K ile ~30)* |
| **Q6_K MMQ** (`mul_mmq_q6k.comp`) | 51,4 TOPS | **31,6 TOPS** (%61,5) | **8,1 TOPS** *(v: ~3,5)* | 16’lık alt-blok ölçeği (5 VALU/8 dot4) + 210 B hizasız `LoadA` + 24,6 KB LDS | 16–20 TOPS |
| **Prompt FA** (`attention_fa_f16.comp`) | 25,6 TFLOPS | **~15,4 TFLOPS** (%60,2) | **7,0 TFLOPS** | `147 s_waitcnt` (LDS gecikmesi) + 3× bariyer + `v_exp_f32` (1/4 hız) + V transpoze | 11–14 TFLOPS |
| **Decode Dikkat** (`attention_dec_f16.comp`) | 380 GB/s | **~350 GB/s** (%92) | **347 GB/s (%91)** | **Tavana ulaşıldı** (GDDR6 okuma sınırı) | *KV nicemleme ile 2–4×* |
| **Decode Matvec** (`linear_q4k/q6k_dp4a.comp`) | 380 GB/s | **~340 GB/s** (%89) | **271–366 GB/s** *(`--fast`, 11.11; şekil başına profil yok)* | Şekil başına `--fast` profili eksik; aday nedenler: küçük grid, hizasız Q6_K okuma, tam bariyerler | 300–340 GB/s (`tg128` ~260+ t/s) |
| **Küçük Çekirdekler & Bariyerler** | Gecikme | ~1–2 µs/bariyer | ~0,5–0,7 ms/adım | Her dispatch sonrası tam bariyer (pipeline drain) | ~0,2 ms/adım |
| **Sistem / Algoritma** | — | — | 16k prompt: 12 s (yeniden) / `tg` ≤ 380 t/s | Önek tekrarı, 1 token/ağırlık okuması, DeltaNet taraması | Önek: 10–100× [U], spekülatif: 1,5–2× [U] |

---

## 3. Çekirdek Bazında Hesaplar ve Kaçış Yolları

### 3.1 Q4_K Prompt GEMM (`native/vulkan/shaders/mul_mmq_q4k.comp`)

#### Matematiksel alt sınır (51,4 → 34,3 TOPS)
Q4_K × Q8_1 çarpımında hem ağırlık alt-bloğu (`sc`, `min`) hem aktivasyon bloğu (`d_x`, `s_x`) **her 32 değerde bir** değişir. Bir `(satır m, token c)` çıktısı için her 32 değerlik blok (`8` adet `v_dot4_i32_i8`) sonunda:

$$Y_{m,c} \mathrel{+}= (d_m \cdot sc_{m,b}) \cdot d_{x,c,b} \cdot \text{float}\!\left(\sum_{g=0}^{7} \text{dot4}\right) \;-\; (d_{\min,m} \cdot \min_{m,b}) \cdot s_{x,c,b}$$

`d_{x,c,b}` her 32 değerde değişen FP16 bir ölçek olduğu için toplam `int32`’de bir sonraki bloğa taşınamaz. Her **8 `v_dot4`** başına zorunlu minimum VALU komutları:
1. `v_cvt_f32_i32` (`float(q)`) — 1 VALU
2. `v_mul_f32` (`ds.x * dm.x`) — 1 VALU
3. `v_fma_f32` (`sums += scale * float(q)`) — 1 VALU
4. `v_fma_f32` (`sums -= dm.y * ds.y`) — 1 VALU

$$\text{Mutlak fiziksel tavan} = \frac{8}{8 + 4} \times 51{,}4 = \mathbf{34{,}3\text{ TOPS}} \;(\%66{,}7)$$

Sıfır bellek gecikmesi, sıfır LDS maliyeti ve sıfır nibble açma varsayılsa bile **Q8_1 aktivasyonla ve bu
epilogla** %80 (41,1 TOPS) erişilemez. Bu formata bağlı bir tavandır, mutlak değil: `dm.y * ds.y` terimi `v_dot2_f32_f16`
ile iki blokta bir biriktirilirse (−0,5 VALU) ve ölçek tam sayı `v_mad_i32_i24` ile (tam hız) uygulanıp `d` süper blok
başına bir kez çarpılırsa tavan biraz yükselir; %80'i asıl açan aktivasyonu `Q8_K`'ya taşımaktır (aşağıda). [U]

#### Mevcut ISA komut tavanı (34,3 → ~23,3 TOPS) [U]
`kBM = 128`, `kBN = 32`, `kTM = 4`, `kTN = 8`, `kBkStep = 4` döngüsünde her 32 değerlik blok (`i`) için:
* `256` `v_dot4_i32_i8` (4 blokta **1024 `dot4`**)
* `128` epilog VALU (`float(q)`, ölçekler, 2× FMA × 32 çıktı)
* `48` nibble açma VALU (`shAq` 4-bit paketli saklandığı için her blokta `& 0x0f0f0f0f` ve `(>> 4) & 0x0f0f0f0f`)
* `16–24` `unpackHalf2x16` VALU (`shB` başlıkları)
* Üstüne her 4 blokta bir `LoadA` (`ScaleMinK4`, `PackNibbles`, `float`) + `LoadB` (`slot / 36`) + `ds_read`/`ds_write`.

`RESEARCH.md` `11.9` ISA ölçümü: Tuzak 3 öncesi 1024 `dot4`’e 3277 komut vardı [D]. 1024 fazladan `v_add` kalktığı
varsayılırsa **~2253 komutta 1024 `dot4`** kalır → `1024 / 2253 = %45,4` → **~23,3 TOPS**. Bu bir çıkarma hesabıdır;
düzeltme sonrası ISA dökümü alınmadı [U].

#### 23,3 → 14,0 TOPS (ve `k`/`v`’de 4,7 TOPS) düşüş nedenleri
* **Çifte iş:** `LoadA` nibblaları açıp `PackNibbles` ile tekrar paketliyor, iç döngü her blokta yeniden açıyor.
* **Senkronizasyon ve bellek gecikmesi:** Her 128 K değerinde 2× `barrier()`, çift tampon (double-buffering) yok; `LoadB` tekil `uint` (`buffer_load_dword`) okuyor.
* **Küçük matris (`1024×2048`):** `1024/128 × 512/32 = 128` WG (40 CU’ya 3,2 WG/CU) — GPU dolmuyor.

#### Kaçış yolları
1. **Aynı formatta (Q8_1) — hedef 20–24 TOPS [U]:**
   * `shAq`’ı LDS’de açılmış `int8x4` saklamak (192 VALU/döngü tasarruf). **Bedeli:** LDS 16,6 → 24,5 KB, CU başına
     iş grubu 3 → 2 (SIMD başına 6 → 4 dalga). 11.6'da doluluğun belirleyici olduğu görüldü; net kazanç ölçülmeden
     varsayılamaz. Daha ucuz alternatif: `LoadA`'daki aç → `PackNibbles` → yeniden aç çifte işini, alt blokları
     yükleme anında doğru sırada yazarak kaldırmak (LDS boyutu değişmez).
   * `LoadA`/`LoadB` için çift tampon + `LoadB` vektörlü okuma.
   * `dm.y * ds.y` terimini iki blokta bir `v_dot2_f32_f16` ile biriktirmek (0,5 VALU/blok tasarruf).
   * `rows ≤ 1024` için `kBM = 64` varyantı (2× WG) veya `q+k+v` / `k+v` birleştirme.
2. **34,3 TOPS duvarını delmek için (format değişikliği) — hedef ~28–32 TOPS [U]:**
   * Aktivasyonu `Q8_1` (32 değer) yerine **`Q8_K` (256 değer)** olarak nicemlemek: `d_x` ve `float` dönüşümü 8× seyrekleşir, matematiksel tavan ~41 TOPS’a çıkar. *(Bedel: daha kaba blok ölçeği → gerçek modelde KL `< 0,01` doğrulaması zorunlu.)*

---

### 3.2 Q6_K Prompt GEMM (`native/vulkan/shaders/mul_mmq_q6k.comp`)

#### Matematiksel alt sınır (51,4 → 31,6 TOPS)
Q6_K’da ölçekler **16 değerde bir** (`sc0`, `sc1`) değişir. Her 32 değer (`8` `v_dot4` = 4 `q0` + 4 `q1`) için:
* 2× `v_cvt_f32_i32` (`float(q0)`, `float(q1)`) + `v_mul_f32` (`sc0 * float(q0)`) + `v_fma_f32` (`+ sc1 * float(q1)`) + `v_fma_f32` (`sums += dx * ...`) = **5 zorunlu VALU**.

$$\text{Mutlak fiziksel tavan} = \frac{8}{8 + 5} \times 51{,}4 = \mathbf{31{,}6\text{ TOPS}} \;(\%61{,}5)$$

*(Ölçülmemiş not [U]: `sc0 * q0 + sc1 * q1`’i tam sayıda hesaplamak, derleyici `v_mul_lo_u32` (1/4 oranlı) üretirse
yavaşlatır. Ama işlenenler 24 bite sığıyor (`sc` int8, `q0`/`q1` ≤ 16 × 127 × 32 ≈ 65 bin); derleyici bunu görürse
tam hızlı `v_mad_i32_i24` üretir ve blok başına 5 yerine 4 VALU kalır (8/12 × 51,4 = 34,3 TOPS). ISA dökümüyle
denenmeli.)*

#### Mevcut 8,1 TOPS’un nedenleri
* **Ağır `LoadA`:** 210 baytlık super-block 4-bayt hizalı değil → her blokta 24× dallanmalı `LoadU32HalfAligned` + 8× `LoadI8` + 32× `MinusThirtyTwo`.
* **Yazmaç ve LDS baskısı:** `ql[16]` + `qh[8]` = 24 ek VGPR; LDS 24,6 KB (`shAlo` 8 KB + `shAhi` 8 KB + `shAsc` 4 KB + `shB` 4,6 KB).

#### Kaçış yolları — hedef 16–20 TOPS [U]
1. `VK_KHR_16bit_storage` (`uint16_t` buffer) veya `uvec4` hizalı okuma + şeritler arası karıştırma ile `LoadU32HalfAligned` dallanmasını kaldırmak.
2. `LoadA` yükünü 2 iş parçacığına bölmek (`ql`/`qh` VGPR baskısını yarıya indirir) + çift tampon.
3. `1024×2048` (`v`) için `kBM = 64` varyantı.

---

### 3.3 Prompt FlashAttention (`native/vulkan/shaders/attention_fa_f16.comp`)

#### Komut karışımı tavanı (25,6 → ~15,4 TFLOPS) [D]
Her 32 anahtarlık (`kBk = 32`) karoda 32 sorgu satırı × 128 boyut için:
* Yararlı iş: `512` `v_dot2` (`Q·Kᵀ`) + `512` `v_dot2` (`P·V`) = **1024 `v_dot2_f32_f16`**.
* Zorunlu ek iş: online softmax (`10× v_exp_f32` = **40 çevrim** çünkü 1/4 oranlı, `subgroupClusteredMax`/`Add`, 32× `o *= alpha`), `LoadKV` + `V` transpozu + 3× `barrier()`.
* Sizin ISA ölçümünüz (`RESEARCH.md` `11.10`): döngüde ~1700 komutta 1024 `v_dot2` → `1024 / 1700 = %60,2` → **15,4 TFLOPS** (sıfır bekleme tavanı).

#### 15,4 → 7,0 TFLOPS düşüş nedenleri [D]
* ISA’da **`147 s_waitcnt`**: `Q·Kᵀ` ve `P·V` döngüleri her 4 `dp`/`jp` adımında LDS’den `uvec4` okuyup hemen kullanıyor; LDS gecikmesi gizlenmiyor.
* Her 32 anahtarda **3× `barrier()`** ve `30,2 KB LDS` (CU başına 2 WG).

#### Kaçış yolları — hedef 11–14 TFLOPS [U]
1. **LDS yazılım boru hattı (register prefetch):** `Q·Kᵀ` ve `P·V` döngülerinde bir sonraki `dp + 4` / `jp + 4` `uvec4` grubunu mevcut `v_dot2`’lerden önce yüklemek (`147 s_waitcnt`’yi gizler).
2. `shK` / `shVt` / `shP` LDS alanlarını örtüştürmek veya çift tamponlamak (bariyer sayısını azaltır).
3. Kısa prompt + uzun bağlamda (ör. `n = 64 @ d16384`) **Split-K** ile 40 CU’yu doldurmak.

---

### 3.4 Uzun Bağlam Decode Dikkati (`native/vulkan/shaders/attention_dec_f16.comp`)

* **Durum [D]:** **347 / 380 GB/s (%91,3)** — fiziksel GDDR6 okuma tavanına ulaşıldı. Çekirdek optimizasyonuyla buradan anlamlı ek kazanç beklenmez.
* **Tek kaçış yolu (okunan baytı azaltmak):**
  * **KV önbelleği nicemleme:** FP16 → **Q8_0** (2× daha az bayt → uzun bağlam decode dikkatinde ~1,8× hız) veya **Q4_0** (4× daha az bayt → ~3× hız). `d16384`’te decode’un %56’sı dikkat olduğu için doğrudan `tg128` hızını belirgin artırır *(KL doğrulaması şart)*.

---

### 3.5 Decode Ağırlık Matvec’leri (`linear_q4k_dp4a.comp`, `linear_q6k_dp4a.comp`)

#### Ölçülen açık
* **`--fast` (asıl yol) [D]** (`RESEARCH.md` 11.11, d16384): ağırlık matvec'leri **271–366 GB/s** (%71–96); bu
  adımda ~4,2 ms süren kısım tavanda ~2,7 ms sürerdi. d0'da `tg128` 230–232, llama.cpp 234–236. Şekil başına
  `--fast` profili **henüz alınmadı**; hangi şeklin en zayıf olduğu bilinmiyor.
* **`exact` yol, eski profil [D]** (`RESEARCH.md` 11.4–11.5; damgalar süreleri şişiriyor, yalnız oranlar geçerli):
  `lm_head` Q6_K 349 GB/s, `gate_up` 296, `down` 247–248, `o` 216, **`v` Q6_K 87 GB/s** (llama.cpp 117 µs, biz 279 µs).
  Bu sayılar `linear_q6k.comp` içindir, `linear_q6k_dp4a.comp` için değil; `--fast`'ta aynı açığın olduğu
  varsayılmamalı.

#### Neden sınırlı olabilir? [U] (`--fast` profiliyle doğrulanacak)
1. **Küçük matrislerde yetersiz paralellik + önden yükleme yok:** `linear_q6k_dp4a` `local_size_y = 4` kullanıyor; `v` (1024×2048) için yalnız 256 WG ve satır başına 8 süper blok; bellek gecikmesini örtecek önden yükleme yok.
2. **Hizasız skaler okuma:** `linear_q6k_dp4a.comp` her blokta dallanmalı `LoadU32HalfAligned` + tekil `uint` okuma yapıyor.
3. **Tam bariyerler (`RESEARCH.md` 11.5):** Bizim duvar süremiz (4,83 ms) damgalı GPU toplamına (4,70 ms) eşit; llama.cpp’nin duvar süresi (4,24 ms) damgalı toplamından (5,09 ms) kısa. Her dispatch sonrası tam bariyer küçük çekirdeklerin üst üste binmesini engelliyor.

#### Kaçış yolları — hedef 300–340 GB/s (`tg128 @ d0` ~260–280 t/s) [U]
1. `rows ≤ 2048` için **`rows_per_wg = 1` veya `2`** + **2 tur önden yükleme** (`attention_dec_f16`’yı 192 → 347 GB/s yapan aynı teknik).
2. Q6_K’da `uint16_t` / vektörlü okuma ile `LoadU32HalfAligned` dallanmasını kaldırmak.
3. **Bağımlılık tabanlı bariyer (barrier coalescing):** Bağımsız projeksiyonlar (ör. Q4_K `q`/`k` ile Q6_K `v`) arasına tam bariyer koymamak.

---

### 3.6 Küçük Çekirdekler ve Komut Kuyruğu Gecikmesi

* **Durum [D]:** `attention_reduce` (309–390 µs), `rms_norm` (57 çağrı, 128 µs → ~2,2 µs/çağrı), `silu_mul`, `qk_norm_rope_kv16`, `quantize_q8_1` bellek/ALU’dan değil **dispatch + bariyer boşaltma gecikmesinden** (çağrı başı ~2–4 µs) sınırlı.
* **Kaçış yolları:**
  1. `silu_mul + quantize_q8_1` birleştirmek (ara FP32 tamponu + 28 dispatch + 28 bariyer kalkar).
  2. `attention_reduce + quantize_q8_1` birleştirmek (`o_proj` doğrudan Q8_1 alır; 28 dispatch + 28 bariyer kalkar).
  3. Sabit boyutlu decode adımında önceden kayıtlı ikincil komut tamponu (CPU gönderim yükünü sıfırlar).

---

## 4. Çekirdek-Üstü Sistem Limitleri (En Büyük Çarpanlar)

Hiçbir RDNA2 çekirdeğinin fiziksel olarak aşamayacağı duvarlar yalnız **algoritma değişikliğiyle** aşılır:

| Duvar | Fiziksel Sınır | Kaçış Yolu | Beklenen Çarpan |
|---|---|---|---:|
| **Çok turlu prompt tekrarı** | 4500 t/s ile bile 16k prompt = 3,5 s | **Uygulama güdümlü önek anlık görüntüsü** (sistem + araç şeması + tur sonu KV & DeltaNet durumu) | **10–100×** [U] (`RESEARCH.md` 6: "beklenen", ölçülmedi) |
| **Decode bellek duvarı** | 1 GB ağırlık / 380 GB/s → mutlak tavan ~380 t/s | **Spekülatif çözümleme** (prompt-lookup / MTP): ağırlık 1 kez okunur, birden fazla token doğrulanır *(T2 determinizm testi şart)* | **1,5–2×** [U] (`RESEARCH.md` 7, doğrulanmamış tarama; bölüm 6: kısa cevaplarda kazanç az) |
| **Hibrit model (Qwen3.5 DeltaNet) prompt’u** | Token-token tarama = bellek + dispatch duvarı | **Parçalı (chunked WY/UT) DeltaNet** (~64 tokenlik parçalarla GEMM’e çevirme) | **5–20×** [U] (kaynaksız tahmin; uzun promptta) |
| **Uzun bağlam KV duvarı** | FP16 KV 380 GB/s’de doyuyor (`attention_dec_f16` %91) | **Q8_0 / Q4_0 KV nicemleme** | **1,8–3×** [U] |

---

## 5. Önceliklendirme Özeti

1. **En yüksek getirili sistem/ürün işleri (çekirdeklerden önce):**
   * Gerçek modelde `--fast` **KL ıraksaması (`< 0,01`)** doğrulaması (mevcut hızların varsayılan olabilmesi için kapı).
   * **`core/models/qwen35`** (DeltaNet + parçalı prompt) ve **önek anlık görüntüsü** (ince ayarlı model + beklenen 10–100× kaldıraç [U]).
2. **En yüksek getirili kısa çekirdek işleri (istenirse 1 turda):**
   * Önce **`--fast` decode için şekil başına profil** (hangi matvec 380 GB/s'nin altında kalıyor), sonra en zayıf
     matvec + **bağımlılık tabanlı bariyerler** (d0'da `tg128` 230 → llama.cpp'nin 234–236'sını geçmek).
   * `attention_fa_f16` **LDS prefetch** (`147 s_waitcnt` → 7’den 11–14 TFLOPS’a).
   * Uzun bağlam için **Q8_0 KV** (FP16 KV tavanını 2× aşar).
3. **Azalan getiri (şimdilik bekletilebilir):**
   * `mul_mmq_q4k`’yı 14’ten 22 TOPS’a veya `Q8_K`’ya taşımak (prompt’ta zaten llama.cpp’nin +%27–65 önündeyiz).
