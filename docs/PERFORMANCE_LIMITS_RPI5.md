# Performans Limitleri ve Kaçış Yolları (Raspberry Pi 5 / BCM2712)

Bu doküman, `odana`’nın üçüncü hedefi olan **Raspberry Pi 5** (`ARCHITECTURE.md` bölüm 1.4) için donanım tavanlarını, CPU / GPU / NPU karşılaştırmasını, Mesa `v3dv` sınırlarını ve kaçış yollarını derler. **[D]** doğrudan bu Pi 5 (`yesil`) üzerinde ölçülen değerlerde, kaynağı `RESEARCH.md` bölüm 12'de verilen bilgilerde ya da mimari tanımından doğrudan hesaplanan tavanlarda kullanılır; kaynaksız veya tahmini hedefler **[U]**'dur.

> **Durum (2026-12-19):** Pi 5 (`yesil`, `Linux 6.18.50+rpt-rpi-2712`, `Mesa 26.2.2-1~bpo13+0~rpt1`) üzerinde CPU roofline, V3D 7.1.7.0 roofline, `vulkaninfo` ve `llama.cpp` karşılaştırması **bizzat ölçüldü**. Önceki 2026-12-05 taslağındaki `[U]` bant genişliği ve eski Mesa `v3dv` sınırları (16 KB LDS, `shaderFloat16` kapalı) güncellendi; ayrıntılı sonuçlar `RESEARCH.md` bölüm 39'dadır.

---

## 1. Donanım Temeli (Broadcom BCM2712 — Raspberry Pi 5)

| Bileşen | Özellik / Tavan | İşaret | Not |
|---|---|---:|---|
| **Bellek veri yolu** | 32-bit LPDDR4X-4267 → **17,07 GB/s** teorik | [D] | CPU ve GPU **aynı 32-bit yolu paylaşır** |
| **Ölçülen CPU okuma bant genişliği** | **12,67 GB/s** (64 MiB); 64K/256K/1M/4M/16M/64M: **6,73 / 10,78 / 9,75 / 12,65 / 12,73 / 12,67 GB/s** | [D] | `odana --fast --roofline --threads 4` (teorik tavanın %74,2'si) |
| **Ölçülen CPU bariyer gecikmesi** | **0,52 µs/dispatch** | [D] | `CpuPool` (`seq_cst` Dekker el sıkışması + spin) |
| **CPU** | 4× ARM Cortex-A76 @ 2,4 GHz (ARMv8.2-A, `ondemand` 1,5–2,4 GHz) | [D] | 64 KB L1D / çekirdek; 512 KB L2 / çekirdek; 2 MB ortak L3 |
| **CPU ISA uzantıları** | `fp asimd fphp asimdhp asimddp` (**`SDOT`/`UDOT`**, **FP16 NEON**) | [D] | **`i8mm` (`SMMLA`) ve `BF16` YOK** (ARMv8.6-A’da geldi) |
| **CPU FP32 tavanı (teorik / ölçülen)** | **153,6 GFLOPS** / **0,15 TFLOPS** (%97,7) | [D] | 2× 128-bit ASIMD / çekirdek |
| **CPU FP16 tavanı (teorik / ölçülen)** | **307,2 GFLOPS** / **0,30 TFLOPS** (%97,7) | [D] | Attention (dikkat) için kritik |
| **CPU int8 tavanı (teorik / ölçülen)** | **614,4 GOPS** / **0,60 TOPS** (%97,7) | [D] | 2 `SDOT`/çevrim/çekirdek |
| **GPU (VideoCore VII / V3D 7.1.7.0)** | `Mesa 26.2.2`: **12,49 GB/s** okuma, **27,69 µs** dispatch (`23,62 µs` free), **0,10 TFLOPS FP16**, **0,18 TFLOPS mix**, **0,01 TOPS int8** | [D] | `odana_vk --vulkan --fast --roofline` (`ODANA_MAX_CONTEXT=512 ODANA_VK_ROOF_MB=16 ODANA_VK_ROOF_ITERS=128`); `roof_fp32` 0,00 TFLOPS |
| **NPU** | Yerleşik yok (PCIe ×1 üzerinden isteğe bağlı Hailo) | [D] | Sahibinin Pi'sinde kart yok (bölüm 4.4; sahibi teyit etti) |
| **Çekirdek sayfa boyutu** | `kernel_2712`: **16 KB sayfa** (`getconf PAGESIZE = 16384`), GLIBC `2.41` | [D] | `yesil` üzerinde ölçüldü; `MADV_HUGEPAGE` kazanç vermedi (`3,38 → 3,36 tok/s`) |

---

## 2. Büyük Mimari Sonuçlar (Ölçümlerle Doğrulandı)

1. **Pi 5’te ana hesaplama motoru açık ara CPU’dur (V3D GPU değil) [D]:**
   * CPU’nun ölçülen int8 `SDOT` tavanı (**0,60 TOPS**), V3D 7.1.7.0’ın ölçülen `roof_int8` tavanının (**0,01 TOPS**) **~60 katıdır**; CPU FP16 (**0,30 TFLOPS**), V3D FP16’nın (**0,10 TFLOPS**) **3 katıdır**.
   * CPU bariyer/dispatch maliyeti (**0,52 µs**), V3D Vulkan dispatch maliyetinden (**27,69 µs**; free **23,62 µs**) **~53 kat** düşüktür.
   * Gerçek model ölçümünde `odana_vk` (`Qwen3-1.7B`, `ODANA_MAX_CONTEXT=2048 --vulkan --fast`) `pp5` **0,44 tok/s**, `tg4` **0,48 tok/s** (yükleme `4,49 s`, `"Paris. The capital"`) verdi — yani CPU `cpu-fast`'ten decode'da **~20×**, prompt'ta **~85×** yavaş.
   * Aynı 12,5–12,7 GB/s LPDDR4X veri yolunu paylaştıkları için decode'da V3D'ye iş taşımak anlamsızdır; **bu ölçümle V3D için ayrı gölgelendirici yolu yazılmamasına kesin olarak karar verildi.**

2. **`Mesa 26.2.2` (`v3dv`, V3D 7.1.7.0) gerçek sınırları [D]:**
   2026-12-05'te eski Mesa kaynağından alınan sınırlar Pi 5 üzerinde `vulkaninfo` ve `odana_vk` ile yeniden ölçüldü; birkaçı güncellenmiş:
   * `maxComputeSharedMemorySize = 32768` (**32 KB**, eski kaynaklardaki 16 KB değil).
   * `maxComputeWorkGroupInvocations = 256`, `subgroupSize = 16` (**32 değil** → `linear_*_dp4a.comp`'taki `gl_SubgroupSize == 32u` kontrolü yine yavaş yola düşer).
   * `shaderFloat16 = true`, `storageBuffer16BitAccess = true`, `storageBuffer8BitAccess = true`.
   * `shaderIntegerDotProduct = true` (ancak ölçülen `roof_int8` yalnız **0,01 TOPS**).
   * `timestampComputeAndGraphics = true`, `timestampPeriod = 1 ns`.
   * Varsayılan 65K bağlamda 8 GB RAM'li Pi'de eager FP16 KV (`~7,5 GB`) `MESA: Failed to allocate device memory for BO` hatası verir; küçük bağlamla (`ODANA_MAX_CONTEXT=512`) ve kısa roofline boyutlarıyla (`ODANA_VK_ROOF_MB=16 ODANA_VK_ROOF_ITERS=128`) hatasız çalışır.

3. **Hailo NPU arka ucu yazılmayacak** (sahibinin kartı yok [D]; aşağıdaki Hailo ürün bilgileri kaynaksız [U]):
   * Hailo-8 / 8L yalnız görüntü (CNN) modelleri içindir.
   * Hailo-10H (AI HAT+ 2) Qwen dahil küçük LLM’leri çalıştırabilir, **ancak** doğrudan `.gguf` çalıştırmaz: x86 host’ta Hailo Dataflow Compiler ile kapalı **`.hef`** biçimine derlenmesi gerekir ve HailoRT dışarıdan keyfi `matmul`/`attention` operatörü sunmaz. `ARCHITECTURE.md` bölüm 1.4 kuralı gereği GGUF hedefimize uymadığı için ayrı arka uç yazılmaz.

---

## 3. Özet Tablo: Pi 5 Performans Tavanları (Ölçülen `cpu-fast` `SDOT` + `FP16`)

| İş Yükü / Model | Bağlı Olduğu Duvar | Ham Tavan [D] | Ölçülen `odana cpu-fast` [D] | `llama.cpp` [D] |
|---|---|---:|---:|---:|
| **Decode — Qwen3-1.7B Q4_K_M** (~1,03 GB) | 32-bit LPDDR4X (**12,67 GB/s**) | ~12,3 tok/s | **9,75 tok/s** *(d0 prob 10,41; d40K 2,53)* | 8,84 tok/s |
| **Decode — Qwen3.5-4B Q4_K_M** (~2,5 GB) | 32-bit LPDDR4X (**12,67 GB/s**) | ~5,0 tok/s | **3,63 tok/s** *(§39: 3,76; d130K 1,57)* | 3,18 tok/s |
| **Decode — Qwen3.5-2B Q4_K_M** (~1,28 GB) | 32-bit LPDDR4X (**12,67 GB/s**) | ~9,9 tok/s | **7,98 tok/s** *(RSS 1,53 GiB, ctx 256K)* | 7,32 tok/s *(RSS 2,67 GiB)* |
| **Decode — Qwen3.5-0.8B Q4_K_M** (~0,53 GB) | 32-bit LPDDR4X (**12,67 GB/s**) | ~23,9 tok/s | **17,14 tok/s** *(RSS 0,79 GiB, ctx 256K)* | — |
| **Prompt (`pp532`) — Qwen3-1.7B Q4_K_M** | CPU `SDOT` (**0,60 TOPS**) | ~180 tok/s | **90,1 tok/s** *(471 token, §44; §42: 51,22)* | 49,5 tok/s |
| **Prompt (`pp532`) — Qwen3.5-4B Q4_K_M** | CPU `SDOT` (**0,60 TOPS**) | ~77 tok/s | **36,8–37,4 tok/s** *(483 token, §44; §42: 20,58)* | 19,0 tok/s |
| **Prompt (`pp532`) — Qwen3.5-2B Q4_K_M** | CPU `SDOT` (**0,60 TOPS**) | ~148 tok/s | **51,91 tok/s** | 47,61 tok/s |
| **Prompt (`pp532`) — Qwen3.5-0.8B Q4_K_M** | CPU `SDOT` (**0,60 TOPS**) | ~360 tok/s | **125,92 tok/s** | — |
| **Prompt Dikkati (CPU FP16)** | CPU `asimdhp` (**0,30 TFLOPS**) | 307 GFLOPS | *GQA gruplu NEON + SDOT Q8_0 KV* | — |
| **Uzun Bağlam KV (Q8_0, demand-paged)** | 32-bit LPDDR4X (**12,67 GB/s**) | 12,67 GB/s | `ctx 40K` (1.7B) / `155–181K` (4B) / **`256K`** (2B, 0.8B) | `ctx 4K` (RSS 1,75–1,96× büyük) |

---

## 4. Darboğazlar ve Kaçış Yolları

### 4.1 Decode: 32-bit LPDDR4X Bellek Duvarı (~12 GB/s)
* **Neden sınırlı:** Model ağırlıkları L3’e (2 MB) sığmaz; her token üretiminde bütün ağırlık LPDDR4X’ten 1 kez okunur. 4 Cortex-A76 çekirdeği 12 GB/s’yi kolayca doyurur.
* **Kaçış yolları:**
  1. **Sayfa boyutu ve büyük sayfalar [D]:** Raspberry Pi OS'un varsayılan `kernel_2712` çekirdeği **16 KB
     sayfa** kullanıyor (`getconf PAGESIZE = 16384`), yani 4 KB'a göre TLB baskısı 4 kat düşük. `madvise(MADV_HUGEPAGE)`
     (`ODANA_CPU_THP=1`) Pi 5 üzerinde ölçüldü ve kazanç vermedi (`3,38 → 3,36 tok/s`); varsayılan olarak kapalı tutuldu.
     Kod `sysconf(_SC_PAGESIZE)` kullanır (`kernel8.img` 4 KB uyumlu).
  2. **Daha az bayt/parametre (nicemleme):** Decode hızı bayt/parametreyle ters orantılıdır. 4-bit (`Q4_K`) yerine 3-bit (`IQ3_XXS`) veya 2-bit üçlü (**Bonsai 2.5 `Q2_0`**, T-MAC/LUT çekirdeği) doğrudan ~1,5–2× decode hızı verir.
  3. **Q8_0 / Q4_0 KV önbelleği:** 12 GB/s duvarında uzun bağlam dikkat okumasını 2–4× küçültür.
  4. **Spekülatif çözümleme (prompt-lookup / MTP):** Ağırlığı bir kez okuyup birden fazla token doğrulamak, 12 GB/s duvarını aşmanın tek yoludur *(T2 determinizm doğrulamasıyla)*.

### 4.2 Prompt İşleme: Cortex-A76 `SDOT` + `Q4_K` Açma Maliyeti
* **Neden sınırlı:** `i8mm` yok; her 32 değerde `Q4_K` nibble açma (`AND`, `USHR`) + 6-bit ölçek çözme + `Q8_K` çarpımı 2× 128-bit ASIMD boru hattını paylaşır. Standart satır-sıralı `Q4_K` düzensiz erişimle L1/L2’yi (64 KB / 512 KB) verimsiz kullanır.
* **Kaçış yolları:**
  1. **Yükleme anında ağırlık yeniden paketleme (weight repacking — 4-satır şeritli düzen):** Ağırlıkları L1/L2 dostu 4×4 `SDOT` mikro-karolarına (4 çıktı satırı × 4 token = 16 akümülatör, ARM64’te 32 adet 128-bit NEON yazmacına tam oturur, taşma yok) dizmek. `llama.cpp`’de bu tek başına prompt’u ~2× hızlandırıyor.
  2. **Aktivasyonda `Q8_K` (256’lık blok):** RDNA2’den farklı olarak CPU’da `Q8_K` kullanmak doğal ve ucuzdur; `float` dönüşümü 32 yerine 256 değerde bir yapılır, `SDOT` verimliliği yükselir.
  3. **512 KB L2 karo boyutlandırması:** `BM × BK` karosunu çekirdek başına 512 KB L2 içinde tutmak (ortak 2 MB L3 çekişmesini önler).
  4. **Attention için `asimdhp` FP16 FlashAttention:** FP16 `FMLA 8H` (307 GFLOPS) FP32’nin 2 katıdır; KV’yi de FP16 tutarak hem bant genişliği hem hesap 2× iyileşir.

### 4.3 Çok Turlu Sohbet / Ajan İş Yükü (Pi 5’te En Kritik Kaldıraç)
* **Neden sınırlı:** `Qwen3.5-4B`’de 40 tok/s prompt hızıyla 4096 tokenlik bağlamı her tur yeniden işlemek **~102 saniye** sürer — etkileşimli kullanımda kabul edilemez.
* **Kaçış yolu:** **Uygulama güdümlü önek anlık görüntüsü (prefix checkpointing)** + **parçalı (chunked) DeltaNet**. Önek önbellekten yüklendiğinde yeni turun 30–50 tokeni **~1 saniyede** işlenir (**~100×** kazanç).

### 4.4 RAM ve Termal Kısıtlar (Sahibinin Donanımı)
* **Sahibinin Pi 5’i [D] (sahibi teyit etti, 2026-12-05):** **8 GB RAM**, standart kasadaki aktif soğutucu, **NPU / AI HAT yok**.
* **RAM (8 GB):** `Qwen3-1.7B Q4_K_M` (~1,03 GB) ve `Qwen3.5-4B Q4_K_M` (~2,5 GB) uzun bağlam KV önbelleği ve işletim sistemiyle birlikte swap’a düşmeden rahatça sığar. (7B Q4_K_M ~4,5 GB bile sığar; ancak 12 GB/s bellek duvarında decode ~2 tok/s’ye düşer.)
* **Termal:** Standart kasa fanı kısa/orta koşularda yeterli olur ama uzun süreli 4-çekirdek `SDOT` prompt yükünde 80–85 °C’ye yaklaşıp frekans düşürebilir (`vcgencmd measure_temp` / `get_throttled` ile ölçüm sırasında izlenmeli).
* **NPU:** Kart yok; Hailo desteği kesin olarak kapsam dışı.

---

## 5. Pi 5’e Geçerken Uygulama Sırası

1. **Ölçüm tabanı (ilk adım):** Pi 5’te CPU STREAM + `SDOT` roofline + `v3dv` `--roofline` + sıcaklık/throttling (`vcgencmd`) ölçmek.
2. **ARM64 NEON arka ucu (`core/backend/cpu_backend` + `SDOT`/`FP16` çekirdekleri):**
   * Zig 0.17.1 ile çapraz derleme (`-target aarch64-linux-gnu -mcpu=cortex_a76+dotprod+fp16`), QEMU (`qemu-aarch64`) üzerinde TDD testleri.
   * Önce `Q4_K × Q8_K` ve `Q6_K × Q8_K` `SDOT` matvec + 4×4 repacked GEMM + 4 iş parçacığı.
   * Ardından `asimdhp` FP16 FlashAttention + `MADV_HUGEPAGE`.
3. **V3D Vulkan (yalnız ölçüm haklı çıkarırsa):** 16 KB LDS ve `subgroupSize = 16` uyumlu küçük karo varyantı — sadece hibrit prompt ölçümü net kazanç (+%10+) verirse yazılır.
