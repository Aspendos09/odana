# Performans Limitleri ve Kaçış Yolları (Raspberry Pi 5 / BCM2712)

Bu doküman, `odana`’nın üçüncü hedefi olan **Raspberry Pi 5** (`ARCHITECTURE.md` bölüm 1.4) için donanım tavanlarını, CPU / GPU / NPU karşılaştırmasını, mevcut Vulkan çekirdeklerimizle uyumsuzluk noktalarını ve kaçış yollarını derler. Henüz Pi 5’te kendi ölçümümüz yapılmadı. **[D]** yalnız kaynağı `RESEARCH.md` bölüm 12'de verilen ya da mimari
tanımından doğrudan hesaplanan değerlerde kullanılır; kaynaksız veya çelişkili bilgiler ve tahmini hedefler **[U]**'dur.

> **Durum (2026-12-05):** İlk taslak Gemini tarafından yazıldı, Claude tarafından düzeltildi: kaynaksız [D]'ler [U]'ya
> çekildi, GPU ve bellek değerleri bulunan kaynaklara göre güncellendi, 16 KB sayfa (`kernel_2712`) düzeltmesi eklendi.
> `v3dv` sınırları Mesa kaynağından (Fuchsia yansısı) doğrulandı.

---

## 1. Donanım Temeli (Broadcom BCM2712 — Raspberry Pi 5)

| Bileşen | Özellik / Tavan | İşaret | Not |
|---|---|---:|---|
| **Bellek veri yolu** | 32-bit LPDDR4X-4267 → **17,07 GB/s** teorik | [D] | CPU ve GPU **aynı 32-bit yolu paylaşır** |
| **Pratik bellek bant genişliği** | **~9–14 GB/s** (bildirilen; STREAM değil) | [U] | Geerling: ilk yazılımla ~14, güncel donanım yazılımıyla 9,3 GB/s (RESEARCH 12). Pi'de STREAM ile ölçülecek; tablodaki ~12 GB/s varsayımdır |
| **CPU** | 4× ARM Cortex-A76 @ 2,4 GHz (ARMv8.2-A) | [D] | 64 KB L1I + 64 KB L1D / çekirdek; 512 KB L2 / çekirdek (2 MB); 2 MB ortak L3 |
| **CPU ISA uzantıları** | `asimddp` (**`SDOT`/`UDOT`**), `fphp`, `asimdhp` (**FP16 NEON**) | [D] | **`i8mm` (`SMMLA`) ve `BF16` YOK** (ARMv8.6-A’da geldi) |
| **CPU FP32 tavanı** | **153,6 GFLOPS** (`4 × 2,4 GHz × 2 boru × 4 × 2`) | [D] | 2× 128-bit ASIMD / çekirdek |
| **CPU FP16 tavanı (`asimdhp`)** | **307,2 GFLOPS** (`2 × FP32`) | [D] | Attention (dikkat) için kritik |
| **CPU int8 tavanı (`SDOT`)** | **614,4 GOPS** (0,614 TOPS; 2 `SDOT`/çevrim/çekirdek) | [D] | Gecikme 2 çevrim, verim 2 komut/çevrim (Arm Cortex-A76 Opt. Guide) |
| **GPU (VideoCore VII / V3D 7.1)** | 12 çekirdek (QPU) @ 800 MHz → **~120 GFLOPS FP32** (üçüncü taraf tahmini) | [U] | Kaynaklar çelişkili, birincil kaynak yok (RESEARCH 12); Mesa `v3dv` sürücüsü |
| **NPU** | Yerleşik yok (PCIe ×1 üzerinden isteğe bağlı Hailo) | [D] | Sahibinin Pi'sinde kart yok (bölüm 4.4; sahibi teyit etti) |
| **Çekirdek sayfa boyutu** | Raspberry Pi OS varsayılanı `kernel_2712.img`: **16 KB sayfa** (`kernel8.img` 4 KB) | [D] | RESEARCH 12; `getconf PAGESIZE` ile kontrol |

---

## 2. Büyük Mimari Sonuçlar (Başlamadan Bilinmesi Gerekenler)

1. **Pi 5’te ana hesaplama motoru CPU’dur (V3D GPU değil):**
   * CPU’nun tek başına int8 `SDOT` tavanı (**614,4 GOPS**) ve FP16 tavanı (**307,2 GFLOPS**), VideoCore VII GPU’nun tahmini FP32 tavanının (**~120 GFLOPS** [U]) **2,5–5 katıdır**.
   * Üstelik CPU ve GPU aynı ~9–14 GB/s'lik LPDDR4X veri yolunu paylaşır. Decode zaten tamamen bellek-sınırlı olduğu için GPU’ya taşımak veya CPU+GPU bölmek hız kazandırmaz (bellek çekişmesiyle yavaşlatabilir).
   * V3D GPU yalnız **prompt işlemede** (CPU 614 + GPU ~120 [U] ≈ en fazla +%15–20 ek hesap) hibrit yardımcı olarak teorik değer taşır; ancak 16 KB LDS kısıtı ve Vulkan gönderim yükü yüzünden Pi 5’te `--roofline` ile ölçülmeden V3D’ye yatırım yapılmamalıdır.

2. **Mevcut Vulkan `--fast` gölgelendiricilerimiz Pi 5 `v3dv`’de doğrudan çalışmaz [D]:**
   `v3dv` sınırları Mesa kaynağından (`v3dv_device.c`, `v3d_limits.h`; Fuchsia yansısı, `RESEARCH.md` bölüm 12)
   doğrulandı. Kurulu Mesa sürümünün değerleri Pi'de `vulkaninfo` ile de bakılmalı:
   * `maxComputeSharedMemorySize = 16384` (**16 KB**) → Bizim `mul_mmq_q4k` (~16,6 KB), `mul_mmq_q6k` (24,6 KB) ve `attention_fa_f16` (30,2 KB) pipeline oluşturmada **`VUID-RuntimeSpirv-Workgroup-06530`** ile reddedilir.
   * `subgroupSize = 16` (**32 değil**) → `linear_*_dp4a.comp`’taki `gl_SubgroupSize == 32u` kontrolü `v3dv`’de yavaş LDS yedek yoluna düşer.
   * `maxComputeWorkGroupInvocations = 256`.
   * `shaderFloat16`: `v3dv`'nin `get_features`'ında açılmıyor; FP16 aritmetiğe dayanan `--fast` çekirdekleri ayrıca
     bu yüzden çalışmaz (Gemini'nin "Mesa 26.2+ yazılımsal düşürme" notu doğrulanmadı [U]).
   * `shaderIntegerDotProduct = true` [D] (Vulkan 1.3 zorunluluğu); ancak V3D 7.1’de masaüstü DP4A hızında donanım birimi yok [U] (Pi 5’te `--roofline` ile doğrulanacak).

3. **Hailo NPU arka ucu yazılmayacak** (sahibinin kartı yok [D]; aşağıdaki Hailo ürün bilgileri kaynaksız [U]):
   * Hailo-8 / 8L yalnız görüntü (CNN) modelleri içindir.
   * Hailo-10H (AI HAT+ 2) Qwen dahil küçük LLM’leri çalıştırabilir, **ancak** doğrudan `.gguf` çalıştırmaz: x86 host’ta Hailo Dataflow Compiler ile kapalı **`.hef`** biçimine derlenmesi gerekir ve HailoRT dışarıdan keyfi `matmul`/`attention` operatörü sunmaz. `ARCHITECTURE.md` bölüm 1.4 kuralı gereği GGUF hedefimize uymadığı için ayrı arka uç yazılmaz.

---

## 3. Özet Tablo: Pi 5 Performans Tavanları (CPU `SDOT` + `FP16`)

| İş Yükü / Model | Bağlı Olduğu Duvar | Ham Tavan | Gerçekçi Fiziksel Tavan [U] | Pratik Hedef [U] |
|---|---|---:|---:|---:|
| **Decode (`tg128`) — Qwen3-1.7B Q4_K_M** (~1,03 GB) | 32-bit LPDDR4X (~12 GB/s) | ~11,6 tok/s | ~10–11 tok/s | **8–10 tok/s** |
| **Decode (`tg128`) — Qwen3.5-4B Q4_K_M** (~2,5 GB) | 32-bit LPDDR4X (~12 GB/s) | ~4,8 tok/s | ~4,2–4,6 tok/s | **3,5–4,5 tok/s** |
| **Prompt (`pp512`) — Qwen3-1.7B Q4_K_M** (~3,4 GFLOP/tok) | CPU `SDOT` (614 GOPS) | ~180 tok/s | ~100–120 tok/s *(repacked)* | **80–100 tok/s** |
| **Prompt (`pp512`) — Qwen3.5-4B Q4_K_M** (~8,0 GFLOP/tok) | CPU `SDOT` (614 GOPS) | ~77 tok/s | ~42–50 tok/s *(repacked)* | **35–42 tok/s** |
| **Prompt Dikkati (CPU FP16)** | CPU `asimdhp` (307 GFLOPS) | 307 GFLOPS | ~160–200 GFLOPS | ~140–180 GFLOPS |
| **Uzun Bağlam KV (FP16, 4k–8k)** | 32-bit LPDDR4X (~12 GB/s) | 12 GB/s | ~10–11 GB/s | *Q8_0 KV ile 2×* |

*(Doğrulama referansı: `llama.cpp` Pi 5’te 3B Q4_K_M/Q4_0 modellerde decode **4–6 tok/s**, repacked Q4_0 ile `pp512` **35–40+ tok/s** alıyor [U] — kaynak verilmedi; doğrulanınca RESEARCH 12'ye URL'siyle eklenecek. Hesapla
uyumlu görünüyor ama bağımsız kanıt değil.)*

---

## 4. Darboğazlar ve Kaçış Yolları

### 4.1 Decode: 32-bit LPDDR4X Bellek Duvarı (~12 GB/s)
* **Neden sınırlı:** Model ağırlıkları L3’e (2 MB) sığmaz; her token üretiminde bütün ağırlık LPDDR4X’ten 1 kez okunur. 4 Cortex-A76 çekirdeği 12 GB/s’yi kolayca doyurur.
* **Kaçış yolları:**
  1. **Sayfa boyutu ve büyük sayfalar [U]:** Raspberry Pi OS'un varsayılan `kernel_2712` çekirdeği zaten **16 KB
     sayfa** kullanıyor [D], yani 4 KB'a göre TLB baskısı 4 kat düşük. 16 KB taneciklikte PMD büyük sayfası 32 MiB'tır;
     2 MiB'lık eşleme ancak bitişik-PTE (mTHP) ile olur. `madvise(MADV_HUGEPAGE)` + `mmap` + `__builtin_prefetch`
     denenebilir, ama kazanç önce Pi'de ölçülmeli (kaynaksız "10 → 12–13 GB/s" iddiası kaldırıldı). Kod 4 KB
     sayfa varsaymamalı (`sysconf(_SC_PAGESIZE)`); `kernel8.img` ile koşan kullanıcılar da var.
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
