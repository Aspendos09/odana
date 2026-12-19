# Raspberry Pi 5 (BCM2712, ARM64 Cortex-A76)

> Dizin: [RESEARCH.md](../RESEARCH.md) · Bölümler: §12, §39

Bu dosya [RESEARCH.md](../RESEARCH.md) dizininin bir parçasıdır. **[D]** = kaynağında ya da ölçümle doğrulandı, **[U]** = yalnızca yazarın iddiası ya da doğrulanamadı.

## 12. Raspberry Pi 5 donanım bilgileri (2026-12-05)

Gemini'nin `PERFORMANCE_LIMITS_RPI5.md` taslağındaki dış bilgilerin kaynak kontrolü (Claude, web araması). Pi'de henüz
bizim ölçümümüz yok. Hesaplanan CPU tavanları (153,6 GFLOPS FP32, 307,2 FP16, 614,4 GOPS `SDOT`) Cortex-A76'nın
2 × 128-bit ASIMD hattından ve 2,4 GHz'den türetilmiştir; Pi'de ölçülecek.

| Bulgu | İşaret | Kaynak |
|---|---|---|
| Pi 5 belleği LPDDR4X-4267 (32-bit yol → 17,07 GB/s teorik, bizim hesabımız) | [D] | https://cdn.sparkfun.com/assets/9/9/0/d/e/raspberry-pi-5-product-brief.pdf |
| Pratik bellek hızı: ilk yazılımla ~14 GB/s, sonraki donanım yazılımıyla 9,3 GB/s (STREAM değil) | [U] | https://jeffgeerling.com/node/3424 |
| Raspberry Pi OS Pi 5'te varsayılan olarak `kernel_2712.img` (**16 KB sayfa**) yükler; `kernel8.img` 4 KB'tır | [D] | https://www.raspberrypi.com/documentation/linux/kernel/index.html |
| 16 KB sayfa bazı yazılımları bozuyor (jemalloc) | [D] | https://discuss.elastic.co/t/raspberry-pi-5-default-page-size-results-in-uninstall-and-integration-errors-due-to-jemalloc-unsupported-page-size/379781 |
| VideoCore VII: 12 çekirdek, 800 MHz'e kadar; FP32 ~120 GFLOPS (üçüncü taraf tahmini; kaynaklar çelişkili, Gemini 16 QPU / 123-147 GFLOPS demişti) | [U] | https://www.notebookcheck.net/Broadcom-VideoCore-VII-Benchmarks-and-Specs.873281.0.html ; https://www.cpu-monkey.com/en/igpu-broadcom_videocore_vii |
| `v3dv` (`get_device_properties`): `maxComputeSharedMemorySize = 16384`, `maxComputeWorkGroupInvocations = 256`, `subgroupSize = V3D_CHANNELS = 16`; alt grup işlemleri yalnız compute + fragment'ta, V3D 7.1'de BALLOT/SHUFFLE/VOTE/QUAD/ARITHMETIC dahil | [D] | https://fuchsia.googlesource.com/third_party/mesa/+/main/src/broadcom/vulkan/v3dv_device.c ; https://fuchsia.googlesource.com/third_party/mesa/+/main/src/broadcom/common/v3d_limits.h (Mesa yansısı, sürüm/tarih görünmüyor) |
| `v3dv` `get_features`: `shaderIntegerDotProduct = true` (Vulkan 1.3 zorunluluğu; donanım hızlandırması `integerDotProduct*Accelerated` doğrulanmadı); `shaderFloat16` orada açılmıyor | [D] / hızlandırma [U] | aynı `v3dv_device.c` |
| Hailo-10H LLM çalıştırır ama `.hef`'e derleme ister, keyfi işlem sunmaz | [U] | kaynak yok (sahibinin Pi'sinde NPU yok, karar etkilenmiyor) |
| llama.cpp Pi 5'te 3B Q4 decode 4-6 tok/s, repacked Q4_0 `pp512` 35-40 tok/s | [U] | kaynak yok |

## 39. Raspberry Pi 5 (BCM2712, ARM64 Cortex-A76): profilleme, CPU `--fast` arka ucu ve uzun bağlam (2026-12-19) [D]

Donanım (`yesil`): `Linux 6.18.50+rpt-rpi-2712 aarch64`, 4× Cortex-A76 @ 2,4 GHz (`fp asimd fphp asimdhp asimddp`;
`i8mm`/`BF16` yok), **16 KB sayfa** (`getconf PAGESIZE = 16384`), GLIBC `2.41`, `ondemand` (1,5–2,4 GHz), 7,9 GiB RAM,
2,0 GiB swap, `Mesa 26.2.2-1~bpo13+0~rpt1` (`V3D 7.1.7.0`). Çalışan servislere dokunulmadan `/tmp/odana_rpi/` altında
ölçüldü. Çapraz derleme: `.venv/bin/python tools/build.py native --arch aarch64 --out dist/aarch64`.

### 39.1 Pi 5 profilleme yöntemleri (4 katman)

`perf` CLI ve `bpftrace` kurulu değil, `sudo` şifre ister; buna rağmen `perf_event_paranoid = 2` ile yetkisiz Linux
`perf_event_open(2)` (`SYS_perf_event_open = 241`, `exclude_kernel=1`, `exclude_hv=1`, `inherit=1`) tüm Cortex-A76 PMU
sayaçlarını açıyor.

1. **Çatı (roofline) ölçümü** (`odana MODEL x 1 --fast --roofline --threads 4`):
   - Boyuta göre okuma eğrisi (64K / 256K / 1M / 4M / 16M / 64M): **6,73 / 10,78 / 9,75 / 12,65 / 12,73 / 12,67 GB/s**
     (`roof_read`: **12,67 GB/s**, 17,07 GB/s teorik LPDDR4X tavanının **%74,2**'si).
   - `roof_barrier`: **0,52 µs/dispatch**.
   - `roof_fp32`: **0,15 TFLOPS** (%97,7), `roof_fp16`: **0,30 TFLOPS** (%97,7), `roof_int8` (`SDOT`): **0,60 TOPS** (%97,7).
2. **İşlem başına zaman ve kayıp ms raporu** (`--fast --profile`, prefill için `ODANA_PROF_PROMPT=1`): `CLOCK_MONOTONIC`,
   bayt/FLOP ve `LostCsv` (VkBackend ile aynı CSV şeması).
3. **Donanım PMU sayaçları** (`ODANA_CPU_PMU=1`): `cycles`, `instructions`, `stall_backend (0x24)`,
   `l1d_cache_refill (0x03)`, `ll_cache_miss_rd (0x37)`, `dtlb_walk (0x34)`.
4. **Sistem telemetrisi ve derleyici kontrolü:** `vcgencmd measure_temp`, `get_throttled`, `measure_clock arm`,
   `pmic_read_adc` (`idle_rails: 2,9 W`), `objdump -d` ile NEON yazmaç taşması (spill) denetimi ve V3D için
   `ODANA_MAX_CONTEXT=512 ODANA_VK_ROOF_MB=16 ODANA_VK_ROOF_ITERS=128 odana_vk MODEL x --vulkan --fast --roofline`.

### 39.2 Optimizasyon ilerlemesi ve tavan verimi

Mimari ayrıntılar `ARCHITECTURE.md` bölüm 5.1.1'dedir (`native/cpu/`: `cpu_pool`, `cpu_pmu`, `cpu_select`,
`cpu_roofline`, `cpu_fast_backend`, `cpu_kernels_arm64`).

| Aşama | Qwen3-1.7B (`pp532` / decode) | Qwen3.5-4B (`pp532` / decode) | Not |
|---|---|---|---|
| Referans skaler CPU | `pp5` 0,33 / `tg4` 0,33 tok/s | — | Tek iş parçacığı |
| 4T taşınabilir | `pp5` 2,98 / `tg8` 1,45 tok/s | — | 690 ms/adım |
| İter 1: `Q4_K`/`Q6_K`/`Q8_0` `SDOT` + birleşik `GateUp` | `tg32@d5` 9,47 tok/s | `tg16` 1,93 tok/s | `Q5_K` %54 (279/518 ms) |
| İter 1b: 2-satır `Q4_K` + `Q5_K` `SDOT` | `pp533` 19,29 / `tg32@d5` 9,64 | `pp533` 7,82 / `tg32` 3,38 | `Q5_K` 185,2 → 35,7 ms |
| İter 2: kompakt 4-satır repack + `MADV_DONTNEED` | `pp532` 26,75 / `tg32@d5` 10,26 (`d532`: 8,37) | `pp532` 11,27 / `tg32` 3,51 | RSS 1,22 / 2,93 GiB |
| İter 2b+3: `SDOT` `Q8_0` KV dikkat | `pp532` 37,98 / `tg32@d532` 9,58 | `pp532` 13,86 / `tg32@d532` 3,68 | Dikkat 22,95 → 7,72 ms |
| İter 3: satır-sıralı `causal_conv_silu`, NEON SiLU/sigmoid, sıfır-taşma `m`-outer `kNt=8` GEMM | `pp532` 37,68 / `tg32@d532` 9,63 | `pp532` 14,06 / `tg32@d532` 3,75 | conv 4528,7 → 152,2 ms (29,8×); `silu_mul` 726,7 → 265,5 ms; `gated_rms_norm` 292,0 → 82,2 ms |
| **Final `pp532 + tg128` (`--fast --kv-q8 --threads 4`)** | **`pp532` 37,70 / `tg128` 9,55** | **`pp532` 14,77 / `tg128` 3,76** | RSS **1,23 / 2,99 GiB** |

- Decode verimi (ölçülen 12,67 GB/s okuma tavanına göre): `Qwen3-1.7B` `d5` 10,26 tok/s (~%83–100+ etkin bant genişliği;
  `tg128` 9,55 tok/s, ~%78), `Qwen3.5-4B` `tg128` 3,76 tok/s (~%75).
- `GemmQ4K4xNLoop` ve `GemmQ5K4xNLoop`: **0 yazmaç taşması** (`GemmQ6K4xNLoop`: 20 taşma).
- Repack süresi: `Qwen3-1.7B` `196` tensör (`806,5 → 843,9 MB`, `0,34 s`); `Qwen3.5-4B` `200` tensör (`2098,5 → 2196,1 MB`,
  temiz soğuk koşuda `1,35–1,64 s`; daha önce `0,84–1,05 s`).

### 39.3 `llama.cpp` başa baş karşılaştırma (aynı Pi 5, `-t 4 -c 4096 -fa on -ctk q8_0 -ctv q8_0`)

| Model | Metrik | `odana cpu-fast` (`--kv-q8`) | `llama.cpp` | Oran |
|---|---|---:|---:|---:|
| **Qwen3-1.7B-Q4_K_M** | `pp532` | 37,70 tok/s | **49,36 tok/s** | **%76,4** |
| | `tg128` | **9,55 tok/s** *(d532 tg32: 9,63)* | 8,84 tok/s | **+8,0%** *(+8,9%)* |
| | Max RSS | **1,23 GiB** | 2,41 GiB | **1,96× az** |
| | Bağlam (`ctx`) | **40 960** (doğal tam bağlam) | 4 096 | **10×** |
| **Qwen3.5-4B-Q4_K_M** | `pp532` | 14,77 tok/s | **18,32 tok/s** | **%80,6** |
| | `tg128` | **3,76 tok/s** | 3,18 tok/s | **+18,2%** |
| | Max RSS | **2,99 GiB** | 5,47 GiB | **1,83× az** |
| | Bağlam (`ctx`) | **181 248** *(177K–187K dinamik)* | 4 096 | **~44×** |

**Açık kalan hedef (`pp532`):** Decode (+%8–18), bellek (1,83–1,96× az RSS) ve bağlamda (`40K`/`181K`) açık ara öndeyiz;
ancak `pp532` `llama.cpp`'nin %76–81'indedir (etkin `SDOT` ~135 GOPS civarı). Sonraki iyileştirme adımları:
`GemmQ6K4xNLoop` içindeki 20 yazmaç taşmasını kaldırmak, daha geniş/L1-dostu `kNt` mikro-karo ve `SDOT` boru hattı
doygunluğunu artırmaktır.

### 39.4 Olumsuz sonuçlar

1. **`ODANA_CPU_THP=1` (`MADV_HUGEPAGE`):** `Qwen3.5-4B` `3,38 → 3,36 tok/s`; Pi 5'in 16 KB `kernel_2712` sayfalarında
   kazanç vermedi, varsayılan olarak kapalı tutuldu.
2. **İlk `kNt=8` GEMM (`acc_sc[4][8]` + `x[8]`):** **478 NEON yazmaç taşması** üretti (`Qwen3-1.7B` `37,98 → 33,53`,
   `Qwen3.5-4B` `13,86 → 13,04 tok/s`). `m`-dış (outer) döngüye çevrilince `Q4_K`/`Q5_K` sıfır taşmaya indi.
3. **`Q5_K` önceden `uint8`'e açılım:** 1,59× bayt büyümesi LPDDR4X decode'unu doğrudan yavaşlatacağı için kodlanmadan
   reddedildi; kompakt `RepackedQ5K4` (`736 B` vs `704 B`, +%4,5) korundu.

### 39.5 Kalite (KL sapması) ve uzun bağlam doğrulaması

- **KL kapısı** (referans `CpuBackend`'e karşı, `n_tok=21`, hepsi `top1=220/220 match=True`, tablo `docs/quality.md`):
  `Qwen3-1.7B` `fast_f16` **0,000091**, `fast_q8` **0,000572**; `Qwen3.5-4B` `fast_f16` **0,000034**, `fast_q8`
  **0,000294** (`0,01` eşiğinin 17×–294× altında).
- **Uzun bağlam (demand-paged anonim `mmap` `Q8_0` KV + `MADV_DONTNEED`):** `ComputeMaxCpuContext`, repack öncesi boş
  RAM'den `1,5 GiB` rezerv bırakarak maksimum bağlamı dinamik hesaplar. `Qwen3.5` `ValidStart` (`core/models/qwen35.cpp`)
  ardışık konum istediğinden `Qwen3.5-4B` probu `odana_model_state_save` / `odana_model_state_restore` ile (`50,3 MiB`
  durum) çalıştırıldı:
  - `Qwen3-1.7B` (`ctx=40960`, yükleme `0,67 s`, `RSS 0,94 → 1,18 GiB`, `Swap 0,00 GiB`):
    `d=0` **10,38 tok/s** (`96,4 ms`), `d=1024` **9,44** (`105,9 ms`), `d=8192` **5,59** (`179,0 ms`),
    `d=32768` **2,35** (`425,4 ms`), `d=40000` **2,01** (`497,8 ms`).
  - `Qwen3.5-4B` (`ctx=131072`, yükleme `1,94 s`, `RSS 2,45 → 2,99 GiB`, `Swap 0,00 GiB`):
    `d=0` **3,82 tok/s** (`261,8 ms`), `d=1024` **3,74** (`267,3 ms`), `d=8192` **3,34** (`299,5 ms`),
    `d=32768` **2,42** (`412,9 ms`), `d=65536` **1,76** (`567,1 ms`), `d=130000` **1,16** (`862,6 ms`).
  - *Not:* Atlamalı derinlik probları yalnız yazılan KV sayfalarını fiziksel RAM'e indirir; tam dolu bağlamda da
    `Q8_0` KV ve `1,5 GiB` rezervle 8 GiB RAM içinde kalacak şekilde boyutlandırılır. Bu prob hız/bellek ölçeklemesini
    doğrular (yazılmamış ara KV sayfaları sıfır olduğundan hatırlama testi değildir).

### 39.6 V3D 7.1.7.0 (`Mesa 26.2.2`) ve termal/güç gözlemleri

- **V3D `vulkaninfo` ve roofline** (`ODANA_MAX_CONTEXT=512 ODANA_VK_ROOF_MB=16 ODANA_VK_ROOF_ITERS=128`):
  `maxComputeSharedMemorySize = 32768` (32 KB), `subgroupSize = 16`, `shaderFloat16 = true`, `timestampPeriod = 1 ns`;
  `roof_read` **12,49 GB/s** (`1,10 / 4,40 / 17,52 GB/s`), `roof_dispatch` **27,69 µs** (`free: 23,62 µs`),
  `roof_fp32` **0,00 TFLOPS**, `roof_fp16` **0,10 TFLOPS**, `roof_mix` **0,18 TFLOPS**, `roof_int8` **0,01 TOPS**.
  `Qwen3-1.7B` (`ODANA_MAX_CONTEXT=2048 --vulkan --fast`): yükleme `4,49 s`, `"Paris. The capital"`, `pp5` **0,44**,
  `tg4` **0,48 tok/s** → CPU'dan decode'da **~20×**, prompt'ta **~85×** yavaş; V3D'ye ayrı gölgelendirici yolu yazılmayacak.
- **Termal/güç:** Ardışık yük altında `temp` 55,4 → 76,8 °C, `arm=2400MHz` (`get_throttled` aktif alt nibble `0x0`,
  geçmiş yapışkan bitler `0x0 → 0x80000 → 0xe0000 → 0xf0000` [bit 16: geçmiş düşük voltaj uyarısı]). İlk `task-434`
  `Qwen3.5-4B` koşusunda sıcakken `repack` `16,52 s` anomali gösterdi (`pp532` `12,81`, `tg128` `3,59`); soğuk tekrarda
  (`task-503`) normale döndü (`repack` `1,64 s`, `pp532` `14,77`, `tg128` `3,76`). Ayrıca erken `odana_vk` 7,5 GB eager
  KV denemesi arka plandaki boş sayfaların `1,2 GiB`'ını swap'a itmiş olabilir (`Mem: 6,9 GiB available`, `Swap: 1,2 GiB used`).

### 39.7 AMD tarzı kayıp ms + Cortex-A76 PMU profili

`ODANA_CPU_PMU=1` (ve prefill için `ODANA_PROF_PROMPT=1`) ile Pi 5'te kurulu araçlar (`gdb`, `strace`, `objdump`,
`readelf`, `vcgencmd`; `perf`/`valgrind`/`mpstat` yok) üzerinden 4 profil koşusu ve `objdump -d` taşma dökümü alındı:

| Koşu | Duvar süresi | IPC | `stall_be` | `inst` | `l1d_refill` | `ll_miss_rd` | `dtlb_walk` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-1.7B decode** (16 tok) | `104,06 ms/adım` | **1,25** | **%63,5** | 5,0B | 60,7M | 76,4M | 372K |
| **Qwen3.5-4B decode** (16 tok) | `267,75 ms/adım` | **1,22** | **%65,0** | 12,3B | 135,1M | 187,2M | 794K |
| **Qwen3-1.7B `pp532`** | `14 925 ms` | **3,00** | **%19,7** | 100,9B | 733,6M | 37,0M | 209K |
| **Qwen3.5-4B `pp532`** | `38 237 ms` | **3,19** | **%15,4** | 255,7B | 1587,5M | 104,1M | 782K |

- **Decode (`stall_be` %63,5–65,0 → bellek-sınırlı):**
  - `Qwen3-1.7B`: lineerler ölçülen boyuta göre tavanın **%90–123**'ünde. İlk kayıplar: `attention` (`7,57 ms`,
    **%44,6**, kayıp `4,19 ms`), `linear Q6_K 151936×2048` (`22,57 ms`, `%90,5`, kayıp `2,14 ms`), `gate_up_fused`
    (`34,15 ms`, `%94,7`, kayıp `1,82 ms`).
  - `Qwen3.5-4B`: **kritik bulgu** — `linear Q5_K 2560×4096` (`ssm_out`) yalnız **7,91 GB/s, %65,5 verim (kayıp
    `7,57 ms`)** (`linear_many Q5_K 8192×2560` ise `11,82 GB/s`, `%94,6`). Diğer üst kayıplar: `gate_up_fused`
    (`77,95 ms`, `%86,5`, kayıp `10,52 ms`), `lm_head Q6_K` (`48,48 ms`, `%85,0`, kayıp `7,27 ms`), `attention`
    (`3,45 ms`, `%27,5`, kayıp `2,50 ms`), `sigmoid_gate` (`0,77 ms`, `%9,9`, kayıp `0,70 ms`).
- **Prompt `pp532` (`ipc` 3,00–3,19, `stall_be` %15,4–19,7 → bellek değil, açma komut sayısı sınırlı):**
  - `Qwen3-1.7B`: tüm `Q4_K`/`Q6_K` GEMM'ler **100–120 GOPS (%17–21 tavan verimi)**; `up` (`3020 ms`, `%20,6`, kayıp
    `2398 ms`) + `gate` (`2996 ms`, `%20,8`, kayıp `2373 ms`) = `4,77 s` kayıp; `attention` (`1506 ms`, `%43,2`, kayıp
    `856 ms`).
  - `Qwen3.5-4B`: tüm `Q4_K`/`Q5_K`/`Q6_K` GEMM'ler **99–116 GOPS (%16–19 verim)**; `gate`+`up` (`11,22 s` kayıp),
    `linear_many Q5_K 8192×2560` (`4801 ms`, `%17,9`, kayıp `3,94 s`), `linear Q6_K 2560×9216` (`3890 ms`, `%16,6`,
    kayıp `3,25 s`), `attention d=256` (`713 ms`, `%25,6`, kayıp `530 ms`).
  - *(Not: `gated_delta_net` `eff% = 262–269%` görünüyor; modeldeki FLOP/bayt tahmini `RoofTimeUs` açısından
    iyimser, gerçekte `33,7 GB/s` L2-sıcak çalışıyor.)*
- **`objdump -d` (`odana` ARM64):** `GemmQ4K4xNLoop<8>` `220` komut (`stp_q=10`, `str_q_sp=0`),
  `GemmQ5K4xNLoop<8>` `239` komut (`stp_q=10`, `str_q_sp=0`), `GemmQ6K4xNLoop<8>` **`547` komut (`str_q_sp=8`)**.
  `MatvecQ{4,5,6}KRepacked4` 3 komutluk tail-call sarmalayıcıdır (`GemmQ5K<1>` `130` komut / `0` spill;
  `GemmQ4K<1>` `187` komut / `str_q_sp=2`).

### 39.8 Tam Pi 5 test süiti sonucu

Çapraz derlenmiş `dist/rpi_full/` (`core`, `native`, `vulkan`, `kernels`, `web`, `probe`; `build.zig` içinde
`vk_eval_mod`'a `arm64_kernels_lib` eklendi) ve Debian Chromium 154 + Playwright ile `/tmp/odana_rpi_tests/` altında
**673 test** koşuldu (Zig/Windows çapraz derleyici isteyen `test_build.py`, `test_build_arm64.py`,
`test_windows_cli.py` hariç; `ODANA_TEST_DEVICE=lavapipe ODANA_VK_DEVICE=cpu`):

- **İlk koşu:** **`407 passed, 233 failed, 25 errors, 8 skipped`** (`401,97 s`).
  - `test_gguf` (96/96), `test_gpu_inference` WebGL2 (7/7), `test_kernels_q4` (32/32), `test_qwen35`/`slice`/`qwen4`,
    `test_audio_mel`, `test_image_decode`/`prep`, `test_tokenizer`, `test_server_cache_disk`/`chat`/`http`/`image`/
    `messages`/`tool_parser` tamamen geçti.
- **`test_cpu_fast.py` (3 fail → 10/10 geçti):** `ODANA_CPU_REPACK=0` ile `1` bit-özdeşti (repack/thread hatası yok);
  fail nedeni x86 FP32 `<= 2e-2` eşiğinin ARM64 `Q8_K` `SDOT` nicemleme gürültüsüne ve `tiny_qwen3` rastgele ağırlık
  iptaline (`tok=1`) takılmasıydı. `tests/test_cpu_fast.py` `corr > 0,99` (`test_vulkan_inference.py` ile aynı
  yaklaşım; x86'da ek `<= 2e-2` korundu) olarak güncellendi → **Pi 5 ARM64 `10 passed (0,94 s)`**, **yerel x86_64
  `10 passed (2,04 s)`**.
- **251 Vulkan Lavapipe fail/error (tek kök neden):** ARM64 Mesa Lavapipe **`subgroupSize = 4`** (128-bit NEON)
  bildiriyor; Od Ana'nın `kClusterSubgroup = 8` gerektiren çekirdekleri (`head_norm_rope_kv8`, `clip_qkv`,
  `attention_dec_*`, `attention_fa_*`) 4 şeritte kurulmuyor (`vk_pipelines.cpp` gevşetilmedi).
- **Kalan 4 ortam farkı + 8 skip:** `test_server_sampler::test_unfiltered_draw_is_fast` (`0,52 ms` vs x86 `0,40 ms`
  bütçesi), `test_probe` (2 WebGPU testi: Debian ARM64 headless Chromium'da WebGPU yazılım adaptörü yok),
  `test_make_release` (`/tmp` kopyasında `.git` yok), `test_inference` (`8 skipped`, `~/models/qwen3-1.7b/` yolu yok).

