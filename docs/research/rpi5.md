# Raspberry Pi 5 (BCM2712, ARM64 Cortex-A76)

> Dizin: [RESEARCH.md](../RESEARCH.md) · Bölümler: §12, §39, §40, §41, §42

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

## 40. Pi 5 (Cortex-A76) için uç nokta ARM64 optimizasyon araştırması (2026-12-19)

Arm Cortex-A76 Software Optimization Guide ve güncel çıkarım motoru bulguları (`llama.cpp`, `T-MAC`, `SuffixDecoding`)
taranarak §39 profil sonuçlarına eşleştirildi:

- **`MLA.4S` yürütme darboğazı [D]:** Arm Cortex-A76'da vektör tam sayı `MLA.4S` (Q-biçimi) yalnız **`V0` hattında
  0,5 komut/çevrim** verimlidir; buna karşılık `SDOT`, `FMLA.4S` ve `ADDP.4S` **`V0+V1` hatlarında 2 komut/çevrim**
  (4× daha yüksek verim) çalışır. §39'daki `Q4_K`/`Q5_K`/`Q6_K` GEMM'lerde `vmlaq_n_s32` kullanımı prefill'i %17–21
  verimde kilitliyordu; `ADDP+FMLA` dönüşümü doğrudan `SDOT` boru hattı doygunluğunu açar.
- **GQA KV-baş yeniden kullanımı [D]:** §39'da `Attention` her Q başı için K/V önbelleğini yeniden okuyordu; bu,
  12,67 GB/s duvarında teorik verimi `1/group` (`Qwen3-1.7B`'de `group=2` → %50; `Qwen3.5-4B`'de `group=4` → %25)
  ile sınırlıyordu. K/V satırını tek kez okuyup `group` Q başına paylaştırmak hem prefill hem uzun bağlam decode'da
  doğrudan kazanç sağlar.
- **Derleyici hedefi ve çekirdek sabitleme [D]:** `build.zig` `aarch64` hedefinde `cortex_a76` ve `-O3` açık
  değildi; ayrıca `CpuPool` üzerinde Linux `sched_setaffinity` (iş parçacığı → çekirdek 0..3) yoktu.
- **L3 baskısı (`ssm_out`) [D]:** `Qwen3.5-4B`'de `linear Q5_K 2560×4096` (`ssm_out`) 7,91 GB/s'ye düşüyor; öncesindeki
  2,0 MiB kirli `GatedDeltaNet` durumu Pi 5'in 2 MB ortak L3 önbelleğinin tamamını dolduruyor. Gelecek aday: FP16
  durum (FP32 güncelleme) + KL/NIAH kapısı.
- **Gelecek sıçrama adayları:**
  - **T-MAC (`vqtbl1q_u8`) LUT:** Yalnız ≤2-bit/üçlü nicemlemede anlamlıdır (3B BitNet için Pi 5'te ~11 tok/s [U]);
    4-bit `Q4_K` için `SDOT` daha hızlıdır.
  - **Sıfır-RAM spekülatif çözümleme (n-gram / SuffixDecoding):** `SDOT` tam sayı toplama deterministik olduğundan
    T2 bit-özdeş doğrulama ile ek RAM/model gerektirmeden 12,67 GB/s LPDDR4X duvarını aşabilir.

## 41. Od Ana Pi 5 zarfına göre güncel model araştırması ve Loyal AI Pack of Pups analizi (2026-12-19)

`llama.cpp` yerine doğrudan Od Ana'nın Pi 5 zarfına göre hesaplandı:
`RSS_GiB ≈ 1,10 × GGUF_GB` (8 GB Pi'de rahat tavan **~4,5–5,0 GB GGUF**) ve `tok/s ≈ 10,8 GB/s / etkin_GB`.

| Kategori | Model | Boyut / Quant | Beklenen / Durum | Not |
|---|---|---:|---|---|
| **Bugün hazır** | `Qwen3.5-4B` | 2,6 GB `Q4_K_M` | ~3,6–3,8 tok/s, ~160K–181K ctx | §42'de doğrulandı |
| **Bugün hazır** | `Qwen3.5-2B` | 1,28 GB `Q4_K_M` | ~8,0 tok/s, **256K ctx** | §42'de indirildi ve doğrulandı |
| **Bugün hazır** | `Qwen3.5-0.8B` | 0,53 GB `Q4_K_M` | ~17 tok/s, **256K ctx** | §42'de indirildi ve doğrulandı |
| **Bugün hazır** | `Qwen3-1.7B` | 1,1 GB `Q4_K_M` | ~9,8 tok/s, 40K ctx | §42'de doğrulandı |
| **Sıfır yeni grafik** | `Ternary-Bonsai-2-9B` | 2,00 GB `PTQ1_0` (`PQ2_0`: 2,42 GB) | ~5,0–5,4 tok/s, 256K ctx [U] | Üçlü/LUT çekirdeği gerekir (HF API [D]) |
| **Sıfır yeni grafik** | `Ternary-Bonsai-2-4B` | 0,95 GB `PTQ1_0` (`PQ2_0`: 1,15 GB) | ~9–10,5 tok/s [U] | HF API ile doğrulandı [D] |
| **Sıfır yeni grafik** | `Bonsai-27B` (1-bit) | ~3,9 GB `Q1_0_g128` | ~2,7 tok/s [U] | 1-bit çekirdek gerekir |
| **Yeni grafik** | `LFM2.5-8B-A1B` / `Gemma 4 E2B/E4B` | — | ~10–13 tok/s (MoE) / multimodal [U] | Yeni mimari grafiği gerekir |
| **Kapsam dışı** | `Inkling 2 Mini` (8,5 GB), `Qwen4-35B` (23,4 GB), `Ternary-Bonsai-2.5-27B` (5,95 GB), `Qwen3.5-9B Q4_K_M` (5,68 GB), `BitNet b1.58 2B4T` (4K ctx) | — | RAM/ctx uyumsuz | — |

- **Loyal AI "Pack of Pups" (`3,4 GB RAM` iddiası) Pi 5 incelemesi [D]:**
  Model (`LoyalAI/Pack-of-Pups`, 16,05 GB; 2,92 GB 8-bit paylaşımlı + 8,71 GB üçlü uzman + 4,42 GB Engram/PLE)
  "3,4 GB RAM" (`pp 21 / tg 14 tok/s` [U]) sonucunu **Apple M5 Max üzerinde ~7 GB/s NVMe SSD'den** uzman akıtarak
  elde ediyor. `yesil` Pi 5'te `lsblk` ile doğrulandı: **NVMe SSD yok**, kök disk **`mmcblk0` (59,7 GB microSD, 27 GB boş)**.
  Rastgele okuma tavanı microSD'de ~15–40 MB/s olduğundan token başına ~110–270 MB uzman okuması **~0,1–0,5 tok/s**
  verir. Yalnız PCIe Gen3 NVMe HAT (~800 MB/s) takıldığında veya Windows PC'de (`RX 6700 XT` + 32 GB DDR4 + NVMe)
  mantıklıdır; ayrıca `CpuFastBackend` henüz `Feature::kQwen4` desteklemez.

## 42. Uygulanan optimizasyonlar (Faz 1–4): `pp532` ve uzun bağlamda `llama.cpp`'yi geçme (2026-12-19) [D]

Uygulanan değişiklikler (`native/cpu/`, `build.zig`):
- **Faz 1 (derleyici + sabitleme + `LinearMany`):** `build.zig`'de `-O3` ve `.cortex_a76`; `cpu_pool.cpp`'de Linux
  `sched_setaffinity` (çekirdek 0..3 sabitleme, `ODANA_CPU_PIN=0` ile kapatılır; tekil A/B'de `pin=1` `pp532`
  `35,55 → 36,71 tok/s` +%3,3); `LinearMany` içinde `QuantizeInputFor` ağırlıklar arasında tek kez kaldırıldı
  (`linear_many Q8_0` `0,621 → 0,490 ms` +%27).
- **Faz 2 (sıfır-`MLA.4S` `ADDP+FMLA` GEMM ve `Q8_K` paketleme):** `n == 1` için özel `MatvecQ{4,5,6}KRepacked4`
  (`mla=0`); `n >= 2` için `PackQ8KPanel4` (`q8k_packed_`) + `kTileP = 16` (64 token) karolarında
  `GemmQ{4,5,6}K4x4Packed`.
  - **`GemmQ4K4x4Packed`:** açık Lo/Hi blokları (`insns=412, sdot=64, mla=0, fmla=12, str_q_sp=2`) → **`191,0–191,1 GOPS`**.
    *(Not: `for (int hi = 0; hi < 2)` döngüsü Clang'de çalışma zamanı dallanması bırakıp `sdot=32, 155 GOPS`'a düşürdüğünden
    açık bloklara geri alındı.)*
  - **`GemmQ5K4x4Packed`:** `ExtractQhBit4` derleme zamanı kaydırmalı `run_pair` (`insns=1120, sdot=256, mla=0, fmla=36,
    str_q_sp=15`) → **`148,6 GOPS`**.
  - **`GemmQ6K4x4Packed`:** **`m`-outer + `mask30`** (`insns=232, sdot=16, mla=0, fmla=5, str_q_sp=0` — önceki **39**
    yazmaç taşması **0'a** indi!) → **`108,3–114,6 GOPS`** (önceki `91–99 GOPS`).
- **Faz 3 (GQA KV-baş gruplamalı dikkat):** `DotQ8_0_Q8_0_Group`, `AccumQ8_0_F32_Group`, `DotF16_F32_Group`,
  `AccumF16_F32_Group`, NEON `SoftmaxRowF32` ve önceden ayrılmış `thread_q_q8_`.
- **Olumsuz sonuç (Faz 2b):** `#pragma clang loop unroll(disable)` + dinamik kaydırma denemesi `Q4_K`'yı `192 → 158`,
  `Q5_K`'yı `~150 → 127`, `Q6_K`'yı `97 → 92 GOPS`'a ve `pp532`'yi `49,86 → 38,22–43,57` (1.7B) / `19,69 → 17,17–17,32`
  (4B) seviyesine düşürdü; tamamen geri alındı.

### 42.1 Önce → Sonra ve `llama.cpp` karşılaştırması (tam 532 token prompt, `-t 4`, `Q8_0` KV)

| Model | Metrik | §39 öncesi | **Faz 1–3 (`odana cpu-fast`)** | `llama.cpp` | `odana` / `llama.cpp` |
|---|---|---:|---:|---:|---:|
| **Qwen3-1.7B-Q4_K_M** | `pp532` | 37,70 tok/s | **51,22 tok/s** *(PMU: 51,24 / 50,70)* | 49,36 tok/s | **+3,8%** *(+35,9% vs §39)* |
| | `tg128` | 9,55 tok/s | **9,75 tok/s** | 8,84 tok/s | **+10,3%** |
| | Max RSS | 1,23 GiB | **1,23 GiB** | 2,41 GiB | **1,96× az** |
| | Bağlam (`ctx`) | 40 960 | **40 960** | 4 096 | **10×** |
| **Qwen3.5-4B-Q4_K_M** | `pp532` | 14,77 tok/s | **19,96–20,58 tok/s** *(temiz: 19,96; PMU: 20,46 / 20,58)* | 18,32 tok/s | **+9,0%..+12,3%** *(+35–39% vs §39)* |
| | `tg128` | 3,76 tok/s | **3,63 tok/s** | 3,18 tok/s | **+14,2%** |
| | Max RSS | 2,99 GiB | **2,99 GiB** | 5,47 GiB | **1,83× az** |
| | Bağlam (`ctx`) | 181 248 | **154 624–165 888** *(dinamik)* | 4 096 | **~38–40×** |
| **Qwen3.5-2B-Q4_K_M** | `pp532` | — | **51,91 tok/s** | 47,61 tok/s | **+9,0%** |
| | `tg128` | — | **7,98 tok/s** | 7,32 tok/s | **+9,0%** |
| | Max RSS | — | **1,53 GiB** | 2,67 GiB | **1,75× az** |
| | Bağlam (`ctx`) | — | **262 144** *(256K!)* | 4 096 | **64×** |
| **Qwen3.5-0.8B-Q4_K_M** | `pp532` | — | **125,92 tok/s** | — | — |
| | `tg128` | — | **17,14 tok/s** | — | — |
| | Max RSS | — | **0,79 GiB** *(load 1,06 s, repack 0,13 s)* | — | — |
| | Bağlam (`ctx`) | — | **262 144** *(256K!)* | — | — |

- Termal: `54,9 → 77,9 °C`, `arm=2400 MHz`, `get_throttled=0xf0000` (aktif alt nibble `0x0`, **aktif throttling yok**).
- `Qwen3.5-2B` ve `0.8B` tutarlılık testi (`"What is the capital of France? Answer in one sentence."`): ikisi de
  `'The capital of France is Paris.'` üretti. `llama-server` geçici `18089` portunda koşuldu ve kapatıldı (`closed=True`).

### 42.2 PMU ve uzun bağlam (`d=40K` / `d=130K`) karşılaştırması

| Koşu | Duvar süresi | IPC | `stall_be` | `inst` | `l1d_refill` | `ll_miss_rd` | `dtlb_walk` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-1.7B decode** (128 tok) | `102,27 ms/adım` | 1,15 | %67,9 | 36,0B | 371,1M | 608,1M | 2,97M |
| **Qwen3-1.7B `pp532`** | `10 421 ms` *(§39: 14 925)* | 2,46 | %33,0 | **60,2B** *(−%40,4 vs 100,9B)* | 545,8M | 43,3M | 229,6K |
| **Qwen3.5-4B decode** (128 tok) | `274,98 ms/adım` | 1,03 | %71,1 | 86,8B | 869,1M | 1499,3M | 6,40M |
| **Qwen3.5-4B `pp532`** | `25 747 ms` *(§39: 38 237)* | 2,42 | %34,1 | **144,4B** *(−%43,5 vs 255,7B)* | 1388,1M | 112,9M | 782,5K |

- **Dikkat hızlanması:** `Qwen3-1.7B` prefill `1506 → 1044 ms` (`%43,2 → %61,1`), decode `7,57 → 6,17 ms` (`%44,6 → %55,8`);
  `Qwen3.5-4B` prefill `713 → 384 ms` (**1,86×**, `%25,6 → %55,3`), decode `3,45 → 2,06 ms` (**1,67×**, `%27,5 → %49,7`).
- **Uzun bağlam ölçekleme (`Q8_0` KV, `swap=0,00 GiB`):**
  - `Qwen3-1.7B` (`ctx=40960`, `rss=1,18 GiB`): `d=0` `10,41` / `d=1024` `9,64` / `d=8192` **`6,32`** *(§39: 5,59)* /
    `d=32768` **`2,96`** *(§39: 2,35)* / `d=40000` **`2,53 tok/s`** *(§39: 2,01 → **+%25,9**)*.
  - `Qwen3.5-4B` (`ctx=131072`, `state=50,3 MiB`, `rss=2,99–3,00 GiB`): `d=0` `3,65` / `d=1024` `3,62` / `d=8192` `3,37` /
    `d=32768` **`2,70`** *(§39: 2,42)* / `d=65536` **`2,20`** *(§39: 1,76)* / `d=130000` **`1,57 tok/s`** *(§39: 1,16 → **+%35,3**)*.
- **KL kapısı (`docs/quality.md`):** Dört modelin tamamında `fast_f16` ve `fast_q8` **KL < 0,01** ve `top1_match=True`
  geçti (`Qwen3.5-4B` `fast_q8`: `0,000214`, `16/16`; `Qwen3.5-2B` `fast_q8`: `0,001911`, `16/16`; `Qwen3.5-0.8B`
  `fast_q8`: `0,000283`, `16/16`; `Qwen3-1.7B` `fast_q8`: `0,001963`, `top1=True`, `greedy16=2/16` — `". The"` sonrası
  eş-olasılıklı ayrılma).
- **Son doğrulama (`clang-format` sonrası):** `tests/test_cpu_fast.py` yerel x86_64 `10 passed`, Pi 5 ARM64 `10 passed
  (0,92 s)`.

### 42.3 Gerçek çok-parçalı uzun bağlam NIAH doğrulaması (~14,5K token) [D]

512 tokenlik 29 parça boyunca RoPE konumları, causal mask, `Q8_0` GQA gruplamalı dikkat (`DotQ8_0_Q8_0_Group` /
`AccumQ8_0_F32_Group`), `FastExpF32x4` softmax ve hibrit Gated DeltaNet durum aktarımının uçtan uca doğrulanması için
çeşitli sensör kayıtlarından oluşan **36 953 karakter / 265 satırlık** günlük içine 3 derinlikte kod yerleştirildi:
%10 (`Project Orion`: `KESTREL-4829`), %50 (`Sector Delta`: `MARBLE-7315`), %90 (`Node Vega`: `COBALT-9164`).

| Model (`--fast --kv-q8 --threads 4`) | Gerçek token (parça) | Prefill | Decode | Max RSS *(vs `pp532`)* | Duvar süresi | Hatırlama |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-2B-Q4_K_M** (`ctx 262 144`, 3:1 DeltaNet) | **14 638** (29× 512) | **34,56 tok/s** | **6,50 tok/s** *(62 tok)* | **1,61 GiB** *(+0,08 GiB)* | 434,56 s | **3/3** |
| **Qwen3-1.7B-Q4_K_M** (`ctx 40 960`, 28 tam dikkat) | **14 401** (29× 512) | 9,58 tok/s | 3,74 tok/s *(72 tok)* | 2,01 GiB *(+0,78 GiB)* | 1 524,40 s | **3/3** |

- **Mimari fark (aynı ~14,5K bağlamda):** `pp532`'de benzer hızda olan iki modelden **Qwen3.5-2B** (6 tam dikkat + 18
  DeltaNet katmanı), **Qwen3-1.7B**'ye (28 tam $O(N^2)$ dikkat katmanı) kıyasla **3,61× daha hızlı prefill**, **1,74×
  daha hızlı decode** ve **0,40 GiB daha az RAM** tüketti.
- **Termal (32 dk 40 sn kesintisiz yük):** `PRE 55,4 °C →` (ara ölçüm `80,7 °C`) `→ POST 75,2 °C`, `arm=2400 MHz`,
  `get_throttled=0xf0000` (aktif alt nibble `0x0`, **aktif throttling yok**).
- İki model de `--kv-q8` ile 3/3 eksiksiz geçtiği için FP16 KV geri dönüş koşusuna gerek kalmadı.

## 44. Prompt GEMM'inin ve dikkatin bloklanması, çözüm yolları (2026-12-24) [D]

Ölçüm düzeneği: `yesil`, 4 iş parçacığı, `--fast --kv-q8`, soğutulmuş dönüşümlü koşular, saat 2400 MHz. "Önce" = aynı
günün çalışma ağacı, bu değişiklikler olmadan. Kısa prompt 471 / 483 token, uzun prompt 3765 token.

| Model | Metrik | Önce | Sonra | `llama.cpp` (aynı prompt) |
|---|---|---:|---:|---:|
| Qwen3-1.7B Q4_K_M | kısa prompt | 52,2 tok/s | **90,1** (+%72) | 49,5 |
| | uzun prompt | 26,8 | **61,1** (2,28×) | ölçülmedi |
| | çözüm | 9,9 | 9,9 | 8,8 |
| Qwen3.5-4B Q4_K_M | kısa prompt | 20,5–20,9 | **36,8–37,4** (+%79) | 19,0 |
| | çözüm | 3,69 | 3,64 | 3,23 |

Uzun promptun "sonra" değeri tam sayılı değer karışımından önceki derlemededir. Qwen3.5-4B başka bir modelden hemen sonra
koşunca 28–32 tok/s ölçüldü; arka arkaya koşularda 36,8–37,3. Olası neden, paketlenmeyen `lm_head`'in (510 MB) SD karttan
yeniden okunması (doğrudan ölçülmedi).

### 44.1 Ne değişti

1. **Karo GEMM (`cpu_gemm_arm64`):** ağırlık bloğu her 4 token için değil, 128 tokenlik karo başına bir kez `int8`'e açılır;
   iki taraf 4 sütunluk gruplarla iç içedir, `SDOT` şerit indeksiyle 4 satır toplar, yatay toplama yok. Bellekteki paketli
   ağırlık düzeni aynı kaldı: çözüm ve RAM etkilenmez. Yapay veriyle 4 çekirdekte:

   | Tür | Eski (profil) | 1 şerit | 2 şerit birlikte |
   |---|---:|---:|---:|
   | Q4_K | 191–195 GOPS | 291 | **321** |
   | Q5_K | ~148 | 286 | **313** |
   | Q6_K | 110–113 | 296 | **313** |

   Bu, 0,60 TOPS `SDOT` tavanının ~%52'si; gerçek modelde %49–54. Tarama: 32 panel (128 token), 10 blokluk sütun dilimi en
   iyi; 64 panel ve kısa dilim daha yavaş. Alt blok ölçeği için `MLA.4S` 416, `SCVTF + FMLA` 378 GOPS (açma maliyeti hariç
   deney); §40'taki "`MLA.4S`'ten kaçın" sonucu bu düzende geçerli değil.
2. **Ortak bloklu dikkat (`cpu_attention`, bütün mimariler):** 32 sorgu satırı bir K/V bloğunu L1'deyken paylaşır. Önceden
   her sorgu tokeni önbelleğin tamamını bellekten yeniden okuyordu. Q8_0 KV'de değerler `int8` kalır, 14 bitlik ağırlıkla
   `SDOT` ile karıştırılır. 512 konumdan uzun tek token çözümünde iş, başa göre değil konuma göre bölünür: 1527 tokende
   dikkat 15,6 → 12,8 ms/token (iki ara sürüm arası).
3. **DeltaNet:** bir tokenin güncellemesi sonrakinin sönümüyle tek geçişte. KV satırı yazımı NEON ve çok iş parçacıklı.

### 44.2 Kalite

KL, son token + 4 zorlanmış adım, `--kv-q8`; bütün satırlarda en olası token aynı (5/5).

| Karşılaştırma | Ortalama | En yüksek |
|---|---:|---:|
| Qwen3.5-0.8B, referansa karşı (21 token) | 0,00195 (önce 0,00138) | 0,0033 |
| Qwen3-1.7B, referansa karşı (21 token) | 0,00201 (önce 0,00314) | 0,0041 |
| Qwen3.5-0.8B, eski derlemeye karşı (1400 token) | 0,00226 | 0,0086 |
| Qwen3-1.7B, eski derlemeye karşı (1400 token) | 0,00089 | 0,0014 |

KL koşuları DeltaNet geçiş birleştirmesini içerir. Qwen3.5-2B 3912 tokenlik kayıtta gizli 3 kodun 3'ünü buldu.

### 44.3 Çözümü hızlandırma denemeleri

- **n-gram spekülatif çözümleme (`--spec-ngram`, zaten vardı) [D]:** kod yeniden yazmada Qwen3.5-4B 3,46 → 4,31 (taslak 3) /
  **4,35** (taslak 7), Qwen3-1.7B 9,92 → **11,72** / 11,65 tok/s. Serbest metinde taslak hiç oluşmadı: 2,98 → 2,87 ve
  10,10 → 10,30 (gürültü). Çıktı her durumda birebir aynı. Model başına bir kod ve bir metin istemi.
- **FP16 DeltaNet durumu (`--gdn-fp16`), NEON çevirimiyle:** 4B çözüm 3,69 → 3,73–3,74 tok/s (~%1,3). Qwen3.5-2B'de 61 adım:
  ortalama KL 0,0004, **en yüksek 0,0159**; hatırlama 3/3. Kapıyı (< 0,01) geçmediği için varsayılan **değil**.
- **İş parçacığı sayısı:** 4B çözüm 2 / 3 / 4 iş parçacığında 3,28 / 3,67 / 3,70. Ayrı çözüm sayısı gerekmez.

### 44.4 Olumsuz sonuçlar

- GEMM'de etkinleştirme için yazılımsal önden getirme (512 / 1104 / 2208 B): fark yok, çıkarıldı.
- Çözüm dikkatinde satır önden getirme (4–16 satır ileri): fark yok ya da daha yavaş, çıkarıldı.
- DeltaNet tek token adımı 4'er satırla: 10,7 → 11,2–13,1 ms; kazanç yalnız promptta.

### 44.5 Güç kaynağı

Yük altında çekirdek günlüğünde bir kez `Undervoltage detected!` görüldü (`get_throttled` geçmiş bitleri `0xf0000`); bir
llama.cpp koşusunda `0x8` (yumuşak sıcaklık sınırı) etkindi ve saat 2,2 GHz'e indi.

### 44.6 Ternary-Bonsai-2-4B: biçim (kod yazılmadı) [D]

Kaynak: https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf (dosya başlıkları) ve
https://github.com/PrismML-Eng/llama.cpp `prism` dalı.

- Dosyalar: `PTQ1_0` 0,95 GB (ggml türü **143**), `PQ2_0` 1,15 GB, `Q2_0` 1,21 GB (tür 42). Mimari `qwen35`, 32 blok, 2560 / 9216.
- Dönüşüm `prism.hadamard.*` alanlarında: sürüm 2, blok **512**, `sign_mode = explicit` (2560 / 4096 / 9216 genişlikleri için
  işaret vektörü), dönüştürülmüş 200 ağırlığın adı, `token_embd` için ters dönüşüm, `gdn_v_grouped = true`.
- **Od Ana bugün bunu okumuyor:** `core/models/qwen35.cpp` `qwen35.hadamard_block_size` arıyor. Bu dosya yüklenirse dönüşüm
  atlanır ve çıktı yanlış olur; önce açık bir ret, sonra destek gerekir.
- `PTQ1_0` üçlü sırası bizim `kCodecPtq1_0` ile aynı değil: değerler 5'li bayt içinde değil, bayt grupları boyunca dizilir ve
  `q · 3^n` taşmasıyla çözülür (`dequantize_row_ptq1_0`).
