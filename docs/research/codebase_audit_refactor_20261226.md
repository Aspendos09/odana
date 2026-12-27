# Odana Proje Geneli Ölümcül Hata (P0/P1) ve Refactoring Denetim Raporu (2026-12-26)

> **Kapsam:** 4 paralel salt-okunur denetim ajanı tarafından tüm `odana` deposunun (`core/`, `native/cpu/`, `native/vulkan/`, `native/engine/`, `native/server/`, `native/eval_session.h`, `native/eval.cpp`, `build.zig`, `tools/`, `tests/`) kaynak satırı doğrulanarak çıkarılmış konsolide rapordur.
>
> **Özet Sayılar:** **40 `P0`** *(çökme / UB / GPU OOB / bellek-kaynak sızıntısı / derleme bozukluğu)* · **44 `P1`** *(sessiz yanlış çıktı / KV & durum sapması / sahte-yeşil test)* · **18 `P2`** *(yüksek getirili refactor & teknik borç)*.
>
> **Önceki Checkpoint Commit’leri:** `475c41d`, `3020694`, `cf47e43`, `0c62dde` (bu raporda hiçbir kaynak dosyası henüz değiştirilmedi).

---

## Acil İlk 10 ("En Tehlikeli & Hızlı Kazanç" Özeti)

| # | Seviye | Konum | Neden Çok Kritik? |
|---:|---|---|---|
| 1 | `P1` *(tr_TR için kritik!)* | `native/engine/policy.cpp:75-85` | `ParseDoubleDecimal`, `,`→`.` çevirip **locale-bağımlı `strtod`** çağırıyor → **`tr_TR.UTF-8` / `de_DE.UTF-8`** altında tüm `QualityTable` satırlarını sessizce düşürüyor! |
| 2 | `P0` | `native/vulkan/vk_ops.cpp:1712-1713` | `QkvNormRope`, Q8_0/Turbo4 olarak ayrılmış daha küçük KV tamponlarına **koşulsuz FP16 yazıyor** → **GPU OOB / `VK_ERROR_DEVICE_LOST`**. |
| 3 | `P0` | `native/engine/engine.cpp:91-94`, `policy.cpp:270-273` | `TensorInfo::alias` yoksayılıyor → `safetensors` / Qwen3.5 alias’lı tensörlerde **heap over-read** ve yanlış MoE/MTP sınıflandırması. |
| 4 | `P0` | `native/server/sampler.cpp:72-86, 180-195, 338-355` | `min_p >= 1.002f` veya `logits[0] == NaN` tüm 16 SIMD şeridini zehirleyip **`ids_[SIZE_MAX]` heap OOB çökmesi** yapıyor. |
| 5 | `P0` | `build.zig:624, 997-1002` + `tools/prune_zig_cache.py:150-156` | 9 shader’ın `#include` ettiği `kv_turbo.glsl` build input’ta **yok** (bayat SPIR-V) + `prune_cmd` derlemeyle **paralel çalışıp taze `h/` manifest’lerini siliyor**. |
| 6 | `P0` | `native/vulkan/vk_backend.cpp:1666-1686` | `Argmax` CPU readback öncesi **`HostReadBarrier()` eksik** → Vulkan sync validation ihlali / bayat okuma riski. |
| 7 | `P0` | `native/server/chat_api.cpp:1615-1625` | `[geçerli_resim, bozuk_resim]` isteklerinde `EvictImages` erken dönüşte çalışmıyor → **sınırsız RAM sızıntısı**. |
| 8 | `P0` | `native/engine/engine.cpp:102` | Vulkan `WeightPlaces`, `enable_mtp == true` iken bile MTP ağırlıklarını **atlıyor** → `--spec-mtp`’de `VK_NULL_HANDLE` çökmesi. |
| 9 | `P0` | `tools/thinking_notes/benchmarks/judges.py:148-167` | Üretilen kod `sys.exit(0)` çağırıp testleri atlayarak **`["pass"]`** döndürebiliyor + timeout’ta yetim alt süreçler kalıyor. |
| 10 | `P1` | `tests/test_qwen35_golden.py:45-47` | `KL_TOLERANCE = PROB_TOLERANCE = TIE_MARGIN = float("inf")` → **herhangi bir yanlış çıktı yeşil geçiyor**! |

---

## Bölüm 1 — `P0`: Ölümcül / Çökme / UB / Bellek ve Kaynak Sızıntıları (40 Bulgu)

### 1.1 `core/` ve `native/cpu/` (10 `P0`)
1. **`core/models/gemma4.cpp:498-532`** (`ForwardGreedyAll`, `ForwardNoHead`): `Forward` içindeki token ID sınır kontrolü yok → `-1` veya `>= vocab` ile `Embed()` OOB okuma. *Çözüm:* Ortak `ValidTokens()` yardımcısı.
2. **`core/models/gemma4_audio.cpp:19-23, 259-266, 304-316`** (`WeightF32`, `RunSubsampling`, `RunCausalDepthwiseConv`): `WeightF32` F32 dışı/boş tensörde `nullptr` döner, sınır kontrolü yok → doğrudan `Conv2d`/`w[j]` deref çökmesi. *Çözüm:* `FindWeights` içinde tip/şekil/bayt doğrulaması (`kShapeMismatch`), `memcpy`/`LoadLe`.
3. **`core/models/gemma4.cpp:250-265`** (`ComputeRopeTable`): `AllocateSpan` OOM durumunda sessizce `return` edip `kOk` döner → sıfırlanmış RoPE tabloları. *Çözüm:* `InitStatus::kOutOfMemory` döndür.
4. **`core/models/inkling2.cpp:99-105, 239, 692-694, 854-856`** (`ReadInkling2Config`, `PushBlock`, `Layers`): `(layers + block_size - 1) / block_size <= kMaxBlocks (8)` kontrolü yok → `stack_` taşması; ayrıca `bank_blocks_` `-1` olabilir; `ff`/`conv`/`context`/`n_rel`/`max_context`/`max_batch` pozitiflik kontrolü eksik.
5. **`native/cpu/cpu_attention.cpp:168-174, 281, 317` & `cpu_fast_backend.cpp:722, 765-771, 847, 1278`**: `std::vector<float>` (`alignof=4`) ve `uint8_t` tamponları `alignas(16) PanelQ8_0*`/`BlockQ8K*`’e doğrudan `reinterpret_cast` ediliyor (**strict-aliasing + alignment UB**); `cpu_attention.cpp:89, 266, 305` ham KV baytlarını `const uint16_t*` olarak okuyor. *Çözüm:* Tipli/hizalı tampon + `memcpy`.
6. **İşaretli tamsayı taşması & sıfıra bölme:**
   - `core/models/gemma4.cpp:66-70` (`NaN`, `<= 0` kontrolünü atlatıyor)
   - `core/models/gemma4_audio.cpp:106-116` (`mel_bins <= 0` → `sub_flat_dim_` sarıyor)
   - `core/models/qwen4exp.cpp:102-104, 349` (negatif `ple_layer`, `uint64_t` sarmalı PLE sınır atlama)
   - `core/models/qwen35.cpp:470` (`offset == INT64_MIN` iken `-offset` UB)
   - `core/models/kv_rows.h:59-67, 89` & `gemma4.cpp:568, 577, 603, 629` (`first + count`, `count * row_bytes` taşması)
   - `native/cpu/cpu_attention.cpp:503, 510` (`job.n == 0 && first_position == 0` → `AttnRowsPerBlock` sıfıra bölme)
   - `native/cpu/cpu_fast_backend.cpp:2482` (`situ_beta` koşulsuz bölme), `2624-2645` (`ClipQKV` `scale_floor`/`ss`/`rss`/`ring`), `2580` (`ShortConv` `head_size <= 0`).
7. **`core/backend/cpu_backend.cpp:693` & `native/cpu/cpu_fast_backend.cpp:2236, 2462`** (`MoeSoftmaxFfn`, `MoeFfn`): `used > experts` iken `best == -1` → **`chosen[SIZE_MAX] = 1` OOB yazım**.
8. **`native/cpu/cpu_fast_backend.cpp:475-581, 2777` & `core/backend/cpu_backend.cpp:86, 108, 122`**: Kontrolsüz `rows*cols*4` + fırlatan `new`, `kQ8_0` `UploadRows`/`ReadRows` sessiz no-op, `ElemBinary` sıfır sınır kontrolü, `CpuBackend::UploadRows`/`ReadRows` `t.id` kontrolsüz, `F32` 4-bayt hizalama varsayımı.
9. **Eksik şekil kontrolleri:** `inkling2.cpp:200-208` (yalnız `layers_[0]`), `gemma4.cpp:142-157` (`ple_tok_embd_.rows == embed_.rows` yok), `gemma4_vision.cpp:166-225, 283`, `qwen35.cpp:277-291` (`l.up`, `output_.cols`), `qwen4exp.cpp:226, 343-348` (`ratio >= 0`, `ple_norm_*`).
10. **`core/quants/dequant.cpp:398, 468` & `core/models/kv_rows.h:29`**: `Dequantize`/`RowBytes` `n < 0 || n % block_size != 0` kontrolü eksik; `RotateLeft` `by <= bytes.size` koruması yok.

### 1.2 `native/vulkan/` ve `native/engine/` (13 `P0`)
11. **`native/engine/engine.cpp:102, 532`** (`WeightPlaces`): `enable_mtp == true` iken bile MTP ağırlıklarını `kSkip` yapıyor → `--spec-mtp`’de `VK_NULL_HANDLE` çökmesi.
12. **`native/engine/engine.cpp:91-94` & `policy.cpp:270-273`**: `TensorInfo::alias` okunmuyor → `safetensors` / Qwen3.5 alias’larında **heap over-read** ve yanlış özellik/yerleşim.
13. **`native/vulkan/vk_ops.cpp:1712-1713`** (`QkvNormRope`): Q8_0 / Turbo4 tamponlarına koşulsuz FP16 yazıp `kv_fmt = kF16` eziyor → **GPU OOB / `VK_ERROR_DEVICE_LOST`**.
14. **`native/vulkan/vk_backend.cpp:854-855, 1562-1564` & `vk_ops.cpp:159-162`**: `EnsureStaging` `void` dönüyor; OOM durumunda `staging_.mapped()` null/küçükken doğrudan `memcpy`.
15. **`native/vulkan/vk_backend.cpp:1451, 658, 1191, 1257-1258, 1305, 1379`**: `vkAllocateDescriptorSets`, `vkCreateQueryPool`, `vkBeginCommandBuffer`, `vkEndCommandBuffer`, `vkResetFences`, `vkResetCommandPool` **`VkResult` kontrolsüz**.
16. **`native/vulkan/vk_backend.cpp:1763-1766` & `vk_qwen4.cpp:545-552`**: `EnsureScratch` ve `QsaDecodeAttention` büyüdüğünde eski `TensorRecord::buf`’u serbest bırakmıyor → **VRAM sızıntısı**.
17. **`native/vulkan/vk_ops.cpp:155`** (`Embed`): `tok < 0 || tok >= w.rows` kontrolsüz → `uint64_t` sarımıyla host segfault.
18. **`native/vulkan/vk_backend.cpp:1553, 1578, 1747` & `vk_backend.h:836, 843`**: `UploadRows`/`ReadRows` `t.id` kontrolsüz; `WaitToken` `cmd_slot`/`token_slot` kontrolsüz; **`kTokenRing (4) < kCmdRing (6)`** → beklemeksizin >4 submit’te slot ezilmesi.
19. **`native/vulkan/vk_backend.cpp:1666-1686`** (`Argmax`): `Flush()` + `memcpy` öncesi **`HostReadBarrier()` eksik**.
20. **`native/vulkan/vk_backend.cpp:1506-1517`** (`AllocateKv`): `AllocateBytes` başarısız olsa bile `kv_alloc_index_`, `kv_host_bytes_`, `kv_vram_bytes_` güncellenmiş kalıyor.
21. **`native/vulkan/vk_backend.cpp:1439`** (`BindBuffers`): `desc_used_ >= 3072` olunca adım ortasında `Flush()` + `BeginCmd()` çağırıp profil zaman damgalarını ve `step_rows_`’u sıfırlıyor.
22. **`native/vulkan/vk_ops.cpp:1491, 1520, 2070, 2084, 2149, 2158`**: `EnsureQ8Shadow` başarısız olsa bile `q8_shadow_key_.valid = writes_q8` işaretleniyor.
23. **`native/engine/engine.cpp:211, 58` & `policy.cpp:29-31`**: `OpenSplitParts` `part >= 100000`’de `size_t` underflow (`length_error`); `BlockOf`/`BlockIndexOf` >19 hanede işaretli `int64_t` taşması.

### 1.3 `native/server/`, `native/eval_session.h` ve `native/eval.cpp` (9 `P0`)
24. **`native/server/sampler.cpp:180-195, 338, 345, 355`** (`Candidates`, `Sample`): `min_p >= 1.002f` veya `best == NaN` durumunda `ids_` boş kalıyor → **`ids_[SIZE_MAX]` heap OOB çökmesi**.
25. **`native/server/sampler.cpp:72-86, 226, 236, 294, 312-313`**: `logits[0] == NaN` tüm 16 SIMD şeridini zehirliyor; `repeat_penalty == 0.0f` (`+inf`); `temperature == 1e-40f` (`0 * inf = NaN`).
26. **`native/server/chat_api.cpp:368-384`, `json.cpp:264-268`, `eval_session.h:167, 196, 287, 302, 465-467, 666-690`**: Kontrolsüz `double → int64_t/uint64_t` (`1e999`, `1e30`, `-1`), `errno == ERANGE` yoksayılıyor, `IdsOf` string/`null`/`true` öğelerini sessizce token `0` yapıyor.
27. **`native/server/chat_api.cpp:566-610, 1615-1625`** (`AddImage`, `RenderAndTokenize`): `[geçerli_resim, bozuk_resim]` hatasında `EvictImages` çalışmıyor → **sınırsız RAM sızıntısı**.
28. **`native/server/text.cpp:30, 49`** (`DecodeUtf8`, `Trim`): 32+ continuation baytta `0x7F >> n` → **shift-overflow UB**.
29. **`native/server/http.cpp:131, 193, 218, 243, 270`**: Timeout yok (tek iş parçacıklı DoS, `/health` dahil kilitlenir), başlıkta `O(N^2)` arama, kalıcı `accept` hatasında %100 CPU busy-loop, `Listen` hatasında socket sızıntısı, `Transfer-Encoding: chunked` sessizce boş body sayılıyor.
30. **`native/eval.cpp:106, 124, 53, 122`**: Negatif `STEPS` sonsuz döngüye giriyor; `fwrite`/`fclose` kontrolsüz.
31. **`native/server/chat_store.cpp:471` & `chat_api.cpp:1158`**: Disk-cache `.meta` yüklemesinde `part.count * row_bytes_` taşma UB ve eksik sınır kontrolü.
32. **`native/server/chat_api.cpp:790, 846` & `eval_session.h:410, 443, 670, 686`**: `StateBytes()` / `KvRowBytes()` `< 0` ve çarpım taşması kontrolsüz `resize()` (kontrat ihlali sertleştirmesi).

### 1.4 `build.zig`, `tools/` ve `tests/` (8 `P0`)
33. **`build.zig:624`** (`buildShaderHeaders`): 9 shader’ın `#include` ettiği `kv_turbo.glsl` `addFileInput`’ta **eksik** → bayat SPIR-V başlıkları.
34. **`build.zig:997-1002` + `tools/prune_zig_cache.py:150-156`**: `prune_cmd` derlemeyle **paralel** koşuyor ve eski tek bir `o/` kaydı silinince `--min-age-seconds` yoksayıp **tüm `.zig-cache/h/` içeriğini** siliyor.
35. **`tools/thinking_notes/benchmarks/judges.py:148-167` (`judge_code`) & `tasks.py:305-315` (`passes_examples`)**: `sys.exit(0)` ile erken çıkış testleri atlayıp `["pass"]` veriyor; timeout’ta `os.killpg` yok (yetim süreç); `resource.setrlimit` / sandbox yok.
36. **`tools/thinking_notes/session.py:31-36, 44-55, 71-86`**: `__init__`’te `_read()` patlarsa süreç/pipe sızıyor; `close()` timer’ı iptal etmiyor; `json.loads` ve `BrokenPipeError`/`OSError` `SessionError`’a çevrilmiyor.
37. **`tools/thinking_notes/drive.py:549-554`** (`end_leftovers`): PowerShell string içine kaçışsız `{path}`, `timeout=` yok, aynı exe’yi kullanan tüm süreçleri öldürüyor.
38. **`tools/thinking_notes/drive.py:702` & `probes.py:319`**: Paylaşılan sabit `check.bin` / `probe.bin` → paralel koşuda birbirinin logit’lerini sessizce eziyor.
39. **`tools/build.py:63-71`** (`_ensure_vk_inc`): Kırık symlink varsa `exists()` `False` dönüp `symlink_to` `FileExistsError` fırlatıyor.
40. **`tools/thinking_notes/variants.py:553-554`**: `open_session(...)` `with` bloğu dışında açılıyor (`TemporaryDirectory` patlarsa VRAM sızıntısı) ve `todo` boşken bile model yükleniyor.

---

## Bölüm 2 — `P1`: Sessiz Yanlış Çıktı / Durum Bozulması / Sahte-Yeşil Testler (44 Bulgu)

### 2.1 `core/` ve `native/cpu/` (8 `P1`)
- `core/models/gemma4.cpp:445, 542-550` (`ForwardEmbeddings`): `n > max_batch_` iken `bidirectional=true` parçaları birbirini göremiyor.
- `native/cpu/cpu_attention.cpp:342`, `cpu_backend.cpp:280-296, 755, 896`, `cpu_fast_backend.cpp:2391, 2550, 2759`, `inkling2.cpp:477, 604, 644`: Softmax / `ContrastLogits` / `ContrastAitken` / `Softcap` içinde sessiz `NaN`/`+inf` yayılımı (`SetLoopContrast` `omega=+inf` kabul ediyor).
- **`native/cpu/cpu_gemm_arm64.cpp:477-498` (`MixPanelsQ8_0`)**: Negatif Q8_0 blok scale değerleri `peak` dışı kalıp **`vcvtnq_u32_f32` ile sessizce 0’a kırpılıyor**!
- `native/cpu/cpu_gemm_arm64.cpp:276` (`GemmStripTile`): `panels > kMaxPanels` iken sessizce `return`.
- `core/models/qwen35.cpp:621-623` (`MtpDraft`): `mtp_pos_ >= max_context_` son KV slotunu sessizce eziyor; `position + rope_offset_` sınır kontrolsüz.
- `core/models/inkling2.cpp:395` (`Rewind`): `Mark()` çağrılmadan veya farklı pozisyonda çağrılırsa sıfır tamponları canlı conv durumuna kopyalıyor.
- `core/models/gemma4_audio.cpp:259-266` (F16 bias/norm sessizce kapanıyor), `core/quants/dequant.cpp:150-156` (`Ue4m3HalfToFloat` üst bit mod 16 sarıyor).
- `core/models/gguf_lookup.h:37-46` (`Name::Add` negatif sayıda bozuk ASCII), `core/models/gemma4.cpp:558-561` (`Logits()` unchecked).

### 2.2 `native/vulkan/` ve `native/engine/` (10 `P1`)
- **`native/vulkan/vk_ops.cpp:618, 666, 821, 1727, 1983` & `vk_qwen4.cpp:403, 538`**: `keys.kv_fmt != values.kv_fmt` hiç doğrulanmıyor.
- **`native/vulkan/vk_backend.cpp:1506-1511`**: `kv_alloc_index_ / 2` sliding, global ve MTP KV’lerini karıştırıyor; `by_budget` K’yi VRAM’e V’yi RAM’e koyabiliyor.
- `native/vulkan/vk_ops.cpp:698-700, 1878-1910`: `RelAttention`/`UseFlashAttention`/`UseDecodeAttention` yanlış pipeline handle’ı veya küresel `kv_q8_` kontrol ediyor (`kTurbo4` ve karma modları bozar).
- `native/vulkan/vk_qwen4.cpp:233` (`MoeSplitPrompt`): `kMoeMmF32` seçimini yoksayıp FP16 zorluyor.
- `native/vulkan/vk_ops.cpp:416` (`DispatchLinear`): `dst_override != VK_NULL_HANDLE` iken bile `y.tensor.version` artırıp önbelleği bozuyor.
- **`native/vulkan/vk_tune.cpp:78-145`**: Gerçek GPU ölçümü yapmayan bir stub; yalnız `linear`/`attention` satırlarını okuyup **ölçülmemiş varsayılanları kullanıcı Perf DB’sine kazanan olarak yazıyor**!
- `native/engine/engine.cpp:497-550` vs `vk_backend.cpp:451`: `ODANA_VK_FAST=1`, `ComputePolicy` sonrası `fast_math_`’i açıp 64K bütçelemesini atlıyor.
- **`native/engine/policy.cpp:75-85, 126`**: Locale-bağımlı `strtod` (`tr_TR.UTF-8`’de tüm `kDefaultQualityMd`’yi siler!) + negatif/`-inf` KL kabulü.
- `native/engine/policy.cpp:294-305, 328`: `EstimateContextBytes` `double → int64_t` taşma UB + `kv_room < 0` iken hâlâ `hybrid_kv = true`.
- `native/engine/engine.cpp:446, 498-578`: `Engine::Load` yeniden yüklemede eski state/backend’i sıfırlamıyor; `std::atoi` geçersiz env’i sessizce `0` yapıyor.

### 2.3 `native/server/`, `native/eval_session.h` ve `native/eval.cpp` (10 `P1`)
- **`native/server/chat_api.cpp:1961-1974, 2027`**: Speculative stop token kabul edilince `consumed_` motor durumundan sapıyor.
- **`native/server/chat_api.cpp:1992-2016`**: `reasoning_budget_` zorla kapatırken `spec_queue` temizlenmiyor.
- `native/server/chat_api.cpp:1988-1991, 2011-2014`: `finish == "error"` olduğunda `consumed_` temizlenmiyor.
- `native/server/chat_api.cpp:1004`: Geçici `SaveKvRows` okuma hatası `store_writable_`’ı süreç ömrü boyunca kalıcı `false` yapıyor.
- `native/eval_session.h:364, 456, 477-481, 630, 686-695`: `Restore`/`Drop`/`WriteKv`/ara-döngü `Advance` hatalarında bayat `logits_`/`early_logits_`/`mid_logits_` veya karma KV durumu kalıyor (dosya başlığı kontratını ihlal ediyor).
- `native/eval_session.h:335, 345-351, 372`: `temp_min > temp_max` `std::clamp` UB, `rep_ids` çift ceza + her adımda `std::map`, `break_on` yalnız tek tokene bakıyor.
- `native/server/tool_parser.cpp:186, 222, 239-240`: `int64_t(v->number)` UB + aralık taşması.
- `native/server/json.cpp:217, 264, 303`: Tekil surrogate’lar bozuk UTF-8 olarak çıkıyor, `Infinity` geçersiz JSON’a yazılıyor, `DumpValue` derinlik korumasız.
- `native/eval_session.h:524-607`, `chat_api.cpp:1703`: Skaler `std::exp` ile 3 geçiş + maskeleme eşiği aşılmadan tam `json::Value` derin kopyası.
- `native/server/main.cpp:108, 191, 202-213`: `--port`, `--temp`, `--cache-ram` sessiz `atoi`/`atof`/`<< 20` taşması.

### 2.4 `build.zig`, `tools/` ve `tests/` (16 `P1`)
- `tools/thinking_notes/probes.py:197-200` (`Rule.ends()` hâlâ `answer_mean` yerine `mean` kullanıyor).
- `tools/thinking_notes/benchmarks/loader.py:82-155` (`load_math`, `load_mcq` `probe=` ve `values=` doldurmuyor; `level`/`len(opts)` korumasız).
- `tools/thinking_notes/benchmarks/judges.py:37-58, 87-113` (`extract_aime_int` düz metin fallback’i `"Step 5 gives Answer: 1234"` → `5`, `"123,456"` → `456`; `_try_sympy_equal` geniş `except Exception`; `\boxed{\{}` ve `\frac{\sqrt{2}}{2}`).
- `tools/run_tests.sh:24-34` (kontrolsüz `mkdir`, `grep` filtresi `ImportError`/`SyntaxError`/`INTERNALERROR` satırlarını yutuyor).
- `tools/perf_matrix.py:47, 73, 139-158` (eksik metrikleri sessizce atlayıp exit `0`, sabit A/B sırası, `TimeoutExpired` yakalanmıyor).
- `tests/test_qwen35_golden.py:45-47` (üç tolerans da `float("inf")`).
- `tools/thinking_notes/drive.py:434-441` (`"shared"` cache `drawn` parametrelerini yoksayıyor → `pressure` `full`’u kirletiyor).
- `tools/thinking_notes/drive.py:472-475` (`pressure` döngüde `finish="loop"` vermiyor).
- `tools/thinking_notes/drive.py:574-602, 645-660` (`parse_policy` `1.0` reddediyor, `aime24:5-` `ValueError`).
- `tools/thinking_notes/experiment.py:216, 227` (`WSLENV` üzerine yazılıyor → `ODANA_VK_DEVICE` düşüyor).
- `tools/thinking_notes/variants.py:346, 372, 414` (`run_slots` boş `COLD` geçiriyor, `run_kv` negatif drop, `run_chain` `sizes[-1]`).
- `tools/thinking_notes/branches.py:46-88, 111, 127` (sabit Inkling işaretleri, `done` anahtarında `--fold` yok, `tasks.right()` yok).
- `tools/thinking_notes/tasks.py:279, 311` (`modules.judge` tekilleştirmiyor; `passes_examples` statement doctest’te patlıyor).
- `tools/thinking_notes/score.py:47` & `replay.py:171, 191, 223` (`KeyError` / `TypeError` / `ZeroDivisionError`).
- `tests/test_server_http.py:88-89, 645-1189` (8 başlangıç döngüsünde timeout yok; fixture’da `TimeoutExpired` kill yok).
- `build.zig:769-793` (`native_cli_mod` / `native_server_mod` `-O3` ve `-fvisibility=hidden` taşımıyor).

---

## Bölüm 3 — `P2`: Yüksek Getirili Refactor & Yapısal Borç (18 Bulgu)

- **`native/engine/decode_controller.{h,cpp}` (en büyük mimari kaldıraç):** `chat_api.cpp` (327 satır `Generate`) ve `eval_session.h` (`Generate`) tek yerde birleşir → `P1 #10/#11/#12/#15` yapısal olarak ortadan kalkar, kapalıyken bit-birebir 0 ek yük, `DRY`/`min_p`/`stall-gate`/`LoopCD` tek kaynakta yaşar.
- **`KvSlotSpec` (`core/backend/backend.h` + `vk_backend.cpp` + `policy.cpp`):** `keys.kv_fmt != values.kv_fmt` ve `kv_alloc_index_ / 2` hatalarını kalıcı kapatırken 128K Inkling karma KV (`Mix B/C`) yolunu açar.
- **`RuntimeConfig` / `VulkanEnv` tek noktadan ayrıştırma:** 26 dağınık `std::getenv` + `std::atoi` çağrısını `std::from_chars` ile tek yerde toplar.
- **`vk_ops.cpp` `DispatchSimple` sadeleştirmesi:** 21 tekrarlanan `vkCmdBindPipeline` dizisini ~200 satır kısaltır.
- **`eval_session.h` IPC & bellek hızlandırma:** Lazy `early`/`mid` kopyası, `score_from` toplu prefill, `WriteKv`’de boyutlu `read()`, vektörize `ComputeRowStats`, `topk_logits`/`probe_answer`.
- **`core/` ortak yardımcılar & tahsis temizliği:** `Gemma4`’ün `FillRopeTable`/`kv_rows.h` kullanması, ortak `ValidateTokenBatch`/`ForEachChunk`, `Top2Lead`/`SoftmaxInPlace`/`GatedRmsNormImpl`, `CpuFastBackend`/`cpu_attention` per-call `std::vector` yerine thread-local scratch, little-endian state serileştirme, `Reshape` boyut assert’i, duplicate `#include <vector>` (`vk_backend.h:35-36`).
- **`build.zig` & `tools/thinking_notes/` temizliği:** `arm64_kernel_flags` yeniden adlandırma, ölü `ShaderSpec.define4`, ortak `read_jsonl`/`windows_path`/`open_thinking`, `notes.py:116` `" \n"` ban düzeltmesi, `scratch/*.py` kırık referansları, `drive.py:693` iç döngü `break`, `test_server_cache_disk.py:106` sabit `sleep`.

---

## Bölüm 4 — Önerilen Dalga Dalga Düzeltme Planı (Her Dalga TDD + Yeşil Test)

| Dalga | Kapsam | Tahmini Süre | Doğrulama |
|---|---|---|---|
| **Dalga 1 — Kritik Güvenlik & `tr_TR` / GPU Çökme Düzeltmeleri** | `policy.cpp` (`ParseDoubleDecimal` locale-free + `alias`), `engine.cpp` (`alias`, `enable_mtp`, `ODANA_VK_FAST`, `OpenSplitParts`, `BlockOf`), `vk_ops.cpp` (`QkvNormRope` Q8/Turbo guard, `kv_fmt` assert, `Embed` bounds, `DispatchLinear` version), `vk_backend.cpp` (`Argmax` barrier, `EnsureStaging`, `EnsureScratch` leak, `kTokenRing`, `AllocateKv` accounting, `VkResult`) | ~1 oturum | `test_engine_policy`, `test_vk_qwen4`, `test_vk_quant_types`, `test_eval_session`, validation |
| **Dalga 2 — Server / Sampler / JSON / CPU Çökme & UB Düzeltmeleri** | `sampler.cpp` (`min_p`, `NaN` SIMD, `repeat_penalty`), `json.cpp` / `eval_session.h` / `tool_parser.cpp` (checked `int64_t` casts, `IdsOf`), `chat_api.cpp` (`images_` leak, spec stop, `reasoning_budget_`, `finish=error`, `SaveStep`), `http.cpp` (timeouts, `O(N^2)`, `Listen` leak), `text.cpp` (`Trim` UB), `eval.cpp` (`steps < 0`), `core/` (`Gemma4` bounds/RoPE/bidir, `Gemma4Audio`, `Inkling2` `kMaxBlocks`/`Rewind`, `MixPanelsQ8_0`, `chosen[SIZE_MAX]`, `cpu_attention` alignment/div0) | ~1–2 oturum | `test_server_sampler`, `test_server_http`, `test_eval_session`, UBSan/ASan CPU tests |
| **Dalga 3 — Build, Harness & Sahte-Yeşil Test Düzeltmeleri** | `build.zig` (`kv_turbo.glsl`, `prune_cmd`, `-O3`), `prune_zig_cache.py`, `judges.py` (`sys.exit(0)`, `killpg`, `strict`), `probes.py:194` (`answer_mean`), `loader.py` (`probe=`/`values=`), `drive.py` (`shared` key, `pressure`, `end_leftovers`, temp scratch), `session.py`, `experiment.py` (`WSLENV`), `run_tests.sh`, `perf_matrix.py`, `test_qwen35_golden.py`, `test_server_http.py` timeouts | ~1 oturum | `ruff` + tüm Python/build testleri |
| **Dalga 4 — Yüksek Getirili Mimari Refactor (Faz-2 Hazırlık)** | `DecodeController` (`chat_api` ↔ `eval_session`), `KvSlotSpec` (128K karma KV zemini), `RuntimeConfig`, `vk_ops.cpp` `DispatchSimple`, `eval_session.h` süreç-içi `topk_logits`/`probe_answer`/`score_from`, `vk_tune.cpp` stub kararı | ~1–2 oturum | Tam regresyon + Faz-2 `P2-W0` hazır! |

---

## Bölüm 5 — Mimari Karar Sorgulaması (“Kutsal İnek Denetimi”: Neyi Koruyalım, Neyi Değiştirelim?)

Elimizdeki **40 `P0` / 44 `P1` / 18 `P2`** gerçek veri, geçmişteki bazı temel tasarım kararlarımızın ödediği vergiyi netçe ortaya koydu:

1. **`zig c++` + `build.zig` → Derleyiciyi KORU, `build.zig` disiplinini DÜZELT**
   - **Neden koru:** Tek bir taşınabilir arşivle Linux x86_64, RPi5 aarch64, Windows `.exe` ve WASM çapraz derlemesi CMake+MinGW+Emscripten üçlüsüne göre açık ara üstün.
   - **Nesi yanlıştı:** `prune_cmd.step`’i paralel derleme adımlarına bağlayıp aktif `.zig-cache/h/` manifest’lerini silmek, `kv_turbo.glsl` include’unu takip etmemek, `native_cli_mod`/`native_server_mod`’u `-O3` dışı bırakmak. **Çözüm:** `addShaderIncludes`, açık `zig build prune-cache`, tek tip `native_shared_flags`. Uzun vadede shader tablosunu tek kaynakta üretmek (`build.zig` + `vk_pipelines.cpp` + `vk_backend.h` üçlü senkronunu kaldırmak).

2. **`wasm32-freestanding` (no-libc) `core/`’u yerel GPU motoruyla paylaşmak → Gerçek vergisi ~10 `P0` bug!**
   - **Veri:** `core/` içindeki 10 `P0` hatasının çoğu (`ComputeRopeTable`, `RotateLeft`, `Dequantize`/`RowBytes`, `Name::Add`, `WeightF32`, taşma/NaN kontrolleri) std/libc olmadığı için elle yazılan sınır/bellek/matematik kodlarından doğdu.
   - **Hemen düzeltme:** Test edilmiş, freestanding güvenli yardımcıları `core/base/` altında merkezileştir (`ValidTokens`, `CheckedAdd/Mul`, `IsFiniteF32`).
   - **Ürün kararı (sahip için):** Tarayıcı WASM hâlâ ana ürünse bu yapı korunur; asıl ürün yerel GPU/RPi5 ise WASM’ı dondurmak/ayırmak `core/` hata yüzeyini yarıya indirir.

3. **`odana_eval` JSON-over-stdin + geçici dosya logit IPC’si & çiftlenmiş decode döngüsü → Boruyu KORU, dosya IPC ve çiftlemeyi SİL**
   - **Neden koru:** WSL→Windows `.exe` JSON borusu, OS sınırını aşan en sade GPU kontrol mekanizması.
   - **Nesi yanlıştı:** `chat_api.cpp` ve `eval_session.h`’ta iki ayrı decode döngüsü biriktirmek (`spec_ahead`, `reasoning_budget_`, `std::clamp`, `std::map` hatalarını üretti) ve probe başına ~13 MB disk/9P geçici dosya yazmak. **Çözüm:** Tek `DecodeController` + süreç-içi `topk_logits`/`choice_probs`/`score_from`.

4. **Tek iş parçacıklı, timeout’suz `http.cpp` ve 2K satırlık monolit dosyalar (`vk_ops.cpp`, `vk_backend.cpp`, `chat_api.cpp`) → YANLIŞ KARAR, ŞİMDİ BÖL**
   - **Veri:** 21 tekrarlanan `vkCmdBindPipeline` bloğu, ~100 tekil `VkPipelineObj` alanı, 327 satırlık `ChatApi::Generate` ve tek asılı istemcinin `/health`’i bile kilitlediği `http.cpp` doğrudan copy-paste `P0`/`P1` hataları üretti. **Çözüm:** Dalga 3–4’te `DecodeController`, `ChatApi::Generate` yardımcıları, `http.cpp` timeout’ları ve `vk_ops.cpp` `DispatchSimple`.

5. **İnsan için yazılmış Türkçe virgüllü Markdown’ı (`docs/quality.md`) C++’ta parse etmek + stub `vk_tune.cpp` + `float("inf")` golden testleri → KESİNLİKLE YANLIŞ**
   - **Veri:** `tr_TR.UTF-8` locale’de `strtod` tüm kalite tablosunu sessizce sildi; `vk_tune.cpp` ölçülmemiş varsayılanları kullanıcı Perf DB’sine kazanan yazdı; `test_qwen35_golden.py` her çıktıyı yeşil geçti. **Çözüm:** Makine tarafından okunan politika locale-bağımsız olmalı (`ParseDecimalC` şimdi, JSON/C-locale uzun vadede); stub’lar asla kalıcı DB’ye yazamaz; kalibre edilmemiş testler `inf` değil `skip`/`xfail` olmalı.

6. **Katmanlara dağılmış 26 `std::getenv` + `std::atoi` çağrısı → YANLIŞ KARAR, MERKEZİLEŞTİR**
   - **Veri:** `ODANA_VK_FAST=1`’in `Engine::Load`’da `ComputePolicy` sonrası `VkBackend::CreateDevice` tarafından açılması 64K VRAM bütçelemesini tamamen bozdu. **Çözüm:** `native/engine/runtime_config.h` ile tek noktadan katı parse ve çözülmüş yapılandırmayı aşağıya açıkça geçirmek.

---

## Bölüm 6 — WASM `no-libc` vs `wasi-libc` Değerlendirmesi ve Hibrit Ağ Cluster Hazırlık İlkeleri

### 6.1. Kendi `core/base/` yardımcılarımız vs `wasi-libc` (`musl`)

Zig araç zinciri kendi içinde `wasi-libc` (`musl`) ve `libc++` taşır; yani istesek `core/` katmanını `wasm32-wasi` hedefine derleyip hazır bir `libc` kullanabilirdik. **Karar: `core/` için `wasm32-freestanding` (`no-libc`) mimarisinde kalıyoruz.**

| Kriter | `wasm32-freestanding` + `core/base/` (Seçilen) | `wasm32-wasi` (`wasi-libc` / `musl`) |
|---|---|---|
| **Tarayıcı / `file://` taşınabilirliği** | Sıfır dış import; tek `.wasm` dosyası doğrudan tarayıcıda ve `file://` altında çalışır. | WASI import shim’i (`wasi_snapshot_preview1`) gerektirir; binary boyutu büyür. |
| **Bellek determinizmi (gömülü / RPi5 / cluster)** | Gizli `malloc`/global state yok; tüm tensör ve arena bütçesi üst katmanda açıkça hesaplanır. | `libc` kendi heap/locale/errno state’ini getirir; bellek muhasebesi bulanıklaşır. |
| **Derleme zamanı doğrulaması** | `LoadLe`, `StoreLe`, `CheckedMul`, `AlignUp`, `IsPowerOfTwo` tamamı `constexpr` ve `static_assert` ile test edilir. | Standart `memcpy`/`memcmp` runtime çağrısıdır; `static_assert` içine alınamaz. |
| **Bakım maliyeti** | `core/base/` küçük ve izole (~200 satır); sadece iki modülün ihtiyaç duyduğu yardımcılar eklenir. | `libc` bugları düşüktür ama `tr_TR.UTF-8` locale’li `strtod` gibi **zaten `libc` kaynaklı** tuzaklar taşır (bkz. `policy.cpp`!). |

**Özet kural:** `core/` asla `libc`/STL/OS header’ı almaz. Buna karşılık **gerçekten OS/ağ/dosya/string parsing gerektiren** `native/` katmanında kendi `strtod`/`atoi` yerine `runtime_config.h` gibi test edilmiş, **locale-bağımsız, katı** sarmalayıcılar kullanılır ve mümkün olduğunda test edilmiş C++20/sistem kütüphanelerinden faydalanılır.

### 6.2. Hibrit Ağ Cluster Computing Hazırlık İlkeleri (Dalga 2–4’te Gömülen Invariant’lar)

Gelecekte yerel GPU (Windows RX 6700 XT), CPU/arm64 (RPi5) ve uzak düğümlerin ağ üzerinden hibrit çalışması için bu refactor boyunca aşağıdaki 5 mimari sınır zorunlu tutulur:

1. **Açık Little-Endian serileştirme (`core/base/bytes.h`):** Model durum/KV/checkpoint serileştirmelerinde (`qwen35.cpp`, `qwen4exp.cpp`) ham pointer cast veya host-endian `memcpy` yerine `StoreLe<T>` / `LoadLe<T>` kullanılır; farklı endian/hizalama düğümlerinde bit-özdeşlik korunur.
2. **Saf örnek durumu (sıfır gizli global):** `core/` ve `native/engine/` içinde process-geneli gizli durum tutulmaz; tüm yapılandırma `RuntimeConfig`, tüm bellek `Backend&` üzerinden açıkça geçirilir; `Engine::Load` yeniden çağrıldığında önceki yükleyici/backend durumu tamamen sıfırlanır. Bu, tek süreçte çoklu düğüm/model veya düğüm yeniden başlatma için şarttır.
3. **Koordinatöre hazır, GPU-bağımsız `DecodeController`:** Dalga 3’te çıkarılacak `native/server/decode_controller.{h,cpp}`, sadece saf C++20 ve `std::span<const float>` üzerinde çalışır (Vulkan/CUDA/HTTP bağımlılığı yok). İleride merkezi koordinatör veya kenar düğüm doğrudan aynı örnekleme/DRY/termostat/LoopCD kontrolcüsünü koşabilir.
4. **Dar, ağ dostu IPC sözleşmesi (`eval_session.h` ve sunucu):** Tüm tam-vocab (~150K float ≈ 600 KB) logit dizilerini disk veya ağ üzerinden taşımak yerine tembel (lazy) kopya, süreç-içi `topk_logits`, `choice_probs` ve `score_from` ile sadece karar için gereken az sayıda bayt taşınır.
5. **Sertleştirilmiş soket katmanı (`http.cpp`):** Soket okuma/yazma zaman aşımları, `O(N)` başlık tarama, ölümcül `accept` hatalarının güvenli işlenmesi, temiz `Listen` kapatma ve katı `Content-Length` / `501 chunked` reddi ile düğümler arası bağlantılar tek asılı eş (peer) yüzünden kilitlenmez.

### 6.3. Ham Pointer Yasağı ve İzole İstisna Listesi

Proje kuralı: **gerçekten zorunlu olmayan hiçbir yerde ham pointer işlemi yapılmayacak; tek performans izni, gerçekten çok büyük fark yaratan izole sıcak çekirdeklerdir.**

- **Varsayılan (her yerde):** ham pointer aritmetiği yok, ham sahip pointer (`new`/`delete`/`malloc`/`free`/`posix_memalign`) yok, ham `(T*, size_t)` arayüzü yok, serileştirme/bayt görünümü için `reinterpret_cast` yok, `const_cast` yok. Yerine `Span<T>` (`core/`), `std::span<T>` (`native/`), `std::vector`, `std::unique_ptr`/RAII sarmalayıcılar, referanslar, `std::optional`, `StoreLe`/`LoadLe`, `BitCast` ve `std::as_bytes`/`std::as_writable_bytes` kullanılır.
- **İzinli tek iki dar istisna sınıfı:**
  1. **Büyük performans farkı yaratan izole sıcak çekirdekler:** `native/cpu/cpu_kernels_{arm64,x86}.cpp`, `native/cpu/cpu_gemm_arm64.cpp` ve `core/quants/dequant.cpp` iç blok döngüleri — tamamı `Span`/`std::span` sınırları arkasında tutulur ve kısa performans gerekçesi yorumu taşır.
  2. **Kaçınılmaz C / OS / FFI / allocator dikiş noktaları:** `core/base/bytes.h` (`Bytes`/`Str`/`Span` tanımları), `core/base/heap.cpp`, `extern "C"` köprüleri (`core/gguf/gguf_c_api.cpp`, `native/c_api.cpp`, `core/wasm/`), OS dosya/mmap/soket/dlopen sarmalayıcıları ve `native/vulkan/` Vulkan C API çağrıları.

Bu kural Dalga 4’te `tests/test_build_hygiene.py` içine eklenecek statik hijyen testiyle otomatik denetlenir.

---

## 7. Uygulama Özeti, Doğrulama Sonuçları ve Test Hızlandırma Ölçümü

Bu rapordaki bulgular 4 dalga hâlinde uygulandı; sahip tarafından eklenen üç gereksinim (hibrit ağ cluster hazırlığı, sıkılaştırılmış ham-pointer yasağı ve test koşusu hızlandırma) doğrudan mimari ve CI katmanlarına gömüldü. **Hiçbir `git commit` veya `git push` yapılmadı**; tüm değişiklikler inceleme için çalışma ağacındadır.

### 7.1. Dalgalara Göre Tamamlanan Başlıca Değişiklikler

- **Dalga 1 — Build, Politika, Motor ve Vulkan Güvenliği:**
  - `native/engine/runtime_config.h` (yeni): dağınık `std::getenv` / `std::atoi` çağrıları yerine tek noktadan katı ayrıştırma.
  - `native/engine/policy.cpp`: locale-bağımsız `ParseDecimalC` (`tr_TR.UTF-8`’de `QualityTable` kaybını kapatır), negatif/`NaN`/`inf` KL reddi, özel `ODANA_QUALITY_FILE` için fail-closed davranış (`entries.clear()`).
  - `native/engine/engine.{h,cpp}`: `Engine::Load` yeniden yüklemede tam durum sıfırlama, `effective_fast` değerinin `ComputePolicy` öncesinde hesaplanması, `enable_mtp`, `OpenSplitParts` sınır koruması, `StoreLe` tabanlı `AppendLeU64`/`F64` ve `MappedFile`’da `const_cast`’sız `mapping_` üyesi.
  - `native/vulkan/vk_tune.cpp`: ölçülmemiş varsayılanları Perf DB’ye yazan stub dry-run’a çekildi.
  - `native/vulkan/vk_backend.{h,cpp}`, `vk_ops.cpp`, `vk_qwen4.cpp`: `QkvNormRope` Q8/Turbo koruması, `kv_fmt` tutarlılığı, `Argmax` `HostReadBarrier()`, `EnsureStaging`/`EnsureScratch`/`AllocateKv`/`VkResult`/`Embed`/`DispatchLinear` düzeltmeleri.
  - `build.zig`, `tools/prune_zig_cache.py`, `tools/build.py`: `kv_turbo.glsl` shader include takibi, paralel `prune_cmd` yarışının ve kırık symlink hatasının giderilmesi.
- **Dalga 2 — `core/`, CPU Güvenliği, RAII ve Ham-Pointer Temizliği:**
  - `core/base/bytes.h`: `StoreLe`, `IsFiniteF32`, `IsFiniteF64`, `CheckedAddI64` ve `static_assert` garantileri (`wasm32-freestanding` uyumlu).
  - `core/models/*` & `core/quants/*`: `ValidTokenBatch`, `kv_rows.h` ve `gguf_lookup.h` taşma/sınır korumaları, `dequant.cpp` `kFp4Values` tekilleştirme ve `reinterpret_cast` temizliği, `gemma4_audio` `F32WeightView`, `inkling2` `mark_pos_`/`Top2Lead()`, `qwen35`/`qwen4exp` LE serileştirme ve `INT64_MIN`/PLE sınır düzeltmeleri.
  - `native/cpu/cpu_gemm_arm64.cpp`, `cpu_attention.{h,cpp}`, `cpu_fast_backend.{h,cpp}`: işaretli `MixPanelsQ8_0`, parçalı `GemmStripTile`, tipli/hizalı `PanelQ8_0`/`BlockQ8K` tamponları, RAII `Buffer` (`MmapDeleter`) ve `RepackedWeight` (`AlignedDeleter`), `CheckedMul` + `nothrow`, `kQ8_0` `UploadRows`/`ReadRows`, önceden ayrılmış scratch vektörler.
  - `native/kernel_check.cpp`: `const_cast` kaldırıldı.
- **Dalga 3 — Server, GPU-Bağımsız `DecodeController` ve `eval_session.h`:**
  - `native/server/decode_controller.{h,cpp}` (yeni): saf C++20, GPU’suz ve ham-pointersız ortak örnekleme/termostat/DRY/LoopCD kontrolcüsü (`build.zig` `engine_sources`’a bağlı).
  - `native/server/sampler.cpp`, `json.cpp`, `text.cpp`, `tool_parser.cpp`, `chat_store.cpp`, `main.cpp`, `eval.cpp`: `min_p`/`NaN` SIMD/`repeat_penalty` korumaları, katı `int64_t` dönüşümleri, `reinterpret_cast` temizliği, `std::as_bytes`, katı CLI argüman ayrıştırma.
  - `native/server/http.cpp`: 30 s soket zaman aşımları, `O(N)` başlık tarama, ölümcül `accept` çıkışı, temiz `Listen` kapatma, katı `Content-Length`, `501` chunked reddi, `ODANA_IDLE_DELAY_MS`.
  - `native/server/chat_api.{h,cpp}` ve `native/eval_session.h`: ortak `DecodeController` entegrasyonu, `RunSpeculativeStep`, RAII resim geri alma, spec-stop/`reasoning_budget_`/`finish=="error"`/`SaveStep` düzeltmeleri, `InvalidateLogits`, 16 şeritli `ComputeRowStats`, `score_from`, `topk_logits`, `choice_probs`, boyutlu `fread`, çok-tokenlı `break_on`.
- **Dalga 4 — Araçlar, Test Sertleştirme, `KvSlotSpec` ve `DispatchSimple`:**
  - `core/backend/backend.h`, `core/models/inkling2.cpp`, `native/vulkan/vk_backend.{h,cpp}`: `KvRole`, `KvKind`, `KvSlotSpec` (geriye uyumlu `AllocateKv` aşırı yüklemesi) ve `vk_ops.cpp`’de mevcut `VkBackend::DispatchSimple`’ın 4 sıcak noktada yeniden kullanımı.
  - `tools/thinking_notes/*`, `tools/run_tests.sh`, `tools/perf_matrix.py`, `tests/test_qwen35_golden.py`, `tests/test_server_http.py`, `tests/test_server_cache_disk.py`, yeni `tools/thinking_notes/confound_check.py`.
  - Kurallar ve mimari belgeler: `CLAUDE.md` (sıkılaştırılmış ham-pointer yasağı), `docs/ARCHITECTURE.md` (Bölüm 17), `tests/test_build_hygiene.py` (`test_no_raw_ownership_or_const_cast_outside_whitelist` dahil 6 statik hijyen testi).

### 7.2. Derleme ve Doğrulama Matrisi

| Kontrol | Kapsam | Sonuç | Süre | Kayıt |
|---|---|---|---:|---|
| 4 Zig hedefi (`task-1261`) | `web`, `native`, `vulkan`, `vulkan-win` | Exit `0` (4/4) | `40s` | `task-1261.log` |
| 4 Zig hedefi (`const_cast` sonrası, `task-1305`) | `web`, `native`, `vulkan`, `vulkan-win` | Exit `0` (4/4) | `34s` | `task-1305.log` |
| `ruff check` (19 değişen Python dosyası) | `tools/`, `tests/` | `All checks passed!` | — | — |
| Dalga 1 hedef koşusu (`task-1017`) | `test_engine_policy.py`, `test_build_hygiene.py` | **7 passed** | `24.68s` | `/tmp/odana_tests/20261226T120600Z-440074.log` |
| Dalga 2 CPU/model koşusu (`task-1085`) | 12 CPU/model test dosyası | **107 passed, 2 deselected** | `500.20s` | `/tmp/odana_tests/20261226T121100Z-441138.log` |
| Dalga 3 Linux/sunucu koşusu (`task-1209`) | `test_build_hygiene`, `test_server_sampler`, `test_server_http`, `test_server_cache_disk` | **83 passed** *(sonraki 2 `vulkan-win` derleme hatası düzeltildi)* | `179.96s` | `/tmp/odana_tests/20261226T122506Z-447823.log` |
| Final sweep ilk koşu (`task-1276`) | 8 test dosyası (128 test) | 127 passed, 1 failed (`engine.cpp:137` `const_cast` yakalandı) | `206.17s` | `/tmp/odana_tests/20261226T123208Z-449764.log` |
| **Final sweep (`task-1314`)** | `test_build_hygiene`, `test_engine_policy`, `test_eval_session`, `test_vk_qwen4`, `test_vk_quant_types`, `test_vk_inkling`, `test_thinking_notes_probes`, `test_universal_benchmarks` | **128 passed, 0 failed** | **`205.11s`** | `/tmp/odana_tests/20261226T123637Z-507665.log` |

*Not: `task-1276` içindeki tek hata `test_no_raw_ownership_or_const_cast_outside_whitelist` tarafından `native/engine/engine.cpp:137` satırındaki `munmap(const_cast<uint8_t*>(bytes_.data), ...)` için üretildi; test zayıflatılmadan `MappedFile` içine POSIX `void* mapping_` üyesi eklenip `const_cast` kaldırıldı ve 4 build + 128 test sıfır hatayla geçti.*

### 7.3. Test Süresi Hızlandırma Kök Nedeni ve Ölçümü

- **Kök neden:** `tools/build.py` her test modülüne benzersiz `-Dvk-inc={tmp_path}/vk_inc` yolu veriyordu. Bu, Zig `.zig-cache` anahtarını her modülde bozarak **modül başına ~50–59 saniyelik sıfırdan Vulkan yeniden derlemesine** (30 test dosyasında 14 Vulkan derlemesi ≈ 12+ dakika kayıp) yol açıyordu; ayrıca `test_server_cache_disk.py` sabit 2 s idle gecikmesi bekliyordu.
- **Uygulanan çözüm:**
  1. Kanonik `DEFAULT_VK_INC = REPO / ".zig-cache" / "vk_inc"` (`_ensure_vk_inc(DEFAULT_VK_INC.parent)`).
  2. Süreç-içi `_SESSION_BUILDS` önbelleği: aynı hedef bir kez derlenip sonraki modüllerin `out_dir` dizinlerine `os.link` (yedek `shutil.copy2`) ile bağlanır; ayrı `dlopen`/`ctypes` yolları korunur (`ODANA_BUILD_CACHE=0` ile devre dışı bırakılabilir).
  3. `http.cpp` içinde `ODANA_IDLE_DELAY_MS` (varsayılan `2000`, `test_server_cache_disk.py` içinde `100`).
- **Önce / sonra ölçümü:**

| Koşu | Test Sayısı | En Yavaş Setup Süreleri | Toplam Süre |
|---|---:|---|---:|
| Önce — `20261226T115713Z-384468.log` | 89 | `59.01s` (`eval_session`), `50.05s` (`vk_quant_types`), `49.50s` (`vk_qwen4`) | `333.01s` (`5m33s`) |
| Önce — `20261226T121100Z-441138.log` | 107 | `53.36s` (`inkling2_vision`), `52.23s` (`qwen35_mrope`), `51.59s` (`qwen35_vision`) | `500.20s` (`8m20s`) |
| **Sonra — `20261226T123208Z-449764.log` (soğuk ilk Vulkan kurulumu)** | **128** | `10.52s` (`eval_session`; diğer Vulkan modüllerinde tekrar derleme yok) | **`206.17s`** (`3m26s`) |
| **Sonra — `20261226T123637Z-507665.log` (sıcak önbellek)** | **128** | **İlk 5’te setup yok** (en yavaş 5 öğe gerçek GPU test çağrısı: `28.17s`–`12.87s`) | **`205.11s`** (`3m25s`) |

Yalnızca bu 3 Vulkan test modülündeki tekrar derleme maliyeti **`158.56s`’ten `10.52s`’ye (soğuk) / ilk-5-dışı (sıcak)** indi; test sayısı %44 daha fazla (`89 → 128`) olmasına rağmen toplam koşu süresi **`333.01s → 205.11s` (%38 daha kısa)** oldu.

### 7.4. Sahibin Çalıştırması Gereken Tam Test Takımı

Depo kuralı gereği (`CLAUDE.md`) tam test takımı proje sahibi tarafından çalıştırılır:

```bash
wsl.exe -d ubuntu -e /home/aspendos/claude_zone/odana/tools/run_tests.sh
```
