# Modeller, Görüntü/Ses Kodlayıcıları, Qwen4 ve Üçlü Modeller

> Dizin: [RESEARCH.md](../RESEARCH.md) · Bölümler: §24, §25, §26, §29, §36, §38

Bu dosya [RESEARCH.md](../RESEARCH.md) dizininin bir parçasıdır. **[D]** = kaynağında ya da ölçümle doğrulandı, **[U]** = yalnızca yazarın iddiası ya da doğrulanamadı.

## 24. Bu donanımda çalışabilecek güncel açık modeller (2026-12-07)

Donanım: RX 6700 XT 12 GB (~366 GB/s), Ryzen 7 5700X, 32 GB DDR4-3600 (~40-45 GB/s pratik), PCIe 4.0.
- Hız tahmini = 0,8 × bant genişliği ÷ token başına okunan bayt. VRAM'e sığmayan MoE için katman bölmesi: `t = VRAM baytı / 293 GB/s + RAM baytı / 42 GB/s`.
- Tahminler ölçülmedi [U]. Benchmark sürümleri kartlar arasında farklı (Terminal-Bench 2.0 ile 4.1 gibi), skorlar modeller arasında doğrudan karşılaştırılamaz.

| Model | Bilgi | İşaret | Kaynak |
|---|---|---|---|
| Qwen4-35B-A3B (Aralık 2026) | 35B toplam / 3B aktif + 20B n-gram gömme (2. katmanda 10M bigram/trigram) + 2B MTP; Hub'da 57B | [D] | https://huggingface.co/Qwen/Qwen4-35B-A3B |
| | 40 katman: 10 × (3 × Gated DeltaNet → MoE, 1 × Qwen Sparse Attention → MoE), gizli boyut 2048 | [D] | aynı |
| | Sparse Attention: 16 Q, 2 KV başı, baş boyutu 256, RoPE 64; indexer MQA 4 sorgu + 1 paylaşılan anahtar başı (128); bütçe 512 blok ya da 2048 token | [D] | aynı |
| | 256 uzman, 8 yönlendirilen + 1 paylaşılan, uzman ara boyutu 512; gated residual (4 dal, rank 256); 1 048 576 doğal bağlam; Apache-2.0 | [D] | aynı |
| | Kartın metninde benchmark sayısı yok. Kenar çubuğundaki üçüncü taraf ölçümleri: GPQA-D 86,9, Deep SWE 61,8, Terminal-Bench 4.1 21,2 | [D] | aynı |
| | Unsloth GGUF (n-gram tablosu dahil): UD-IQ2_XXS 23,4 GB, UD-IQ4_XS 32 GB, UD-Q4_K_M 35,2 GB, Q8_0 60 GB, MTP Q8_0 2,01 GB; GGUF mimarisi `qwen4exp` | [D] | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF |
| | Gerekli yeni işler: Sparse Attention (indexer + blok seçimi), n-gram tablosu (RAM / SSD'de). Tahmin Q4'te ~40 tok/s, IQ2'de 100+ | [U] | — |
| Qwen3.6-35B-A3B | 35B / 3B; 40 katman, 10 × (3 × Gated DeltaNet → MoE, 1 × Gated Attention → MoE); 256 uzman (8 + 1), uzman ara boyutu 512 | [D] | https://huggingface.co/Qwen/Qwen3.6-35B-A3B |
| | 262 144 doğal bağlam, 1 010 000'e uzatılabilir; Apache-2.0; SWE-bench Verified 73,4, Terminal-Bench 2.0 51,5 (kartın kendi tablosu) | [D] | aynı |
| | Unsloth GGUF: IQ2_XXS 10,8 GB, IQ4_XS 17,7 GB, Q4_K_M 22,1 GB. Tahmin IQ2 VRAM'de ~120-150 tok/s, IQ4 + RAM ~50 tok/s | [D] / [U] | https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF |
| Qwen3.8-27B (yoğun, Ağustos 2026) | 64 katman hibrit (DeltaNet + gated attention), MTP; 12 GB'a yalnız 2-bit (IQ2_XS 7,63 GB, Q2_K_XL 9,95 GB); tahmin ~30-38 tok/s | [U] (alt ajan raporu, doğrulanmadı) | https://huggingface.co/Qwen/Qwen3.8-27B |
| Gemma 4 26B-A4B | 25,2B / 3,8B; 128 uzman (8 + 1), kayan pencere + global; IQ3_S 11,3 GB VRAM'e sığar; tahmin ~100+ tok/s | [U] (alt ajan raporu, doğrulanmadı) | https://huggingface.co/google/gemma-4-26B-A4B-it |

**Sıralama (yetenek / GB ve mimarinin bize uzaklığı):**
1. Qwen3.6-35B-A3B. Qwen4'ün sparse attention ve n-gram'sız hali; DeltaNet ve gated attention bizde var, MoE düzeni Inkling çekirdeklerine yakın.
2. Qwen4-35B-A3B. 1'in üstüne sparse attention ve n-gram tablosu.
3. Qwen3.8-27B ya da Gemma 4 26B-A4B.

**Karar (sahip, 2026-12-07):** yeni modellerden önce mevcut modellerin tüm özellikleri donanım tavanında desteklenecek. Sıra: önce görüntü, sonra ses.

## 25. Elimizdeki modellerin görüntü ve ses kodlayıcıları (2026-12-07)

[D] işaretli olanlar birincil sayfadan okundu; [U] ikincil kaynak ya da hesap. llama.cpp `clip.cpp` /
`mtmd` kaynağı GitHub'dan okunamadı (404 / 401), eski bir HF ayna kopyasından okundu.

**Qwen3.5-4B / 9B (görüntü var, ses yok)**
- 4B kodlayıcı: 24 blok, gizli 1024, 16 baş, MLP 4096, gelu_tanh, yama 16, zaman yaması 2, birleştirme 2, çıkış
  2560, deepstack yok. Bu değerler gerçek `mmproj-BF16.gguf` başlığıyla doğrulandı: `clip.projector_type`
  `qwen3vl_merger`, `is_deepstack_layers` hepsi false. [D]
  https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/config.json
- 9B kodlayıcı: 27 blok, gizli 1152, çıkış 4096. [D] https://huggingface.co/Qwen/Qwen3.5-9B/raw/main/config.json
- Katmanlar: Conv3d yama gömmesi (bias'lı); öğrenilmiş 48 × 48 konum tablosu, çift doğrusal (align_corners) ve 2D
  RoPE; LayerNorm ε 1e-6; birleşik qkv (bias'lı); pencere dikkati yok. Birleştirici: LayerNorm → 4 yama → fc1 → GELU
  → fc2. [D] transformers `models/qwen3_5/modeling_qwen3_5.py`.
- Ön işleme: ortalama ve std 0,5; `min_pixels` 65 536, `max_pixels` 16,7 M, 32'nin katları. Token ≈ H·W/1024
  (1024 × 768 → 768 token). [D] https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/preprocessor_config.json
- Dil modeline giriş: id'ler `vision_start` 248053, `vision_end` 248054, `image` 248056, `video` 248057;
  `mrope_section [11, 11, 10]` iç içe. Görüntüden sonra metin konumu `+max(gh, gw)` ilerler. [D] config.json,
  transformers `get_rope_index`.
- mmproj (unsloth): 4B BF16 675 569 344 bayt, 9B BF16 921 705 024 bayt. [D] HF API.

**Gemma 4**
- E2B görüntü: 16 katman, gizli 768, 12 baş, MLP 3072, RMSNorm; yama 16, 3 × 3 havuzlama (token başına 48 px),
  2D RoPE θ 100, "kırpılmış doğrusal" katmanlar. Token bütçesi 280 (70 – 1120 arası seçilebilir). Ön işleme 0..1, mean
  ve std yok. Görüntü bloğu dil modelinde çift yönlü dikkat ister. [D]
  https://huggingface.co/google/gemma-4-E2B-it/raw/main/config.json
- E2B ses: Conformer 12 katman, gizli 1024, 8 baş, parça başına dikkat (12, sol 13), 16 kHz, 128 mel, pencere 320,
  adım 160, FFT 512; 25 token/s, parça en çok 30 s. [D] aynı config ve processor_config.json.
- 12B'de ayrı kodlayıcı yok: 48 × 48 piksellik yamalar tek matris çarpımıyla 3840'a, ses 40 ms'lik çerçeveler
  halinde. [D] https://developers.googleblog.com/en/gemma-4-12b-the-developer-guide/
- mmproj (ggml-org): E2B BF16 986 833 696 bayt (görüntü + ses), 12B BF16 175 115 648 bayt. Aynı depoda 12B için MTP
  dosyaları da var (Q4_0 253 708 960 bayt). [D] HF API.

**Inkling 2 Mini (görüntü var, ses yok)**
- 23 katman, gizli 1024, 16 baş, MLP ×4, LayerNorm ε 1e-5, yama 20, birleştirme 2, sınıf tokeni, LayerScale;
  token başına 40 × 40 px. [D] https://huggingface.co/thinkingmachines/Inkling-2-Mini/raw/main/config.json; [U]
  ailenin blog yazısı.
- mmproj (ggml-org) BF16 641 805 984 bayt. [D] HF API.
- `inkling2v` ayrıntıları (`config.json`, `processor_config.json`, `llama.cpp` `tools/mtmd/models/inkling2v.cpp`, `mtmd-model.cpp`, `mtmd-subcontext.cpp`, `mtmd-graph.cpp`) [D]:
  - Konum tablosu 32 × 32 (`posemb_grid_size: 32`), `align_corners = false` çift doğrusal (`GGML_SCALE_MODE_BILINEAR`); yama 20, birleştirme 2 (`adapter_merge_size: 2`), `temporal_patch_size: 2`, `projection_hidden_dim: 4096`, `projector_bias: false`, `text_hidden_size: 2304`, ortalama/std `[0.5, 0.5, 0.5]`.
  - `v.class_embd + v.class_position_embd.weight` (konum `(0, 0)`), yamalar 1-tabanlı `(x + 1, y + 1)`; 2D normal-çift RoPE (`ggml_rope_ext` mode 0, ilk yarı `pos_w`, ikinci yarı `pos_h`, `freq_base = 10000.0`, `interleave_freq = false`).
  - `v.pre_ln` bloklardan önce; bloklarda ayrı `attn_q/k/v`, `ls1`/`ls2` LayerScale, `FFN_GELU_ERF`; projektörde `mm.1` → `GELU_ERF` → `mm.2` (biassız).
  - İstem: `<|content_image|>` (id 200005), `chat_template.jinja` içinde `<|message_user|><|content_image|>...<|end_message|>`.

**Ternary Bonsai 2.5 27B (görüntü var)**
- mmproj (prism-ml) BF16 931 145 856 bayt. Kodlayıcının Qwen3.x ViT'si olduğu tahmin ediliyor [U]; başlıktan
  doğrulanacak.

**İş miktarı [U, hesap]:** 1024 × 768 görüntü Qwen3.5-4B'de ~2,8 TFLOP, Gemma E2B'de ~1,1 TFLOP, Inkling'de
~1,5 TFLOP. 4B'nin 768 tokenlik prefill'i ~6 TFLOP. Yeni bir darboğaz sınıfı değil, aynı GEMM yolu.

**Başlıklardan doğrulanan projektör tipleri (2026-12-07) [D]:**
- Qwen3.5-9B ve Ternary Bonsai 2.5 27B: `qwen3vl_merger`, 27 blok, gizli 1152, yama 16, deepstack yok. Çıkış 4096
  (9B) ve 5120 (Bonsai). Qwen3.5-4B ile aynı grafik.
- Inkling 2 Mini: `clip.vision.projector_type` `inkling2v`, 23 blok, gizli 1024, yama 20, çıkış 2304.
- Gemma 4 E2B: `gemma4v` (16 blok, gizli 768, mean 0 / std 1) ve `gemma4a` (12 blok, gizli 1024, 128 mel); çıkış
  1536. Tensörlerde kırpılmış doğrusal katmanlar (`input_min/max`, `output_min/max`), `per_dim_scale`, `attn_k_rel`,
  `conv_dw` (5 dokunuş), `conv1d.0/1` alt örnekleme var.
- Gemma 4 12B: `gemma4uv` / `gemma4ua`, blok sayısı 0 (kodlayıcısız), çıkış 3840; ses gömmesi 640.

**Gemma 4 ses ön ucu (transformers `feature_extraction_gemma4.py`, `audio_utils.py`; E2B `processor_config.json`)
[D]:** 16 kHz. Örnekler sağdan 128'in katına sıfırla doldurulur, başa 160 sıfır eklenir. Çerçeve 320 + 1 örnek, adım
160; ön vurgu kapalı, 321. örnek atılır. Periyodik Hann (`0,5 − 0,5 cos(2πn/320)`). 512 noktalı rfft'nin
büyüklüğü (güç değil). 128 HTK mel (0–8000 Hz, normalizasyonsuz üçgenler, rfft frekansları `linspace(0, 8000, 257)`).
Ardından `ln(mel + 0,001)`, kanal başına normalizasyon yok. Çerçeve sayısı `(dolu + 160 − 321) // 160 + 1`. Bir
çerçevenin 321. örneği dolgudaysa o çerçeve sıfırlanır. En fazla 30 s (480 000 örnek). Kodumuz:
`core/audio/audio_input`.

## 26. Gerçek GPU'da Qwen3.5 görüntü doğrulaması ve standart hız ölçümü (2026-12-07)

Donanım: RX 6700 XT 12 GB, Windows Vulkan (`odana_vk_vision.exe` ile `llama.cpp b12628` `llama-mtmd-cli.exe` karşılaştırması).

### 26.1 Doğruluk ve sayısal güvenlik
- İlk gerçek GPU denemesinde (`vision_shapes.png`, `exact`) `bias_gelu.comp`'taki sınırlanmamış `tanh` argümanı AMD RDNA2 sürücüsünde `exp(2x)` taşmasıyla `Inf/Inf = NaN` üretti; `argmax` 248320 döndürdüğünden çıktı boş kaldı.
- Çözüm: `bias_gelu.comp`'ta `tanh` girdisi `[-15, 15]`'e kırpıldı (`kTanhClamp = 15.0`); `full_attention.comp`'ta ilk blokta `-Inf` aritmetiği kaldırıldı.
- Doğrulama (`vision_shapes.png`: beyaz zeminde kırmızı daire, mavi kare, yeşil üçgen):
  - **Qwen3.5-4B (`exact` ve `--fast`)**: üç şekli ve konumlarını ("Kırmızı daire (solda), Mavi kare (orta), Yeşil üçgen (sağda)") doğru açıkladı.
  - **Qwen3.5-9B (`exact` ve `--fast`, `head_dim = 72`, `ffn = 4304`)**: `exact` ve `--fast` bit bit aynı Türkçe yanıtı üretti ("Resimde üç geometrik şekil var: kırmızı bir daire, mavi bir kare ve yeşil bir üçgen.").
  - **Birim / entegrasyon testi:** `tests/test_qwen35_vision.py` (`cpu`, `vulkan`, `vulkan_bf16_gemm`, `vulkan_fast` @ 5e-3 tolerans) + `tests/test_server_image.py` **19/19 yeşil**.

### 26.2 Hız basamakları (Qwen3.5-4B `mmproj-BF16`, RX 6700 XT)
- `ODANA_VK_BF16_GEMM` dönüşümlü A/B (`vision_shapes.png`, 3 tur): `0` → 1,631 / 1,623 / 1,624 s (medyan 1,624 s); `1` → 1,441 / 1,439 / 1,441 s (medyan 1,441 s, -%11,3). Varsayılan yapıldı.
- `1024×768` (3072 yama / 768 token) kodlama süresi gelişimi:
  - İlk sürüm (seri `full_attention` + WDDM duraksamaları): **51,5–52,5 s**
  - `UploadRows`/`ReadRows` + döşemeli FP32 FlashAttention-2 (`exact`): **1,984 s** (GPU 1901,5 ms)
  - İlk `--fast` (`mul_mm_bf16_f16` + `full_attention_f16` 30,2 KB LDS): **0,716 s** (GPU 638,6 ms)
  - `full_attention_f16_d64` (16,9 KB LDS, 71 VGPR) + bitişik kayıt döşemeli `mul_mm_bf16_f16` + `mul_mm_f32_f16`: **0,543 s** (GPU **465,2 ms**, 1024×768: `full_attention_f16_d64` 204,1 ms @ 4,55 TFLOPS, `mul_mm_bf16_f16` 7,48–8,66 TFLOPS, `mul_mm_f32_f16` 4,42 ms @ 2,18 TFLOPS).

### 26.3 Standart görüntü benchmark'ı: `odana --bench --mmproj` vs `llama.cpp b12628`

VLM standardına uygun olarak (bkz. `llama-mtmd-cli` / vLLM TTFT kırılımı) üç sabit çözünürlük kovasında `encode` (ViT kodlayıcı), `prefill` (dil modelinde görüntü + istem) ve toplam `TTFT` (ms) ölçüldü. `odana` ısınma sonrası 5 tekrar (`mean ± sd`); `llama-mtmd-cli.exe -ngl 99` her çözünürlükte `-fa on` ve `-fa off` ayarlarının iyisi (`mtmd batch encoding done` ve `prompt eval time`).

| Çözünürlük (token) | `odana exact` (enc / ttft ms) | `odana --fast` (enc / ttft ms) | `llama.cpp` en iyi (`-fa`) (enc / ttft ms) | `--fast` / `llama.cpp` |
|---|---:|---:|---:|---|
| `512×512` (256, 16×16) | 387,8 / 939,1 | **147,2 / 387,9** | 435 / 810,0 (`-fa off`) | **2,96× enc / 2,09× ttft** |
| `1024×768` (768, 32×24) | 1978,3 / 3192,6 | **542,9 / 1081,8** | 2206 / 3698,6 (`-fa on`) | **4,06× enc / 3,42× ttft** |
| `1024×1024` (1024, 32×32) | 3132,8 / 4651,2 | **797,7 / 1478,0** | 3082 / 4028,9 (`-fa on`) | **3,86× enc / 2,73× ttft** |

(Not: `llama-mtmd-cli` `-fa on`'da 512×512 için 748 / 1036,9 ms; `-fa off`'ta 1024×768 ve 1024×1024 için 3825 / 4439,8 ms ve 5241 / 6033,2 ms verdi. Tabloda her çözünürlükte en iyi ayarı alındı.)

### 26.4 Inkling 2 Mini (`inkling2v`) gerçek GPU doğrulaması ve hız ölçümü (2026-12-08)

Model: `Inkling-2-Mini-UD-IQ2_XXS.gguf` + `mmproj-Inkling-2-Mini-BF16.gguf` (23 blok, gizli 1024, yama 20, birleştirme 2, `clip.vision.projector_type = inkling2v`, çıkış 2304). RX 6700 XT, `odana_vk_vision.exe --vulkan --fast --kv-q8`:

- **Doğruluk (`vision_shapes.png`, `13×10` = 130 token):**
  - İngilizce (`"What is in this image?"`): `"The image shows three shapes arranged horizontally on a white background: a red circle on the left, a blue square in the middle, and a green triangle on the right.<|end_message|>"` (kodlama **0,122 s**, üretim **63,83 tok/s**).
  - Türkçe (`"Bu resimde ne var?"`): `"Bu resimde üç farklı geometrik şekil var: solda kırmızı bir daire, ortada mavi bir kare ve sağda yeşil bir üçgen."` (kodlama **0,125 s**, üretim **67,22 tok/s**).
- **Birim / entegrasyon testleri:** `tests/test_inkling2_vision.py` (`cpu`, `vulkan`, `vulkan_bf16_gemm`, `vulkan_fast` + `test_cli_with_inkling2_image` Windows GPU), `tests/test_qwen35_vision.py`, `tests/test_server_image.py` ve `tests/test_vk_inkling.py` **35/35 yeşil**.
- **Standart görüntü benchmark'ı (`--bench --profile --mmproj`):**

| Çözünürlük (token, ızgara) | `encode` ms (mean ± sd) | `prefill` ms (mean ± sd) | `ttft` ms (mean ± sd) |
|---|---:|---:|---:|
| `512×512` (169, 13×13) | 94,65 ± 2,16 | 683,18 ± 11,28 | 777,84 ± 12,78 |
| `1024×768` (494, 26×19) | 326,31 ± 10,11 | 1104,72 ± 45,16 | 1431,03 ± 54,91 |
| `1024×1024` (676, 26×26) | 459,08 ± 17,97 | 1569,29 ± 28,19 | 2028,37 ± 38,99 |

- **Çekirdek profili (`1024×768`, GPU etkin = 274,52 ms):**
  - `full_attention_f16_d64` (23 çağrı, 1977 satır): **90,30 ms (%32,9)** @ 4,08 TFLOPS
  - `mul_mm_bf16_f16` (138 çağrı: Q/K/V/out + FFN up/down): **157,30 ms (%57,3)** @ 6,41–8,02 TFLOPS; `mm.1/mm.2` (2 çağrı, 494 satır): 3,45 ms (%1,3) @ 7,08–7,78 TFLOPS
  - `add_bias` %4,1, `layer_norm` %1,5, `add_scaled` %0,8, `gelu` %0,7, `rope_normal` %0,7, `mul_mm_f32_f16` (yama conv) %0,6.
- **Donanım tavanına göre değerlendirme (eski FP16 birikimli `mul_mm_bf16_f16` ile; güncel değerler 26.6):** RX 6700 XT tavanları FP16→FP32 `25,6 TFLOPS`, bellek `380 GB/s`. `mul_mm_bf16_f16` (`%58,6` GPU payı) **6,41–8,02 TFLOPS** ile tavanın **~%25–31**'inde, `full_attention_f16_d64` (`%32,9`) **4,08 TFLOPS** ile **~%16**'sında çalışıyordu; `326,31 ms` encode ile `274,52 ms` GPU etkin süresi arasında **~51,8 ms** CPU yeniden boyutlandırma / yama yükleme payı vardı.



### 26.5 `mul_mm_bf16_f16`: FP16 kısmi toplam taşması ve FP32 birikim (2026-12-08) [D]

- **Sorun:** `--fast` BF16/F32 GEMM (`mul_mm_bf16_f16.comp`, `-DW_F32` ile `mul_mm_f32_f16`) her `BK=32` adımını `f16vec4 hacc[8]` içinde topluyordu. Çarpımlar FP16 için tam olsa bile 32 çarpımın kısmi toplamı 65504'ü aşınca `Inf` çıkıyordu. `tests/test_vk_f16_gemm.py` bunu yakalıyor: pozitif ağırlıklar {16, 20} ve girdiler {192, 256} ile eski çekirdekte RX 6700 XT'de 1024/1024 çıktı `Inf`.
- **Düzeltme:** LDS (k, k+1) FP16 çiftlerini `uint` olarak paketli tutuyor. İç döngü `Dot2Acc` ile çalışıyor: FP16 çarpımlar FP32'de toplanıyor (RDNA2'de `v_dot2_f32_f16`; bkz. `full_attention_f16.comp`). LDS boyutu aynı kaldı (8,7 KB). Girdi FP16'ya çevrildiği için |x| > 65504 olan tekil değerler hâlâ taşar; bu, FP16 GEMM'in kendi sınırıdır.
- **Hız (RX 6700 XT, Qwen3.5-4B `mmproj-BF16`, `--fast --bench --mmproj`):** eski/yeni sırayla dönüşümlü 3 tur yapıldı. Her tur 5 tekrarın ortalaması. Encode süresi **düştü**:

| Çözünürlük | eski encode ms (3 tur) | yeni encode ms (3 tur) | fark |
|---|---|---|---:|
| `512×512` | 144,1 / 142,0 / 142,8 | 119,8 / 118,9 / 118,0 | **−%17** |
| `1024×768` | 521,1 / 516,0 / 518,2 | 456,4 / 455,5 / 453,3 | **−%12** |
| `1024×1024` | 784,1 / 773,5 / 773,6 | 698,4 / 691,2 / 690,0 | **−%11** |

Prefill değişmedi (508–641 ms). Hızlanmanın olası nedeni şu: çift paketleme LDS okumalarını yarıya indiriyor ve `v_dot2_f32_f16` iki çarpımı tek komutta yapıyor; önceki yolda buna ek olarak FP16→FP32 dönüşümleri vardı. Profil alınmadı, bu yüzden bu açıklama doğrulanmış değil.

### 26.6 Inkling 2 Mini görüntü kodlayıcısı FP32 birikimli GEMM ile yeniden ölçüldü (2026-12-08) [D]

26.4'teki sayılar 26.5'ten önceki (FP16 birikimli) çekirdekle alınmıştı. Aynı model (`Inkling-2-Mini-UD-IQ2_XXS` + `mmproj-Inkling-2-Mini-BF16`), RX 6700 XT, `--vulkan --fast --kv-q8 --bench --mmproj`; 26.5'in iki derlemesi (`4c12f40` öncesi / sonrası) eski/yeni sırayla dönüşümlü 3 tur, her tur 5 tekrarın ortalaması. Model dosyaları yerel diskten (`E:`) yüklendi.

| Çözünürlük (token) | eski encode ms (3 tur) | yeni encode ms (3 tur) | fark |
|---|---|---|---:|
| `512×512` (169) | 92,6 / 91,8 / 91,1 | 76,8 / 79,8 / 76,7 | **−%15** |
| `1024×768` (494) | 296,7 / 297,0 / 295,8 | 257,5 / 259,1 / 257,7 | **−%13** |
| `1024×1024` (676) | 436,2 / 435,5 / 435,1 | 380,7 / 394,3 / 383,9 | **−%11** |

- **TTFT (yeni, 3 tur ortalaması):** `512×512` ~721 ms, `1024×768` ~1311 ms, `1024×1024` ~1899 ms. Prefill turdan tura iki derlemede de birlikte kaydı (eski 651–704, yeni 630–663 ms @ 512×512); bu fark GEMM'e bağlanamaz, prefill değişmedi sayılır. TTFT'nin hâlâ ~%80'i prefill.
- **Not:** 26.4'teki eski sayılar (`326,31 ms` @ 1024×768) bu ölçümün eski derlemesinden (~297 ms) yüksek; aradaki fark model dosyasının ağ sürücüsünden (`\\wsl.localhost`) okunması ve ölçüm oturumu farkı olabilir, doğrulanmadı. Kararlar bu tablonun dönüşümlü A/B'sine dayanır.
- **Çekirdek profili (yeni, `1024×768`, `--profile`, GPU etkin = 201,61 ms; önceki 274,52 ms):**
  - `full_attention_f16_d64` (23 çağrı): **81,90 ms (%40,6)** @ 4,50 TFLOPS → tavanın **~%18**'i. Artık en büyük tek kalem.
  - `mul_mm_bf16_f16` (Q/K/V/out 92 çağrı 39,57 ms @ 9,64; FFN up 32,91 ms @ 11,59; FFN down 32,68 ms @ 11,67; `mm.1/mm.2` 2,58 ms @ ~10): toplam **~107,7 ms (%53,4)** @ 9,6–11,7 TFLOPS → tavanın **~%38–46**'sı (önce ~%25–31).
  - `layer_norm` %1,3, `add_bias` %2,0, `mul_mm_f32_f16` (yama conv) %0,7.
  - Profil turunda encode 265,6 ms ile GPU etkin 201,6 ms arasında **~64 ms** CPU ön işleme / yükleme / gönderim payı var (önce ~51,8 ms); bu artık encode süresinin ~%24'ü.
- **Tavana uzaklık:** Kodlayıcı GPU süresinde GEMM tavanın ~%40'ında, dikkat ~%18'inde; %80 hedefi için en büyük pay sırasıyla `full_attention_f16_d64` (~2×+ alan), GEMM (~2×) ve CPU tarafındaki ~64 ms.

### 26.7 Kodlayıcı dikkat çekirdeği `full_attention_f16_d64` (2026-12-08, sürüyor) [D]

Düzenek: `odana_kernel_check --full-attention --repeat 50 --profile` (Inkling `1024×768` şekli: 1977 token, 16 baş × 64), `scratch/fa_vision_bench.py`, dönüşümlü 3 tur. Doğruluk: `tests/test_vk_full_attention.py` (20 durum, `exact` + `--fast`; tabanda 20/20).

| Varyant | çağrı başına µs | TFLOPS | not |
|---|---:|---:|---|
| taban (32 satır, seri yükle-bekle-yaz) | 3631–3644 | 4,40 | 71 VGPR, `v_dot2` kullanılıyor, 16,9 KB LDS |
| 64 satır (4×4 yazmaç döşemesi) | 3609–3611 (bir tur 4025) | 4,43 | **etkisiz**: LDS / K-V trafiği darboğaz değil |
| 64 satır + K/V yazmaç önden getirme | 3337–3352 | 4,79 | **−%8**; ama **239 VGPR**: tam açılan döngülerde derleyici tüm Q/K okumalarını yazmaçlara çekiyor |
| 32 satır + K/V önden getirme (`pf32`) | 3426–3446 | 4,66 | −%4; 126 VGPR |
| + `dot2` döngüleri `[[dont_unroll]]` (çalışma ağacı) | 3331–3347 | 4,80 | `pf` ile aynı; **VGPR 239'da kaldı**: `dont_unroll` etkisiz |

2026-12-09 ölçümü (dönüşümlü 3 tur; taban bu oturumda 3575–3586 µs): en iyi varyant tabana göre yalnız **−%7** (tavanın ~%19'u). Yan etki: önden getirme genel `full_attention_f16` çekirdeğini (Qwen3.5 görüntü yolu) 85 → **236 VGPR** ve **464 B scratch taşmasına** götürüyor. Karar: bu hâliyle commit yok. Kazanç küçük, yazmaç maliyeti büyük ve satır sayısı `-DROWS` makrosu (specialization constant kuralına aykırı). Doğru yol: `portable-tuning` dalının `fa_rows` specialization constant'ı üzerine, yalnız d64'e uygulanan ve yazmaç bütçeli bir önden getirme. Daha büyük kazanç için yapısal değişiklik gerekir (ör. skorların `dot2` yerine matris yoluyla hesaplanması).

**Çıkarım (ölçülmedi, sonraki işin başlangıcı):** çekirdek bellek beklemekten çok **hesaptan** yavaş görünüyor. Dayanak: K/V trafiğini yarıya indiren 64 satır etkisiz; okumayı hesapla örten önden getirme yalnız −%7. Yani darboğaz ne bant genişliği ne de okuma gecikmesi. Asıl kazanç skorları ve P·V'yi `dot2` yerine matris yoluyla hesaplamakta aranmalı (RDNA2'de `v_dot2` dışında WMMA yok; RDNA3+/NVIDIA'da cooperative matrix). Doğrulamak için önce ISA'da komut karışımına bakılır (`ODANA_VK_PIPELINE_ISA=full_attention_f16_d64`).

## 29. Kodlama için yerel model seçimi (RX 6700 XT, 2026-12-09)

Soru: kodlama ajanları (Claude Code, Cline) için bu kartta uygun hızda en güçlü açık model hangisi? Varsayım:
12 GB VRAM, ~384 GB/s, 32 GB DDR4 (bölüm 24). Tüm skorlar üreticinin kendi beyanı; harness'lar farklı (bash-only,
mini-swe-agent, Qwen iç scaffold), sürümler farklı (TB 2.0/2.1/4.x). 2–3 bitte ölçülmüş skor yok. Hız tahminleri [U].

| Model | Mimari | Kodlama skorları | Sığan quant | Decode (tahmin) | Taşıma |
|---|---|---|---|---|---|
| **Inkling 2 Mini** (2026-11-20, Apache-2.0) | döngülü MoE 26,4B / 5,4B etkin, 128 uzman top-8, yerel/global dikkat, 1M | SWE-V (bash-only) 79,2; Terminal-Bench 2.1 71,6; MCP Atlas 82,7 [D] | IQ2_XXS (bugün, 8,5 GB); IQ3/Q4 ~11–15 GB [U] | ölçülen 60–66 (IQ2_XXS); Q4 + biraz offload ~35–45 [U] | yok |
| Qwen3.6-35B-A3B (2026-04, Apache-2.0) | 35B / 3B MoE (256 uzman), 3:1 Gated DeltaNet : gated attention | SWE-V 73,4; TB2.0 51,5; LCB v6 80,4 [D] | IQ2_XXS 10,8 GB; IQ4_XS 17,7 GB + RAM [D] | ~100+ (IQ2) / ~45–50 (IQ4 + RAM) [U] | çok düşük (Qwen3.5 blokları + mevcut MoE) |
| Qwen3.8-27B (2026-08) | yoğun 27B, DeltaNet + gated attention, MTP | TB2.1 73,0; SWE-V 77,8 (Inkling kartında) [D] | yalnız 2 bit (~7,6 GB) [U] | ~35–40 [U] | çok düşük (MTP başları yeni) |
| Qwen4-35B-A3B (2026-12) | 35B / 3B MoE + n-gram gömme + sparse attention | DeepSWE 61,8 [D]; SWE-V yok | UD-IQ2_XXS 23,4 GB (n-gram tablosu RAM'de) | ~40–100 [U] | orta |
| Qwen3-Coder-Next, Devstral Small 2, Gemma 4 26B-A4B | — | SWE-V 70,6 [U] / 68,0 [D] / 17,4 [D] | — | — | önerilmez |

Kaynaklar: https://www.thinkingmachines.ai/model-card/inkling-2-mini/ ,
https://huggingface.co/Qwen/Qwen3.6-35B-A3B , https://huggingface.co/Qwen/Qwen3.8-27B ,
https://huggingface.co/Qwen/Qwen4-35B-A3B , https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF ,
https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512 , https://huggingface.co/Qwen/Qwen3.5-9B .
Qwen3.5-9B kartında SWE/TB yok (LCB v6 65,6, BFCL-V4 66,1) [D]: ajan kodlamasında hepsinin altında.

**Karar (2026-12-09):** kodlama için Inkling 2 Mini kalır; hızlandırma işi Inkling'e. Sonra denenecekler:
(1) Inkling'in daha yüksek quant'ı (IQ3/Q4) ile kalite/hız ölçümü, (2) yeni model olarak Qwen3.6-35B-A3B (mevcut
DeltaNet ve MoE çekirdekleriyle neredeyse doğrudan; Qwen4'ün de ~%90'ı).

## 36. Qwen4-35B-A3B UD-IQ2_XXS: `--fast` KL, hız ve uzun bağlam (2026-12-17) [D]

- **KL(exact‖fast)** (`scratch/qwen4_kl.py`, `odana_eval`, RX 6700 XT, 8K bağlam; prompt: depo kaydı içinde gizli kod,
  2 247 token, QSA seçimi + uzman prompt GEMM'i + toplanmış decode dikkati çalışır, 16 açgözlü adım): cevap ve tur sonu
  boyunca (satır 0–11) greedy eşleşme tam, KL adım 0 `0,0019`, en çok `0,0082`, ortalama ~`0,001`. EOS'tan (248044)
  sonraki satırlarda KL `0,26`'ya çıkıyor (model yeni tur açıyor; yüksek entropi). ~500 tokenlik promptta da aynı tablo
  (adım 0 `0,00085`). Sonuç: `--fast` bu iki promptta KL < 0,01 kapısını geçiyor; geniş panel (`panel_bench.py`) açık.
- **Hız** (`--bench`, ARCHITECTURE 4.10.1 tablosu): 8K'da pp512 1 342, tg128 83,7; 64K varsayılan 1 194 / 73,2;
  128K F16 1 028 / 66,2. llama.cpp aynı dosyada 127 / ~32 (pp ~9x, tg ~2,3x).
- **Uzun bağlam:** 2 051 tokeni geçen promptlar (QSA seçimi) önceden ya çok yavaştı (decode 2 247 tokende ~20 tok/s)
  ya da Windows TDR ile `VK_ERROR_DEVICE_LOST` (sessiz asılma) veriyordu; yeni çekirdeklerle 5 488 token 64K'da doğru.
- **Q8 KV:** KL(exact‖fast + Q8 KV), 2 247 tokenlik prompt: adım 0 `0,0004`, cevap boyunca en çok `0,0033`. Decode
  dikkati 8'lik grupları 4'lük dilimlerle çalıştırınca Q8 decode d1024'te 37,9 → 84 tok/s; 64K'da Q8 ile 37 blok VRAM'de,
  tg128 73,2 → 78,6. Qwen4 `--fast` varsayılanı Q8 KV oldu. Tüm needle metni (~4,5K token, QSA seçimi devrede, 16K
  bağlam): adım 0 `0,0035`, cevap boyunca ≤ `0,0035`, greedy 17/17 (EOS sonrası satırlar yine yüksek, anlamsız bölge).
- **Decode süre dökümü (ablasyon, 8K, tüm uzmanlar VRAM'de, tg128 en iyi adım 11,89 ms):** bölüm atlanarak ölçüldü
  (çıktı yanlış, yalnız hız). MoE bloğu ~4,5 ms (uzman çekirdekleri 2,9 ms ≈ 300 MB / token → ~103 GB/s, tavan 384;
  kalan ~1,6 ms yönlendirici + paylaşılan uzman), GDN ~2,6 ms (fark), hc karıştırıcılar ~1,9 ms, QSA ~1,0 ms,
  `HcCombine` 0,3 ms, geri kalan (PLE, çıkış katmanı, gömme) 1,6 ms. `CopyColumns` (120 dispatch) atlamak +%0,5:
  **dispatch sayısı asıl sorun değil**; tembel bariyerle küçük çekirdekler ucuz. En büyük pay: uzman matvec'lerinin
  bant genişliği (satır başına az iş: down 512 sütun = 2 blok / 32 şerit, 8 uzman sırayla). Up geçişi ~0,8 ms;
  gate+up birleştirmek aynı baytı okur (tahmini ≤ %3). Yalnız MoE için iş grubu başına satır 1 / 2 / 8: tg128 80,5 /
  83,5 / 82,4 (4: 83,9); değişmedi — kazanç çekirdeğin iç yapısında (şerit başına iş), ızgara boyutunda değil.
- **Olumsuz sonuçlar:** (1) `moe_iq.comp` decode çekirdeklerinde IQ2_XXS / IQ2_XS ızgarasını iş grubu başına paylaşımlı
  belleğe kopyalamak (llama.cpp `init_iq_shmem` gibi) tg128'i **83,8 → 78,9** düşürdü: 4 satırlık iş grubu ~2 KB ağırlık
  okurken 2–4 KB ızgara yüklüyor; geri alındı. (2) `matvec_rows` 2 / 8: tg128 79,0 / 81,0 (4: 83,7); varsayılan kaldı.
- **Gerçek dosyanın uzman tipleri** (`scratch/gguf_keys.py`): gate/up 24 katman IQ2_XXS, 8 IQ2_XS, 8 IQ2_S; down 24
  IQ2_XS, 8 IQ2_S, 8 IQ3_XXS; MTP bloğu Q4_K.


## 38. Loyal "Pack of Pups": Qwen4-35B-A3B'nin üçlü (ternary) sürümü (2026-12-19)

Kaynak: https://loyal.ai/packofpups (17 Aralık 2026; otomatik okuyucuya 403, tarayıcıda okundu) ve
https://huggingface.co/LoyalAI/Pack-of-Pups. Sayılar yayıncının [U] (bizde ölçülmedi).
- **Ne:** Qwen4-35B-A3B'den türetilmiş, Apache-2.0. Uzmanlar (32,2 milyar ağırlık) −1/0/+1, 8,71 GB; dikkat ve
  paylaşılan katmanlar "çoğu 8 bit", 2,92 GB; "Engram" 4,42 GB, üçlü. Toplam 16,05 GB (BF16: 111,04 GB). Görüntü kısmı yok.
  **Engram = bizim PLE tablosu** (`per_layer_token_embd`, 160 M satır × 128 ≈ 20,5 milyar değer, son tokenlerle arama; bizim
  UD-IQ2_XXS dosyasında IQ4_NL 11,52 GB, ARCHITECTURE 4.10). [D: boyut eşleşmesi]
- **Kalite (ilk checkpoint, BF16 Qwen4'e göre "korunan"):** τ²-bench 78,8 / 79,9 (%99), τ³ 71,9 / 77,8 (%92), BFCL v4
  67,2 / 70,4 (%96), IFEval 80,0 / 87,1 (%92), IFBench 41,0 / 53,0 (%77), MuSR %95, MBPP+ 65,3 / 70,9 (%92); ortalama
  %92 (matematik dışarıda). Sonraki "factuality" revizyonunda 22 dikkat izdüşümü değişti, skorlar yeniden koşulmadı.
- **Hız (M5 Max):** GPU'da hepsi bellekte (15,7 GB) pp ~1000 token 1310, decode 108 tok/s; Engram SSD'de (12,4 GB)
  860 / 71. CPU'da uzmanlar SSD'den akıtılarak 3,4 GB bellekle 21 / 14; uzman önbelleğiyle (~%60 isabet) 3,9 GB, 20 / 18.
- **Biçim:** kendi paketlenmiş üçlü biçimi; resmi yol `unpack.py` ile BF16'ya açıp (≈112 GB ek disk) vLLM. GGUF yok
  (HF'de 1 türev quant listeleniyor, bakılmadı). odana için: ya biçim okuyucu ya GGUF'a üçlü tiple dönüştürücü; üçlü
  çekirdek Bonsai hedefiyle ortak (ARCHITECTURE 2.2, H3).
- **Paketleme (`unpack.py`, HF `raw/main/unpack.py`) [D]:** safetensors (`experts-*` 4 × 1,67 GB, `expert-steps-*`
  4 × 503 MB, `shared` 1,81 GB, `embeddings` 1,03 GB, `small` 59 MB), `lookup/` ve düzeni tarif eden `pack.json`.
  - *Uzman:* üçlü değerler taban 3, bayt başına 5 basamak (en düşük önce); 256 değerde bir ölçek; 4 değerde bir 2 bitlik
    kod: `adım = clamp(1 + levels[kod] / sqrt(max(1, 4'lükteki sıfır olmayan sayısı)), 0.125, 2)`.
    `T' = T · ölçek · adım` olmak üzere `W = T' · diag(işaret_n) · H₅₁₂` (normalize, simetrik Hadamard; girdi boyutunda
    512'lik bloklar). Yani `W·x = T' · (işaret_n ⊙ (H₅₁₂·x))`: **önce Hadamard, sonra işaret**. Döndürme ağırlık yerine
    girdiye uygulanabilir; işaretler yalnız girdi genişliğine bağlı. Gate / up için girdi uzmanlar arasında ortak (tek
    dönüşüm); down'ın girdisi uzman başına farklı (seçilen uzman başına bir dönüşüm).
  - *Diğer ağırlıklar:* 8 bit, `kod − 127`, 128 değerde bir ölçek; bir kısmı paketlenmemiş. *Engram / PLE:* önce tüm üçlü
    kodlar, sonra satır başına FP16 ölçek.
- **Bizim için anlamı:** (1) Disk/RAM: 23,40 GB'lık UD-IQ2_XXS yerine 16,05 GB; PLE tablosu 11,52 → 4,42 GB host RAM.
  (2) VRAM: uzmanlar 2,16 bit / ağırlık, 8,71 GB; bizim dosyanın tip sayılarından (bölüm 36) ortalama 2,34 bit, 9,41 GB:
  yalnız **%7** daha az bayt, yani bayt sayısı tek başına belirgin hız getirmez; üstüne Hadamard işi eklenir.
  (3) Hız: üçlü çözme ızgara tablosu istemez (IQ2'nin dolaylı okumaları yok); en kötü kalemimiz MoE uzman matvec'i
  (%25–27 verim, bölüm 37) için daha basit bir mikro-çekirdek. Ölçülmeden kazanç iddia edilmez. (4) Kalite: bizim
  UD-IQ2_XXS'in BF16'ya göre benchmark kaybı bilinmiyor; karşılaştırma için aynı testler gerekir. (5) SSD'den uzman
  akıtma + uzman önbelleği Raspberry Pi 5 hedefi için ilgili.

