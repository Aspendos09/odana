# Inkling 2 Mini: İleri Geçiş, Uzun Bağlam, Kalite ve Tokenizer

> Dizin: [RESEARCH.md](../RESEARCH.md) · Bölümler: §13, §16, §17, §18, §23, §31, §32, §34, §35

Bu dosya [RESEARCH.md](../RESEARCH.md) dizininin bir parçasıdır. **[D]** = kaynağında ya da ölçümle doğrulandı, **[U]** = yalnızca yazarın iddiası ya da doğrulanamadı.

## 13. Inkling 2 Mini: llama.cpp b12628 ileri geçişi ve dosya biçimi (2026-12-06)

Kaynak: llama.cpp `8a97fa98a` (`b12628`, sahibinin `E:\local-llm\bin` sürümü; MIT):
`src/models/inkling2-loop.cpp`, `src/models/inkling2.cpp`, `src/models/models.h`, `src/llama-graph.cpp`
(`build_moe_ffn`), `ggml/include/ggml.h`, `ggml/src/ggml-common.h`, `ggml/src/ggml-quants.c`
(https://github.com/ggml-org/llama.cpp/tree/8a97fa98a). Dosya üst verisi bizim ham GGUF okuyucumuzla
(`scratch/gguf_raw_header.py`; kurulu `gguf` paketi tür 42'yi tanımıyor). [D] (kaynak okundu; formüller koddan)

**Dosya** (`Inkling-2-Mini-UD-IQ2_XXS.gguf`, 8 486 237 632 bayt): 24 fiziksel katman, `n_embd` 2304, 24 Q / 8 KV başı,
baş boyutu 128, 128 uzman × top-8, uzman ara boyutu 1152, sözlük 201 024 (kullanılan 200 058), bağlam 1 048 576,
kayan pencere 1024 (her 6. katman global: 5, 11, 17, 23), döngü `start 6, end 18` (yarı açık), `count 3`,
`gate_rank 64`, `attn_res.block_size 6`, `situ_beta 4`, `situ_linear_beta 25`, `expert_weights_scale 8`,
`final_logit_softcapping 30`, `qk_clip 22,63`, `relative_length 16`, `relative_extent 1024`, `relative_clip 8`,
`log_scale_floor 8192`, `log_scale_alpha 0,1`. Ağırlık türleri: Q8_0, Q4_K, Q5_K, Q6_K, BF16 (küçük projeksiyonlar);
uzman `gate_up` IQ2_XXS / IQ2_XS / IQ1_S / IQ3_S; uzman `down` **NVFP4 (40)** ve **Q2_0 (42)**; `attn_q`'nun 3'ü IQ3_XXS.

**Yeni ggml türleri** (`ggml.h`: MXFP4 39, NVFP4 40, Q1_0 41, Q2_0 42, F8_E4M3 43):
- `NVFP4`: 64 değerlik blok = 4 × UE4M3 ölçek baytı (16 değerlik alt blok başına) + 32 bayt E2M1 nibble (36 bayt).
  Alt blok `s`, bayt `j`: `y[16s+j] = kv[q & 15]·d_s`, `y[16s+j+8] = kv[q >> 4]·d_s`;
  `kv = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}` ("doubled" E2M1). `ggml_ue4m3_to_fp32` (`ggml-impl.h`):
  0 ve 0x7F → 0; üs 0 → `man·2⁻⁹`, değilse `(1 + man/8)·2^(üs−7)`; sonuç **× 0,5** (kv'nin iki katlı olmasını
  dengeler). gguf-py 0.19'un `NVFP4.ue4m3_to_fp32`'si aynı. [D] (llama.cpp master, 2026-12-06)
- `Q2_0`: 64 değerlik blok = fp16 `d` + 16 bayt; değer j `qs[j/4] >> 2·(j%4)` bitlerinde, `(q − 1)·d`, seviyeler
  {−1, 0, +1, +2} (`dequantize_row_q2_0`). Bonsai'nin türüyle aynı: iki model aynı çekirdeği paylaşır. [D]
- Vulkan'da sekiz türün matvec'i (`linear_iq.comp`) gerçek GPU'da gguf-py dekuantına karşı 1,1e-7…2,1e-7 göreli
  hatayla eşleşiyor (`tests/test_vk_quant_types.py`, 2026-12-06). [D]

**Katman** (`build_layer`):
1. Girdiler: `attn_res_query` (katman > 0; global katmanda 3, kayan katmanda 1 sorgu) ile derinlik karışımı
   `mix(blocks, cur, query)`: `states = rms_norm([blocks…, cur])` (ağırlıksız, 1e-6), `softmax(states·query/√n_embd)`
   ağırlıklı toplamı. `blocks`: her 6. katmanın girdisi (ilki embedding).
2. Döngü geçişi > 0 ise q/k/v girdilerine `control` (aşağıda).
3. Normlar: kayan katmanda tek `attn_norm`; global katmanda ayrı `attn_q/k/v_inp_norm`.
4. `Q = Wq·in0`; `K = conv(Wk·in1)`, `V = conv(Wv·in2)`: 4 uzunluklu nedensel derinlemesine konvolüsyon + artık,
   `(x + conv(x) [+ dinamik dallar]) / √(n_dyn·4 + 1)`; global katmanda dinamik dallar `attn_k/v_conv_proj·in`
   (baş başına gecikme ağırlığı). `R = W_rel·in0` (16 boyut × 24 baş), `sinks = W_sink·in0`.
5. Kırpma (satır başına L2 normunu eşiğe indirir): `Q = clip(Q·attn_q_clip, 22,63)`, `K = clip(K, 22,63)`,
   `V = rms_norm(V)` (ağırlıksız), `R = clip(R·attn_rel_clip, 8)`. **RoPE yok**; konum göreli biasla gelir.
6. Global katmanda `Q, R ×= τ`, `τ = 1 + 0,1·ln(max(1, (pos+1)/8192))`.
7. Göreli bias: `table = pad(attn_rel_bias)·R − sinks`, `kq_b = table[rel_pos]`; sink sıfır logitli ek anahtar gibi
   davranır. Ölçek `1/√128`.
8. Dikkat çıkışı `· sigmoid(W_gate·in0)`, sonra `conv(Wo·cur)` (`attn_post_conv`).
9. Her 6. katmanda artık eklenmez (girdi `blocks`'a eklenir); diğerlerinde `cur = girdi + cur`.
10. FFN girdisi: `mix(blocks, cur, ffn_res_query)`, (döngüde `control`), `ffn_norm`.
11. MoE: `p = sigmoid(W_router·x)`; seçim `top8(p + exp_probs_b)`, ağırlık seçilenlerin yansız `p`'si,
    `w / (Σw + 1e-20) · 8`. Uzman: birleşik `gate_up`, ilk 1152 satır gate, sonraki 1152 up;
    `situ(g, u) = 4·tanh(g/4)·sigmoid(g) · 25·tanh(u/25)`; `down`; ağırlıklı toplam. Dosyada uzman başına
    `ffn_gate_up_exps.scale` / `ffn_down_exps.scale` ([128], 20 katman) var; `build_lora_mm_id` bunları
    `get_w_scale` ile seçilen uzmanın çıkışına çarpıyor, ama `get_w_scale`'in bunları yüklediği doğrulanmadı [U].
12. `conv(cur)` (`ffn_post_conv`), `çıkış = ffn_girdisi + cur`.

**Döngü** (`inkling2-loop.cpp`): katman 0-5 bir kez, 6-17 üç kez (her geçiş 6'nın çıkışından ve o andaki `blocks`
ile yeniden başlar), 18-23 bir kez: 48 katman uygulaması, ağırlıklar ortak, her uygulamanın KV'si ve conv durumu ayrı
(`n_slot = 24 + 2·12 = 48`). Geçiş > 0'da mesajlar `mix(önceki geçişin blokları (ilki hariç), önceki çıkış,
loop_msg_query[4])`; denetleyici `c ∈ {Q, K, V, FFN}`:
`g = ctrl_down[c]·[rms(x); rms(m)]` (rank 64), `x ← (1 − tanh(ctrl_forget[c]·g))·x + tanh(ctrl_gain[c]·g)·m`.

**Çıkış:** `mix(blocks, cur, output_res_query)`, `output_norm`, `output` (ayrı tensör, F32 hassasiyet),
`30·tanh(logit/30)`, ilk 200 058 logit.

**Decode maliyeti (bizim tahminimiz [U], ölçülecek):** token başına 48 katman uygulaması; her biri 8 uzmanın
`gate_up` (2304 × 2304) ve `down` (1152 × 2304) satırlarını okur (~2-4 bit); çoğu küçük matvec. Sahibinin
llama-swap notu: llama.cpp ~38 t/s.

### 13.1 Düzeltmeler ve kesinleşenler (llama.cpp master kaynağı, 2026-12-06) [D]

Kaynak: `src/models/inkling2.cpp`, `inkling2-loop.cpp`, `src/llama-graph.cpp` (`build_moe_ffn`, `build_attn_mha`,
`build_inp_mem_hybrid_iswa_rel`), `src/llama-kv-cache.cpp` (`set_input_relative_pos`), `ggml/src/ggml.c`
(`ggml_mul_mat_id_ext`); https://github.com/ggml-org/llama.cpp/tree/master. Yukarıdaki maddeleri şunlar düzeltir:

- **Dosyanın türleri (başlıktan):** `token_embd` ve `output` **IQ4_XS** (23), `[2304, 201024]`; uzman `gate_up` IQ2_XXS /
  IQ2_XS / IQ1_S / **IQ2_S** (22); IQ3_S yok. `attn_q` 3 katmanda IQ3_XXS; geri kalan Q8_0/Q4_K/Q5_K/Q6_K; küçük
  projeksiyonlar (`attn_k/v_conv_proj` [2304, 32], `attn_sink_proj` [2304, 24]) BF16; norm, conv, sorgu, döngü
  denetleyicileri ve yönlendirici (`ffn_gate_inp` [2304, 128]) F32.
- **Girdi:** gömme satırı `token_embd_norm` ile RMSNorm (eps `1e-6`).
- **`mix(blocks, cur, Q)`:** `S = [rms(b_0) … rms(b_k), rms(cur)]` (ağırlıksız, eps 1e-6); her sorgu sütunu `q` için
  `w = softmax(S·q / √2304)`, çıktı `Σ w_i S_i` (normlu durumların toplamı). `attn_res_query` kayan katmanda
  `[2304, 1]`, global katmanda `[2304, 3]` (Q, K, V girdileri ayrı); katman 0'da yok, girdi `cur`.
- **Blok sınırı:** `ip % 6 == 0` katmanında (0, 6, 12, 18; döngüde `ip` fiziksel indeks) dikkat girdisi `blocks`'a
  eklenir ve **artık eklenmez**: `ffn_inp = attn_out`. Diğer katmanlarda `ffn_inp = girdi + attn_out`.
- **Kayan katman normu:** döngü geçişi > 0'da Q/K/V girdileri ayrı denetlenir ve her biri ayrı `attn_norm`'lanır.
- **`convolve(x, w, dyn)`:** kanal başına nedensel konvolüsyon, `out[t,c] = Σ_{k=0..3} w[c,k]·x[t−3+k, c]`
  (`w[c,3]` o anki token), artı dinamik dallar `Σ_lag dyn[t, h(c), lag]·x[t−lag, c]` (`h(c) = c / 128`,
  `dyn = conv_proj·girdi`, `[n_kv_heads, 4]`, indeks `h·4 + lag`), sonra `(x + conv) / √(4·m + 1)`, `m` dinamikte 2,
  değilse 1. Geçmiş durum katman uygulaması (48 yuva) başına: K kanal 0, V 1024, dikkat sonrası 2048, FFN sonrası
  4352 (son 3 girdi).
- **Kırpma:** `clip(x, s, t) = t·(x·s) / max(‖x·s‖, t)` baş başına; Q ölçeği `attn_q_clip` [128, 24], R ölçeği
  `attn_rel_clip` [16, 24], K ölçeksiz; V `rms_norm` (eps 1e-6, ağırlıksız).
- **Dikkat logiti:** `q·k / √128 + B[h, idx] − t_h`; `t = attn_sink_proj·girdi_q` (baş başına), artı logiti **0** olan
  değer-siz bir sink anahtarı (softmax paydasına `exp(0)`). Bias ölçeklenmez (maskeye eklenir). `B = pad(rel_bias)·R`:
  `B[h, d] = Σ_j rel_bias[d, j]·R[h, j]`, `d < extent`; `B[h, extent] = 0`. İndeks `idx = d` (`0 ≤ d < extent`,
  `d = poz_q − poz_k`), aksi hâlde `extent` (sıfır). Kayan katmanda extent = pencere = 1024 (`attn_rel_bias`
  [16, 1024]); global katmanda extent 1024, daha uzak anahtarlar biassız. Maske ayrıca: kayan pencere 1024.
- **MoE (`build_moe_ffn`):** `p = sigmoid(W_router·x)` (F32); seçim `top8(p + exp_probs_b)`; ağırlık seçilenlerin yansız
  `p`'si, `w / (Σw + 1e-20) · 8`. `gate_up` çıkışının ilk 1152'si gate, sonraki 1152'si up;
  `situ = 4·tanh(g/4)·σ(g) · 25·tanh(u/25)`; `down`; ağırlıklı toplam.
- **Uzman ölçeği:** `ffn_gate_up_exps.scale` / `ffn_down_exps.scale` ([128], 20 katman) `ggml_mul_mat_id_ext`'e
  uzman başına ölçek olarak gider (`src[3]`); çarpım çekirdekte. Anlamı büyük olasılıkla seçilen uzmanın çıkışı ×
  `scale[uzman]` [U]: çekirdek okunmadı, uçtan uca llama.cpp çıktısıyla doğrulanacak.
- **Döngü:** geçiş > 0'da `bank` = önceki geçişin prelüd + 1'den sonraki blokları (yalnız katman 12'nin girdisi),
  `bank_out` = önceki geçişin çıktısı; mesajlar `mix(bank, bank_out, loop_msg_query [2304, 4])`. `control`:
  `g = ctrl_down·[rms(x); rms(m)]` (eps 1e-6, 4608 → 64), `x ← x − tanh(forget·g)·x + tanh(gain·g)·m`.
- **Çıkış:** `mix(blocks, cur, output_res_query)`, `output_norm`, `output` (IQ4_XS), `30·tanh(z/30)`, ilk 200 058.

### 13.2 Gerçek dosyada ilk sonuçlar ve hız (RX 6700 XT, 2026-12-06) [D]

- **Doğruluk (exact):** "The capital of France is Paris. The capital of Germany is" promptunda 25 açgözlü token
  llama.cpp b12628 (llama-server, `temperature 0`) ile birebir aynı ("Berlin. ... Italy is Rome. ... Spain is
  Madrid. ... the UK is London."); seçilen tokenlerin logprob farkı en çok 0,025 (llama.cpp Q8_1 aktivasyonla
  hesaplıyor). Uzman başına `.scale`'in çıkışı çarptığı ([U] idi) böylece uçtan uca doğrulandı.
- **`--fast` (FP16 KV, DP4A/Q8_1, `moe_mm_*_f16`):** kısa promptta KL(exact‖fast) ortalama 5e-4, en çok 6,3e-3; 3 527
  tokenlik promptta (sonraki 17 adım) Q8_0 MMQ öncesi ortalama 0,004, en çok 0,019 (açgözlü tokenler exact ile aynı).
  Q8_0 MMQ ve `v_dot2_f32_f16` MoE GEMM eklendikten sonra kısa prompt ("The capital of France...") yine aynı 25
  açgözlü tokeni üretir; 3 527 tokenlik promptta adım 0 KL(exact‖fast) **`0,00005`**, adım 1 KL `0,01044`, ancak
  `exact` adım 1'de iki token 0,0935 logit farkıyla başa baş olduğundan (`220`: 28,658 vs `150212`: 28,565) Q8_1
  nicemlemesi adım 1 seçimini çeviriyor. (Not: FP16 biriktiricili ilk `moe_mm` denemesi taşma/sapma nedeniyle adım
  0'da KL `0,119` vermişti; FP32 biriktirmeli `Dot2Acc` ile giderildi.) Yeni decode dikkatinin payı küçük: eski
  çekirdekle fast arasında KL ortalama 3,4e-4 (fast'ın exact'tan uzaklığı FP16 KV ve Q8_1 aktivasyonlardan).
- **Minik model fast yolu ölçemez:** rastgele 16 uygulamalı model 1e-3 göreli ağırlık gürültüsünü logitlerde ~%50'ye
  büyütüyor (top-k seçim değişimi + uygulama başına > 1 kazanç; `scratch/tiny_inkling_sensitivity.py`); seçim sabit
  tutulsa bile 1e-4 → %3. Fast çekirdekler bu yüzden tek tek test ediliyor.

| Inkling IQ2_XXS, `--fast` | odana | llama.cpp b12628 (fa1) |
|---|---:|---:|
| pp512 | 107 → 278 → 494 → **696** (+`moe_mm_*_f16` Wave32) | 418 |
| tg128 | 42,7 → **46,1** (decode dikkati; `moe_mm_*_f16` sonrası **44,8**) | 42,2 |
| pp512 @ d1024 | 104 → 265 → 462 → **594** | 209 |
| tg128 @ d1024 | 18,0 → **44,4** (**43,5**) | 40,3 |
| pp512 @ d8192 | 98,6 (MoE GEMM öncesi) | 69,7 |
| tg128 @ d8192 | **43,0** | 23,7 |

- **Profil (pp512, `moe_mm_*_f16` + Wave32 sonrası, temiz GPU, GPU etkin 395,5 ms):** `moe_mm_gate_up_f16` 225,8 →
  **115,6 ms** (`10,91 TFLOPS`, %29,2), `moe_mm_down_f16` 117,0 → **57,3 ms** (`11,00 TFLOPS`, %14,5) = toplam
  **%43,7**; toplam `pp512` 493,7 → **695,6 t/s** (llama.cpp 418'in **+%66** üstü; `pp512 @ d1024` 594,5 t/s, 2,84×).
  Kalan: `linear_f32` (2304×64, %11,5 + 64×4608, %4,1 + 128×2304, %2,2 = **%17,8**), `mul_mmq_q8_0` (**%13,4**),
  `rel_attention_kv16` (%8,5), `short_conv` (%5,7), `mul_mmq_q6k` (%4,3).
- **Kalan (sırayla):** MoE GEMM'de dekuant + `Dot2Acc` iyileştirmesi (%43,7), 64 sütunlu F32 döngü denetleyici
  `linear_f32` (%17,8), decode MoE matvec'i (bant genişliğinin ~%25'i: 8 uzmanın satırları 90-130 GB/s), 48 uygulama
  × ~40 küçük dağıtımın gecikmesi.

## 16. Yerel kodlama sunucusu: Inkling-2 şablon/araç desteği ve çoklu tur checkpoint doğrulaması (2026-12-06)

Kodlama ajanlarında uzun `system + tools` önekinin her turda baştan işlenmesini (ve geçmişten `<think>` blokları
çıkarılınca önek eşleşmesinin bozulmasını) çözmek ile Inkling-2-Mini için yerel sohbet/araç çağrısı desteğini
eklemek amacıyla iki değişiklik yapıldı:
- **Inkling-2 şablon & ayrıştırıcı:** `tests/golden/inkling2_chat_template.jinja` içindeki model şablonuna bayt bayt
  uyumlu `RenderInkling2` (`<|message_system|>`, `tool_declare`, `Thinking effort level:`, `<|message_model|>`,
  `<|message_tool|>`, `<|content_model_end_sampling|>`) ve `ParseInkling2Reply` (`<|content_thinking|>`,
  `<|content_text|>`, `<|content_invoke_tool_json|>`) yazıldı. Birim/HTTP testleri (`test_server_chat.py`,
  `test_server_tool_parser.py`, `test_server_http.py`): **44/44** geçti.
- **Durum kontrol noktaları (`sticky_cp_` + `rolling_cps_`):** `Backend::{TensorBytes, ReadBytes, UploadBytes}`
  (`CpuBackend` ve Vulkan `VkBackend`) üzerinden `Qwen35` (DeltaNet `conv_state` + `state`) ve `Inkling2` (`k/v/attn/ffn_state`
  + kayan pencere KV halkaları) için `StateBytes`/`SaveState`/`RestoreState` eklendi.

**RX 6700 XT gerçek GPU doğrulaması (`odana_server.exe --vulkan --fast --ctx 65536`, `stream: true`, `temperature: 0`):**

| Model / Senaryo | Soğuk 1. tur TTFT | Kontrol noktalı sonraki tur TTFT | Kazanç / Doğruluk |
|---|---:|---:|---|
| Qwen3.5-9B (`18 370` önek, soyulmuş `<think>`) | `22,880 s` | **`0,507 s`** (`2.` tur), **`0,497 s`** (`3.` sticky dal) | **45–46× daha hızlı TTFT** (`"Goodbye friend take care."`, `"42"`) |
| Inkling-2-Mini IQ2_XXS (`5 405` önek, tool çağrısı) | `15,073 s` (`get_weather({"city":"Ankara"})`, 0 sızıntı) | **`2,050 s`** (`fresh` baştan çalıştırma: `15,253 s`) | **7,4× daha hızlı TTFT**; `checkpoint` ile temiz `fresh` çıktı **birebir aynı** |

## 17. Q8_0 KV (`--kv-q8`) ve `rel_attention_fa`: 128K Inkling & Qwen3.5 uzun bağlam (2026-12-06)

12 GB kartta Inkling-2-Mini'yi 128K bağlama (`--ctx 131072`) sığdırmak ve uzun promptta `rel_attention_kv16`
darboğazını (%46,6 paylaşım @ `d8192`) kaldırmak için:
1. **`rel_attention_fa.comp` (`-DKV16`, `-DKV8`):** Inkling için `kRows=32`, `group=3` (`bq=10`, 30 etkin satır),
   halka kayan pencere, `shR`/`shSink` ve `Dot2Acc` (`v_dot2_f32_f16`) kullanan FlashAttention-2 prompt çekirdeği.
2. **Q8_0 KV (`KvFormat::kQ8`, `--kv-q8` / `ODANA_KV_Q8=1`):** 128 boyutluk blok başına 9 `uvec4` (`uvec4[0]` = 4 FP32
   alt-blok ölçeği, `uvec4[1..8]` = `packSnorm4x8`, **1,125 B/öğe**, %44 KV VRAM tasarrufu) — `clip_qkv`,
   `head_norm_rope_kv`, `attention{,_fa,_dec}` ve `rel_attention{,_fa,_dec}` içinde desteklendi.

**Birim testler (`tests/test_vk_rel_attention.py`, `tests/test_vulkan_qwen35.py`):**
- `rel_attention` 12/12 geçti (`sliding`/`full` × `exact`/`fast`/`kv_q8` × `decode`/`prefill`), `KV8` Qwen3.5 `d128`/`d256`
  (`attention_fa_kv8` + `attention_dec_kv8` ≤ `3e-2` ve `1,125 B/öğe` tahsis) geçti.

**RX 6700 XT gerçek GPU sonuçları:**
- **Açgözlü doğruluk (`--kv-q8` vs `--fast`):** Inkling-2-Mini (25 token) ve Qwen3.5-9B (32 token) çıktıları **birebir aynı**.
- **Ölçekli kıyas (`--bench --depth 8192`):**

| Model / Kip | `pp512 @ d0` | `tg128 @ d0` | `pp512 @ d8192` | `tg128 @ d8192` | Dikkat çekirdeği @ `d8192` |
|---|---:|---:|---:|---:|---|
| Inkling `--fast` (eski `rel_attention_kv16`) | `695,6` | `44,8` | `470,9` | `41,7` | `rel_attention_kv16` (%46,6 süre) |
| Inkling `--fast` (`rel_attention_fa_f16`) | **`723,16`** | `43,59` | **`730,69`** (**+%55**) | `40,56` | `rel_attention_fa_f16` (`6,94 TFLOPS`, %8,3) |
| Inkling `--fast --kv-q8` | `718,96` | `43,55` | **`724,74`** | `40,18` | `rel_attention_fa_kv8` (`7,05 TFLOPS`, %8,2) |
| Qwen3.5-9B `--fast` (FP16 KV) | `969,40` | `57,69` | `835,31` | **`54,43`** | `attention_fa_f16` (`98,3 ms`, `5,77 TFLOPS`) |
| Qwen3.5-9B `--fast --kv-q8` | **`974,08`** | **`57,95`** | **`851,49`** | `53,43` | `attention_fa_kv8` (`86,7 ms`, `6,54 TFLOPS`) |

- **128K (`odana_server.exe --vulkan --fast --kv-q8 --ctx 131072`) gerçek çalışma:**
  - **Inkling-2-Mini IQ2_XXS:** FP16 KV ile sığmadığı 12 GB RX 6700 XT'de **128K bağlamla açıldı**; `36 072` token prompt
    TTFT **`118,88 s` (`303,1 t/s`) → `72,52 s` (`497,4 t/s`, +%64)**, `~67K` istekte `total-TTFT` üzerinden `~27,6 t/s` decode.
  - **Qwen3.5-9B Q4_K_M:** 128K ile açıldı; `64 986` token (`64K`): `TTFT = 107,33 s` (`605,5 t/s`), **`33,64 t/s`**
    decode; `102 366` token (`102K`): **`TTFT = 207,18 s` (`494,1 t/s`)**, ilk `unpackSnorm4x8` decode `~27,4 t/s` →
    **DP4A (`dotPacked4x8EXT`) KV8 sonrası `30,24 t/s`** (`128` token üretim).
- **DP4A (`v_dot4_i32_i8`) KV8 decode iyileştirmesi (`attention_dec_kv8`, `rel_attention_dec_kv8`):** Q başını bir kez
  `packSnorm4x8` ile 8-bit'e çevirip (`qmax / 16129` ölçeği), Pass 1 (`q·k`) içinde FP32/FP16 açma yerine doğrudan
  `dotPacked4x8EXT` ve Pass 2'de (`p·v`) satır-ölçek çarpımı kullandı:
  - `attention_dec_kv8` (Qwen3.5-9B @ `d8192`): `1130,0 µs` (`134,9 GB/s`) → **`884,6 µs` (`172,3 GB/s`, %28 artış, `tg128 @ d8192 = 53,96 t/s`)**; `102K` decode `27,4 → 30,24 t/s`.
  - `rel_attention_dec_kv8` (Inkling-2-Mini küresel @ `d8192`): `4,7–5,2 µs` (`142–155 GB/s`) → **`3,8–4,1 µs` (`182–194 GB/s`, `tg128 @ d8192 = 40,61 t/s`)**.
  - Birim testleri ([test_vk_rel_attention.py](tests/test_vk_rel_attention.py) + `kv_q8` Qwen3.5): **16/16** geçti; gerçek modellerde açgözlü çıktılar (Inkling 25, Qwen3.5 32 token) birebir aynı kaldı.

## 18. `--kv-q8` KL ıraksaması, 38K–119K kod içi NIAH ve tam 48 katmanlı Inkling profili (2026-12-06)

- **Birim testi düzeltmesi (`20/20` yeşil):** `tests/qwen35_reference.py` içindeki Python referansına `Q8_0` matrislerde yalnızca `len(tokens) >= 4` (`kGemmMinTokens = 4`, `cols % 128 == 0`) iken `Q8InputMatrix` kullanan `prompt_only` desteği eklendi ve `tests/test_vulkan_qwen35.py` içindeki `FAST_PROMPT` 8 tokena çıkarıldı; `.venv/bin/pytest tests/test_vulkan_qwen35.py -v` **`20 passed in 40.40s`** ile tamamen geçti.
- **KL(`FP16 KV || --kv-q8`) ölçümü (`odana_eval.exe`, ~2K Python kodu + 16 adım):**
  - `Qwen3.5-9B-Q4_K_M` (`1 914` prompt token): `greedy_match = 17/17`, `step0 KL = 0,000358`, `mean KL = 0,000209`, `max KL = 0,001497`.
  - `Inkling-2-Mini-UD-IQ2_XXS` (`2 235` prompt token): `greedy_match = 16/17`, `step0 KL = 0,008155`, `mean KL = 0,002537`, `max KL = 0,024442`.
- **Kod içi NIAH (`odana_server.exe --vulkan --fast --kv-q8 --ctx 131072`, çok dosyalı Python yığını, %50 derinlikte iğne):**
  - `Qwen3.5-9B` (`chat_template_kwargs: {"enable_thinking": false}`, `max_tokens: 32`):
    - `38K` (`38 042` tok): **PASS** (`47291`), `TTFT = 52,75 s` (`721,2 t/s`), decode `24,6 t/s`.
    - `76K` (`76 729` tok): **PASS** (`83914`), `TTFT = 135,86 s` (`564,8 t/s`), decode `22,6 t/s`.
    - `119K` (`119 648` tok): **PASS** (`59127`), `TTFT = 263,32 s` (`454,4 t/s`), decode `20,5 t/s`.
  - `Inkling-2-Mini`:
    - `43K` (`42 948` tok, `reasoning_effort: "low"`): **PASS** (`47291`, reasoning içinde), `TTFT = 87,76 s` (`489,4 t/s`), decode `30,2 t/s`.
    - `64K` (`64 785` tok, `reasoning_effort: "none"`, `max_tokens: 256`): **PASS** (`61847`), `TTFT = 141,83 s` (`456,8 t/s`), decode `28,3 t/s`.
    - `86K` (`86 624` tok, `reasoning_effort: "none"`, `max_tokens: 256`): **PASS** (`83914`), `TTFT = 201,65 s` (`429,6 t/s`), decode `27,5 t/s`.
    - Not: `Inkling-2-Mini` üzerinde `Thinking effort level: 0` verildiğinde bile model ~`180–249` `<|content_thinking|>` tokenı üretmeyi sürdürdü.
- **Tam 48/48 Inkling-2-Mini profili (`vk_backend` stamp havuzu `1024 → 4096`, `odana_vk.exe --vulkan --fast --kv-q8 --bench --profile --depth 8192`, `ODANA_MAX_CONTEXT=16384`):**
  - Zamanlanan bench: `pp512 @ d0 = 724,85 ± 13,22 t/s`, `tg128 @ d0 = 43,59 ± 0,54 t/s` (`ITL p50/p95/p99 = 23,07 / 23,85 / 24,18 ms`), `pp512 @ d8192 = 724,48 ± 4,63 t/s`, `tg128 @ d8192 = 41,17 ± 0,49 t/s`.
  - **`pp512 @ d0` (tam GPU aktif `692,78 ms`, wall-clock `706,4 ms`):**
    - `moe_mm_gate_up_f16` (48 çağrı): `202,76 ms` (**%29,3**, `10,29 TFLOPS`) + `moe_mm_down_f16` (48 çağrı): `102,58 ms` (**%14,8**, `10,17 TFLOPS`) = **%44,1**.
    - `linear_f32` loop controller katmanları (`2304×64` 192 çağrı `94,62 ms` / `%13,7` @ `0,31 TFLOPS`; `64×4608` 96 çağrı `31,75 ms` / `%4,6` @ `0,91 TFLOPS`; `128×2304` 48 çağrı `14,54 ms` / `%2,1` @ `1,00 TFLOPS`): toplam **`140,9 ms` (%20,4)** (tiled F32/FP16 GEMM eksik olduğu için per-token matvec çalışıyor).
    - `mul_mmq_q8_0`: ~`73,7 ms` (**%10,7**, `7,7–13,1 TFLOPS`); `short_conv`: `43,22 ms` (**%6,2**); `mul_mmq_q6k`: ~`26,8 ms` (**%3,9**); `linear_iq3_xxs` (sadece 3 `attn_q` `3072×2304` çağrısı): **`24,05 ms` (%3,5, `0,90 TFLOPS`, `1,7 GB/s`)** (tiled GEMM yok, matvec düşüşü); `rel_attention_fa_kv8` (48 çağrı): `17,99 ms` (**%2,6**, `8,59 TFLOPS`).
  - **`tg128 @ d8192` (profilli GPU aktif `34,87 ms`, profilsiz wall-clock `24,29 ms` — ~`1 600+` dispatch'te ~`10 ms` timestamp yükü):**
    - `moe_gate_up` (`8,31 ms`, `%23,8`, `65,5 GB/s`) + `moe_down` (`4,67 ms`, `%13,4`, `80,6 GB/s`) = **%37,2** (8 dağınık uzman okuması, 384 GB/s tepe bant genişliğinin oldukça altında).
    - `linear_q8_0` (203 çağrı): ~`5,38 ms` (**%15,4**, `88–214 GB/s`).
    - `depth_mix` (120 çağrı): `3,61 ms` (**%10,4**, `1,0–3,4 GB/s`).
    - `rel_attention_dec_kv8` (`40` sliding `1,78 ms` / `%5,1`, `8` global split ~`0,15 ms`) + `attention_reduce` (`0,73 ms` / `%2,1`) ≈ **%7,7**.
    - `linear_f32` (`1,91 ms` / `%5,5`), `linear_q6k_dp4a` (`1,32 ms` / `%3,8`), `linear_iq4_xs` (`lm_head`, `1,31 ms` / `%3,7`, `188,9 GB/s`), `short_conv` (`1,06 ms` / `%3,1`, `1,3–3,7 GB/s`).

### 18.1 Birebir `Q8_0 KV` (`odana --kv-q8` vs `llama.cpp b12628 -ctk q8_0 -ctv q8_0 -fa 1`) kıyası (2026-12-06)

- **Inkling-2-Mini-UD-IQ2_XXS (`RX 6700 XT`, `llama-bench` `-r 1` vs `odana_vk --fast --kv-q8`):**
  - `pp512 @ d0`: `odana` **724,85 t/s** vs `llama.cpp` `411,22 t/s` (**1,76×**)
  - `tg128 @ d0`: `odana` **43,59 t/s** vs `llama.cpp` `41,39 t/s` (**+%5,3**)
  - `pp512 @ d8192`: `odana` **724,48 t/s** vs `llama.cpp` `74,59 t/s` (**9,7×**)
  - `tg128 @ d8192`: `odana` **41,17 t/s** vs `llama.cpp` `23,86 t/s` (**1,73×**)
  - `llama-bench` `-d 32768 -r 1` `>180 s` içinde ilk çıktıyı tamamlamadığı için durduruldu.
  - **128K (`-c 131072`) VRAM sığması:** `llama-completion.exe -c 131072 -ctk q8_0 -ctv q8_0 -fa 1 -ngl 99 -no-cnv -n 1` 12 GB RX 6700 XT'de **başarıyla açıldı ve 1 token üretti** (`41,06 t/s` tek-token eval); yani `Q8_0 KV` açıldığında `llama.cpp` de 128K Inkling'i 12 GB'a sığdırabiliyor.
- **Qwen3.5-9B-Q4_K_M (`RX 6700 XT`, `llama-bench` `-r 1` vs `odana_vk --fast --kv-q8 --ctx 131072`):**
  - `pp512 @ d0`: `odana` **970,21–973,24 t/s** vs `llama.cpp` `742,01 t/s` (**1,31×**)
  - `tg128 @ d0`: `odana` `57,73–57,80 t/s` vs `llama.cpp` **59,06 t/s** (`llama.cpp` **+%2,2** önde)
  - `pp512 @ d8192`: `odana` **850,11 t/s** vs `llama.cpp` `258,17 t/s` (**3,29×**)
  - `tg128 @ d8192`: `odana` `54,84 t/s` vs `llama.cpp` **55,91 t/s** (`llama.cpp` **+%1,9** önde)
  - `pp512 @ d16384`: `odana` **748,48 t/s** vs `llama.cpp` `153,62 t/s` (**4,87×**)
  - `tg128 @ d16384`: `odana` `52,67 t/s` vs `llama.cpp` **53,95 t/s** (`llama.cpp` **+%2,4** önde)
  - `llama-bench` `-d 32768 -r 1` `>180 s` içinde tamamlanmadığı için durduruldu.



## 23. Inkling decode: tavanın %46'sı nereye gidiyor? (2026-12-07) [D]

Durum: `71f6b07`, Inkling 2 Mini `--fast --kv-q8`, ~7,4K derinlik, 60,2 tok/s = **16,6 ms/token**. Ölçümler:
RGP yakalaması (`scratch/rgp_capture.ps1`, 6000 dispatch ≈ 3,3 token, `scratch/rgp_analyze.py`) ve `--profile`
(`scratch/profile_classes.py` ile sınıflara ayrıldı).

**Tavanın kendisi (yeniden hesap):** damga baytları token başına 2,98 GB; RGP'de ölçülen L2-miss trafiği
9518 MB / 3,33 token = 2,86 GB. 366 GB/s'te taban **8,15 ms → ~123 tok/s** (RESEARCH 22'deki ~131 tahmini fazlaydı).
%80 hedefi ≈ 98 tok/s = **≤ 10,2 ms/token**; bugünkü fark ~6,4 ms. Şu an tavanın **%49**'u.

**RGP: GPU meşgul ama bant genişliği yarıda.**
- 3 ms'lik dilimlerde GPU %96–98 aktif; bu sürede L2-miss trafiği yalnız **175–213 GB/s** (tavanın ~%52'si).
- Token başına bir boşluk: kararlı hâlde ~1,4 ms (aktiflik %54'e düşen dilim; pencerenin başındaki ~5 ms'lik
  boşluk yakalamanın başlangıcına ait). Yakalama altında token ~18,2 ms (yakalamasız 16,6).

**Baytlar ve dispatch'ler, sınıf sınıf** (`--profile`, token başına; "küçük" = 512 KB'tan az taşıyan dispatch,
süresi bant genişliği değil sabit maliyet):

| Sınıf | Dispatch | Küçük | MB | Tavanda ms | Profil ms |
|---|---|---|---|---|---|
| Yoğun matvec (Q8_0, K-quant, lm_head dahil) | 289 | 3 | 1480 | 4,04 | 6,57 |
| MoE uzmanları | 96 | 0 | 921 | 2,51 | 5,95 |
| F32/BF16 matvec (döngü kontrolcüleri) | 400 | 64 | 296 | 0,81 | 2,19 |
| Dikkat | 142 | 88 | 251 | 0,69 | 1,86 |
| `depth_mix` | 240 | 240 | 14 | 0,04 | 1,67 |
| Norm / niceleme | 397 | 396 | 13 | 0,04 | 1,48 |
| Yönlendirme / konvolüsyon / diğer | 385 | 384 | 7 | 0,02 | 1,31 |
| **Toplam** | **1949** | **1175** | **2981** | **8,15** | **21,04** |

`--profile` toplamı (21,0 ms) gerçek meşgul süreden (~15,2 ms) büyük: damgalar şişiriyor (RESEARCH 20). Satırlar
mutlak değil, oransal okunmalı.

**16,6 ms'nin yaklaşık dağılımı** (RGP toplamları + profil oranları; MoE için RESEARCH 20'deki ~0,7 damga katsayısı):

| Kalem | ~ms | Tavandaki karşılığı |
|---|---|---|
| Token arası boşluk (host) | 1,4 | 0 |
| 1175 küçük dispatch (norm, `depth_mix`, yönlendirme, konvolüsyon, küçük dikkat) | ~2,5 | ~0,1 |
| Yoğun matvec | ~5,5 | 4,04 |
| MoE uzmanları | ~4,2 | 2,51 |
| F32/BF16 matvec | ~1,5 | 0,81 |
| Dikkat (büyükler) | ~1,3 | 0,69 |

Toplam ≈ 16,4 ms (ölçülen 16,6). **Sonuç:** fark üç parçaya bölünüyor. Kabaca 1/4'ü boşluk ve sabit dispatch
maliyeti (~3,9 ms; 1949 × 1,02 µs `roof_dispatch` tek başına ~2 ms), kalanı büyük çekirdeklerin tavan altında
çalışması (~4,4 ms: MoE ~%60, yoğun ~%73, F32 ~%55). Bayt tarafı zaten küçük: 1175 küçük dispatch toplam baytın %1'i.

**%80 için gereken (tahmini kazançlarla, toplamı ~5,5–6 ms):**
1. **Token arası boşluk ve kayıt:** grafik her adımda aynı; komut tamponunu bir kez kaydedip konum/argmax'ı GPU
   tamponundan okuyarak yeniden oynatmak (GPU'da kalan döngü: argmax → gömme satırı → sonraki adım). Boşluk ~1,4 →
   ~0,2 ms, CPU kaydı (~0,6 ms) da kalkar. **~1,2 ms.**
2. **Küçük dispatch birleştirme:** norm ve niceleme komşu matvec'in girişine (`rms_norm_q8_1` örneği var),
   `depth_mix` geçişleri ve yönlendirme/konvolüsyon zincirleri tek çekirdeğe. Hedef 1175 → ~300 küçük dispatch.
   **~1,5–2 ms.**
3. **Q8_0 yoğun matvec'i DP4A** (203 çağrı, en büyük bayt sınıfı; lm_head'deki gibi tavana yakın): **~1 ms.**
4. **MoE %60 → %85:** %25 fazla okuma (RESEARCH 20) ve dispatch rampası. **~1 ms.**
5. **F32 döngü kontrolcüleri `--fast`'ta BF16/FP16** (0,28 GB → 0,14 GB, KL ile doğrulanarak): **~0,5 ms**
   (tavanı da yükseltir).

Hepsiyle ~10,5–11 ms → ~91–95 tok/s (%74–77). %80 için üstüne büyük çekirdeklerde %90 verim gerekiyor. Yani
hedef tek bir hamleyle değil, beşinin birlikteliğiyle ulaşılabilir; en büyük tek kalemler 1 ve 2.

**Belirsizlik:** çekirdek başına gerçek süre SQTT (komut düzeyi iz) olmadan tahmin; profil damgaları şişkin. Her
adım, önceki bölümlerdeki gibi dönüşümlü A/B ile doğrulanacak.

### 23.1 Çekirdek başına gerçek süre: yöntemler (2026-12-07) [U]

- **RGP arayüzü, Event timing:** dispatch süreleri SQTT verisinden ve shader saatinden hesaplanır (damgasız).
  Yakalamalarımız SQTT içeriyor (`--rgp-sqtt-buffer-size high`); komut satırından CSV dışa aktarma bulunamadı.
  https://radeon-gpuprofiler.readthedocs.io , https://gpuopen.com/?p=62146
- **SQTT çözümü:** AMD `rocprof-trace-decoder`'ı ve iz biçimi belirtimini Mart 2026'da MIT lisansıyla açtı
  (https://phoronix.com/news/amd-rocprof-trace-decoder). ROCm belgesi gfx1030'u yalnız "iz" desteğiyle listeliyor,
  gfx1031 (RX 6700 XT) listede yok (https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-thread-trace.html).
  Windows RGP'nin SQTT parçalarını okuyup okumadığı doğrulanmadı. RGP'nin dispatch başına olay işaretçileri Mesa
  `ac_sqtt.h`'de belgeli (https://fuchsia.googlesource.com/third_party/mesa/+/main/src/amd/common/ac_sqtt.h).
- **Fark ölçümü (araçsız):** bir çekirdeği adımda tekrar ettirip ya da atlayıp tam modeli dönüşümlü A/B ölçmek;
  marjinal gerçek maliyeti verir (dispatch maliyeti dahil). Tekrarlanan kopya önbellekten okur, bant genişliği
  çekirdeklerini olduğundan az gösterir; küçük, gecikme sınırlı çekirdeklerde doğru.
- **Seyrek damga:** dispatch yerine bölüm başına damga; şişme damga sayısıyla orantılı olduğu için grup süreleri
  gerçeğe yakın.
- **Öneri:** önce RGP arayüzünde mevcut yakalamanın en pahalı dispatch'leri; kalıcı araç olarak fark ölçümü
  (`ODANA_VK_REPEAT=<çekirdek>:N`); SQTT çözümü araştırma olarak sonra.

### 23.2 SQTT'den dispatch başına süre: kendi çözücümüz (2026-12-07) [D]

Araçlar:
- `scratch/rgp_sqtt.py`: gfx10 SQTT belirteç çözücüsü.
- `scratch/rgp_dispatch.py`: dispatch başına süre.

Biçim AMD'nin MIT lisanslı `rocprof-trace-decoder` kaynağından okundu (`source/gfx10/gfx10token.{h,cpp}`).

**Yöntem:**
- **Dispatch'i bulmak:** sürücü RGP işaretçilerini `SQ_THREAD_TRACE_USERDATA_2/3`'e dword akışı olarak yazar; bunlar REG belirteci olarak gelir, adresleri 0xc342 ve 0xc343.
  - `api_type` = 6 olan EVENT işaretçisi bir vkCmdDispatch'tir. Komut tamponu içindeki sırası `cmd_id` alanındadır.
  - BIND_PIPELINE işaretçisi (tanımlayıcı 12) 64 bit API PSO hash'ini taşır.
- **Dalgayı dispatch'e bağlamak:** her dalganın başlangıcı ve bitişi, shader saatiyle zamanlanmış bir belirteçtir. Eşleştirme anahtarı (sa, wgp, simd, wid).
  - Bir dalga, başlangıcından önceki son dispatch işaretçisine aittir.
  - Dispatch süresi = iki SE üzerinde ilk dalga başlangıcından son dalga bitişine kadar.
- **Çekirdek adı:** zincir şöyle: PsoCorrelation (API hash → iç hash) → COLoadEvent yükleme sırası → odana'nın pipeline oluşturma sırası.
  - Oluşturma sırası, aynı exe `ODANA_VK_PIPELINE_STATS=1` ile çalıştırılınca basılan `[pipeline AD]` satırlarından alınır.
- **Saat:** gerçek zaman TIMESTAMP belirteçlerinden (100 MHz) türetildi: 2.377 GHz. İki SE arasında aynı işaretçinin zaman farkı 782 saat (0.3 µs), yani ortak zaman tabanı doğrulandı.

**Doğrulama:**
- Duvar süresi 59.33 ms; SPM'in verdiği 60.66 ms ile uyumlu.
- lm_head token başına bir kez çalışıyor; argmax ve softcap da token başına birer kez.
- Token başına ~1972 dispatch; profil sayımı 1949.

**İlk sonuç** (`E:\odana_tmp\rgp_now\dec.rgp`):
- Kapsam: Inkling decode, derinlik ~7.4k, `--fast`, zincirleme öncesi exe, 5917 dispatch, ~3 token.

| Ölçü | Değer |
|---|---|
| Dispatch sürelerinin toplamı | 49.3 ms |
| Dispatch'ler arası boşta | 10.0 ms (%17; token başına ~3.3 ms) |

| Çekirdek | Sayı | Toplam (ms) | Ortalama (µs) | Pay |
|---|---|---|---|---|
| linear_q8_0 | 620 | 9.98 | 16.1 | %20.2 |
| linear_f32 | 1010 | 4.68 | 4.6 | %9.5 |
| rel_attention_dec_kv8 | 146 | 3.57 | 24.5 | %7.2 |
| moe_down_dp4a (iki varyant) | 146 | 6.06 | – | %12.3 |
| moe_gate_up_dp4a (dört varyant) | 146 | 7.71 | – | %15.6 |
| linear_q6k_dp4a | 155 | 2.82 | 18.2 | %5.7 |
| depth_mix_partial + apply | 728 | 3.72 | ~5 | %7.5 |
| linear_iq4_xs_dp4a (lm_head) | 3 | 1.97 | 657 | %4.0 |

**Okuma:**
1. **Q8_0 matvec en büyük tek kalem**, MoE'den de önce geliyor; token başına ~3.3 ms. DP4A Q8_0 matvec en yüksek getirili iş.
2. **F32 kontrol matrisleri (`linear_f32`)**: token başına ~337 dispatch, ~1.6 ms. Plandaki BF16 geçişi ve birleştirme doğrulanıyor.
3. **Dispatch'ler arası boşluk**: ~3.3 ms/token. 23. bölümdeki ~1.4 ms tahmininden büyük. Ancak SQTT açıkken bu yakalamada token ~19.8 ms sürdü; normalde 17.4 ms. Boşluğun bir kısmı izleme yükü olabilir.

**Sınırlar:**
- Engel (barrier) olmayan ardışık dispatch'ler örtüşebilir. Bu durumda toplam süre örtüşen kısmı iki kez sayar; boşluk ise sıfırdan aşağı sayılmaz.
- Varyant numaraları (`#2`…) oluşturma sırasıdır.

Kullanım:

    .venv/bin/python -I scratch/rgp_dispatch.py X.rgp NAMES.txt

**Q8_0 ve F32 üzerine sonraki ölçüm (aynı gün):**
- **Q8_0 matvec zaten tavana yakın.** Büyük matrisler (3072×2304, 2304×3072) 290–325 GB/s ile çalışıyor; k/v 260 GB/s, rel 126 GB/s.
  - Q8_0 token başına ~933 MB okuyor; tavanda bu 2,55 ms eder, ölçülen 3,33 ms.
  - DP4A en çok ~0,8 ms kazandırabilir. 23.2'deki "en yüksek getiri" değerlendirmesi yanlıştı: Q8_0 verimsiz olduğu için değil, en çok veriyi okuduğu için en büyük kalem.
- **Denetleyiciler (`LoopControl`) 5 dispatch'ten 2'ye indi** (ARCHITECTURE 5.3.8).
  - Token başına ~290 dispatch eksildi.
  - Inkling decode 59,54 → 62,04 tok/s (+%4,2). Dönüşümlü A/B, 5 tur, 5/5 kazandı; dizi açıktı ama aralıklar ayrık.
- **`--fast`'ta denetleyici ağırlıkları BF16** (ilk kullanımda GPU'da bir kez çevrilir).
  - Inkling decode 63,10 → 64,56 tok/s (+%2,3). Dönüşümlü A/B, 5/5 kazandı, ama turlar boyunca iki exe birlikte yükseldi (gürültü).
  - **Kayıpsız:** Inkling GGUF'unda F32 saklanan kontrol ağırlıklarının alt 16 biti sıfır (örnek: `blk.6.loop_q_ctrl_*`, 589 824 değerde 0); değerler eğitimden BF16.
    `odana_eval` logit'leri F32 ve BF16 denetleyiciyle bit bit aynı (64 adım, KL 0). `--fast`'ın exact'a göre KL'si değişmedi: ortalama 2,3e-3, en çok 1,1e-2.
  - Profil: denetleyici adım başına 96 çağrı. `loop_ctrl_down_bf16` ~4,6 µs/çağrı (258 GB/s), `loop_ctrl_apply_bf16` ~4,0 µs/çağrı; token başına ~0,83 ms.
    Bayt tavanı ~0,36 ms. Kalan fark küçük dispatch gecikmesi; Q/K/V denetleyicilerini tek çağrıda birleştirmek sıradaki adım.
- **Q/K/V denetleyicileri tek çağrıda (`LoopControlMany`):**
  - Profilde denetleyici GPU süresi adım başına 1,50 → 0,98 ms, dispatch 192 → 96. Aynı oturumda, iki çalıştırmada ölçüldü; profil damgaları süreleri şişirir.
  - Uçtan uca A/B **sonuçsuz:** 61,53 → 61,26 tok/s (medyan). Dizi açıktı; iki exe de turlar boyunca 65'ten 60'a kaydı, yani gürültü beklenen ~%1–2 kazançtan büyük.
  - Temiz ölçüm aşağıda. Üretilen metin aynı.

**Temiz merdiven (2026-12-07):**
- Koşullar: dizi kapalı, arka planda yük yok. Beş exe dönüşümlü çalıştı, 5 tur, Inkling decode `--fast --kv-q8`, 7441 token prompt, 300 token üretim.

| Adım | exe | Medyan tok/s | Öncekine göre |
|---|---|---|---|
| lm_head DP4A (zincir öncesi) | `odana_vk_iq4d` | 59,16 | – |
| Zincirleme greedy decode (5.3.10) | `odana_vk_chain` | 60,78 | +%2,7 |
| `LoopControl` 5 → 2 dispatch | `odana_vk_ctrl` | 63,53 | +%4,5 |
| Denetleyici BF16 (`--fast`) | `odana_vk_bf16` | 64,69 | +%1,8 |
| Q/K/V denetleyicileri tek çağrıda | `odana_vk_many` | 66,06 | +%2,1 |

- Toplam: 59,16 → 66,06 tok/s (+%11,7). Tavanın (~123 tok/s) ~%54'ü.
- Her turda sıra korundu, aralıklar örtüşmüyor. Yukarıdaki gürültülü ölçümlerin yerine bu tablo geçerli.

## 31. HumanEval+ (EvalPlus) ile Inkling 2 Mini (2026-12-10) [D]

Düzenek: `scratch/humaneval_plus_run.py` (OpenAI uyumlu `/v1/chat/completions`, greedy, düşünme açık,
`max_tokens` 6144; EvalPlus'ın kendi 768'i düşünen model için az), `odana_server --vulkan --fast --kv-q8 --ctx
16384`. Üretim Windows'ta (`E:\odana_tmp\bench\venv`, WSL'den Windows sunucusuna ağ yok). Puanlama **Linux'ta**
yapılmalı: EvalPlus'ın `reliability_guard`'ı Windows'ta her örneği düşürüyor (sahte 0,000). Puan reponun `.venv`'inde
(`evalplus` paketi).

| Quant | HumanEval (base) pass@1 | HumanEval+ pass@1 | 6144'te kesilen |
|---|---|---|---|
| UD-IQ2_XXS (8,49 GB) | **0,835** | **0,823** | 27 / 164 |

**UD-Q2_K_XL ile (2026-12-10, 03:33'te kapanış için 103/164'te durduruldu):** aynı ayarlar, aynı ilk 103 görevde
karşılaştırma (`scratch/humaneval_subset_compare.py`):

| Quant (ilk 103 görev) | HumanEval (base) | HumanEval+ | 6144'te kesilen |
|---|---|---|---|
| UD-IQ2_XXS | 0,845 | 0,835 | 16 |
| **UD-Q2_K_XL** | **0,874** | **0,854** | 12 |

+3 / +2 puan (103 görevde 3 ve 2 görev farkı: küçük örnek, eğilim). Kalan 61 görev için
`humaneval_plus_run.py` aynı çıktı dosyasıyla (`humaneval_inkling_q2kxl.jsonl`) kaldığı yerden devam eder.

Kesilen 27 örnek (çoğu uzun düşünme döngüsü) başarısız sayılıyor; daha yüksek `max_tokens` ile puan biraz artabilir.
Toplam üretim süresi ~1,5 saat (164 görev, kesintiyle).

## 32. Inkling 2 Mini için daha iyi quant: adaylar ve tür desteği (2026-12-10) [D]

Sahibin onayıyla (bağlam büyük kalmalı: 64K). Adayların GGUF başlıkları HTTP Range ile ilk 40 MB okunarak incelendi
(`scratch/gguf_raw_header.py`). Motorun bilmediği türler:

| Dosya | Boyut | Desteklenmeyen tensörler |
|---|---:|---|
| unsloth UD-IQ2_XXS (bugünkü) | 8,49 GB | yok |
| **unsloth UD-Q2_K_XL** | **9,14 GB** | **yalnız 1 `ffn_down_exps`, MXFP4 (39)** |
| unsloth UD-IQ3_XXS | 11,66 GB | 4 `ffn_down_exps` IQ4_NL (20); 64K KV ile 12 GB'a sığmaz |
| ISTA-DASLab GSQ-RCO IQ2_S | 8,98 GB | 9 `ffn_down_exps` IQ4_NL, 3 `ffn_gate_up_exps` IQ1_M (29) |
| ISTA-DASLab GSQ-RCO Q2_K_XL | 9,79 GB | 13 IQ4_NL, 2 IQ1_M |
| ISTA-DASLab GSQ-RCO IQ3_XXS | 10,61 GB | 18 IQ4_NL |

Seçim: **UD-Q2_K_XL**. Ek iş yalnız MXFP4 oldu (ARCHITECTURE 5.3.8, `c8f993e`). Dosya
`E:\local-llm\models\inkling-2-mini-mainline\Inkling-2-Mini-UD-Q2_K_XL.gguf`, SHA256 `b4284160…2fc6c1`
(Hugging Face LFS kaydıyla aynı). Kaynak: https://huggingface.co/unsloth/Inkling-2-Mini-GGUF ,
https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF

**Hız, 64K bağlam ayrılmış** (`ODANA_MAX_CONTEXT=65536`, `--fast --kv-q8 --bench --depth 32768`, RX 6700 XT, aynı exe
`7f13c36`):

| Quant | pp512 @ d0 | tg128 @ d0 | pp512 @ d32768 | tg128 @ d32768 |
|---|---|---|---|---|
| UD-IQ2_XXS | 779,6 | 77,95 | 603,0 | 67,55 |
| UD-Q2_K_XL | 770,9 | 72,78 (−%6,6) | 597,7 | 63,79 (−%5,6) |

64K bağlam ve 32K derinlikte Q2_K_XL sığıyor; sistem belleğine taşma belirtisi yok (derinlikle düşüş IQ2_XXS ile
aynı oranda). Decode farkı ağırlık baytlarından (+%7,6). Kalite: HumanEval+ (RESEARCH 31).

## 34. Inkling 2 Mini önerilen örnekleme ayarları (2026-12-11) [U]

Cline'da ~52,7K bağlamda görülen düşünme tekrar döngüsünün (`Let me just use range(80, 10) — no. ...`)
ardından Inkling 2 Mini'nin önerilen örnekleme parametreleri kontrol edildi:

- **Kaynaklar:**
  - Unsloth Inkling 2 Mini çalıştırma rehberi (`https://unsloth.ai/docs/models/inkling-2-mini`) ve Hugging Face model
    kartı / Thinking Machines Lab notları.
- **Önerilen ayarlar:**
  - `temperature = 1.0`
  - `top_p = 1.0`
  - `top_k = 0` (kapalı)
  - `min_p = 0.0` (kapalı)
- **Neden önemli:** Inkling 2 Mini, orta katmanların token başına yinelemeli olarak çalıştığı **looped transformer**
  mimarisine sahip. Düşük sıcaklık (`< 0.6`, örneğin önceki profildeki `--temp 0.5 --min-p 0.05`) yinelemeli akıl
  yürütmede kendini tekrar döngülerine girmeye yatkınlaştırıyor.
- **Öneri:** `ocak` deposundaki `llama-swap-pc-odana.yaml` içindeki `inkling-2-mini` profili
  `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0` (ve istenirse `--presence-penalty` / `--repeat-penalty`) olarak
  güncellenmeli.

## 35. Inkling 2 Mini tokenizer kök nedeni: `tokenizer.ggml.pre = "inkling2"` ve `ignore_merges` (2026-12-11) [D]

Cline oturumunda (`ocak` deposu, `embed_failover.py`) Inkling 2 Mini'nin çok basamaklı sayıları ve aralıkları
bozmasının (`range(80, 100)` → `range(80, 10)`, `200-400` → `20-4`, `100-240` → `1.0-2.4`, `20` → `2.0`) kök nedeni
`native/engine/tokenizer.cpp` içindeki ön bölme ve birleştirme mantığıydı:

- **llama.cpp karşılığı (`src/llama-vocab.cpp`, PR #32694 ve #32799):** `tokenizer.ggml.pre == "inkling2"` değeri
  **`LLAMA_VOCAB_PRE_TYPE_GPT4O`** (`o200k_base` ön bölme ifadesi) ve **`ignore_merges = true`** olarak eşlenir.
- **Sayı bölme farkı:** Qwen2 ön bölmesi her rakamı tek tek böler (`\p{N}`). `o200k_base` ise `\p{N}{1,3}` kuralıyla
  1–3 basamaklı sayıları (`10`, `20`, `80`, `100`, `200`, `400`, `477`) tek parçada tutar. Qwen2 kuralı zorlandığında
  Cline istemindeki tüm satır numaraları ve sayısal aralıklar modele dağılım dışı tek basamaklı parçalar
  (`['2', '0']`, `['2', '0', '0']`) olarak verildi; ayrıca modelin ürettiği çok basamaklı tokenler sonraki turda
  tek basamaklara bölündüğü için önek önbelleği de bozuluyordu.
- **`ignore_merges = true`:** `o200k_base` / `inkling2` sözlüğünde ön bölmeden çıkan parça doğrudan sözlükte varsa
  (`ids_` içinde ve `UNUSED` değilse), BPE birleştirme basamaklarına girmeden tek token olarak verilir (PR #32799).
- **Unicode sınıfları:** `c >= 0x80` baytlarının hepsini harf sayan yaklaşım yerine `native/engine/unicode_cat.h` içinde
  Unicode 15.1 kategori aralık tablosu kullanıldı; böylece Türkçe harfler, CamelCase (`o200k_base` Büyük/Küçük/İşaret
  ayrımı), birleştirici imler ve `—`, `❯`, `∙`, `🐍` gibi noktalama/semboller doğru sınıflanır.

