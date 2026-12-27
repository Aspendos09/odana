# NVIDIA modelleri: Dory2.0-4B, Cascade-3-30B-A3B, Halos-Safety-Reasoner (2026-12-27)

[D] doğrulandı (dosya başlığı, `config.json` ya da başvuru kodu okundu), [U] yayıncının iddiası.
GGUF bilgileri yalnız dosya başlığı okunarak alındı (HTTP aralık isteği); model indirilmedi.

## 1. Özet karar

| Model | Mimari | odana'daki durum | Karar |
|---|---|---|---|
| Dory2.0-4B | `dory2`, 52 fiziksel / 124 sanal katman | çalışıyor; prompt dikkatinde 15 yavaş yol | hızlı yolu genelleştir (ARCHITECTURE 17.8) |
| Cascade-3-30B-A3B | `nemotron_h_moe`, 23 Mamba-2 + 23 MoE + 6 dikkat | yok | yeni grafik + 2 yeni işlem + 4 yeni tür (17.9) |
| Halos-Safety-Reasoner | `qwen35` (Qwen3.5-9B) + görüntü | mimari destekli | doğrula, çok görüntülü istek (17.10) |

Üçünün de lisansı OpenMDW-1.1; Dory2 ve Cascade-3 metin, Halos görüntü + metin. Üçü de erişim izni istemiyor [D].

## 2. Dory2.0-4B

- Resmî depo tek dosya verir: `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf`, 8,24 GB, 774 tensör, matrisler `BF16` [D]
  (<https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF>).
- `num_loops = 4`, `recurrent_kv_cache_mode = per_loop`, tokenizer `gpt2 / pixtral` [D]. Kart varsayılan olarak **2 döngü**
  önerir, 4 doğruluk içindir [U]. odana'da `ODANA_DORY_LOOPS=2` decode'u 45,8'den 74,0 tok/s'ye çıkarıyor [D] (`phase2_results_20261226.md`).
- Aynı modelin düşük döngüyle taslak, yüksek döngüyle doğrulama yapması (`loop_draft`) vLLM'de var [U]; odana'da yok.
- Örnekleme: sıcaklık 1,0, top_p 0,95 [U].

## 3. Cascade-3-30B-A3B

- `hidden 2688`, 52 katman, desen `MEMEM*EMEMEM*...`, 32/2 baş × 128, `rope` kullanılmıyor (NoPE), Mamba-2: 64 baş × 64,
  durum 128, 8 grup, evrişim 4 (bias'lı). MoE: 128 uzman, 6 seçili, `ff 1856`, ortak uzman 3712, ölçek 2,5 [D]
  (<https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/raw/main/config.json>).
- Başvuru grafiği: llama.cpp `src/models/nemotron-h.cpp`, `src/models/mamba-base.cpp` (`build_mamba2_layer`) [D].
- Resmî depoda GGUF yok (63,2 GB safetensors). Topluluk GGUF'u (`bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF`) [D]:

| Dosya | GB | `up_exps` | `down_exps` | `ssm_in` | `ssm_out` |
|---|---:|---|---|---|---|
| IQ2_XXS | 18,09 | IQ4_NL | IQ4_NL | IQ4_NL | IQ2_XXS / Q4_K |
| **Q4_0** | **18,27** | Q4_0 | Q4_0 (2 katman Q4_1) | Q4_0 | Q4_0 / Q8_0 |
| Q3_K_M | 19,07 | Q4_0 | Q4_0 / Q5_0 | Q4_0 | Q3_K / Q8_0 |
| Q4_K_S | 22,45 | Q5_0 | Q5_0 / Q5_1 | Q5_0 | Q4_K / Q8_0 |
| Q4_K_M | 24,73 | Q5_0 | Q5_0 / Q8_0 | Q5_0 | Q4_K / Q8_0 |

- **Sonuç: düşük bitli dosya kazanç getirmez.** Genişlikler 256'ya bölünmediği için uzmanlar en az 4 bit kalır; "IQ2_XXS"
  ile Q4_0 arasında yalnız 0,18 GB vardır. 12 GB VRAM + 32 GB RAM için seçim: **Q4_0**.
- Beklenen darboğaz: Q4_0'da uzmanlar ~16,5 GB; yaklaşık 10 uzman katmanı host belleğinde kalır. Token başına okunan uzman
  baytı katman başına 6/128 × 0,72 GB ≈ 34 MB, 10 katman için ≈ 0,34 GB PCIe trafiği. Hedef ölçülünce buraya yazılacak.

## 4. Halos-Safety-Reasoner

- Sürüş sahnesi güvenlik denetçisi: 576×320 kamera ve 640×640 kuş bakışı kareleri + sahne JSON'u alır, iki geçişte JSON
  üretir (önce en çok 64 token karar, sonra en çok 4032 token açıklama), greedy [U]
  (<https://huggingface.co/nvidia/Halos-Safety-Reasoner>).
- GGUF (`bartowski/Halos-Safety-Reasoner-GGUF`): Q4_K_M 5,80 GB, `mmproj` BF16 0,92 GB; düzen birleşik `attn_qkv_gate`,
  `ssm_beta_alpha`; görüntü 27 katman, `qwen3vl_merger` [D]. `general.architecture = qwen35`, sözlük 248320 [D].
- Yayıncı bütün ağırlıkları BF16'ya çevirmenin özet metni ve ölçüm denetimlerini değiştirdiğini yazıyor [U]: nicemlenmiş
  sürüm, resmî beklenen raporla birebir aynı metni vermeyebilir. Karar alanları karşılaştırılmalı.

## 5. Sonuçlar (2026-12-27, RX 6700 XT)

| Model | `--plan --ctx 8192 --fast` | Gerçek dosyayla çıktı | Hız |
|---|---|---|---|
| Dory2 Q4_K_M | 0 yavaş yol, 0 desteklenmeyen (önce 15) | GPU'da tutarlı metin | tg128 46,2; pp512 353 tok/s (açıklanmadı) |
| Halos Q4_K_M | 0 / 0 | GPU'da tutarlı metin; görüntü yalnız küçük test modeliyle | 59 tok/s (40 token, ayar yok) |
| Cascade-3 Q4_0 | 0 / 0 | CPU `--fast`: "Paris.</think>The capital of France is Paris." ve durdu; **GPU'da yüklenemedi** (commit) | 2,2 tok/s (CPU, soğuk dosya) |

- **RDNA2'de `packHalf2x16` sıfıra kırpar [D]:** MoE prompt GEMM'inde bütün çıktılar sistematik %0,18 küçülüyordu; `f16vec2(v)`
  ile paketleme de aynı komuta derleniyor. FP32 bitlerine yarım FP16 birimi ekleyip atılan 13 biti temizlemek en büyük hatayı
  2,3e-3'ten 5,6e-4'e indirdi (18 tür çifti, `scratch/moe_diag.py`).
- Hız ayarı ve KL ertelendi; liste `docs/PENDING_CHECKS.md`'de.
