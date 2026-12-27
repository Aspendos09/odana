# Araştırma bulguları dizini

Bu doküman motorun tasarım kararlarının dayandığı dış bilgiyi ve ölçümleri konu dosyalarına ayırarak indeksler. **[D]** = kaynağında ya da ölçümle doğrulandı, **[U]** = yalnızca yazarın kendi iddiası ya da doğrulanamadı. Yeni bulgu eklerken ilgili konu dosyasını güncelleyin ve aynı işaretleri kullanın.

*(Eski tek dosyalık `docs/RESEARCH.md` 2026-12-19'da kayıpsız olarak `docs/research/` altına bölündü; §27 orijinal dosyada da yoktu.)*

## Konu dosyaları

| Dosya | Bölümler | Kapsam |
|---|---|---|
| [foundations.md](research/foundations.md) | §1–§10 | Tarayıcı GPU/motorları, hedef model mimarileri, `llama-server`, dış motor iddiaları, hibrit çıkarım ve ReBAR/SAM. |
| [vulkan_rdna2.md](research/vulkan_rdna2.md) | §11, §14, §15, §19, §20, §21, §28 | Benchmark yöntemi, RDNA2/GFX10.3 analizi, NVIDIA kıyası, RGP yakalamaları, MoE/MoE-dışı decode ve specialization constant A/B ölçümleri. |
| [inkling2.md](research/inkling2.md) | §13, §16, §17, §18, §23, §31, §32, §34, §35 | İleri geçiş, kontrol noktası, Q8 KV, 128K NIAH, decode profili, HumanEval+, quant adayları, örnekleme ve `o200k_base` tokenizer kök nedeni. |
| [models_vision_qwen4.md](research/models_vision_qwen4.md) | §24, §25, §26, §29, §36, §38 | Güncel açık modeller, görüntü/ses kodlayıcıları, Qwen3.5 GPU görüntü doğrulaması, kodlama model seçimi, Qwen4-35B ve Loyal Pack of Pups. |
| [benchmarks_and_methodology.md](research/benchmarks_and_methodology.md) | §22, §30, §33, §37 | Toplu `odana` vs `llama.cpp` karşılaştırmaları, sunucu logit okuma darboğazı ve model bağımsız optimizasyon çerçevesi literatürü. |
| [rpi5.md](research/rpi5.md) | §12, §39–§42, §44 | Pi 5 donanım bilgileri, profilleme, CPU `--fast` arka ucu, uç nokta optimizasyon/model araştırmaları, Pack of Pups analizi ve Faz 1–4 sonuçları (`llama.cpp`'yi geçme, uzun bağlam, `Qwen3.5-2B`/`0.8B`). |
| [reasoning_context.md](research/reasoning_context.md) | §43 | Düşünürken not alma, ham düşünmeyi KV'den çıkarma: literatür ve plan. |

## Bölüm dizini (§1–§43)

| § | Başlık | Dosya |
|---:|---|---|
| 1 | Tarayıcıda GPU: kim ne zaman çalışıyor | [foundations.md](research/foundations.md) |
| 2 | Tarayıcı motorları | [foundations.md](research/foundations.md) |
| 3 | Model mimarileri | [foundations.md](research/foundations.md) |
| 4 | Yerel sunucu (llama-server) bulguları | [foundations.md](research/foundations.md) |
| 5 | "Bizim motor daha hızlı" iddiaları | [foundations.md](research/foundations.md) |
| 6 | Bize en çok kazandıracak teknikler (sıralı) | [foundations.md](research/foundations.md) |
| 7 | Aygıtta yaşayan arka uç için literatür taraması (2026-12-05) | [foundations.md](research/foundations.md) |
| 8 | CPU+GPU hibrit çıkarım taraması (2026-12-05) | [foundations.md](research/foundations.md) |
| 9 | Sahibinin paylaştığı üç iddia (2026-12-05) | [foundations.md](research/foundations.md) |
| 10 | Resizable BAR (ReBAR) / AMD Smart Access Memory (SAM) (2026-12-05) | [foundations.md](research/foundations.md) |
| 11 | Standart LLM çıkarım benchmark yöntemi (2026-12-05) | [vulkan_rdna2.md](research/vulkan_rdna2.md) |
| 12 | Raspberry Pi 5 donanım bilgileri (2026-12-05) | [rpi5.md](research/rpi5.md) |
| 13 | Inkling 2 Mini: llama.cpp b12628 ileri geçişi ve dosya biçimi (2026-12-06) | [inkling2.md](research/inkling2.md) |
| 14 | RDNA2 (GFX10.3) Vulkan donanım optimizasyonu: NEGATIVE_RESULTS.md değerlendirmesi ve mimari kaynaklar (2026-12-06) | [vulkan_rdna2.md](research/vulkan_rdna2.md) |
| 15 | Aynı sınıf NVIDIA kartlarla kaba kıyas (2026-12-06) [U] | [vulkan_rdna2.md](research/vulkan_rdna2.md) |
| 16 | Yerel kodlama sunucusu: Inkling-2 şablon/araç desteği ve çoklu tur checkpoint doğrulaması (2026-12-06) | [inkling2.md](research/inkling2.md) |
| 17 | Q8_0 KV (`--kv-q8`) ve `rel_attention_fa`: 128K Inkling & Qwen3.5 uzun bağlam (2026-12-06) | [inkling2.md](research/inkling2.md) |
| 18 | `--kv-q8` KL ıraksaması, 38K–119K kod içi NIAH ve tam 48 katmanlı Inkling profili (2026-12-06) | [inkling2.md](research/inkling2.md) |
| 19 | RGP yakalamalı ölçümler: faz doğrulama, bant genişliği ve GPU boşluğu (2026-12-06) [D] | [vulkan_rdna2.md](research/vulkan_rdna2.md) |
| 20 | MoE decode profili: yalıtılmış düzenek ve gerçek decode (RGP, 2026-12-06) [D] | [vulkan_rdna2.md](research/vulkan_rdna2.md) |
| 21 | MoE dışı decode: dispatch maliyeti, token arası boşluk ve çekirdek düzeltmeleri (2026-12-06/07) [D] | [vulkan_rdna2.md](research/vulkan_rdna2.md) |
| 22 | Toplu benchmark: odana ve llama.cpp, üç model (2026-12-07) [D] | [benchmarks_and_methodology.md](research/benchmarks_and_methodology.md) |
| 23 | Inkling decode: tavanın %46'sı nereye gidiyor? (2026-12-07) [D] | [inkling2.md](research/inkling2.md) |
| 24 | Bu donanımda çalışabilecek güncel açık modeller (2026-12-07) | [models_vision_qwen4.md](research/models_vision_qwen4.md) |
| 25 | Elimizdeki modellerin görüntü ve ses kodlayıcıları (2026-12-07) | [models_vision_qwen4.md](research/models_vision_qwen4.md) |
| 26 | Gerçek GPU'da Qwen3.5 görüntü doğrulaması ve standart hız ölçümü (2026-12-07) | [models_vision_qwen4.md](research/models_vision_qwen4.md) |
| 28 | Specialization constant dönüşümleri: RX 6700 XT'de A/B (2026-12-09) [D] | [vulkan_rdna2.md](research/vulkan_rdna2.md) |
| 29 | Kodlama için yerel model seçimi (RX 6700 XT, 2026-12-09) | [models_vision_qwen4.md](research/models_vision_qwen4.md) |
| 30 | Sunucu decode'u CLI'dan %26 yavaştı: logit okuma (2026-12-10) [D] | [benchmarks_and_methodology.md](research/benchmarks_and_methodology.md) |
| 31 | HumanEval+ (EvalPlus) ile Inkling 2 Mini (2026-12-10) [D] | [inkling2.md](research/inkling2.md) |
| 32 | Inkling 2 Mini için daha iyi quant: adaylar ve tür desteği (2026-12-10) [D] | [inkling2.md](research/inkling2.md) |
| 33 | Toplu benchmark yenilemesi: odana ve llama.cpp, dört model (2026-12-10) [D] | [benchmarks_and_methodology.md](research/benchmarks_and_methodology.md) |
| 34 | Inkling 2 Mini önerilen örnekleme ayarları (2026-12-11) [U] | [inkling2.md](research/inkling2.md) |
| 35 | Inkling 2 Mini tokenizer kök nedeni: `tokenizer.ggml.pre = "inkling2"` ve `ignore_merges` (2026-12-11) [D] | [inkling2.md](research/inkling2.md) |
| 36 | Qwen4-35B-A3B UD-IQ2_XXS: `--fast` KL, hız ve uzun bağlam (2026-12-17) [D] | [models_vision_qwen4.md](research/models_vision_qwen4.md) |
| 37 | Model başına elle optimizasyon: genel bir optimizasyon sorunu olarak literatür (2026-12-19) | [benchmarks_and_methodology.md](research/benchmarks_and_methodology.md) |
| 38 | Loyal "Pack of Pups": Qwen4-35B-A3B'nin üçlü (ternary) sürümü (2026-12-19) | [models_vision_qwen4.md](research/models_vision_qwen4.md) |
| 39 | Raspberry Pi 5 (BCM2712, ARM64 Cortex-A76): profilleme, CPU `--fast` arka ucu ve uzun bağlam (2026-12-19) [D] | [rpi5.md](research/rpi5.md) |
| 40 | Pi 5 (Cortex-A76) için uç nokta ARM64 optimizasyon araştırması (2026-12-19) | [rpi5.md](research/rpi5.md) |
| 41 | Od Ana Pi 5 zarfına göre güncel model araştırması ve Loyal AI Pack of Pups analizi (2026-12-19) | [rpi5.md](research/rpi5.md) |
| 42 | Uygulanan optimizasyonlar (Faz 1–4): `pp532` ve uzun bağlamda `llama.cpp`'yi geçme (2026-12-19) [D] | [rpi5.md](research/rpi5.md) |
| 44 | Pi 5: karo GEMM, bloklu ortak dikkat, spekülatif çözüm ve Bonsai 2 biçimi (2026-12-24) [D] | [rpi5.md](research/rpi5.md) |
| 43 | Yüksek düşünme bağlamı doldurmasın: literatür ve odana planı (2026-12-22) | [reasoning_context.md](research/reasoning_context.md) |
| 45 | NVIDIA modelleri: Dory2.0-4B, Cascade-3-30B-A3B, Halos-Safety-Reasoner (2026-12-27) | [models_nvidia_20261227.md](research/models_nvidia_20261227.md) |
