# Araştırma bulguları (2026-12-04)

Bu doküman motorun tasarım kararlarının dayandığı dış bilgiyi kaynaklarıyla toplar. **[D]** = kaynağında doğrulandı,
**[U]** = yalnızca yazarın kendi iddiası ya da doğrulanamadı. Yeni bulgu eklerken aynı işaretleri kullanın.

## 1. Tarayıcıda GPU: kim ne zaman çalışıyor

| Bulgu | İşaret | Kaynak |
|---|---|---|
| Chrome, Linux + NVIDIA'da WebGPU'yu "modern NVIDIA drivers (2024-05) on Wayland" için açtı (Chrome 147-148). X11 anılmıyor | [D] | https://developer.chrome.com/blog/new-in-webgpu-147-148 |
| `shader-f16` Linux'ta "recent NVIDIA GPU drivers" için Chrome 155-156'da geldi; sürücü sürümü yazılmamış | [D] | https://developer.chrome.com/blog/new-in-webgpu-155-156 |
| Dawn, NVIDIA Vulkan'da f16'yı eski sürücü hataları yüzünden kapatıyordu; `vulkan_enable_f16_on_nvidia` anahtarı bunu aşar | [D] | https://issues.chromium.org/issues/338730587 |
| Windows'ta Chrome, dizüstülerde WebGPU için de tümleşik kartı seçiyor; `powerPreference` güvenilir değil. Çözüm: Windows Grafik ayarlarında Chrome → Yüksek performans | [D] | https://developer.chrome.com/docs/web-platform/webgpu/troubleshooting-tips |
| D3D12'de f16 için SM 6.2 + `Native16BitShaderOpsSupported` gerekli (öneri metni); GTX 10xx'te yok | [U] | https://github.com/gpuweb/gpuweb/issues/2512 |
| Firefox'ta WebGPU Linux'ta yalnız Nightly'de varsayılan açık | [D] | https://github.com/gpuweb/gpuweb/wiki/Implementation-Status |
| WebGPU açık Chrome oturumlarının yaklaşık %93-95'inde `shader-f16` var | [D] (örneklem küçük) | https://webgpu.report/features/shader-f16 |
| WSL2'de gerçek GPU: Playwright Chromium 153 **pencereli** (`headless=False`), `--use-angle=gl --ignore-gpu-blocklist`, ortam `GALLIUM_DRIVER=d3d12 DISPLAY=:0 WAYLAND_DISPLAY=wayland-0 XDG_RUNTIME_DIR=/mnt/wslg/runtime-dir LD_LIBRARY_PATH=/usr/lib/wsl/lib` → WebGL2 `ANGLE (Microsoft Corporation, D3D12 (AMD Radeon RX 6700 XT), OpenGL 4.6)`. Headless kabuk ve `--use-angle=vulkan` yalnız SwiftShader/llvmpipe veriyor | [D] (bizim denememiz, 2026-12-05) | — |
| GPU'suz Chromium 153 (Playwright, `--disable-gpu --use-angle=swiftshader --enable-unsafe-swiftshader`, `file://`): WebGPU adaptörü `null`; WebGL2 SwiftShader (Vulkan), `EXT_color_buffer_float` var, `MAX_TEXTURE_SIZE` 8192; Blob çalışanı açılıyor; `crossOriginIsolated` false. `--enable-unsafe-webgpu --use-webgpu-adapter=swiftshader` eklenince WebGPU yazılım adaptörü (`architecture: swiftshader`, `isFallbackAdapter`, `shader-f16` yok) ve aygıt geliyor | [D] (bizim denememiz, 2026-12-04) | — |

## 2. Tarayıcı motorları

| Motor | WebGPU şart mı | `shader-f16` şart mı | `file://`'da çok iş parçacığı | Qwen3.5 | Not |
|---|---|---|---|---|---|
| wllama (llama.cpp WASM) | hayır (CPU'ya düşer) | GPU için evet | hayır (COOP/COEP gerekir) | evet (llama.cpp) | Bugün en yaygın tarayıcı içi seçenek |
| ggml-webgpu (llama.cpp) | - | **evet, f32 yolu yok** | - | - | #23844, PR #23879 yalnız çökmeyi önler [D] |
| WebLLM (MLC) | evet | `q4f32_1` modellerinde hayır | CPU yolu yok | evet, MLC biçiminde | Ağırlıklar MLC'ye derlenmeli; `file://` [U] |
| Transformers.js / ONNX Runtime Web | hayır (WASM varsayılan) | [U] | hayır (`crossOriginIsolated` gerekir) | topluluk ONNX'leri [U] | |
| ONNX Runtime Web WebGL | - | - | - | - | Durumu [U], LLM için kullanılan yok |
| picoLLM | [U] | [U] | [U] | yok | İnternetten erişim anahtarı doğrulaması ister |
| LiteRT-LM (MediaPipe'ın devamı) | evet | [U] | [U] | yok (Gemma 4) | |
| LlamaWeb (llama.cpp WebGPU) | evet | | | | Çözümleme WebLLM'den %54 hızlı, prompt %21-51 yavaş (yazarların makalesi) |

Kaynaklar: https://github.com/ngxson/wllama, https://github.com/ggml-org/llama.cpp/issues/23844,
https://github.com/ggml-org/llama.cpp/pull/23879, https://webllm.mlc.ai/models,
https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html,
https://huggingface.co/docs/transformers.js/guides/dtypes, https://github.com/Picovoice/picollm.

**Sonuç:** WebGPU'suz ya da f16'sız makinede GPU kullanan bir tarayıcı motoru yok. `file://`'da CPU'yu çok çekirdekli
kullanan bir motor da yok. Motorun tarayıcı tarafındaki iki arka ucunun (WebGL2, çok çalışanlı CPU) gerekçesi bu.

## 3. Model mimarileri

Ayrıntılar `ARCHITECTURE.md` bölüm 2'de. Kaynaklar:
- Qwen3.5-4B: https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/config.json,
  https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35.cpp [D]
- Gemma 4: https://huggingface.co/google/gemma-4-E4B/raw/main/config.json, `-E2B`, `-12B-it`,
  https://github.com/ggml-org/llama.cpp/blob/master/src/models/gemma4.cpp [D]. MatFormer bilgisi bulunamadı [U].
- Inkling 2 Mini: https://huggingface.co/thinkingmachines/Inkling-2-Mini,
  https://github.com/ggml-org/llama.cpp/blob/master/src/models/inkling2-loop.cpp [D]. Yönlendirici türü,
  `attn_res`, `qk_l2_clip`, `log_scaling` [U] (`inkling2.cpp` okunmadı). Unsloth dosyası "UD-IQ2_XXS" bir karışım,
  düz IQ2_XXS değil.
- Ternary Bonsai 2.5 27B: https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF [D]: `qwen35`, 64 blok,
  Hadamard tabanında üçlü ağırlık, `Q2_0` stok llama.cpp'de b11556'dan beri. Gizli boyut ve sözlük [U].
- `Q2_0` ve `IQ2_XXS` blok tanımları: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h [D].
  `IQ2_XXS`'in işaret ve ızgara bitlerinin yerleşimi `ggml-quants.c`'de, okunmadı [U].

Açık doğrulama: Gated DeltaNet'te q'nun `1/√128` ile ölçeklenmesi (`src/models/delta-net-base.cpp`, okunmadı).

## 4. Yerel sunucu (llama-server) bulguları

| Bulgu | İşaret | Kaynak |
|---|---|---|
| `--ctx-checkpoints` varsayılan 32, `--checkpoint-min-step` (`-cms`) varsayılan **8192** token, `--cache-ram` varsayılan 8192 MiB | [D] | https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md |
| Hibrit modellerde her tur bütün prompt yeniden işleniyor: 12k token ≈ 11 s; denetim noktası düzeltmesiyle yalnız 31 yeni token 115 ms | [D] (sorun kaydı) | https://github.com/ggml-org/llama.cpp/issues/22384 |
| llama.cpp #24086: DeltaNet işlemi başlangıç durumu ve anlık görüntü sayısı alıyor (b12676) | [D] | https://newreleases.io/project/github/ggml-org/llama.cpp/release/b12676 |
| Parçalı (chunked) DeltaNet prompt yolu PP-512'de 165 → 220 (+%30); özel Vulkan gölgelendirici taslağı küçük iGPU'da daha yavaş | [D] | https://github.com/ggml-org/llama.cpp/pull/20377, https://github.com/ggml-org/llama.cpp/pull/20340 |
| SWA modellerinde denetim noktası döngüsü hatası var | [U] | araştırma ajanı raporu |
| RX 6700 XT Vulkan, Llama 2 7B Q4_0: pp512 1247 → 1305, tg128 84 → 88 (FA ile) | [D] (eski, farklı model) | https://github.com/ggml-org/llama.cpp/discussions/10879 |
| RDNA2'de cooperative matrix yok; Vulkan'da int8 dot product varlığı | [U] | https://github.com/ggml-org/llama.cpp/pull/12135 |
| Spekülatif çözümleme kapalı tutulur: sıcaklık 0'da bile metni değiştirdi (T2) | [D] (bizim ölçümümüz) | yerel bench ölçümü |

## 5. "Bizim motor daha hızlı" iddiaları

Çoğu [U]. Ayrıntılı tablo:

| Motor | İddia | Donanım / model | İşaret | Teknik | Bize uyar mı |
|---|---|---|---|---|---|
| PrismML (Bonsai) | tg 150'ye karşı 109; MTP ile 194 → 296 | H200, `-np 1`, yalnız tg | [U] | Kendi paketleme, Hadamard ağırlığa gömülü, MTP | MTP evet; biçimler çatallarına bağlı; MTP prompt'u %9-23 yavaşlatıyor |
| ZINC (Zig, Vulkan) | prompt %105-208, tg %101-151 | RDNA4 (R9700) | [U]; aynı yazar RX 9070 XT'de Qwen3.5-9B prompt'unda 219'a karşı 973 (llama.cpp lehine) bildiriyor | Sabit çözümleme grafiği, birleştirilmiş işlemler, daha az dispatch | Vulkan'da evet; RDNA2'de gösterilmedi |
| ik_llama.cpp | CPU prompt'ta daha iyi | CPU | karışık (bir kullanıcıda 8 kat yavaş, birinde %6 hızlı) | IQK nicemleme, yeniden paketleme | yalnız CPU |
| ExLlamaV3 | prompt 2,5 kat, tg %15-21 yavaş | RTX 5090 | [U] | EXL3, tensör çekirdekleri | hayır (CUDA, GGUF yok) |
| llamafile / tinyBLAS | prompt %30-500 | CPU, 2024 | çekirdekleri llama.cpp'ye girdi | Yazmaç bloklu matmul | WASM SIMD'de fikir olarak |
| PowerInfer | 11,7 kat | RTX 4090, 2023 | [U], ReLU modelleri | Sıcak/soğuk nöron | hayır (SwiGLU) |
| Hazy "No Bubbles" / MPK | 1,5-2,5 kat (vLLM/SGLang'e karşı) | H100/B200, yalnız tg | kısmen / hakemli | Megaçekirdek | hayır (Vulkan/WebGPU çalışma grupları arası senkron vermiyor); "daha az başlatma" fikri evet |
| mistral.rs | Gemma 4 E4B prompt 27,7k'ya karşı 12k | B200, farklı nicemleme | [U] | Önek önbelleği varsayılan | fikir |
| uzu | 92'ye karşı 22 | Apple M5, Qwen3.5-9B | [U], kazancın çoğu spekülatif | | fikir |
| bitnet.cpp / T-MAC | 1,4-6,5 kat | CPU, fp16 ile karşılaştırma | [U] | Arama tablolu üçlü çekirdek | Bonsai için WASM CPU'da |

Kaynak listesi araştırma ajanının raporundan: https://zolotukhin.ai/blog/2026-07-01-amd-rdna-zinc-faster-than-llama-cpp-measured-sweep/,
https://docs.prismml.com/models/bonsai-2-5-27b, https://arxiv.org/abs/2412.06464 (Gated DeltaNet),
https://arxiv.org/abs/2512.22219, https://arxiv.org/pdf/2611.26020,
https://discuss.vllm.ai/t/rfc-pr-stack-application-directed-prefix-checkpoints-for-hybrid-gdn-mamba-up-to-7-6x-speedup-on-l40s/2949.md,
https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/,
https://llmrequirements.com/news/2026-05-17-llama-cpp-mtp-merged.

**Şüphecilik kuralları** (iddiaları okurken):
- Başlık rakamlarının çoğu toplu iş 1 çözümleme (tg). Bizim iş yükümüz çoğunlukla prompt işleme.
- Bazı karşılaştırmalar yanlış ayarlı ya da eski llama.cpp'ye karşı yapılmış (CPU'ya taşınmış katmanlar, fp16,
  farklı nicemleme).
- `llama-bench` ile sunucu farklı davranabilir. Uçtan uca ve ısınmış ölçüm yapın; hibrit modellerde ilk istek yavaştır.

## 6. Bize en çok kazandıracak teknikler (sıralı)

1. **Uygulamanın seçtiği yerlerde önek anlık görüntüsü** (sistem metni + araç şemaları sonu, her tur sonu; KV + DeltaNet
   durumu). Sabit ızgara yetmez. Beklenen: N. turda 10-100 kat. Her hedefte, WASM dahil, çalışır.
   → `ARCHITECTURE.md` bölüm 6, H1/H4.
2. **Parçalı Gated DeltaNet prompt işleme** (WY/UT biçimi, yaklaşık 64 tokenlik parçalar): taramayı matris çarpımına
   çevirir. → bölüm 5.2, H2.
3. **Daha az dispatch:** işlemleri birleştirme, önceden kaydedilmiş komut tamponları. Dispatch başına maliyet WebGPU/Vulkan'da
   24-36 µs. WebGL2'de çizim maliyeti ölçüm sayfasında ölçülecek.
4. **Tensör çekirdeksiz donanıma göre prompt matmul'ü:** int8 dot (DP4A + Q8_1 etkinleştirme), alt grup (subgroup)
   işlemleri. RDNA2'de int8 dot desteği [U].
5. **MTP / spekülatif çözümleme:** cevaplar kısa olduğu için kazanç az, prompt'u yavaşlatıyor. T2
   kuralı gereği metni değiştirmediği kanıtlanmadan kullanılmaz.

## 7. Aygıtta yaşayan arka uç için literatür taraması (2026-12-05)

Ucuz bir ajanın (Haiku) taraması. [D]/[U] işaretleri ajanındır; ben kaynakları ayrıca açmadım. Karar vermeden önce
kritik olanlar birincil kaynaktan doğrulanmalı.

| Bulgu | İşaret | Kaynak |
|---|---|---|
| WebGL2'de LLM matvec hızı ölçen birincil kaynak bulunamadı; TF.js ve ORT-Web WebGL LLM çözümlemesi yapmıyor | — | (bulunamadı) |
| WebGL2'de eşzamansız geri okuma: `readPixels` → `PIXEL_PACK_BUFFER`, `fenceSync`, sonra `getBufferSubData`; tampon halkasıyla boru hattı | [U] | https://www.khronos.org/webgl/public-mailing-list/public_webgl/1701/msg00039.php |
| Batch 1'de baskın maliyet dispatch sayısı: Chrome'da sıralı dispatch 23-67 µs, Firefox'ta ~1 ms. Birleştirme (RMSNorm 6→1, gate/up/SiLU 3→1) Qwen2.5-0.5B'de 876→564 dispatch, 13,5→20,6 tok/s (Dawn, RTX 5090); Chrome Vulkan'da RMSNorm birleştirme yalnız 1,06 kat | [D] | https://arxiv.org/html/2604.02344v1 |
| LlamaWeb: f32 biriktirme (f16 biriktirme Apple'da Qwen2.5'i bozdu); q8_0 çözümlemede f16'dan %20-53 hızlı; WebLLM'den %54 hızlı çözümleme, ama prompt işleme WebLLM'in %49'u | [D] | https://arxiv.org/abs/2605.20706 |
| WebGPU paketli int8 nokta çarpım (`dot4I8Packed`): 8 bit matvec f16'dan 1,6-2,8 kat hızlı (Chrome'un kendi ölçümü) | [D] | https://developer.chrome.com/blog/io24-webassembly-webgpu-2 |
| Prompt-lookup decoding (prompttan n-gram taslak, taslak model yok): bağlamı kopyalayan çıktıda 1,5-2 kat; kodlama ajanları için uygun | [D] | https://github.com/apoorvumang/prompt-lookup-decoding |
| Flash-Decoding (KV'yi parçalara bölüp log-sum-exp ile birleştirme): uzun bağlamda dikkatte 8 kata kadar | [D] | https://crfm.stanford.edu/2023/10/12/flashdecoding.html |
| Megakernel: H100'de batch 1'de 1,5-2,5 kat; karşı çalışma farkın sıralama düzeltmesiyle %5,7'ye indiğini söylüyor. WebGPU/WebGL2'de ızgara bariyeri yok, uygulanamaz | [D] | https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles ; https://arxiv.org/pdf/2611.00495 |
| Spekülatif doğrulama toplu ileri geçişle yapılır; toplu yol batch-1 ile bit düzeyinde aynı değil (T2 riski, bölüm 4) | [U] | ajanın çıkarımı |

## 8. CPU+GPU hibrit çıkarım taraması (2026-12-05)

Ucuz bir ajanın (Haiku) taraması; ajan çoğunlukla özetleri okudu, sayılar yazarların beyanı. [D]/[U] işaretleri ajanındır.

| Bulgu | İşaret | Kaynak |
|---|---|---|
| Katman/uzman bölme (llama.cpp `-ot`, Fiddler, KTransformers) VRAM'e sığmayan MoE için; 1,7-4B yoğun modelde kazanç beklenmez | [D] | https://arxiv.org/abs/2402.07033 |
| PowerInfer sıcak/soğuk nöron ayrımı ReLU seyrekliğine dayanır; SwiGLU'da seyreklik zayıf: bizim için tuzak | [D] | https://arxiv.org/abs/2406.06282 |
| Birleşik bellekte (Snapdragon 8 Gen 3) tensör düzeyinde CPU+GPU bölme katman düzeyinden ~%40 iyi; tek işlemci SoC bant genişliğini doyurmuyor (ikisi birlikte 68 GB/s'nin ~60'ı); bölme prompt ve çözümleme için farklı | [D] | https://arxiv.org/pdf/2501.14794v2 |
| Apple M4'te CPU-GPU birlikte koşmak çözümlemeyi veri yolu çekişmesiyle yavaşlatıyor | [U] | https://arxiv.org/pdf/2610.03394 |
| Tokenler arası boru hattı (N+1. adımı N'nin geri okumasından önce kuyruğa koymak): WebLLM'de 19,1 → 11,0 ms/token (Qwen2.5-0.5B) | [U] | https://arxiv.org/pdf/2610.39761 |
| CPU'da taslak + GPU'da doğrulama (DuoDecoding); batch 1 analizi yok. Toplu doğrulama batch-1 ile bit düzeyinde aynı değil (T2) | [D] | https://arxiv.org/html/2503.00784v1 |
| Dikkat/KV'yi CPU'ya taşımak (NEO, InfiniGen) büyük toplu sunucu ya da VRAM'e sığmayan KV için; batch 1'de değil | [D] | https://arxiv.org/abs/2411.01142 |
| Pi 5 V3D için llama.cpp tok/s ölçümü bulunamadı; Pi 4'te GPU'nun CPU'dan yavaş olduğu bildirilmiş | [U] | (birincil kaynak yok) |

**Bizim için sonuç (2026-12-05):** Bugünkü hedeflerde (yoğun 1,7-4B model, ayrık GPU'ya sığıyor) hibrit çözümleme
kazandırmaz. Kazanç olası yerler: önek KV anlık görüntülerinin ana bellekte tutulması (bölüm 6), prompt-lookup
taslağı CPU'da (GPU ile çakışır), Pi 5'te ölçülmüş prompt bölmesi. Arayüz etkisi: `Backend` arayüzü bir "bileşik
arka uç" ile (işlemi tensörün bulunduğu aygıta yönlendiren) genişletilebilir, grafik değişmez; bu yüzden aygıt
etiketi, eşzamansız gönderim ve KV anlık görüntüsü işlemi gerektiğinde eklenir (ARCHITECTURE 4.5).

## 9. Sahibinin paylaştığı üç iddia (2026-12-05)

Ucuz bir ajanın (Haiku) incelemesi; bazı sayfalar özetleyici üzerinden okundu. [D]/[U] işaretleri ajanındır.

| Bulgu | İşaret | Kaynak |
|---|---|---|
| llm.asm gerçek: Qwen3-0.6B Q8_0, çıplak donanım çekirdeği, 2 MiB büyük sayfalar, 32 konumluk sayfalı KV. `FAST_Q8=1`: etkinleştirme matmul başına bir kez int8'e (32'lik blok, max/127 ölçek), sonra int8×int8 (`vpmaddubsw`/`vpmaddwd`) | [D] | https://github.com/alesha-pro/llm.asm/tree/main/02-baremetal-os |
| llm.asm'in paylaşılan başlık sayıları (+31-54%, 24 KB, +%10 büyük sayfa, PyTorch eşleşmesi) depoda yok. Depodaki tablo: EPYC 7642'de llama.cpp Q8_0'a göre +%18-36; llama.cpp sürümü ve bayrakları yazmıyor; SMP ölçümleri QEMU/KVM altında | [D] | aynı depo, kök README |
| llama.cpp #32768 (Inkling 2 Mini döngü KV paylaşımı) açık, bakımcı yanıtı yok; yama satır sayısı ve PPL/NIAH sonuçları yok. Yapılandırma: 24 katman, 6-17 arası 3 geçiş, global katmanlar 5/11/17/23 | [D] | https://github.com/ggml-org/llama.cpp/issues/32768 |
| vLLM'de `loop_share_cache` var ama yalnız varloop araştırma checkpoint'inde; vLLM bunu Inkling 2 Mini gibi sabit döngülü checkpoint'lerde reddediyor. vLLM ölçümünde kapasite kazancı ~%11 (geçiş başına durum önbellekleri kalıyor) | [D] | vLLM blogu (2026-11-20, ajan) |
| Döngü KV paylaşımında, parçalı prompt işlemede aynı parçadaki tokenler çözümlemeden farklı bir geçişe bakabilir: yalnız bellek değil doğruluk riski | [D] | #32768 |
| openset-llm gerçek: llama.cpp üstüne üçlü (ternary) çekirdek yaması (AVX-512, AVX2/VNNI), MTP spekülatif başlık, KV sıkıştırma. Manşetteki 19,67 tok/s spekülatif; spekülatifsiz rakiplerle kıyaslanıyor. Adil oran: 10,01 / 4,58 = 2,2 kat (ik_llama.cpp), 3,2 kat (PrismML) | [D] | https://github.com/opensetlabs/openset-llm |
| openset-llm modeli Bonsai 2 27B (Qwen3.8 tabanı), bizim Bonsai 2.5 (`qwen35`, FWHT, Q2_0) değil; rakiplerin iş parçacığı sayısı ve prompt uzunluğu yayımlanmamış; spekülatif çıktının açgözlüyle aynı olduğu gösterilmemiş | [D]/[U] | aynı depo |

*Mimari ve performans kararları (büyük sayfalar, `Q8_1`/DP4A, spekülatif çözümleme ve determinizm ayrımı) `ARCHITECTURE.md` bölüm 1.2, 5.3 ve 8'de tanımlıdır.*

## 10. Resizable BAR (ReBAR) / AMD Smart Access Memory (SAM) (2026-12-05)

BIOS'tan açılan ReBAR/SAM, CPU'nun PCIe üzerinden GPU VRAM'ine erişim penceresini klasik **256 MiB** sınırından
**tüm VRAM'e** genişletir.

| Bulgu | İşaret | Kaynak |
|---|---|---|
| Tarayıcıda (WebGL2/WebGPU) doğrudan VRAM eşleme API'si yoktur; uygulama ReBAR'ı seçemez, yalnızca sürücünün doku yükleme yolundan dolaylı yararlanır | [D] | https://registry.khronos.org/webgl/specs/latest/2.0/ ve https://www.w3.org/TR/webgpu/ |
| Yerel Vulkan'da ReBAR açıkken `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT \| HOST_VISIBLE_BIT \| HOST_COHERENT_BIT` yığını tüm VRAM'i kapsar; kapalıyken yalnız 256 MiB'tir | [D] | https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/ggml-vulkan.cpp |
| Model tamamen VRAM'e sığdığında (ör. Qwen3-1.7B → RX 6700 XT 12 GB) çözümleme ve prompt hızı GPU'nun kendi GDDR6 bant genişliğine (~384 GB/s) bağlıdır; ReBAR yalnız yükleme/aktarım (PCIe) yolunu hızlandırır | [D] | Yerel ölçüm (RX 6700 XT: 1,03 GiB yükleme 0,77 s, staging yok) |
| VRAM'e sığmayan MoE/hibrit yüklerde uzman kopyalamada staging baypası ile hızlanma bildirilmiştir | [U] | llama.cpp Vulkan SAM/ReBAR PR tartışmaları |

**Bizim için:**
- Bugünkü **WebGL2** arka ucu ReBAR'ı doğrudan kullanamaz (tarayıcı API'si buna izin vermez).
- **Yerel Vulkan Compute** arka ucunu yazarken ReBAR'dan doğrudan yararlanacağız: yığın boyutu ≥ VRAM ise `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` bellek seçilerek (1) ara staging tamponu olmadan anlık model yükleme, (2) tek token gömme/çıktı için sıfır kopyalı CPU↔VRAM erişimi, (3) önek KV + DeltaNet anlık görüntülerinin (bölüm 6) ve ileride Bonsai 27B / MoE gibi VRAM'i zorlayan modellerin hızlı aktarımı sağlanır. ReBAR kapalı sistemlerde ise (yığın ≤ 256 MiB) güvenli şekilde saf `DEVICE_LOCAL` + staging yoluna düşülür.

## 11. Standart LLM çıkarım benchmark yöntemi (2026-12-05)

| İlke | Standart (`llama-bench` / MLPerf) | Önceki hatamız |
|---|---|---|
| Temel testler | `pp512` (512 token prefill) ve `tg128` (128 token decode), bağlam derinliği `d=0` ve `d=1024+` [D] | Yalnız 5 token prompt + 64 token tek koşu |
| Isınma ve tekrar | Ölçümsüz ısınma + `r = 5` tekrar → `ortalama ± std sapma` (t/s) [D] | Isınmasız tek koşu |
| G/Ç izolasyonu | Zamanlama döngüsünde tokenizer / `stdout` / `fflush` yok [D] | Her tokende `fputs` + `fflush` zamanlamaya dahildi |
| Gecikme dağılımı | TTFT, TPOT ve tokenlar arası gecikme (ITL) p50 / p95 / p99 [D] | Yalnız ortalama tok/s |
| Rakip kıyaslaması | Aynı GGUF, aynı GPU, aynı `-fa 1` / `pp512` / `tg128` ile `llama-bench.exe` (`b12628` Vulkan) karşısında ölçüm | Rakipsiz tek başına ölçüm |

Kaynaklar: `llama.cpp/tools/llama-bench` (https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench) [D].

### 11.1 İlk başa baş ölçüm: `odana_vk` vs `llama-bench` (`b12628`, Windows Vulkan, RX 6700 XT)

Aynı dosya (`Qwen3-1.7B-Q4_K_M.gguf`, 1,03 GiB, `E:\odana_tmp\qwen3.gguf`), aynı GPU (`AMD Radeon RX 6700 XT`, `rebar: 1`, `fp16: 1`, `warp size: 32`, `shared memory: 32768`, `int dot: 1`, `matrix cores: none`), `r = 5` tekrar:

| Test | `odana_vk --bench` | `llama-bench` (`-fa 1`) | Fark | Ana darboğaz (`odana_vk`) |
|---|---:|---:|---:|---|
| `pp512 @ d0` | **391,33 ± 0,79 t/s** | **2767,18 ± 10,61 t/s** | **7,1× yavaş** | 1 token/WG matmul (ağırlık 64× tekrar okunuyor); döşemeli `mul_mm` GEMM yok |
| `tg128 @ d0` | **168,42 ± 1,57 t/s** (ITL p50/p95/p99: 5,92/7,01/7,21 ms) | **234,35 ± 0,94 t/s** | **1,39× yavaş** | `wave32` GPU'da `local_size_x=64` + `barrier()`/LDS; `fp16` KV ve DP4A (`Q8_1` + `int dot`) yok |
| `tg128 @ d1024` | **40,13 ± 0,02 t/s** | **217,06 ± 0,77 t/s** | **5,4× yavaş** | `attention.comp` yalnız 16 WG (1/kafa) açıyor, `j=0..1024+t` seri tarıyor; Flash-Decoding (split-KV) yok |
| `pp512 @ d1024` | — | **753,08 ± 0,63 t/s** | — | — |
| Model yükleme | **0,96 s** (ReBAR sıfır-staging) | — | — | — |

### 11.2 Optimizasyon turu sonrası başa baş ölçüm (RX 6700 XT — Qwen3-1.7B Q4_K_M, `r = 5`)

Aynı dosya (`E:\odana_tmp\qwen3.gguf`), aynı GPU (`RX 6700 XT`, ReBAR/SAM aktif). Varsayılan **`exact`** modu (tam FP32 KV + FP32 aktivasyon/GEMM, T2 determinizmi) ile isteğe bağlı **`--fast`** modu (paketli FP16 KV + DP4A `Q8_1` + 2× FP16 döşemeli GEMM):

| Test | `odana_vk` (`exact`, FP32) | `odana_vk` (`--fast`, FP16/DP4A) | `llama-bench` (`b12628`, `-fa 1`) | `--fast / llama-bench` |
|---|---:|---:|---:|---:|
| **`pp512 @ d0`** | 2041,79 ± 3,73 t/s | **2613,31 ± 7,45 t/s** | 2767,18 ± 10,61 t/s | **%94,4** |
| **`tg128 @ d0`** | 206,00 ± 0,72 t/s *(p50: 4,86 ms)* | **229,86 ± 0,30 t/s** *(p50: 4,36 ms)* | 234,35 ± 0,94 t/s | **%98,1** |
| **`pp512 @ d1024`** | 1440,60 ± 0,63 t/s *(1,91×)* | **1740,22 ± 0,91 t/s** *(2,31×)* | 753,08 ± 0,63 t/s | **%231,1** |
| **`tg128 @ d1024`** | 178,62 ± 0,34 t/s | **197,96 ± 0,49 t/s** | 217,06 ± 0,77 t/s | **%91,2** |
| **Model yükleme** | 0,77 s | 0,76 s | — | — |

### 11.3 Bağımsız doğrulama ve düzeltme: llama.cpp'nin en iyi ayarı `-fa 0` (2026-12-05)

Claude, mevcut kaynaktan ayrı bir klasöre yeniden derlenen `odana_vk.exe` ile aynı dosyayı ve aynı GPU'yu yeniden
ölçtü; `llama-bench` bu kez **`-fa 1` ve `-fa 0`** ile koşuldu (`-p 512 -n 128 -d 0,1024 -r 5 -ngl 99`). `pytest`:
167 test geçti (Vulkan 5/5).

| Test | `odana_vk` `exact` | `odana_vk` `--fast` | `llama-bench` `-fa 1` | `llama-bench` `-fa 0` | En iyiye göre `exact` / `--fast` |
|---|---:|---:|---:|---:|---:|
| `pp512 @ d0` | 2037,78 ± 4,15 | 2602,28 ± 8,22 | 2776,52 ± 9,08 | **3509,03 ± 28,37** | %58 / %74 |
| `tg128 @ d0` | 205,61 ± 0,71 | 226,43 ± 4,85 | **235,82 ± 0,37** | 230,18 ± 1,42 | %87 / %96 |
| `pp512 @ d1024` | 1436,52 ± 3,95 | 1734,78 ± 2,75 | 750,57 ± 1,05 | **2715,13 ± 887,84** | %53 / %64 |
| `tg128 @ d1024` | 178,90 ± 0,91 | 197,84 ± 2,26 | **217,84 ± 0,69** | 180,30 ± 2,30 | %82 / %91 |

[D] (bizim ölçümümüz, `b12628` = `8a97fa98a`, RX 6700 XT, `E:\odana_tmp\qwen3.gguf`)

- `odana_vk` sayıları 11.2 ile %1-2 içinde tekrarlandı.
- **11.2'deki "`pp512 @ d1024`'te 2,31× hızlı" sonucu geçersiz:** yalnız `-fa 1` ile kıyaslanmıştı. RDNA2'de (matris
  çekirdeği yok) llama.cpp'nin Flash Attention'ı prompt işlemeyi yavaşlatıyor; `-fa 0` prompt'ta en hızlı ayarı.
  `pp512 @ d1024 -fa 0` sapması çok yüksek (± 888), kesin değer için tekrar ölçülmeli; yön açık.
- **Doğru tablo:** decode'da yakınız (`--fast` %91-96), prompt işlemede gerideyiz (`--fast` %64-74, `exact` %53-58).
- Kural: rakip her test için **en iyi ayarıyla** ölçülür (en az `-fa 0` ve `-fa 1`; ileride `-ub` ve `-b` taraması).

### 11.4 İlk çekirdek profili (`odana_vk --bench --profile`, RX 6700 XT, `exact`) (2026-12-05)

Araç: ARCHITECTURE 5.3.1'deki çekirdek profili (dispatch başına zaman damgası; çekirdek ve şekil başına TFLOPS, GB/s).
**Uyarı:** damgalar dispatch'lerin üst üste binmesini engelliyor; profilli `pp512` GPU süresi 352 ms, zamanlı koşu
250 ms. Mutlak sayılar ~%40 şişkin, oranlar geçerli. [D] (bizim ölçümümüz)

**Prompt (`pp512 @ d0`)**, çekirdek ve şekil başına:

| Çekirdek, şekil (satır × sütun, n = 512) | Pay | TFLOPS | Not |
|---|---:|---:|---|
| `mul_mm_q4k` 6144 × 2048 (gate, up; 56 çağrı) | %44,9 | 4,56 | En büyük kalem |
| `mul_mm_q4k` 1024 × 2048 (k, v; 42 çağrı) | %13,0 | 1,97 | Küçük matris, GPU dolmuyor |
| `mul_mm_q4k` 2048 × 2048 (q, o) | %11,6 | 5,90 | |
| `mul_mm_q6k` / `q4k` 2048 × 6144 (down) | %17,4 | 5,6-6,2 | |
| `attention` (16 kafa, 512 sorgu) | %6,8 | 1,26 | |
| `mul_mm_q6k` 1024 × 2048 (v, Q6_K katmanlar) | %5,1 | 1,66 | |

llama.cpp `pp512` (`-fa 0`, 3509 t/s) toplamda ~12 TFLOPS eder (FP32 tepe ~13, FP16 ~26). **Sonuç:** (1) GEMM çekirdeği
büyük şekillerde 4,5-6,2 TFLOPS, ~2× iyileşme gerekli; (2) q/k/v ve gate/up ayrı ayrı dispatch ediliyor. 1024 satırlık
k/v 1,6-2 TFLOPS'ta kalıyor; q+k+v'yi tek 4096 satırlık, gate+up'ı tek 12288 satırlık GEMM'de birleştirmek GPU'yu doldurur.

**Prompt, uzun bağlam (`pp512 @ d1024`):** `attention` %27,6 (126 ms, 1,19 TFLOPS); d0'da 24 ms. Sorgu bloğu başına
K/V döşemesini paylaşan (FlashAttention tarzı) prompt dikkati gerekli. −%29'luk düşüşün nedeni bu.

**Decode (`tg128`)**, çekirdek başına bant genişliği:

| Çekirdek, şekil | µs/adım | GB/s |
|---|---:|---:|
| `linear_q6k` lm_head 151936 × 2048 | 733 | **349** (bu GPU'da pratik tavan referansı) |
| `gate_up_q4k` 12288 × 2048 | 1344 | 296 |
| `linear_q6k` / `q4k` 2048 × 6144 (down) | 586 / 404 | 248 / 247 |
| `qkv_q4k` 4096 / 3072 × 2048 | 268 / 243 | 248 / 205 |
| `linear_q4k` 2048 × 2048 (o) | 308 | 216 |
| `linear_q6k` 1024 × 2048 (v, Q6_K katmanlar) | 279 | **87** |
| `attention_reduce` (d1024, 28 çağrı) | 309 | 47 |
| `rms_norm` (57 çağrı) | 128 | dispatch başına ~2,2 µs |

Bütün matvec'ler lm_head'in 349 GB/s'ine çıksa decode ~4,7'den ~3,2 ms'ye iner (+%45). En zayıf halkalar: Q6_K v
projeksiyonu (87 GB/s), `attention_reduce` (d1024'te 309 µs), o projeksiyonu (216 GB/s).

**llama.cpp çekirdek karşılaştırması:** kurulu llama.cpp'de (`E:\local-llm\bin`, `b12628`) `test-backend-ops` yok;
aynı şekillerde çekirdek çekirdek kıyas için edinilmesi (indirme veya derleme) gerekiyor.

### 11.5 Çekirdek çekirdek kıyas: llama.cpp `GGML_VK_PERF_LOGGER` (2026-12-05)

Resmi `b12628` Windows Vulkan paketinde `test-backend-ops` yok (indirildi ve bakıldı:
https://github.com/ggml-org/llama.cpp/releases/tag/b12628 , `llama-b12628-bin-win-vulkan-x64.zip`). Bunun yerine
llama.cpp'nin Vulkan arka ucundaki yerleşik zamanlayıcı kullanıldı: `GGML_VK_PERF_LOGGER=1 llama-bench ...`, işlem ve
şekil başına µs ve GFLOPS basar. Aynı dosya, aynı GPU. [D] (bizim ölçümümüz). Bizim sayılar 11.4'teki profilden;
onların damga yükü bizimkinden düşük olabilir, kaba bir kıyas.

**Prompt (`pp512`, `-fa 0`), aynı şekiller, TFLOPS:**

| Şekil (m × k, n = 512) | llama.cpp | odana `exact` | Oran |
|---|---:|---:|---:|
| q4_K 6144 × 2048 (gate, up) | **13,1** | 4,6 | 2,9× |
| q4_K 1024 × 2048 (k, v) | **9,4** | 2,0 | 4,8× |
| q4_K 2048 × 2048 (q, o) | **9,2-10,9** | 5,9 | 1,6-1,9× |
| q4_K 2048 × 6144 (down) | **11,8** | 6,2 | 1,9× |
| q6_K 2048 × 6144 (down) | **8,0-8,4** | 5,6 | 1,4-1,5× |
| q6_K 1024 × 2048 (v) | **6,1** | 1,7 | 3,7× |
| Dikkat (`-fa 0`: QKᵀ + PV f16 GEMM + softmax) | **~10,5 ms** | 24 ms | 2,3× |

**Sonuç (prompt):** llama.cpp, birleştirme yapmadan 1024 satırlık k/v'de bile 9,4 TFLOPS alıyor. Yani asıl açık
**GEMM çekirdeğinin kendisi**, birleştirme ikincil. Küçük m'de de GPU'yu dolduran döşeme seçimi gerekli.

**Decode (`tg`, `-fa 1`), aynı şekiller, µs/adım (çağrılar toplamı):**

| İşlem | llama.cpp | odana `exact` | Not |
|---|---:|---:|---|
| gate + up (2 × 6144 × 2048) | 1523 (56 çağrı) | **1344** (28 birleşik) | biz iyiyiz |
| lm_head q6_K 151936 × 2048 | **696** | 733 | eşit |
| down q4_K 2048 × 6144 | **388** | 404 | eşit |
| down q6_K 2048 × 6144 | **459** | 586 | biz %28 yavaş |
| v q6_K 1024 × 2048 | **117** | 279 | biz 2,4× yavaş |
| q, k, o (q4_K) | ~904 | ~819 (qkv birleşik + o) | eşit |
| Normlar + RoPE + KV yazımı | 570 | **250** | biz iyiyiz |
| Toplam (damgalı) | 5,09 ms | 4,70 ms | |

**Sonuç (decode):** Çekirdek çekirdek toplamda eşit, hatta öndeyiz. Açık iki yerde: (1) **Q6_K matvec çekirdeği**
(v ve down); (2) **duvar süresi**: bizim duvar süremiz damgalı GPU toplamına eşit (4,83 ≈ 4,70 ms), llama.cpp'nin
duvar süresi (4,24 ms) damgalı toplamından (5,09) kısa. Bu, llama.cpp'nin bağımsız işlemleri üst üste bindirdiğini
düşündürüyor; bizde her dispatch'ten sonra tam bir bariyer var. [U] hipotez, ölçülecek (bariyerleri yalnız gerçek
bağımlılıklara indirmek).

### 11.6 Prompt GEMM'i: ilk denemeler olumsuz; yazmaç/LDS ölçümü (2026-12-05)

`mul_mm_q4k` (64 × 64 döşeme, BK = 32, 128 iş parçacığı, 8 × 4 yazmaç döşemesi) üzerinde üç deneme, hepsi `pp512 @ d0`
`exact`'i **yavaşlattı** (taban 2046 t/s): [D] (bizim ölçümümüz, RX 6700 XT)

| Deneme | `pp512 @ d0` | Gerekçe ve sonuç |
|---|---:|---|
| Paylaşılan belleği `vec4` okumak (k başına 12 skaler → 3 vektör okuma) | 1886 | LDS okuma darboğazı varsayımı yanlış |
| + satır dolgusu (yazma bank çakışmasını kaldırmak) | 1798 | daha da yavaş |
| Yazmaç önyüklemesi (sonraki döşemeyi hesap sırasında yüklemek) | 1539 | yazmaç artışı dolulukla ödendi |

Bunun üzerine sürücü istatistikleri eklendi (`ODANA_VK_PIPELINE_STATS=1`, `VK_KHR_pipeline_executable_properties`;
her pipeline için VGPR, SGPR, LDS, scratch). Mevcut `mul_mm_q4k`: **82 VGPR, 16,9 KB LDS, taşma yok**. RDNA2'de
(SIMD başına 1024 VGPR, CU başına 64 KB LDS) doluluğu LDS sınırlıyor: CU başına ~3 iş grubu. [D] (sürücü
istatistiği; doluluk hesabı bizim çıkarımımız [U]).

**Sonuç:** küçük yamalar yetmiyor; llama.cpp'nin 9-13 TFLOPS'una farklı bir döşeme tasarımıyla ulaşılır (daha büyük
yazmaç döşemesi ve iş grubu başına daha çok çıktı, iş grubu içinde alt-döşeme, şekle göre seçilen döşeme varyantları).
Sıradaki adım: llama.cpp'nin `mul_mm.comp` tasarımını (MIT) ve AMD için seçtiği döşeme ayarlarını incelemek, sonra
kendi çekirdeğimizi ona göre yeniden kurmak; her varyant bu tablo ve VGPR/LDS istatistikleriyle ölçülür.

### 11.7 llama.cpp bu GPU'da prompt GEMM'inde FP16 değil int8 (MMQ) kullanıyor; FP16 taşma sınırı (2026-12-05)

- **Yol seçimi:** `ggml_vk_mul_mat_q_f16`, cihazda `integer_dot_product` varsa ve B (aktivasyon) FP32 ve bitişikse
  B'yi **Q8_1'e nicemler** (`can_quantize_y`) ve `matmul_q4_k_q8_1` / `matmul_q6_k_q8_1` (MMQ, int8 nokta çarpımı)
  pipeline'larını seçer. Q8_1 B ile FP16 biriktirme hiç seçilmez (`ggml_vk_get_mul_mat_mat_f16acc`:
  `src1_type == Q8_1 → false`). Coopmat'sız RDNA2'de (RX 6700 XT) geçerli olan bu MMQ yoludur. [D] (llama.cpp
  `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, https://github.com/ggml-org/llama.cpp, b12628 kaynakları;
  `ggml_vk_mul_mat_b_type`, `ggml_vk_get_mul_mat_mat_f16acc`, `sg_create_mmq(... "matmul_q4_k_q8_1" ...)`)
- **Düzeltme:** 11.5'teki "hızları FP16 biriktirmeden geliyor" çıkarımı bu GPU için yanlıştı. Yeniden yazılacak hızlı
  GEMM, `--fast`'ın zaten kullandığı Q8_1 aktivasyonları ve DP4A ile MMQ tarzı olacak (int32 biriktirme + FP32 ölçek).
- **FP16 taşması:** mevcut `mul_mm_*_f16` karo başına 32 çarpımı FP16'da topluyor. Küçük test modelinin
  (`tests/tiny_qwen3.py`, ölçekler 0,002-0,02) Q6_K ağırlıkları ~80'e çıktığı için `ffn_down` ara toplamları 65504'ü
  aşıyor ve logitler sıfıra düşüyordu. Ölçekler 100 kat küçültülünce (`FP16_SAFE_SCALE_RANGE`) çekirdek CPU'ya
  4,5e-3 göreli hatayla uyuyor; 10 kat küçültmek yetmedi. Gerçek Qwen3-1.7B'de FP16 yol doğru cevap verdi, ama büyük
  aktivasyonlu kanallarda FP16 toplam riski sürüyor; MMQ'ya geçişin bir gerekçesi de bu. [D] (bizim ölçümümüz, Lavapipe)
- **Windows CLI:** Türkçe sorulara verilen anlamsız cevaplar Vulkan'dan değil, argv'nin ANSI kod sayfasıyla gelmesinden
  kaynaklanıyordu (32 yerine 38 token). Exe'ye `activeCodePage=UTF-8` manifesti gömüldü (`native/windows/odana.manifest`).

### 11.8 `--fast` prompt GEMM'i int8 MMQ ile: llama.cpp'yi pp512'de geçti (2026-12-05)

Yeni `mul_mmq_q4k` / `mul_mmq_q6k` (ARCHITECTURE 5.3.2; Q8_1 aktivasyon + DP4A, int32 biriktirme). RX 6700 XT,
Qwen3-1.7B Q4_K_M, `odana_vk --bench --fast` (r = 5), aynı oturumda `llama-bench -fa 0,1 -r 5`. [D] (bizim ölçümümüz)

| Deneme (iş grubu / iş parçacığı döşemesi) | VGPR / scratch | `pp512 @ d0` |
|---|---:|---:|
| Önceki `--fast` (FP16 `mul_mm_*_f16`, 64×64) | 66 / 0 | 2602 |
| MMQ 128×128, iş parçacığı 4×32 | 233 / 704 B | 1492 |
| MMQ 128×64, 4×16 | 230 / 0 | 2445 |
| + iş grubu sırası (token karosu önce) | 230 / 0 | 2494 |
| + satırlar 32 aralıklı (LDS bank çakışması yok) | 230 / 0 | 2569 |
| + wave32 zorunlu (wave64: 2534, sürücü: 2575) | 232 / 0 | 2626 |
| **MMQ 128×32, 4×8** | **107 / 0** | **3752** |
| MMQ 128×16, 4×4 | - | 3608 |
| MMQ 128×32, 8×4 | 172 / 480 B | 2685 |
| llama.cpp `-fa 0` (aynı oturum) | - | 3512 |

- **Ders:** bu GPU'da MMQ yazmaç sınırlı; iş parçacığı başına 32 biriktirici (4×8) 128'den (4×32) 2,5 kat hızlı.
  Şekil başına (profil, 4×8): 2048×2048 ve 2048×6144 Q4_K **13,1-13,3 TOPS** (llama.cpp 9-13), 6144×2048 10,4,
  Q6_K 2048×6144 7,8, 1024×2048 (k/v) 3,2-4,4.
- **Tam tablo:** `pp512` 3752 (llama.cpp 3512, +%7); `pp512 @ d1024` 2180 (llama.cpp 3107, −%30); `tg128` 232
  (değişmedi); kısa prompt (30-32 token) 1108-1154 t/s (FP16 yolu ~555).
- **Sıradaki:** uzun bağlamda açık prompt dikkatinde (`attention_f16` d0'da bile 1,56 TFLOPS); sonra 1024 satırlık
  şekiller (k+v birleştirme veya satır karosu 64) ve Q6_K.

### 11.9 RX 6700 XT'nin ölçülen tavanları; derleyici tuzakları (2026-12-05)

`odana_vk ... --vulkan --fast --roofline` (ARCHITECTURE 5.3.3), koşular arası ±%0,5. [D] (bizim ölçümümüz; üretici
değerleri https://www.amd.com/en/products/graphics/amd-radeon-rx-6700-xt [U])

| Tavan | Ölçülen | Üretici değeri | Not |
|---|---:|---:|---|
| VRAM okuma | **380 GB/s** | 384 GB/s | 512 MB tampon (Infinity Cache'in 5 katı) |
| FP32 FMA | **12,86 TFLOPS** | 13,2 (2,58 GHz) | yük altında ~2,5 GHz |
| FP16 çarpım + FP32 toplam (`v_dot2_f32_f16`) | **25,6 TFLOPS** | - | = 2 × FP32; dikkat çekirdeğinin tavanı |
| FP16 paketli FMA (`v_pk_fma_f16`) | 18,6 ölçülen, **~25,6 gerçek** | 26,4 | derleyici döngüye her turda 3 paketleme komutu ekledi (8/11 × 25,6 = 18,6) |
| int8 dot4 (DP4A) | **51,4 TOPS** | - | = 4 × FP32 işlem |

- **Tuzak 1 (tek tip değerler):** tüm iş parçacıklarında aynı olan zincirleri AMD derleyicisi skaler tuttu, her FMA'nın
  ardına `v_readfirstlane` + `v_mov` koydu (1/3 hız). `b·gid` (b = 0) ile çözüldü.
- **Tuzak 2 (iki skaler işlenen):** `fma(x, pc.a, pc.b)` gibi iki SGPR işlenenli komutlar ~%75 hızda kaldı (FP32 9,73;
  işlenenler vektör yazmacına alınınca 12,86, int8 38,8 → 51,4).
- **Tuzak 3 (DP4A/dot2 toplaması):** `dotPacked4x8EXT(a, b) + acc` → `v_dot4_i32_i8 ..., 0` + ayrı `v_add` (yarı hız).
  `dotPacked4x8AccSatEXT(a, b, acc)` tek komut üretir. FP16'da `fma(w.y, v.y, fma(w.x, v.x, acc))` tek
  `v_dot2_f32_f16 ..., acc` üretir; `acc + (w.x·v.x + w.y·v.y)` ise dot2 + ayrı toplama. Tuzak 3 `mul_mmq_*`'da da
  vardı (döngüde 1024 dot4'e 3277 komut): düzeltince `pp512` 3752 → **3997 t/s**, `pp512 @ d1024` 2180 → 2258.
- **Tuzak 4 (`f16vec2` dizileri):** dizide tutulan `f16vec2` değerler yarılara bölünüp fazladan `v_mov` üretti; adlı
  değişkenler bunu (neredeyse) kaldırdı.

**Tavanın yüzdesi olarak durum** (`--fast`, profil; sahibinin çıtası tavanın %80'i):

| İş | Biz | Tavan | Tavanın % | llama.cpp |
|---|---:|---:|---:|---:|
| GEMM 2048×6144 Q4_K | 14,0 TOPS | 51,4 | %27 | 9-13 |
| GEMM 6144×2048 Q4_K (gate/up) | 11,5 TOPS | 51,4 | %22 | 13,1 |
| GEMM Q6_K 2048×6144 | 8,1 TOPS | 51,4 | %16 | - |
| GEMM 1024×2048 (k/v) | 3,5-4,7 TOPS | 51,4 | %7-9 | 9,4 |
| Prompt dikkati (`attention_f16`) | 1,58 TFLOPS | 25,6 | %6 | - |
| Decode (matvec, okuma) | ~230 GB/s | 380 | ~%60 | - |

Her şey %80 çıtasının çok altında. Sıradaki: prompt dikkati (`v_dot2_f32_f16` ile FlashAttention) ve uzun bağlam.

### 11.10 Uzun bağlam ve FlashAttention (ilk sürüm) (2026-12-05)

- Bağlam üst sınırı arka uca göre (ARCHITECTURE 5.3.4): CPU 4096, Vulkan `--fast` 32768, `exact` 16384; modelin
  `context_length`'i ile sınırlı, `ODANA_MAX_CONTEXT` ile değişir. `odana_vk --bench --depth N`.
- `attention_fa_f16` (FlashAttention-2, `v_dot2_f32_f16`), RX 6700 XT, Qwen3-1.7B, `--fast`: [D] (bizim ölçümümüz)

| Test | Önce (seri dikkat) | FlashAttention | llama.cpp (en iyi) |
|---|---:|---:|---:|
| `pp512 @ d0` | 3997 | **4345** | 3512 |
| `pp512 @ d1024` | 2258 | **3165** | 3107 |

- Çekirdek: d0'da 3,09, d1024'te 2,82 TFLOPS = dot2 tavanının (25,6) %11-12'si. 218 VGPR, 41,5 KB LDS → CU başına
  bir iş grubu (dört dalga); d0'da yalnız 128 iş grubu (8 KV kafası × 16 sorgu karosu). %80 çıtasından çok uzak.
- Doğruluk: seri çekirdeğe karşı fark ≤ 2e-3 (DP4A kapalıyken); DP4A açıkken akış sonrası Q8_1 yuvarlaması küçük
  farkları 3,5e-2'ye kadar büyütüyor (aynı etki MMQ'da da görüldü, 11.8).

**11.10 devam: FlashAttention ayarı** (aynı ölçüm düzeni; `attention_fa_f16` satırı profilden) [D]

| Deneme | VGPR / LDS | d0 TFLOPS | d1024 TFLOPS | `pp512` / `pp512 @ d1024` |
|---|---:|---:|---:|---:|
| 64 satır, kelime kelime K/V yükleme | 218 / 41,5 KB | 3,09 | 2,82 | 4345 / 3165 |
| + `uvec4` K/V yükleme (dalsız, kenetli) | 218 / 41,5 KB | 3,09 | 2,82 | 4340 / 3172 |
| **32 satır** | **96 / 30,2 KB** | **6,38** | **7,02** | **4510 / 3933** |
| 16 satır | 106 / 24,6 KB | 4,35 | 4,53 | 4430 / 3621 |

- Yükleme yolu darboğaz değildi; doluluk öyleydi. 32 satırda döngü komutlarının ~%60'ı `v_dot2` (1024 / ~1700),
  147 `s_waitcnt`: kalan kayıp LDS gecikmesi. Hâlâ tavanın (25,6) %25-27'si; llama.cpp'ye karşı `pp512 @ d1024`
  +%27 (3933 / 3107).
- Not: yineleme betiğinde PowerShell 5.1 `wsl` argümanındaki çift tırnakları bozup Windows derlemesini sessizce
  atlatmıştı; ölçümler exe zaman damgası kontrolüyle tekrarlandı.

### 11.11 Uzun bağlam ölçümü ve decode dikkati (2026-12-05)

Aynı oturumda RX 6700 XT, Qwen3-1.7B Q4_K_M; biz `--fast`, llama.cpp `-fa 0/1` (her testte en iyisi), r = 3-5. [D]

| Test | Biz (önce) | Biz (`attention_dec_f16`) | llama.cpp en iyi |
|---|---:|---:|---:|
| `pp512 @ d8192` | 2075 | 2077 | 1630 (`-fa 0`) |
| `pp512 @ d16384` | 1344 | 1346 | 818 (`-fa 0`) |
| `tg128 @ d1024` | 200 | 205 | 218 (`-fa 1`, 11.3) |
| `tg128 @ d8192` | 111 | **137** | 140 (`-fa 1`) |
| `tg128 @ d16384` | 74 | **100** | 107 (`-fa 1`) |

- Uzun bağlamda prompt'ta öndeyiz (+%27 / +%64; llama.cpp `-fa 1` uzun bağlamda prompt'ta çöküyor: 131 / 67 t/s),
  decode'da geride kalıyorduk. Eski decode dikkati 205 GB/s'deydi (tavanın %54'ü): sorgu kafası başına dalga (GQA'da
  K/V iki kez), anahtar başına seri indirgeme.
- `attention_dec_f16` (ARCHITECTURE 5.3.5): KV kafası başına iş grubu, dört şerit/anahtar, iki tur önden yükleme,
  P·V'de `uvec4` satır okuma. İlk sürümü (şerit başına 4 bayt, önden yüklemesiz) 192 GB/s ile eskisinden yavaştı;
  önden yüklemeyle **347 GB/s (%91)**. Prompt dikkati gibi FP16 `v_dot2` kullanır.
- `attention_reduce`'u bağımsız yüklemeli iki geçişe çevirmek ölçülebilir kazanç vermedi (390 µs/adım, değişmedi; küçük
  çekirdeğin profil süresi bir önceki çekirdeğin kuyruğunu içeriyor olabilir); geri alındı.
- d16384 decode adımı 9,7 ms: dikkat %56, kalan ~4,2 ms ağırlık matvec'leri (271-366 GB/s) ve küçük çekirdekler;
  ağırlıklar tavanda 2,7 ms sürerdi. Kalan açık oradadır (d0'da da `tg128` 230 vs 236).

### 11.12 Qwen3.5-4B Vulkan'da ilk ölçüm: başlangıç çizgisi (2026-12-06)

Sahibinin kuralı (2026-12-06): Qwen3.5-4B kullanacağımız en küçük model; llama.cpp'yi bu modelde geçmeden başka
modele/özelliğe geçilmez. RX 6700 XT, `Qwen3.5-4B-Q4_K_M.gguf` (Unsloth, 2,54 GiB; `E:\odana_tmp\qwen35-4b.gguf`),
aynı oturumda. Biz: `odana_vk --bench`, `exact` (ARCHITECTURE 5.3.6; `--fast` Qwen3.5'i henüz desteklemiyor).
llama.cpp: `llama-bench -p 512 -n 128 -d 0,1024 -fa 0,1 -r 3 -ngl 99`, `b12628`. [D] (bizim ölçümümüz)

| Test | odana `exact` | llama.cpp `-fa 0` | llama.cpp `-fa 1` | Biz / en iyi |
|---|---:|---:|---:|---:|
| `pp512` | 291 | **1414** | 1383 | %21 |
| `tg128` | 79 | 96 | 96 | %82 |
| `pp512 @ d1024` | 284 | **1384** | 934 | %21 |
| `tg128 @ d1024` | 78 | 95 | 94 | %82 |

Doğruluk: gerçek GPU'da "The capital of France is" → "**Paris**." (`exact`). Decode tavanı: ağırlıklar 2,73 GB +
DeltaNet durumu (24 katman × 2 MB oku + yaz ≈ 0,1 GB) / 380 GB/s ≈ 7,4 ms → **~135 t/s**; llama.cpp tavanın %71'i,
sahibinin çıtası (%80) ≈ 108 t/s.

**Profil** (`--profile`; damgalar süreyi şişirir, oranlar geçerli):
- `pp512` (1870 ms): `linear_q5k` matvec olarak token token %49 (8192×2560 `attn_qkv` %34, 2560×4096 `ssm_out`
  %16; 0,8 TFLOPS: Q5_K GEMM yok); `gated_delta_net` %19 (32 iş grubu, GPU boş; 147 GB/s); `mul_mm_q4k` FP32
  döşemeleri 4,6-6,8 TFLOPS (`--fast` MMQ'su 13+ verirdi); dikkat %0,6.
- `tg128` (11,8 ms): `gate_up_q4k` 2,90 ms (294 GB/s), `lm_head` Q6_K 1,51 ms (347), `linear_q5k` 2,12 ms
  (227-257 GB/s), `gated_delta_net` **1,21 ms** (83 GB/s; tavanda ~0,26 ms), Q6_K/Q4_K `down` 2,0 ms (253-270),
  48 minik Q8_0 matvec (α, β) 0,22 ms, 65 `rms_norm` 0,23 ms.

**Plan (sırayla, her adım ölçülür):** (1) `gated_delta_net`: sütunları daha çok iş grubuna böl, durum sütununu
token boyunca yazmaçta tut (prompt ve decode); (2) Q5_K GEMM (önce FP32 döşeme, sonra MMQ); (3) `--fast`'ı Qwen3.5'e
aç (DP4A/MMQ, FP16 KV); (4) α+β tek matvec, normları birleştir; (5) prompt için parçalı DeltaNet (WY/UT).

**İlerleme (aynı ölçüm düzeni, `exact`)** [D]:

| Adım | `pp512` | `tg128` | `pp512 @ d1024` | `tg128 @ d1024` | Not |
|---|---:|---:|---:|---:|---|
| Başlangıç | 291 | 79,0 | 284 | 77,8 | |
| DeltaNet: iş grubu başına 32 sütun, tek dalga, sütun yazmaçta (128 değer) | 338 | 77,4 | 329 | 76,0 | 256 VGPR + 624 B scratch: taştı; decode'da yalnız 128 dalga, kötüleşti |
| DeltaNet: 32 sütun × 4 anahtar dilimi (iş parçacığı başına 32 değer, kısmi toplamlar LDS'de) | 349 | **85,3** | 339 | 83,4 | 108 VGPR, scratch 0; çekirdek decode'da 1208 → **259 µs** (389 GB/s, okuma+yazma tavanında), prompt'ta 351 → 22 ms |
| Q5_K FP32 GEMM döşemesi (`mul_mm_q5k`) | **803** | 85,2 | **757** | 83,5 | Q5_K artık token token matvec değil |
| `--fast` açıldı (Q4_K/Q6_K DP4A + MMQ; Q5_K FP32; KV FP32) | 1280 | 91,4 | 1170 | 89,5 | |
| + Q5_K DP4A matvec + int8 MMQ | **1547** | 93,8 | **1390** | 92,8 | prompt'ta llama.cpp geçildi (+%9,6 / +%0,7) |
| + Q8 norm önbelleği (`rms_norm_q8_1` 105 → ~57 çağrı) | 1550 | 95,3 | 1391 | 92,9 | |
| + `LinearMany` (qkv/z/α/β ve q/k/v arası bariyer yok) | **1563** | **100,6** | **1403** | **99,3** | dört ölçümde de llama.cpp geçildi |
| + Q8_0 matvec bitişik okuma; LinearMany önce iki girdi, tek bariyer | **1615** | **102,3** | **1442** | **100,1** | llama.cpp aynı oturumda 1418 / 96,65 / — / 95,2 |

- Decode tavanı: token başına ~2,83 GB okuma, 366 GB/s ölçülmüş tavanda 7,74 ms → **~129 t/s**; 102,3 = %79.
  [D] (profil × GB/s toplamı)
- **Bariyer başına ~4,7 µs** (24 bariyer kaldırmak 0,11 ms kazandırdı); token başına ~400 bariyer var → kalan farkın
  çoğu. Sıradaki: üreticilerin Q8_1'i doğrudan yazması (gated_rms_norm → ssm_out, sigmoid_gate → attn_out), conv +
  DeltaNet birleştirme.
- Negatif sonuçlar: gate_up döngüsünü 2'li açmak (değişiklik yok), `row`'u `subgroupBroadcastFirst` ile skaler yapmak
  (değişiklik yok), gate_up'ı 32 satır/iş grubu (1024 iş parçacığı) yapıp Q8_1 de yazdırmak (102,3 → 99,4; geri alındı).

Devam (2026-12-07, aynı makine, ARCHITECTURE 5.3.6 "Bariyer bütçesi"):

| Adım | pp512 | tg128 | pp512@d1024 | tg128@d1024 | Not |
|---|---:|---:|---:|---:|---|
| + `gated_rms_norm` Q8_1'i de yazar (ssm_out quantize'sız) | 1636 | 102,9 | 1462 | 101,4 | quantize 4096: 32 → 8 çağrı |
| + `gate_up` Q8_1'i "son biten iş grubu" ile yazar (down quantize'sız) | 1630 | **103,8** | 1462 | **101,6** | ITL p50 9,58 ms |
| + bariyer yalnız compute→compute (transfer bitleri ayrı `TransferBarrier`) | 1599-1633 | 103,8 | 1461 | 101,7 | etkisiz; daha dar olduğu için tutuldu |
| + `sigmoid_gate` Q8_1'i de yazar (attn_out quantize'sız) | **1633** | **103,9** | 1457 | 101,6 | gürültü içinde |

- Sonuç: tg128 103,9 = ölçülmüş tavanın (~129 t/s) **%80,5**'i; llama.cpp'nin (96,65) %7,5 önünde. pp512 1633 (+%15).
- **Negatif: conv epilogu** (qkv Q5_K DP4A matvec'i kanal başına konvolüsyonu da yapar; bir geçiş ve bariyer kalkar):
  103,8 → 103,0 (state/kernel yükleri indirgemeden sonra) ve → 101,7 (yükler başta: +16 VGPR, doluluk düşer). Bellek-bağlı
  matvec'e iş eklemek ~4,7 µs'lik bariyerden pahalı; geri alındı.
- Ölçüm notu: Vulkan `Allocate` belleği sıfırlamıyor (arayüz "zero-filled" diyor); sayaç tamponu `vkCmdFillBuffer` ile
  sıfırlanıyor. Diğer `Allocate` kullanıcıları ilk yazmadan önce okumuyor gibi, ama sözleşme farkı açık.
- **Tek geçişlik okuma tavanı boyuta bağlı** (`--roofline`, `ODANA_VK_ROOF_MB`; RX 6700 XT): 8 MiB **178**, 26 MiB
  **303**, 64 MiB **351**, 512 MiB **380** GB/s. [D] (bu makinede ölçüm) Bizim matvec'ler kendi boyutlarında bunun
  üstünde (gate_up 26,5 MB → 332; ssm_out 7,2 MB → 309; down Q6_K 19,4 MB → 321): çekirdekler pratik tavanda. 129 t/s
  "tavanı" tek büyük okumanın tavanıdır; decode'un sıralı ~300 dispatch'i bu tavana ilke olarak ulaşamaz. Kalan fark
  dispatch başlama/bitme ve bariyer kaybı; aşmak için ağırlıkları ayrı bir hesaplama kuyruğunda Infinity Cache'e
  (96 MB) önceden okumak gibi bambaşka bir düzen gerekir (denenmedi).
- **Negatif: kalıcı ızgara** (gate_up iş grupları satır grupları üzerinde döner, GPU'yu bir kez dolduracak kadar grup):
  160 grup 82, 320 → 96, 640 → 100,4, 1280 → 102,2 t/s; döngülü yapı sınırsızken bile 102,4 (önce 103,8). Geri alındı.
- **Negatif: split-K** (az satırlı Q4_K matvec'lerde satır başına 4 dalga): ≤2560 satır 103,6, ≤4096 101,8, hepsi
  100,2 t/s (kapalı 103,7). Dalga sayısı darboğaz değil; geri alındı.
- **Önyükleme işe yaramaz:** 64 MiB okuma (Infinity Cache'e, 96 MB, sığar) 351, sığmayan 512 MiB 380 GB/s; yani küçük
  dispatch'i önbellek değil başlama/bitme sınırlıyor. Ağırlıkları ayrı kuyrukta önbelleğe almak bunu kaldırmaz. [D]
- **Negatif: residual matvec'te sonraki RMSNorm** (down/ssm_out/attn_out'un son biten iş grubu, `rms_norm_q8_1` ile
  bit-aynı norm + Q8_1 + float yazar; 64 norm geçişi ve bariyeri kalkar): 103,9 → 97,7 t/s. Çekirdek başına +7..+24
  µs (Q6_K down 967 → 1354 µs): 640 iş grubunun tek sayaca atomiği + tek iş grubunun tutarlı yüklerle iki geçişi, ayrı
  geçiş + bariyerden (~8,4 µs) pahalı. Geri alındı.
- **Prompt tavanı:** `--roofline` int8 **51,4 TOPS** (fp32 12,8, fp16 18,6). pp512 = 4,2 G parametre × 2 × 512 ≈ 4,3 TOP;
  1634 t/s'de 13,8 TOPS = tavanın %27'si (llama.cpp 1418: %23). Prompt'ta decode'dan çok daha fazla boşluk var.
- **`mul_mmq_q6k` hizasız yükler:** Q6_K süper bloğu 210 bayt, satırların yarısı kelimeye 2 bayt kayık başlar;
  `LoadU32HalfAligned` her kelimede dallanıp iki yük yapıyordu. 17 (+9) hizalı yük + dalsız seç-kaydır ile: Q6_K down
  GEMM 8,1 TOPS (Q4_K aynı boyutta 16,3), pp512 **1634 → 1718** (+%5,1), pp512@d1024 1460 → 1522 (+%4,2).
- Prompt'ta kalan büyük kalemler (profil, çakışma yüzünden şişik): gate/up Q4_K GEMM ~11,6 TOPS (K = 2560 kısa: down
  16,3), sıralı `gated_delta_net` ~21 ms/pp512 (~%7; parçalı DeltaNet ile paralelleşir), FlashAttention ~11 ms.
- **Negatif (`mul_mmq_q4k`):** adım başına 8 blok (bir süper blok; LDS 17 → 33 KB) pp512 1718 → **967**; sonraki
  adımın global yüklerini yazmaçlarda önceden almak (çift tampon, ~+30 VGPR) 1718 → 1643. MMQ gecikmeye değil iç
  döngüye (LDS + açma + DP4A) bağlı; doluluk yükleri zaten örtüyor. İkisi de geri alındı. Q8_1 bloklarını LDS'te 16
  bayt hizalı tutmak (9 × b32 yerine 2 × b128 + 1) da kazandırmadı (1685 / 1495): bir dalga aynı token'ı okur, B
  okumaları zaten yayın. Geri alındı.
- **Negatif: birleşik gate+up MMQ** (A karosunun 0..63 satırı gate, 64..127 satırı aynı çıkışların up satırları;
  akümülatör sayısı aynı, B karosu bir kez, gate ara tamponu ve `silu_mul` geçişi yok). Testler geçti, ama A/B iki
  turda pp512 1712 / 1698 (eski) vs 1697 / 1711 (birleşik), d1024 1520 / 1518 vs 1508 / 1503: kazanç yok. Geri alındı.
- **Negatif (`gated_delta_net` prompt):** (1) sonraki token'ın q/k'sini ve α/β/v'yi önceden yüklemek: 21,4 → 21,3 ms,
  yük gecikmesi kritik yolda değil; (2) tek dalga/iş grubu, dalga başına 128 state yazmacı, dilimler arası indirgeme ve
  iş grubu bariyeri yok: 21 → **74 ms** (pp512 1478; 128 adımlık sıralı toplama zinciri + yazmaç baskısı). Mevcut
  4 dalgalı düzen (token başına ~1,7 µs) iyi; ikisi de geri alındı.
- **`mul_mmq_q4k` ISA karışımı** (`ODANA_VK_PIPELINE_ISA=mul_mmq_q4k`, iç döngü, 4 blok): 1024 `v_dot4_i32_i8`,
  256 `v_fma_mix_f32`, 126'şar `v_fma_f32` / `v_cvt_f32_i32` / `v_add_f32`, 141 nibble ayırma (`and`/`lshr`), 128
  LDS okuması, 120 `s_waitcnt`. Vektör komutlarının ~%57'si DP4A: bu karonun ALU tavanı ≈ 0,57 × 51,4 ≈ **29 TOPS**.
  Ölçülen: down 16,3 TOPS (bu tavanın ~%56'sı), gate/up 11,6. [D] (bu makinede ISA dökümü)
- **Üst sınır deneyi (yalnız zamanlama, sonuç yanlış):** iç döngüde blok başına float işlemleri (dönüşüm, ölçek FMA'sı,
  min terimi) kaldırılıp yalnız int toplama bırakıldı: pp512 1642 / d1024 1500 (mevcut 1715 / 1521). Float komutlar
  darboğaz değil; aktivasyonları 256'lık bloklarla nicemlemek (Q8_K, blok başına int ölçek) kazandırmaz. MMQ'yu
  sınırlayan LDS / `s_waitcnt` beklemeleri ve bariyerler; bunlar dört ayrı denemede (adım boyu, ön-yükleme, LDS hizası,
  gate+up birleştirme) iyileşmedi.
- **Negatif: parçalı DeltaNet** (ARCHITECTURE 5.3.6): doğru (exact 1e-4), ama `gated_delta_net` pp512'de 21 ms →
  148 ms (C = 16, LDS bank çakışması) → 128 ms (satır dolgusu) → 73 ms (C = 8, tüm iş grupları tek turda). Parça içi
  seri aşamalar token başına ~6 µs (sıralı: ~1,7 µs). Geri alındı; kârlı sürüm parça içi işin karo/alt grup
  paralelliğiyle yazılmasını gerektirir. MMQ iç döngüsü ~14 TOPS'ta
  (int8 tavanı 51,4): dört farklı değişiklik (adım boyu, ön-yükleme, LDS hizası, gate+up birleştirme) kazandırmadı.
  (B'yi LDS'ten çıkarmak sonradan kazandırdı, aşağıda.) Vazgeçilen denemelerin tamamı, yamaları ve aynı gün sıralı
  A/B ile yeniden ölçümleri: `docs/NEGATIVE_RESULTS.md`.
- **`HeadNormRopeQK`:** dikkat katmanlarında q ve k'nin `head_norm_rope` geçişleri arasında bariyer yok (8 bariyer):
  tg128 103,9 → **104,2**, d1024 101,7 → **102,1**.
- **Negatif: DeltaNet + gated norm birleştirme** (decode, head'i son bitiren iş grubu normu ve Q8_1'i yazar; 24 bariyer
  kalkar): 104,18 → 104,24 / 102,11 → 102,09, fark yok. Geri alındı.
- **MMQ'da B LDS'siz (2026-12-06, ikinci oturum):** Q4_K ve Q5_K MMQ'da Q8_1 aktivasyonları LDS'e kopyalanmıyor; bir
  wave32'nin 32 iş parçacığı aynı 8 token'ı okuduğu için her kelime dalga içinde yayın, doğrudan global bellekten
  okunuyor (bir `LoadB` turu ve LDS trafiği kalkar). Aynı oturumda: yalnız Q4_K pp512 1695 → 1730 / d1024 1497 → 1533;
  Q4_K + Q5_K **1782** / **1560-1570**; tg değişmez. Yükler skaler (`s_buffer_load`) olmadı, vektör yükü kaldı
  (ISA: 69 `buffer_load_dwordx4` + 36 `buffer_load_dword`, `restrict` yetmedi; skaler yük için uniform buffer
  gerekir, denenmedi). [D]
- **Q6_K'da aynı değişiklik zararlı, sebebi taşma:** pp512 1782 → 1668. `mul_mmq_q6k` zaten **228 VGPR**'da (Q4_K
  108); B yükleri eklenince derleyici 194 VGPR + **672 B scratch**'e düştü, Q6_K down GEMM 12,3 → 7,8 TOPS. 228'in
  kaynağı: `[[dont_unroll]]`'a rağmen 4 adımlık iç döngü açılıyor (ISA'da 1024 dot4) ve dört adımın açılmış A okumaları
  (adım başına 32 yazmaç) öne çekiliyor. Döngü sınırı çalışma zamanına bağlanınca (`min(kBkStep, nb - kb0)`) 228 → 151
  VGPR, ama Q6_K hızı değişmedi (12,0 TOPS); bunun üstüne global B de 148 VGPR'da taşmasız ama nötr (11,8). Q6_K'yı
  yazmaç/doluluk sınırlamıyor; ikisi de geri alındı. [D]
- Son durum (aynı oturum): pp512 **~1700-1718**, tg128 **104,2**, pp512@d1024 **1523**, tg128@d1024 **102,1**.
- Kalan fark: ~300 bağımlılık noktası (bariyer) × ~4,7 µs ≈ 1,4 ms ve büyük matvec'lerin dispatch başı/sonu kaybı
  (gate_up 332 GB/s, lm_head 371). Sıradaki adaylar: q/k `head_norm_rope` arasındaki bariyer (8), DeltaNet conv'unu
  `gated_delta_net`'e çift tamponlu state ile katmak (24), sonraki RMSNorm'u residual yazan matvec'in "son biten" iş
  grubuna katmak (64; tek iş grubunun kuyruk gecikmesiyle yarışır, ölçülmeli).
| llama.cpp en iyi (aynı oturumda yeniden: 1412 / 96,5 / 1380 / 95,1) | 1414 | 96 | 1384 | 95 | |

- `--fast` decode profili (Q5_K DP4A sonrası, 9,71 ms GPU): `gate_up_q4k_dp4a` 2,57 ms (332 GB/s), `lm_head` 1,41
  (371), Q5_K qkv 1,07 (324), Q6_K/Q4_K `down` 1,66 (305-324), Q5_K `ssm_out` 0,57 (305), `rms_norm_q8_1` 0,37,
  `gated_delta_net` 0,28, 48 Q8_0 α/β 0,23. Duvar süresi (10,5 ms) ile GPU süresi arasındaki ~0,8 ms bariyer/dispatch.
- **İnce ayarlı model farkı:** `Qwen3.5-4B-FT-v3` birleşik `attn_qkv_gate` (Q4_K/Q6_K) ve 33 `ffn_gate` taşıyor
  (temel modelde ayrı `attn_qkv` + `attn_gate`, 32 blok). Motor bu dosyayı henüz yükleyemez. [D] (başlık taraması)

- Ders: büyük yazmaç dizisi, çalışma zamanı koşullu 128 adımlık döngüde derleyiciyle açılmıyor ve taşıyor; koşulu
  sıfır dolgusuyla kaldırmak ve diziyi 32'ye indirmek (anahtar boyutunu dalgalar arasında bölmek) ikisini birden çözdü.
- Kalan açık: prompt %57 (FP32 döşemeler 4,6-6,8 TFLOPS; `--fast` MMQ ve FP16 gerekli), decode %89 (matvec'ler
  227-347 GB/s, 48 minik Q8_0 ve 65 norm dispatch'i).

### 11.13 head_dim 256 hatası: Qwen3.5 dikkati başın yarısını işliyordu (2026-12-06)

- **Hata:** tek dalgalı dikkat çekirdekleri (`attention`, `attention_f16`, `attention_split`, `attention_split_f16`,
  `attention_reduce`) her iş parçacığına bir `vec4` veriyordu: 32 × 4 = en fazla 128 boyut. `qk_norm_rope_kv16`'nın V
  kolu da `tid >= head4` ile dönüyordu. Qwen3.5'in başı 256: Q·K yalnız ilk 128 boyutla hesaplanıyor, çıktının 128-255
  boyutları yazılmıyordu. Tiny Qwen3.5 test modeli 128'lik baş kullandığı için hiçbir test yakalamadı; 24/32 katman
  DeltaNet olduğundan metin bozuk ama akıcıydı. [D]
- **Kanıt (gerçek 9B, `--raw`, greedy, 48 token):** llama.cpp b12628 ile düzeltilmiş odana **birebir aynı**; eski
  sürüm 6. token'da sapıyor ("27 BC" yerine "264 BC"). [D]
- **Düzeltme:** her dalga şeridi `lane + 32·c` (c < 2) 4'lük gruplarını işliyor (head_dim ≤ 256), V paketleme
  döngüye çevrildi. Testler: tiny Qwen3 head_dim 256 exact + FP16 KV seri yol; tiny Qwen3.5 exact + `--fast` testleri
  128 ve 256 ile. FP16 KV seri yolun CPU'dan göreli farkı 256'da 1e-4..5,5e-3 (dört tohum), 128'de ≤1,2e-3;
  hatalı çekirdek 0,75 veriyordu. [D] (`scratch/hd_fp16_error.py`)
- **FlashAttention head_dim 256:** K ve V^T 128 boyutluk parçalarla aynı LDS'ten geçiyor (Q 16,9 KB + K/V^T 10,2 KB
  + P 2,5 KB = 29,7 KB; Vulkan sınırı 32 KB). Lavapipe'ta seri çekirdekle eşleşiyor. Ama **Qwen3.5'te devreye girmiyor**:
  Qwen3.5 `--fast`'ta FP32 KV tutuyor, FA ve `attention_dec_f16` yalnız FP16 KV okuyor. [D]
- **Doğru 9B sayıları (aynı oturum, RX 6700 XT, `--fast`):** pp512 955, tg128 **60,0**; d1024: pp 873, tg 58,8;
  d16384: pp **321** (llama.cpp fa0 577), tg **46,2** (önceki 50,9 yanlış ölçümdü; llama.cpp fa1 52,15). 4B'nin
  11.12'deki sayıları da bu hatayla alındı; kısa bağlamda dikkatin payı küçük, yeniden ölçülmeli. [D]
- **FP16 KV ile (aynı gün; `head_norm_rope_kv16` + FA d256 + `attention_dec_f16` d256):**

  | 9B, RX 6700 XT | odana | llama.cpp b12628 |
  |---|---:|---:|
  | pp512 | **984** | 751 |
  | tg128 | **60,0** | 59,6 |
  | pp512 @ d1024 | **960** | 745 |
  | tg128 @ d1024 | **59,5** | 58,7 |
  | pp512 @ d16384 | **730** (321'den) | 577 (fa0) |
  | tg128 @ d16384 | **53,4** (46,2'den) | 52,15 (fa1) |
  | pp512 @ d32256 | **570,6** | 86,6 (fa1; fa0 ölçülmedi) |
  | tg128 @ d32256 | **49,3** | 46,1 (fa1) |
  | pp512 @ d65536 | **395,5** | 43,1 (fa1), 19,6 (fa0) |
  | tg128 @ d65536 | **42,6** | 38,5 (fa1), 23,1 (fa0) |

  d65536 satırları `ODANA_MAX_CONTEXT=131072` ile (FP16 KV, `--fast`); llama-bench `-r 1`. 64K'da odana kısa bağlamdaki decode hızının
  %71'ini, prompt hızının %40'ını koruyor; llama.cpp fa1 %65 ve %6. [D]
  d32256 satırları KV önbelleği backend biçiminde ayrıldıktan sonra (`f306f29`) alındı. llama.cpp'nin fa1 prompt
  dikkati 32K'da çok yavaş; adil kıyas için fa0 da ölçülmeli. [D]

  Greedy metin: "Water boils..." promptunda 40 token llama.cpp ile aynı; "Roman Empire" promptunda 17. token'da
  ayrılıyor ("ended with" / "was followed by"). FP32 önbellekli exact yol, seri FP16 çekirdek ve FA aynı seçimi
  yapıyor: yakın eşitlik, çekirdek hatası değil (llama.cpp de Q8 aktivasyonla hesaplıyor). Gerçek modelde nicel ölçüt
  (KL, bölüm 8.0) hâlâ açık. [D]
- Sıradaki: RGP ile FA d256 ve decode çekirdeği profili (donanım tavanına uzaklık).

### 11.14 İlk RGP yakalaması: 9B decode (2026-12-06)

- **Yakalama:** `RadeonDeveloperPanelCLI -m profiling -p odana_vk --rgp-auto-capture=dispatch:1:700
  --rgp-auto-capture-delay 7000 --rgp-counter-collection --rgp-sqtt-buffer-size high -o X.rgp`, sonra
  `odana_vk --bench` (süreç yakalama boyunca açık kalmalı; tek prompt'luk çalıştırmada süreç erken çıkınca yakalama
  -2 ile düşüyor). Sonuç 2 decode adımı: 822 dispatch, 598 bariyer. [D]
- **Büyük çekirdekler tavanda:** lm_head (Q6_K, 834 MB) 2285 µs = **365 GB/s**; gate_up (24576 × 4096 Q4_K) ~163 µs
  = **~347 GB/s** (okuma tavanı 366-380). [D]
- **Bariyerler ucuz:** karenin %0,74'ü (11.12'deki "bariyer ~4,7 µs" tahmini RGP ile doğrulanmadı). Sürücü her
  bariyerde K/L0/L1 ile birlikte **L2'yi de geçersiz kılıp boşaltıyor** (598 L2 invalidate + flush); bariyer zaten
  yalnız compute→compute, shader yaz→oku. Etkisi ölçülmedi. [D]
- **Asıl boşluk tokenler arasında:** token ~17,7 ms, GPU ~15 ms çalışıyor (5,2 GB / 15 ms: tavanın %93'ü); iki token
  arasında ~2,7 ms GPU boş (gönder, bekle, argmax oku, sonraki token'ın ~410 dispatch'ini kaydet). [D]
- **Erken gönderim (ARCHITECTURE 5.3.7, `ODANA_VK_SUBMIT_EVERY`):** her N bariyerde beklemeden gönderim; bit-aynı
  sonuç (test). Aynı oturumda sıralı A/B: eski 55,75 / 55,72, kapalı 55,69 / 55,09, N=48 55,31 / **58,89 ± 1,37**;
  N=16 daha yavaş. Net kazanç yok, varsayılan kapalı. [D]
- **Ortam etkisi:** aynı ikili gün içinde 60,0 → 55,7 t/s; aynı anda llama.cpp 59,7 (değişmedi). odana CPU yüküne
  llama.cpp'den duyarlı (tokenler arası boşluk CPU tarafı). Kalıcı çözüm adayı: adım komut tamponunu bir kez
  kaydedip yeniden oynatmak (token ve konum GPU tamponundan okunur), ölçülmedi.
- **RGP dosyası:** `AMD_RDF ` kabı (sürüm 3; dizin girdisi 64 bayt: ad[16], sıkıştırma, sürüm, başlık/veri konumu ve
  boyutu). İçerik: `SqttData` (19 MB ham iz), `SpmCounterData` ×268 (sayaçlar), `CodeObject` ×42, `QueueEvent`,
  `PsoCorrelation`. Okuyucu: `scratch/rgp_chunks.py`. Sayaç/kuyruk parçaları okunabilir; ham iz kodlaması belgesiz. Backend'in desteklediği en büyük head_dim'i modele bildirmesi (Gemma 4'ün 512'lik başları) açık.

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

## 14. RDNA2 (GFX10.3) Vulkan donanım optimizasyonu: NEGATIVE_RESULTS.md değerlendirmesi ve mimari kaynaklar (2026-12-06)

Bu bölüm, `docs/NEGATIVE_RESULTS.md`'deki 13 yamalı + 14 yamasız negatif denemeyi AMD RDNA2 (RX 6700 XT / Navi 22 /
GFX10.3) resmi mimari dokümanları, Vulkan bellek/senkronizasyon modeli ve açık kaynak LLM çekirdekleriyle (`llama.cpp`
`ggml-vulkan`, `fla-org/flash-linear-attention`) karşılaştırır. Amaç, hangi kapıların fiziksel olarak kapandığını ve
kalan performans boşluğuna hangi araç/yöntemlerle gidileceğini netleştirmektir.

### 14.1 RDNA2 VGPR doluluk tablosu ve `[[dont_unroll]]` / LLPC derleyici davranışı

RDNA2 (GFX10.3) yerel olarak **Wave32** (32 şerit) çalıştırır. Her WGP'de 4 adet **SIMD32** birimi bulunur (CU başına
2); her SIMD32'de **1024 fiziksel VGPR** ve en fazla **16 dalga yuvası (wave slot)** vardır (dalga başına en fazla 256
VGPR) [D]. Tahsis adımı [U]: aşağıdaki tablo 8'lik adım varsayıyor; LLVM AMDGPUUsage GFX10.3 wave32 için 16 olabilir
(doğrulanmalı). Bizim ölçtüğümüz noktalarda (108, 128, 151 VGPR) iki varsayım aynı dalga sayısını verir.

$$\text{SIMD başına maks. dalga} = \min\!\left(16,\ \left\lfloor \frac{1024}{\text{yuvarlanmış VGPR}} \right\rfloor\right)$$

| İstenen VGPR / şerit | Yuvarlanmış tahsis | Dalga / SIMD32 | Doluluk (%) | Etkin şerit / SIMD |
|---|---:|---:|---:|---:|
| 1 – 64 | ≤ 64 | 16 | %100,0 | 512 |
| 65 – 72 | 72 | 14 | %87,5 | 448 |
| 73 – 80 | 80 | 12 | %75,0 | 384 |
| 81 – 96 | 96 | 10 | %62,5 | 320 |
| 97 – 112 | 112 | 9 | %56,25 | 288 |
| **113 – 128** | **128** | **8** | **%50,0** | **256** |
| 129 – 144 | 144 | 7 | %43,75 | 224 |
| **145 – 160** | **160** | **6** | **%37,5** | **192** |
| 161 – 192 | 192 | 5 | %31,25 | 160 |
| **193 – 256** | **256** | **4** | **%25,0** | **128** |

**`[[dont_unroll]]` neden yok sayılabiliyor (NEGATIVE_RESULTS 2.5, 3.11–3.13, 5)?** [D]
- SPIR-V'de `OpLoopMerge DontUnroll`, AMD'nin LLPC/LLVM boru hattında `!llvm.loop.unroll.disable` üst verisine eşlenir.
- Ancak orta-uç (mid-end) LLVM geçişleri (döngü sadeleştirme, CFG yeniden yazımı, invaryant taşıma) `LoopID` düğümünü
  koparabilir veya küçük sabit tekrar sayılı (ör. `kBkStep = 4`) döngülerde LLVM'in standart açma sezgisi devreye girer.
- Döngü açıldığında 4 adımın LDS/global yükleri öne toplanır, değişken ömürleri (live range) çakışır ve VGPR sayısı
  228–235'e (4 dalga/SIMD) ya da scratch taşmasına (3.11: `194 VGPR + 672 B scratch`) fırlıyor.
- Döngü sınırını çalışma zamanına (`min(kBkStep, nb - kb0)`) bağlayarak `228 → 151` VGPR (4 → 6 dalga, 3.12) ve 4×16
  Q4_K karosunda `235 → 128` VGPR (4 → 8 dalga, bölüm 5) elde etmeniz LLVM/LLPC için ders kitabı niteliğinde doğru
  çözümdür.

**Asıl mimari çıkarım [D]:** VGPR taşması tamamen kalktığı ve SIMD başına dalga sayısı %50–%100 arttığı hâlde hızın
değişmemesi (`3.12`: 12,0 TOPS, `3.13`: 11,8 TOPS, 4×16: 1756 vs 1762), **mevcut MMQ çekirdeklerinde doluluğun
(occupancy) artık darboğaz olmadığını** kesinleştirir. AMD GPUOpen RDNA Performans Kılavuzu da %100 doluluk peşinde
koşmanın her zaman kazandırmadığını; belli bir dalga sayısının üstünde darboğazın LDS/bellek bekleme kuyruklarına
geçtiğini vurgular.

### 14.2 MMQ darboğazı: LDS, `s_waitcnt`, tek-issue VALU ve `Q8_K` çelişkisi

- **Tek-issue VALU gerçeği [D]:** RDNA2'de `v_dot4_i32_i8` ve `v_dot2_f32_f16` ayrı bir matris çekirdeğinde değil,
  standart VALU boru hattında koşar ve RDNA3'teki dual-issue VALU yoktur (SIMD32 başına 1 VALU/saat). Her `dot`-dışı
  VALU komutu doğrudan bir `v_dot4` çevrimini yer (`docs/PERFORMANCE_LIMITS.md` bölüm 1).
- **`NEGATIVE_RESULTS.md` vs `PERFORMANCE_LIMITS.md` — `Q8_K` değerlendirmesi [D]:**
  - `PERFORMANCE_LIMITS.md` 3.1, 34,3 TOPS'luk komut karışımı tavanını delmek için aktivasyonu `Q8_1` (32 değer)
    yerine `Q8_K`'ya (256 değer) taşımayı öneriyordu (~41 TOPS teorik tavan).
  - Ancak `NEGATIVE_RESULTS.md` bölüm 5'teki "float işlemleri kaldırmak (yalnız zamanlama)" deneyi hız kazandırmadı
    (`pp512 1642` vs taban `1715`).
  - **Sonuç:** Mevcut MMQ henüz 34,3 TOPS'luk ALU komut karışımı duvarına değil, **~14–16 TOPS'ta LDS / `s_waitcnt`
    duvarına** çarpıyor. LDS gecikmesi ve `LoadA` çifte işi çözülmeden `Q8_K`'ya geçmek ölçülebilir hız getirmez;
    `Q8_K` ancak MMQ ~25+ TOPS'a yaklaşıp gerçekten ALU-bağlı hâle geldiğinde anlam kazanır.
- **LDS 32-bank ve bekleme ölçümü [D]:** RDNA2 LDS'si 32 bank × 4 B = 128 B/saat/WGP yapısındadır. `3.10` (`mmq_b_lds_aligned`)
  B okumaları zaten dalga-içi yayın (broadcast) olduğu için bank çakışması yaratmadığını ve `ds_read_b128`'in kazandırmadığını
  gösterdi; hatta B'yi LDS'ten tamamen çıkarıp global'den yayınla okumak Q4_K/Q5_K'da `1695 → 1782` kazandırdı.
- **Q6_K'nın 11,8 TOPS'ta takılma nedeni [U]:** 148 VGPR + sıfır spill ile hız gelmemesi, darboğazın (a) 210 baytlık
  2-bayt hizalı süper blokların açılması (`ql`/`qh` + `MinusThirtyTwo`) ve (b) 16'lık alt-blok ölçekleme
  (`5 VALU / 8 dot4`) olabileceğini düşündürür; doğrudan ölçülmedi (RGP, 14.5). Adaylar ve durumları:
  1. Dallanmalı `LoadU32HalfAligned` artık yok: `71fee10`'da 17 (+9) hizalı yük + dalsız seç-kaydır
     (`LoadWords16/8`) ile değiştirildi (pp512 1634 → 1718, 11.12). Kalan aday: `VK_KHR_16bit_storage` ile yük
     sayısını azaltmak [U].
  2. `v_mad_i32_i24` önerisi bugünkü koda doğrudan uymuyor: ölçekleme float'ta yapılıyor
     (`dx * (sc.x * float(q0) + sc.y * float(q1))`, `sc` = `d·sc_j`), ortada `v_mul_lo_u32` yok. Uygulamak için ölçekleri
     int8 tutup `sc0·q0 + sc1·q1`'i int'te toplamak gerekir; blok başına komut sayısı yine ~5 (2 int + dönüşüm + `d·dx`
     çarpımı + FMA), ve Q4_K'da float işlemlerini tamamen kaldırmak hızlandırmamıştı (NEGATIVE_RESULTS bölüm 5):
     beklenti düşük.

### 14.3 Vulkan bariyerleri, L1→L2 boşaltma, `coherent` (`glc`) ve "son biten iş grubu"

- **Decode'da ~300 sıralı dispatch ve ~4,7 µs/bariyer (NEGATIVE_RESULTS 2.1) [D]:**
  - RDNA2'de `VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT` → `COMPUTE_SHADER_BIT` bariyerinde `SHADER_WRITE → SHADER_READ`
    erişim bağımlılığı, her CU/WGP'nin yerel L0/L1 vektör yazma önbelleklerinin **L2'ye boşaltılmasını (availability)**
    ve sonraki okuyucu için L1 etiketlerinin **geçersiz kılınmasını (visibility)** gerektirir.
  - Bu işlem hem önbellek senkronizasyonu hem de yeni dalgaların başlamasını bekleten **pipeline bubble** (dalga açlığı)
    yaratır. `matvec_split_k` (3.4) ve kalıcı ızgaranın (bölüm 5) hızlandırmaması, darboğazın CU doluluğu değil bu
    sıralı veri bağımlılıkları olduğunu doğrular.
- **Global `VkMemoryBarrier` vs `VkBufferMemoryBarrier` ve `vkCmdPipelineBarrier2` [U]:**
  - Dar erişim maskesi zaten kullanılıyor: `Barrier()` 2026-12-07'den beri yalnız compute→compute,
    `SHADER_WRITE → SHADER_READ | SHADER_WRITE`; transfer bitleri ayrı `TransferBarrier()`'da. Ölçülen etki yok
    (11.12, "etkisiz; daha dar olduğu için tutuldu"). `vkCmdPipelineBarrier2` aynı maskeleri farklı bir API ile verir;
    sürücünün daha az iş yapmasını beklemek için neden yok, denenmedi.
  - "llama.cpp'de geniş bariyerlerin L2'yi boşalttığı" iddiasının kaynağı bulunmadı [U].
  - Bağımsız dispatch'leri aynı bariyer diliminde toplamak (barrier coalescing) yapıldı ve kazandırdı: `LinearMany`
    (qkv/z/α/β, q/k/v: tg128 95,3 → 100,6) ve `HeadNormRopeQK` (103,9 → 104,2). Kalan bariyerler gerçek veri
    bağımlılıkları; daha fazla birleştirme için iş taşımak gerekiyor, o da 3.1-3.3'te kaybettirdi.
- **"Son biten iş grubu" kalıbı ve `coherent` (`glc`) maliyeti (3.2 `residual_rms_norm_fused`, 3.3 `delta_net_norm_fused`) [D]:**
  - AMD'nin bu desen için resmi referansı **FidelityFX Single Pass Downsampler (SPD)**'dir: her iş grubu yerel işini
    LDS/alt-grupta bitirir, tek bir iş parçacığı `[globallycoherent]` atomik sayacı artırır (`InterlockedAdd`) ve
    `numWorkGroups - 1` değerini gören son iş grubu kuyruk aşamasını tamamlar.
  - RDNA2'de atomik komutlar ve `coherent` yük/yazmalar **L1 vektör önbelleğini atlar (`glc` biti)** ve doğrudan **L2
    atomik birimlerinde** serileşir.
  - `3.2`'de **640 iş grubunun tek sayaca girmesi** L2 atomik çekişmesi yaratmış, üstüne son iş grubunun 2560 değeri
    `coherent` (L1 bypass) ile iki kez okuması ~4,7 µs'lik bariyer tasarrufunu fazlasıyla aşmıştır.
  - **Vulkan Memory Model (`VK_KHR_vulkan_memory_model`) notu [D]:** Tüm tamponu `coherent` işaretlemek yerine,
    yalnız atomik el sıkışmada `gl_ScopeDevice` acquire/release semantiği kullanmak normal yüklerin L1'den faydalanmasını
    sağlar. Yine de 640 WG'lik tek sayaç + 2560 elemanlık tek-WG kuyruğu RDNA2'de ~5 µs'nin altına inmesi zor olduğundan
    bu birleştirme kapalı tutulmalıdır.

### 14.4 Parçalı (Chunked) Gated DeltaNet: monolitik çekirdek vs FLA 3 aşamalı ayrışım (3.5)

Gated DeltaNet geçişi $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + v_t k_t^\top$ (veya ölçekli eşdeğeri) $C$
tokenlik parçalarda **WY temsili** (Bischof & Van Loan, 1985) ile blok matris çarpımlarına çevrilir.

- **`3.5` (`delta_net_chunked`) neden 21 ms → 73–148 ms yavaşladı [D]:** Tüm aşamalar (L2 norm, $A$/$P$ nokta
  çarpımları, üçgensel ileri yerine koyma) tek bir iş grubunda seri yazıldı ve 37 KB LDS yüzünden 128 iş grubu 2–3
  turda çalıştı (~6 µs/token vs sıralı ~1,7 µs/token).
- **Literatürdeki hızlı mimari (`fla-org/flash-linear-attention` — `chunk_gated_delta_rule`) [D]:**
  Hesap tek monolitik çekirdek yerine **3 ayrı boru hattı aşamasına** bölünür:
  1. **Aşama A (Intra-chunk WY):** Her $C$'lik parça bağımsız olarak yerel nedensel maske, bozunma ($\alpha$), kapı
     ($\beta$) ve kompakt $W, Y$ matrislerini blok/alt-grup paralelliğiyle (küçük GEMM / paralel üçgensel çözüm) üretir.
  2. **Aşama B (Inter-chunk durum geçişi):** $c$. parçanın son durumu $S_c$ blok GEMM ile $(c+1)$. parçaya aktarılır
     (sıralı zincir $N$ adımdan $N/C$ adıma iner).
  3. **Aşama C (Çıkış birleştirme):** Global durum katkısı $Q \cdot S$ ile parça içi $(Q K^\top \odot M) V$ terimi
     standart döşemeli GEMM (`v_dot2_f32_f16` / FlashAttention düzeni) olarak hesaplanır.
- **Karar:** sıralı DeltaNet `pp512`'de toplam sürenin ~%7'si (21 ms). Bu pay prompt uzadıkça **büyümez**: DeltaNet de
  GEMM'ler gibi token sayısıyla doğrusal; uzun bağlamda payı büyüyen dikkattir (FlashAttention, O(n²)). Yani 3 aşamalı
  tasarımın üst sınırı her uzunlukta ~%7 kazançtır [D] (11.12 profili + doğrusallık). Yapılacaksa monolitik değil, bu
  3 aşamalı GEMM ayrışımıyla; öncelik GEMM (MMQ) ve uzun bağlam dikkatinden sonra.

### 14.5 Doğrudan ölçüm araçları (RGP / RGA) ve eylem özeti

Mevcut `ODANA_VK_PIPELINE_ISA` (statik ISA) ve `vkCmdWriteTimestamp` (zaman damgası) ikilisine ek olarak AMD'nin
**Radeon Developer Tool Suite** araçları RDNA2'de tahmin yürütmeyi bitirir [D]:
- **Radeon GPU Profiler (RGP):** Windows'ta doğrudan RX 6700 XT üzerinde tek bir `decode` ve `pp512` karesi yakalayarak
  (1) ~300 bariyerin gerçek *pipeline bubble* süresini zaman çizelgesinde, (2) MMQ'daki **`CSALUStalledByLDSCycles`**
  donanım sayacını (ALU'nun LDS beklerken kaybettiği çevrim oranını) doğrudan gösterir.
- **Radeon GPU Analyzer (RGA):** Çevrimdışı SPIR-V → GFX10.3 ISA derlemesi ile VGPR/SGPR tahsisini ve `v_mad_i32_i24`
  gibi komut seçimlerini hızlıca doğrular.

| Kategori | Durum / Öneri | Gerekçe |
|---|---|---|
| **Kapatılan kapılar** | Decode matvec'e ağır epilog/norm gömmek, split-K, kalıcı ızgara, mevcut LDS-bağlı MMQ'da `Q8_K`, tek çekirdekli monolitik chunked DeltaNet | `NEGATIVE_RESULTS.md` (3.1–3.13, bölüm 5) ile ölçüldü; RDNA2 mimari sınırlarıyla uyumlu [D] |
| **1. RGP yakalaması** | RX 6700 XT'de 1× decode + 1× pp512 profili | `CSALUStalledByLDSCycles` ve bariyer bubble oranını kesinleştirmek [U] |
| **2. Bariyer birleştirme + `sync2`** | Birleştirme yapıldı (`LinearMany`, `HeadNormRopeQK`); dar maske kullanılıyor; `sync2` ayrıca beklenmiyor | Kalan bariyerler veri bağımlılığı (14.3) |
| **3. Q6_K `uint16_t`** | `VK_KHR_16bit_storage` ile yük sayısını azaltmak (dallanma zaten kaldırıldı); int ölçekleme beklentisi düşük | Önce RGP ile Q6_K'nın neyi beklediği ölçülmeli [U] |
| **4. Parçalı DeltaNet** | FLA 3 aşamalı WY ayrışımı | Her prompt uzunluğunda üst sınır ~%7 (pay uzunlukla büyümez) |

### 14.6 Kaynak tablosu

| Bulgu | İşaret | Kaynak |
|---|---|---|
| RDNA2 Wave32/SIMD32 kuralları, 1024 VGPR/SIMD, 64-VGPR doluluk eşiği, 32-bank LDS bank çakışmaları, `CSALUStalledByLDSCycles`, Vulkan bariyer en iyi uygulamaları | [D] | https://gpuopen.com/learn/rdna-performance-guide/ |
| AMD RDNA 2 (GFX10.3) ISA Referans Kılavuzu (Doküman #70648): `v_dot4_i32_i8`, `v_dot2_f32_f16`, `v_mad_i32_i24`, `glc`/`dlc` önbellek bayrakları | [D] | https://developer.amd.com/ (Doküman #70648) ; https://llvm.org/docs/amdgpu/AMDGPUUsage.html |
| LLVM AMDGPU GFX10 VGPR tahsis granülaritesi, scratch spill, `llvm.loop.unroll.disable` üst verisi | [D] | https://llvm.org/docs/amdgpu/AMDGPUUsage.html |
| AMD FidelityFX Single Pass Downsampler (SPD): `[globallycoherent]` atomik sayaç + son biten iş grubu kalıbı | [D] | https://gpuopen.com/fidelityfx-spd/ |
| Radeon GPU Profiler (RGP): zaman çizelgesi, doluluk, bariyer boşlukları ve LDS stall sayaçları | [D] | https://gpuopen.com/radeon-gpu-profiler/ |
| Vulkan senkronizasyon, `VK_KHR_synchronization2` (`vkCmdPipelineBarrier2`) ve erişim/aşama kapsamları | [D] | https://docs.vulkan.org/spec/latest/chapters/sync.html ; https://docs.vulkan.org/spec/latest/chapters/extensions/VK_KHR_synchronization2.html |
| Vulkan Memory Model (`gl_ScopeDevice`, acquire/release semantiği, `coherent` yerine hedefli görünürlük) | [D] | https://docs.vulkan.org/spec/latest/chapters/memorymodel.html ; https://docs.vulkan.org/guide/latest/memory_model.html |
| `llama.cpp` `ggml-vulkan` (`mul_mmq.comp`, `mul_mat_vec_q6_k.comp`, `gated_delta_net` ve global vs buffer barrier L2 önbellek tartışmaları) | [D] | https://github.com/ggml-org/llama.cpp |
| Flash Linear Attention (`chunk_gated_delta_rule`): Gated DeltaNet 3 aşamalı blok-WY algoritması | [D] | https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk.py |

## 15. Aynı sınıf NVIDIA kartlarla kaba kıyas (2026-12-06) [U]

Bant genişliği (decode'un tavanı): RX 6700 XT 384 GB/s, RTX 3060 12 GB 360 GB/s, RTX 4060 Ti 288 GB/s. Bulunan
NVIDIA sayıları ölçüm koşulu belirsiz veya tahmin; yalnız yön verir:
- Qwen3.5 9B Q4_K_M, RTX 3060 12 GB: ~45 t/s (https://llmrun.dev/gpu/rtx-3060-12gb, koşul belirtilmemiş),
  ~52 t/s (est., https://openclawdc.com/blog/best-local-llm-rtx-3060-12gb/). Bizde aynı model, kısa bağlam:
  odana **60,0**, llama.cpp Vulkan 59,6 t/s (bölüm 11.13).
- Qwen3 8B, 16K bağlam, llama-bench CUDA 12.8: RTX 3060 ~42,0, RTX 4060 Ti ~34,3 t/s
  (https://www.hardware-corner.net/gpu-ranking-local-llm/). Bizde 9B @ d16384: odana **53,4** t/s.
- Ölçek için: llama.cpp CUDA tablosunda RTX 3060, Llama 2 7B Q4_0 tg128 76,9 t/s
  (https://llamaperf.com/).
Sonuç [U]: odana 6700 XT'de 9B decode'da aynı sınıf NVIDIA kartların bildirilen llama.cpp sayılarının üstünde
görünüyor; aynı GGUF ve bayraklarla NVIDIA'da llama-bench ölçümü olmadan kesin değil. Inkling için NVIDIA sayısı
bulunamadı.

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



## 19. RGP yakalamalı ölçümler: faz doğrulama, bant genişliği ve GPU boşluğu (2026-12-06) [D]

**Yöntem:**
- İkili dosya: `main` `ad20dd7` (`E:\odana_tmp\rgp_main\odana_vk.exe`), RX 6700 XT.
- Yakalama: `scratch/rgp_capture.ps1` ile `RadeonDeveloperPanelCLI` (`dispatch:1:2500`, gecikme, `--rgp-counter-collection`, SQTT `high`).
- Ayrıştırma (GUI açılmadı):
  - `scratch/rgp_analyze.py`: SPM önbellek sayaçları, bant genişliği, VGPR.
  - `scratch/rgp_period.py` (yeni). Üç şey ölçer:
    - L2-miss serisinin otokorelasyon periyodu: decode'da bu periyot `1 / (tok/s)` olur.
    - 50 µs'den uzun GPU boşlukları.
    - Yakalamanın koşudaki yeri: `ClockCalibration` parçasında, gövdenin 8. baytından başlayarak önce CPU QPC (10 MHz), sonra GPU damgası (100 MHz) gelir. Bu damgalar betiğin yazdığı `X.rgp.qpc.txt` ile eşleştirilir.
- SPM penceresi yakalama başına yalnızca 50–375 ms sürer (örnek tamponuyla sınırlı).

**Faz tuzağı:**
- `--bench --depth N`, her tekrardan önce derinliği yeniden doldurur. Bu yüzden `tg128 @ d8192` evresinin yaklaşık %80'i aslında prefill'dir.
- Inkling bench'inde `pp@d8192` ve `tg@d8192` için alınan iki yakalamanın ikisi de prefill'e düştü:
  - L2 isabeti %93; L2 miss 49,5 ve 52,0 GB/s;
  - token periyodu yok.
- Derinlikte decode'u yakalamak için üretim kipi kullanıldı: 28K karakterlik İngilizce prompt (Qwen'de 6 201, Inkling'de 7 441 token), ardından `--raw` ile 2 000 token. Faz, periyot ve QPC konumuyla doğrulandı.

| Yakalama | tok/s (o koşu) | Periyot | L2 miss | 384 GB/s'nin | GB/token | GPU boşluğu |
|---|---|---|---|---|---|---|
| Qwen3.5-9B decode, `--kv-q8`, d≈6,2K | 56,71 | 17,6 ms | 298,1 GB/s | %78 | 5,26 | %4,1 (her token bir boşluk, en uzun 1,8 ms) |
| Qwen3.5-9B decode, FP16 KV, d≈6,2K | 56,34 | 17,6 ms | 303,5 GB/s | %79 | 5,34 | %3,9 |
| Inkling decode, `--kv-q8`, d≈7,4K | 42,20 | 25,4 ms | 120,7 GB/s | %31 | ~3,07 | %7,0 (token başına ~1,9 ms) |
| Inkling decode, FP16 KV, d≈7,4K | 28,89 (yakalama bozdu) | – | 88,9 GB/s | – | – | %8,0 |
| Inkling prefill (bench, 2 yakalama) | pp ~752–763 | – | 49,5 / 52,0 GB/s | %13 | – | %1,5 |

L2 miss, Infinity Cache (96 MB) isabetlerini de içerir; bu yüzden DRAM trafiği için üst sınırdır. Qwen'de token başına 5,26 GB, dosya boyutuna (5,68 GB) uyuyor: ağırlıklar her tokende akıtılıyor.

**Sonuçlar:**
- **Qwen3.5-9B decode, teorik DRAM tavanının %78'inde.** Hedef %80. Kalan pay:
  - Her tokende ~0,7 ms GPU boşluğu var (%4), muhtemelen örnekleme okuma ve submit kaynaklı. Sonraki tokenin komutlarını önceden kaydedip argmax'ı GPU'da zincirlemek yaklaşık +%4 getirebilir.
  - 6K derinlikte FP16 ile Q8 KV, SPM'de ayırt edilemiyor. 18.1'deki `attention_dec_kv8` Pass 2 farkı bu düzeyde görünmüyor.
  - Bugünkü bench (yakalamasız) odana'yı llama.cpp'nin önüne koyuyor, ama kıyas eşli değil:
    - odana: `tg128 @ d0` 60,08 / 60,49; `tg128 @ d8192` 56,56 / 56,89.
    - llama.cpp (18.1'den): 59,06 ve 55,91.
    - Önde olduğunu söylemek için aynı oturumda eşli koşu gerekir.
- **Inkling decode bant genişliğiyle sınırlı değil:**
  - Tavanın yalnızca %31'i kullanılıyor.
  - L0 istek hızı 4,1 TB/s, L0 isabeti %86,7: darboğaz IQ2_XXS ızgara aramaları ve ALU.
  - `--profile` dağılımı (d≈7,4K, 64 token): `moe_gate_up` %25,5 (65 GB/s) + `moe_down` %13,9 (82 GB/s) = %39.
  - Sonraki hedef, bu iki IQ2_XXS decode çekirdeği: ızgarayı LDS'e almak, iş grubu başına daha çok satır, uzmanları paralel işlemek.
  - Token başına ~1,9 ms GPU boşluğu da var (%7).
- **Inkling'de FP16 ile Q8 KV, 7–9K derinlikte aynı hızda (yakalamasız):**
  - 600 token: 42,80 / 42,83 tok/s; 2 000 token: FP16 42,65, Q8 42,20.
  - FP16 yakalama koşusundaki 28,89 tok/s yakalamanın yarattığı bir bozulma. O pencerede aynı iş (L0 istek sayısı aynı) %46 daha uzun sürdü.
  - Genel ders: tok/s her zaman yakalamasız ölçülmeli. Q8 yakalamalarında bozulma ~%7 ile sınırlı kaldı.
- **RGP riski:**
  - llama.cpp `llama-bench` için panel açıktı; yakalama hiç başlamadı (%0) ve hedef süreç çıktı.
  - ~80 s sonra, 20:07:24'te `0x133 DPC_WATCHDOG_VIOLATION` (arg1 = 1) mavi ekranı ve yeniden başlatma geldi.
  - Minidump: `C:\Windows\Minidump\120626-24390-01.dmp`. Sürücü doğrulanmadı; dump'ı okumak yönetici yetkisi istiyor.
  - Önlem: `rgp_capture.ps1` artık hedef çıkınca 5 s içinde "Dumping" görmezse paneli hemen durduruyor.
  - Yakalama yalnızca hedefin yaşam süresi içinde tetiklenmeli.

## 20. MoE decode profili: yalıtılmış düzenek ve gerçek decode (RGP, 2026-12-06) [D]

**Düzenek:**
- `odana_kernel_check --moe --decode-loop R [--profile]`: her satır kendi tek-token `MoeFfn` çağrısı, R tekrar.
  Her çağrıdan sonra satır geri okunur (decode gibi bir submit + bekleme). Komutların hepsi tek bir dev tamponda
  kalınca RGP yakalaması süreci kilitledi.
- `scratch/moe_harness_gguf.py`: Inkling boyutlarında katman (128 uzman, top 8, 2304/1152, rastgele geçerli bloklar).
  Toplam 0,27–0,41 GB; 96 MB Infinity Cache'i aşar.
- `rgp_capture.ps1` artık `-Process`, `-InstrTrace` ve bekçi (`-TimeoutS`: önce panel, sonra hedef durdurulur) içeriyor.

**Ölçümler (RX 6700 XT, `--fast`, `moe_dec` LDS sürümü `785e50d`):**

| Ölçüm | Değer |
|---|---|
| `--profile` (zaman damgalı), çağrı başına | IQ2_XXS gate_up 58 µs, Q2_0 down 40 µs, IQ1_S gate_up 68 µs, NVFP4 down 65 µs; tüm çağrı ~116 µs |
| RGP, IQ2_XXS + Q2_0 düzeneği, damgasız | çağrı başına GPU meşgul ~81 µs; meşgulken L2 miss ≈ 279 GB/s (tavanın %76'sı) |
| Çağrı başına L2 miss | 22,6 MB; beklenen ağırlık + router baytı 18,1 MB → ~%25 fazla okuma |
| Gerçek Inkling decode (2000 token, d≈7,4K, `--kv-q8`) | 47,6 tok/s; L2 miss 141 GB/s; token başına ~3,2 GB; GPU %86 meşgul; token başına bir ~2 ms boşluk |

**Sonuçlar:**
- **`--profile` MoE sürelerini ~%40 şişiriyor.** Çağrı başına ~116 µs gösteriyor, RGP'de damgasız gerçek meşgul
  süre ~81 µs. Dispatch başına damga ve bariyer, küçük ve çok dispatch'li decode'da baskın. Çekirdek verimi bu
  yüzden RGP'deki meşgul zaman ve bayt sayısıyla okunmalı, `--profile`'ın GB/s sütunuyla değil.
- **`moe_dec` meşgulken bant genişliğinin ~%76'sında.** Kalan pay iki yerde:
  - %25 fazla okuma (kaynağı henüz ayrılmadı: satır sınırlarındaki 128 B çizgiler, router F32, iş grubu başına
    aktivasyon kopyaları);
  - dispatch arası rampa ve kuyruk.
- **Inkling decode'un taban baytı ~2,8 GB/token** (hesap ve ölçüm uyumlu). Dağılımı:
  - uzmanlar ~0,92 GB;
  - yoğun Q8_0/Q6_K ~1,06 GB;
  - lm_head 0,25 GB;
  - F32 döngü kontrolcüleri ~0,28 GB;
  - KV ~0,22 GB.

  366 GB/s'de tavan ≈ 131 tok/s; şu an 47,6 (%36). Uzmanlar baytın yalnız ~%33'ü; tavana yaklaşmak için MoE dışı
  çekirdekler (`linear_q8_0`, `depth_mix`, `linear_f32`) ve token arası boşluk da ele alınmalı.

## 21. MoE dışı decode: dispatch maliyeti, token arası boşluk ve çekirdek düzeltmeleri (2026-12-06/07) [D]

RX 6700 XT, Inkling 2 Mini (`Inkling-2-Mini-UD-IQ2_XXS.gguf`, `--fast --kv-q8`), ~7,4K bağlam derinliğinde 300 token
decode. Hızlar dönüşümlü A/B ölçümünün medyanıdır (`scratch/bench_ab.ps1` ortam değişkenleri için,
`scratch/bench_exe_ab.ps1` exe'ler için; 3–5 tur). Çekirdek süreleri tek çekirdek düzeneğinde ölçüldü
(`odana_kernel_check --rel-attention`, girdiler `scratch/attn_harness_gguf.py`: 24 baş, 8 KV baş, pencere 1024,
extent 1024; `--profile`). Mutlak değerler damga yüzünden ~1 µs şişkin (RESEARCH 20), karşılaştırmalar geçerli.

**Ölçüm dersi:** art arda serilerle ölçülen hızlar aynı exe'de 42,9 ile 51,7 tok/s arasında oynadı (saat/ısı
kayması). Bu bölümdeki her karar dönüşümlü ölçümle verildi.

**Dispatch tavanı (`odana_vk --roofline`, yeni satırlar):** `roof_dispatch` (küçük dispatch + bariyer) 1,02 µs;
`roof_dispatch_free` (bariyersiz) 0,06 µs. Inkling tokeni ~1830–1950 dispatch → yalnız sabit maliyet ~2 ms.

**Token arası boşluk (`ODANA_VK_HOST_TIMING=1`):** kayıt token başına ~0,8 ms, `vkQueueSubmit` ~23 µs. GPU kayıt
sırasında boş bekliyordu. Çözüm adım başına tek erken gönderim (`ODANA_VK_SUBMIT_FIRST=64`, ARCHITECTURE 5.3.7):
Inkling 51,30 → 52,72 tok/s; Qwen3.5-9B 57,58 → 57,76. `k` = 16, 32, 160, 400 daha yavaş.

**Çekirdek başına fazlalık** (düzeltmelerden önce, token başına µs; ideal = bayt / 366 GB/s + 1,02 µs/dispatch;
`scratch/profile_summary.py`):

| Çekirdek | Fazlalık |
|---|---|
| `depth_mix` | 1440 |
| `rel_attention_dec_kv8` | 1180 |
| MoE gate / down (`--profile` şişkinliği dahil) | 1030 / 930 |
| lm_head `linear_iq4_xs` | 740 |
| `linear_q8_0` | 580 |
| `linear_f32` | 380 |
| `moe_route` | 350 |
| `linear_q6k_dp4a` | 310 |
| `attention_reduce` | 280 |
| `rms_norm` / `norm_pair` | 240 / 210 |

İdeal toplam ~10 ms, gerçek ~19 ms.

**Düzeltmeler (hepsi testli ve commit'li):**

| Değişiklik | Çekirdek ölçümü | Inkling tok/s |
|---|---|---|
| `depth_mix` tüm durumları aynı anda yükler (1024 iş parçacığı) | 21,9 → 13,2 µs/çağrı | 50,3 → 51,2 |
| `depth_mix` iki geçiş, 256'lık dilimler (tek CU yerine ~dim / 256) | çift ~9,7 µs | 52,73 → 53,54 |
| `attention_reduce` bölmeleri aynı anda okur (iki geçiş, 8'li yük) | 16 bölmede 6,7 → 2,6 µs | 53,54 → 54,29 |
| Decode dikkatinde sorgu başı döngüsü `break` → `continue` (143 → 95 VGPR) | kayan katman 29,3 → 19,4 µs | (aşağıdaki satırla birlikte) |
| `rel_attention_dec` dilimi en az 128 anahtar | 19,4 → 15,2 µs | 54,16 → 56,80 |

Qwen3.5-4B (aynı derinlik; `attention_dec_f16`'da aynı döngü düzeltmesi ve yeni reduce): 96,63 → 98,03 tok/s.

**Bulgu yöntemi, parça çıkarma (ablation):** `scratch/ablate_rel_dec.sh` decode dikkat çekirdeğinin parçalarını tek
tek çıkarıp süreyi ölçtü. 1024 anahtarda geçiş 1 ~13,6 µs, geçiş 2 ~9 µs, softmax ve yazım ~5,5 µs; tek anahtarla
bile 11 µs. K ve rel-bias yüklerini kaldırmak süreyi değiştirmedi: darboğaz bellek değil, kod. ISA dökümü
(`ODANA_VK_PIPELINE_STATS=1` ile `ODANA_VK_PIPELINE_ISA=<pipeline adı>`) sorgu başı döngüsünün açılmadığını ve
`q8[g]` register dizisinin dal zinciriyle indekslendiğini gösterdi. Ders: açılması istenen döngüde `break` değil
`continue`.

**Negatif sonuç:** lm_head'in IQ4_XS çözümünü (bayt başına yük ve sabit dizi indeksi yerine iki kelime yükü ve
seçimli paketli tablo) yeniden yazmak çekirdeği yavaşlattı: 1,42 → 1,65 ms, Inkling 57,24 → 56,50 tok/s. Geri
alındı. lm_head ~174 GB/s'te (tavanın %47'si); sıradaki aday DP4A'lı bir IQ4_XS matvec'i (`linear_q6k_dp4a` gibi
Q8_1 aktivasyonla).

**Durum:** Inkling decode bu bölümde 51,2 → 56,8 tok/s (oturum başı 43,1). Kalan fazlalıklar: lm_head,
`linear_q8_0`, `linear_f32`, `moe_route` (çağrı başına ~8 µs; aynı sabit gecikme zinciri şüphesi), norm çekirdekleri
ve dispatch sayısı (birleştirme).

## 22. Toplu benchmark: odana ve llama.cpp, üç model (2026-12-07) [D]

RX 6700 XT, aynı oturum. odana `71f6b07` (`odana_vk.exe MODEL x --vulkan --fast --bench --depth N`; Inkling ayrıca
`--kv-q8`), llama.cpp b12628 (`llama-bench.exe -m MODEL -p 512 -n 128 -d 0,1024,8192 -fa 0,1`, varsayılan F16 KV).
llama.cpp sütunu her satırda `-fa 0` ve `-fa 1`'in iyisidir. Birim token/s.

**Qwen3.5-4B Q4_K_M** (`E:\odana_tmp\qwen35-4b.gguf`, 2,54 GiB)

| Test | odana | llama.cpp | Oran |
|---|---|---|---|
| pp512 | 1836 | 1390 | 1,32× |
| tg128 | 105,0 | 96,2 | 1,09× |
| pp512 @ d1024 | 1798 | 1357 | 1,32× |
| tg128 @ d1024 | 104,7 | 95,4 | 1,10× |
| pp512 @ d8192 | 1382 | 1154 | 1,20× |
| tg128 @ d8192 | 97,4 | 85,9 | 1,13× |

**Qwen3.5-9B Q4_K_M** (`E:\local-llm\models\qwen3.5-9b\Qwen3.5-9B-Q4_K_M.gguf`, 5,28 GiB)

| Test | odana | llama.cpp | Oran |
|---|---|---|---|
| pp512 | 985 | 747 | 1,32× |
| tg128 | 62,1 | 60,2 | 1,03× |
| pp512 @ d1024 | 975 | 738 | 1,32× |
| tg128 @ d1024 | 62,0 | 59,6 | 1,04× |
| pp512 @ d8192 | 838 | 674 | 1,24× |
| tg128 @ d8192 | 59,4 | 55,8 | 1,07× |

**Inkling 2 Mini UD-IQ2_XXS** (`E:\local-llm\models\inkling-2-mini-mainline\Inkling-2-Mini-UD-IQ2_XXS.gguf`,
7,89 GiB; llama.cpp mimarisi `inkling2_loop`)

| Test | odana (`--kv-q8`) | llama.cpp (F16 KV) | Oran |
|---|---|---|---|
| pp512 | 731 | 436 | 1,68× |
| tg128 | 62,6 | 42,2 | 1,48× |
| pp512 @ d1024 | 765 | 382 | 2,01× |
| tg128 @ d1024 | 61,7 | 40,2 | 1,53× |
| pp512 @ d8192 | 726 | 165 | 4,39× |
| tg128 @ d8192 | 59,9 | 31,0 | 1,93× |

**Notlar:**
- Inkling satırları KV biçiminde eşit değil: odana Q8_0 KV (`--kv-q8`, RESEARCH 17–18'de KL ile doğrulandı),
  llama.cpp F16 KV. Derinlikte KV baytı farkı odana lehine. Eşit karşılaştırma için sıradaki ölçüm llama.cpp
  `-ctk q8_0 -ctv q8_0`.
- llama.cpp'de `-fa 1` derin prefill'de çok yavaş (Qwen3.5-4B pp512 @ d8192: 304 t/s, `-fa 0` ile 1154). Tablo
  ikisinin iyisini aldığı için bu, oranları odana lehine şişirmiyor.
- Tavana göre: Qwen3.5-4B decode büyük-okuma tavanının (~129 t/s, RESEARCH 11.12) %81'i. Inkling d≈7,4K'da token
  başına ~2,9–3,0 GB → tavan ~123 t/s; ölçülen ~60, %49 (RESEARCH 23; önceki ~131 / %46 tahmini fazlaydı). Hedef (%80) Inkling'de henüz uzak; kalan fazlalıklar RESEARCH
  21'in sonunda.
- Bu bölümdeki Inkling decode artışının kaynağı RESEARCH 21'deki düzeltmeler ve lm_head DP4A IQ4_XS matvec'i
  (`linear_iq4_xs_dp4a.comp`, lm_head 1,42 → 0,67 ms, 369 GB/s; A/B 57,38 → 59,95 tok/s).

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

## 28. Specialization constant dönüşümleri: RX 6700 XT'de A/B (2026-12-09) [D]

Ne ölçüldü: ARCHITECTURE 5.3.11 kuralıyla saf sayıları specialization constant'a çevrilen çekirdekler (FP16 GEMM,
`bias_gelu`, MMQ `mul_mmq_*`, decode matvec'leri `linear_*` / `gate_up_q4k*` / `qkv_q4k*` / `moe_iq`, K-quant GEMM
`mul_mm_q*`, FlashAttention satırı). `base.exe` = `4247696` (makro dönemi; varsayılan SPIR-V'si `main` ile bayt bayt
aynı), `new.exe` = `portable-tuning` `b0018fa`. İkisi de `scratch/build_ab_exes.sh` ile derlendi; ölçüm
`scratch/bench_spec_ab.ps1` (base, new, base, new... 3 tur, `--vulkan --fast --bench`, tok/s).

| Model | Ölçüm | base (3 koşu) | new (3 koşu) |
|---|---|---|---|
| Qwen3.5-4B Q4_K_M | pp512 | 1866,7 / 1860,4 / 1859,3 | 1862,1 / 1858,1 / 1861,1 |
| | tg128 | 104,59 / 104,15 / 102,67 | 104,28 / 104,35 / 104,16 |
| | pp512 @ d1024 | 1832,5 / 1826,5 / 1827,1 | 1830,5 / 1827,2 / 1829,2 |
| | tg128 @ d1024 | 103,76 / 103,46 / 104,05 | 104,06 / 104,00 / 103,67 |
| Inkling 2 Mini UD-IQ2_XXS `--kv-q8` | pp512 | 775,4 / 775,6 / 772,3 | 773,4 / 775,9 / 776,1 |
| | tg128 | 70,16 / 70,26 / 70,25 | 70,24 / 70,25 / 70,26 |
| | pp512 @ d1024 | 818,4 / 821,1 / 820,6 | 820,2 / 821,0 / 820,7 |
| | tg128 @ d1024 | 68,91 / 68,91 / 68,93 | 68,91 / 68,92 / 68,91 |

- **Sonuç:** her satırda fark koşular arası gürültünün içinde (en büyük medyan farkı %0,1). Hız kaybı yok.
- **ISA aynı:** `ODANA_VK_PIPELINE_STATS=1` (`scratch/vgpr_ab.ps1`) ile 14 çekirdeğin VGPR / SGPR / LDS değerleri
  base ve new'de birebir aynı (ör. `mul_mmq_q4k` 108 VGPR, `mul_mmq_q6k` 228, `attention_fa_f16_d256` 185, `linear_q4k_dp4a`
  27). Yani AMD sürücüsü specialization sabitlerini eski sabitlerle aynı koda derliyor; glslang'ın `spirv-opt`
  olmadan çalıştığı bu düzende beklenen buydu (ARCHITECTURE 5.3.11).
- **LDS formülleri doğrulandı:** sürücünün bildirdiği `ldsUsageSizeInBytes`, `FaSharedBytesD128(32)` = 30208,
  `FaSharedBytesD256(32)` = 29696, `kDecSharedBytes` = 16896, `MmqSharedBytes` sınırı (q6k 25088) ile aynı.
  `rel_attention_fa` 31744 bildiriyor (formül 31360): RDNA2 LDS'i 512 baytlık parçalarla ayırıyor (bütün değerler
  512'nin katı). Vulkan sınırı (`maxComputeSharedMemorySize`) bildirilen boyuta uygulandığından formül doğru.
- **Gerçek GPU'da testler:** yeni testler (`test_vk_device_profile.py`, `test_fast_gemm_tile_variants`,
  `test_vk_q8_0_mmq.py`, `test_vk_mul_mm_tiles.py`, `test_vulkan_matvec_rows_per_workgroup`) RX 6700 XT'de 22/22 geçti
  (`scratch/gpu_new_tests.sh`).
- **Ölçülmeyen:** varsayılan dışı değerlerin hızı (`mmq_threads=256,...`, `matvec_rows=2|8`, `gemm_tile=128`,
  `fa_rows=64`), Raspberry Pi 5. Tam test takımı 2026-12-09 gecesi dalda koşuldu: **506 geçti**, sonra `main`e merge edildi.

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

## 30. Sunucu decode'u CLI'dan %26 yavaştı: logit okuma (2026-12-10) [D]

Düzenek: `scratch/server_decode_bench.py` (Windows Python ile, çünkü WSL2 NAT ağında WSL'den Windows'taki
`127.0.0.1`'e bağlanılamıyor). `odana_server --vulkan --fast --kv-q8 --ctx 16384`, Inkling 2 Mini UD-IQ2_XXS,
~7,4K token bağlam + kodlama sorusu, akışlı istek, 200 token; hız = (token − 1) / (ilk ile son parça arası süre).
Aşama süreleri geçici ölçüm yamasıyla (`scratch/server_timing_patch.py`, commit edilmez) alındı.

| Yol | tok/s | ms/token |
|---|---:|---:|
| CLI `odana_vk` (zincirli greedy, `bench_exe_ab.ps1`) | 67,4 | 14,8 |
| Sunucu, greedy (önce) | 49,9 | 20,0 |
| Sunucu, sıcaklık 0,7 (önce) | 47,7 | 21,0 |

**Aşamalar (sunucu, token başına):** logit okuma (`Engine::Logits` → `VkBackend::ReadRows`) **4,72 ms**, örnekleme
0,07 (greedy) / 0,44 ms (0,7), akış (ayrıştırma + JSON + soket) 0,04 ms, `Step` 15,4 ms.

**Neden:** okuma ara tamponu `HOST_VISIBLE | HOST_COHERENT` istiyordu; `FindMemoryType` ilk uyan tipi seçiyor ve
AMD sürücüsünde bu CPU önbelleği olmayan (write-combined) bellek. CPU'nun ondan okuması ~170 MB/s: Inkling'in sözlük
satırı (~0,8 MB) her token 4,7 ms. Aynı tampon `ReadBytes` ile durum checkpoint'lerini de okuyordu.

**Düzeltme:** cihazdan okumalar için ayrı `readback_` tamponu (`VkBackend::EnsureReadback`), önce
`HOST_CACHED` ister, yoksa eskisine düşer; yüklemeler `staging_`'de kalır (yazma için write-combined uygun).

| Sunucu (dönüşümlü 2 tur) | tok/s | logit okuma |
|---|---:|---:|
| önce | 49,79 / 50,06 | 4,72 ms |
| `readback_` HOST_CACHED | **65,18 / 65,19** | 0,17 ms |

+%31; sunucu CLI'nın %3 gerisinde. Kalan fark zincirsiz adım (host her adımda bekliyor, ~0,6 ms) ve gömmenin CPU'dan
yüklenmesi. Ayrıca greedy isteklerde logit hiç okunmuyor: `Forward` / `Step` zaten argmax döndürüyor
(`ChatApi::next_greedy_`).

**Sonraki:** (1) sunucuda zincirli greedy decode (fazladan adım `consumed_`'a doğru yazılırsa durum tutarlı kalır),
(2) örneklemeli isteklerde GPU'da top-k + örnekleme (logit okumasını tamamen kaldırır), (3) checkpoint kaydı
(`ReadBytes`) da hızlandı; ilk token süresine etkisi ölçülmedi.

### 30.1 Inkling dikkat izdüşümleri `LinearMany` ile (2026-12-10) [D]

Değişiklik: aynı girdi satırını ve normu okuyan izdüşümler (kayan pencereli katmanda q, rel, sink, gate, k, v; diğer
katmanlarda {q, rel, sink, gate}, {k, k_conv_proj}, {v, v_conv_proj}) tek `LinearMany` çağrısı (ARCHITECTURE 5.3.8).
Önce her `Linear` girdiyi yeniden hazırlıyordu (norm + Q8_1 niceleme dispatch'i) ve her ürün arasında bariyer vardı;
küçük matvec'ler (384×2304 Q8_0 ~96 GB/s) tek başına çalışıyordu. Model kodu değişikliği, yeni çekirdek yok.

| Ölçüm (RX 6700 XT, `--fast --kv-q8`) | önce (`16c81c5`) | `LinearMany` |
|---|---|---|
| decode ~7,4K bağlam (`bench_exe_ab.ps1`, 3 tur) | 66,15 / 66,20 / 66,21 | **71,24 / 71,29 / 71,32 (+%7,7)** |
| `--bench` tg128 @ d0 (2 tur) | 69,54 / 70,62 | **75,19 / 76,39** |
| tg128 @ d1024 | 68,32 / 69,40 | **73,71 / 74,80** |
| pp512 @ d0 | 765,1 / 754,4 | 777,8 / 777,1 |
| pp512 @ d1024 | 811,6 / 815,7 | 826,0 / 835,3 |

Doğruluk: `tests/test_vk_inkling.py` 3/3 (oracle ile, gerçek GPU). Tavana (~123 tok/s) göre decode ~%58'den ~%62'ye.

### 30.2 Tembel bariyer (2026-12-10) [D]

ARCHITECTURE 5.3.12: istenen compute bariyeri yalnız sonraki dispatch son bariyerden beri bağlanmış bir tampona
dokunuyorsa kaydedilir. Sayım (Lavapipe, küçük Inkling, `scratch/barrier_count_run.sh`): `--fast`'ta istenen
bariyerlerin ~%21,5'i atlanabilir (86/400; sayım temkinli).

Ölçüm (RX 6700 XT, Inkling UD-IQ2_XXS `--fast --kv-q8`, aynı exe `ODANA_VK_LAZY_BARRIER=0/1` dönüşümlü):

| Ölçüm | kapalı | açık |
|---|---|---|
| decode ~7,4K bağlam (3 tur) | 72,46 / 72,52 / 72,52 | **73,38 / 73,38 / 73,32 (+%1,2)** |
| tg128 @ d0 (2 tur) | 76,36 / 76,14 | 77,18 / 77,30 |
| tg128 @ d1024 | 74,81 / 74,80 | 75,71 / 75,72 |
| pp512 @ d0 | 776,0 / 776,1 | 784,5 / 786,5 |
| pp512 @ d1024 | 835,0 / 831,7 | 844,1 / 844,3 |

Doğruluk: gerçek GPU'da (Windows derlemesi) Vulkan testleri 87 + 76 + 59 = 222/222 tembel bariyerle geçti
(Inkling, MoE, döngü denetleyicisi, depth_mix, Qwen3.5, dikkat çekirdekleri, görüntü, quant türleri).

Ayrı bulgu (bu değişiklikten önce de var, `5bc6052`): Lavapipe'ta (`ODANA_TEST_DEVICE=lavapipe`)
`test_vk_moe.py` `decode-loop` durumları ve `test_vk_inkling.py` `odana_kernel_check` / `odana_eval` çöküyor
(segfault, -11). Tam takım bu testleri varsayılan olarak gerçek GPU'da koşuyor, bu yüzden görülmemişti.

Bu oturumda Inkling decode (~7,4K bağlam, CLI): 66,2 → **73,4 tok/s** (+%11); tg128 @ d0 ~70 → ~77; tavanın (~123)
~%60'ı. Sunucu yolunda ayrıca logit okuma düzeltmesi (RESEARCH 30): 49,9 → 65,2 (LinearMany ve tembel bariyer
öncesi).

### 30.3 DepthMix ara tamponu dönüşümlü + gecenin toplamı (2026-12-10) [D]

`depth_partials_` iki tampon, çağrı başına dönüşümlü (ARCHITECTURE 5.3.12): Inkling'in mesaj ve dikkat karışımları
artık ortak tampon yüzünden beklemiyor. Decode ~7,4K bağlam (3 tur): 73,38 / 73,39 / 73,33 → **73,92 / 73,96 /
73,97 tok/s (+%0,8)**. Testler gerçek GPU'da: `test_vk_depth_mix`, `test_vk_inkling`, `test_vk_loop_control` 43/43.

**Sunucu yolu, gecenin başı (`5bc6052`) ile sonu** (`scratch/server_decode_bench.py`, Inkling UD-IQ2_XXS, ~7,4K
bağlam, 200 token, dönüşümlü 2 tur):

| | önce | sonra |
|---|---:|---:|
| greedy | 50,30 / 50,50 | **73,75 / 73,76 (+%46)** |
| sıcaklık 0,7 | 47,67 (RESEARCH 30) | **70,02** |

Kaynaklar: logit okuma tamponu (30), greedy'de logit okumama, `LinearMany` (30.1), tembel bariyer (30.2), dönüşümlü
DepthMix tamponu. Inkling decode tavanın (~123 tok/s) ~%60'ında; hedef %80.

### 30.4 Q8_0 matvec DP4A denemesi: alınmadı (2026-12-10) [D]

RESEARCH 23.2'deki "~0,8 ms kazanç olabilir" tahmini denendi: `linear_q8_0_dp4a.comp` (Q8_1 giriş,
`dotPacked4x8EXT`, `4314310`). Testler geçti (gerçek GPU: quant türleri 18, model 98, diğer 132). Ölçüm (Inkling
decode ~7,4K bağlam, dönüşümlü):

| Çekirdek | tok/s |
|---|---|
| FP32 `linear_q8_0` (temel) | 73,92 / 73,99 / 74,00 |
| DP4A, şerit başına 2 int8 dörtlüsü | 72,74 / 72,80 / 72,80 (−%1,6) |
| DP4A, şerit başına 1 dörtlü | 72,26 / 72,19 (−%2,4) |

Geri alındı (`7f13c36`, `git revert`). FP32 çekirdek bu kartta zaten okuma tavanına yakın (23.2: 290–325 GB/s).
X okuması L1'den geliyor, darboğaz değil. DP4A sürümü 34 baytlık hizasız blokları 2 bayt hizalı yüklemelerle
okuyor; bunun maliyeti kazancı aşıyor. Yeniden denenecekse önce ağırlıkları yükleme anında 36 bayta hizalayan
(repack) bir düzen düşünülmeli.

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

## 33. Toplu benchmark yenilemesi: odana ve llama.cpp, dört model (2026-12-10) [D]

RX 6700 XT. odana `be19997` (`odana_vk.exe MODEL x --vulkan --fast --bench --depth 8192`; Inkling `--kv-q8`),
llama.cpp b12628 (`llama-bench.exe -p 512 -n 128 -d 0,8192 -fa 0,1`, F16 KV). Betik: `scratch/bench_all.ps1`.
llama.cpp sütunu `-fa 0` / `-fa 1`'in iyisi. Birim token/s.

**Ölçüm koşulu uyarısı:** ilk koşuda Opera (0,67 GB), Steam (0,51 GB) ve masaüstü (0,88 GB) GPU belleği tutuyordu.
llama.cpp bundan çok etkilendi (Qwen3.5-9B tg128 60 → 11,5; Inkling IQ2_XXS pp512 @ d8192 351 → 166), odana az
(9B tg128 60,4 → 57,1). Qwen3.5-9B ve llama.cpp Inkling IQ2_XXS satırları uygulamalar kapatılıp yeniden ölçüldü
(yalnız masaüstü 0,69 GB). Qwen3.5-4B ve Q2_K_XL satırları ilk koşudan; llama.cpp Q2_K_XL'in d8192 satırları
baskı altında kalmış olabilir.

| Model / test | odana | llama.cpp | Oran | odana 07.12 (b. 22) |
|---|---|---|---|---|
| **Qwen3.5-4B Q4_K_M** pp512 | 1824 | 1420 | 1,28× | 1836 |
| tg128 | 101,5 | 95,9 | 1,06× | 105,0 |
| pp512 @ d8192 | 1382 | 1177 | 1,17× | 1382 |
| tg128 @ d8192 | 94,4 | 82,7 | 1,14× | 97,4 |
| **Qwen3.5-9B Q4_K_M** pp512 | 996 | 770 | 1,29× | 985 |
| tg128 | 60,4 | 60,2 | 1,00× | 62,1 |
| pp512 @ d8192 | 853 | 693 | 1,23× | 838 |
| tg128 @ d8192 | 58,0 | 54,2 | 1,07× | 59,4 |
| **Inkling 2 Mini UD-IQ2_XXS** pp512 | 799 | 458 | 1,74× | 731 |
| tg128 | 75,0 | 42,3 | 1,77× | 62,6 |
| pp512 @ d8192 | 797 | 351 | 2,27× | 726 |
| tg128 @ d8192 | 73,8 | 35,0 | 2,11× | 59,9 |
| **Inkling 2 Mini UD-Q2_K_XL** pp512 | 796 | 453 | 1,76× | — |
| tg128 | 72,9 | 41,7 | 1,75× | — |
| pp512 @ d8192 | 816 | 156 (?) | — | — |
| tg128 @ d8192 | 69,4 | 29,5 (?) | — | — |

**Sonuç:**
- Inkling decode 3 günde %20–23 arttı (RESEARCH 30–32'deki düzeltmeler: lazy barrier, DepthMix çift scratch, MXFP4).
  d8192'de 73,8 tok/s = ~123 tok/s tavanının **%60**'ı (07.12: %49). %80 hedefine (~98) ~24 tok/s var.
- Qwen3.5-9B decode'da llama.cpp ile **başa baş** (1,00×, d8192'de 1,07×): bu modelde decode üstünlüğü yok. 4B'de
  %6–14 önde. 9B'nin decode yolu ayrı bir iş kalemi.
- Qwen 4B'deki ~%3 düşüş (105 → 101,5) ilk koşunun bellek baskısı altında ölçüldü; temiz tekrar yapılmadı, gerileme
  olup olmadığı açık.
- llama.cpp `-fa 1` derin prefill hatası sürüyor (`state_seq_set_data: failed to restore kv cache`).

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


## 37. Model başına elle optimizasyon: genel bir optimizasyon sorunu olarak literatür (2026-12-19)

Soru: yeni her model (Qwen4 gibi) neden ayrı bir optimizasyon gecesi istiyor; büyük projeler ve CS literatürü aynı
sorunu ("iş yükü × donanım × çekirdek" çarpımı) nasıl çözüyor? Kaynaklar arama sonucu başlık/özetten doğrulandı [D];
tam metin okunmadı.

| Yaklaşım | Kaynak | Fikir | Bize karşılığı |
|---|---|---|---|
| Ampirik otomatik ayar (AEOS) | ATLAS, Whaley–Petitet–Dongarra, *Parallel Computing* 27 (2001); https://www.netlib.org/utk/people/JackDongarra/pdf/atlas-sc98.pdf [D] | Elle ayar "aylarca uzman emeği"; parametre uzayı kurulum anında ölçülerek aranır, satıcı BLAS'ına eşit/üstün | `matvec_rows`, split-K eşiği, karo boyutu elle denendi |
| Planlayıcı + "wisdom" | FFTW, Frigo–Johnson, *Proc. IEEE* 2005; https://math.mit.edu/~stevenj/papers/FrigoJo05.pdf [D] | Problem (boyut) → kurallarla ayrıştır, adayları ölç, en iyi planı **problem başına** sakla ve yeniden kullan; hızlı "makul plan" modu da var | Ayarlarımız GPU başına tek ve global; şekil başına değil |
| Problem-config anahtarlı perf DB | MIOpen PerfDb (sistem + kullanıcı DB, `miopen.udb`, `MIOPEN_FIND_ENFORCE`); https://rocm.docs.amd.com/projects/MIOpen/en/latest/perfdatabase.html [D] | Ayar, tensör tanımlarının belirlediği "problem configuration" başına; bilinenler hazır gelir, yeni anahtar ilk görüldüğünde aranır | Doğrudan uygulanabilir model |
| Algoritma / zamanlama ayrımı | Halide, Ragan-Kelley vd., PLDI 2013; https://people.csail.mit.edu/jrk/halide-pldi13.pdf [D] | Ne hesaplandığı ile nasıl (karo, paralellik, sıra) ayrı; zamanlama uzayında arama | Çekirdeklerimiz (işlem × tip × düzen) başına elle yazılı: ayrı gate/up = 20 yeni SPIR-V |
| Mikro-çekirdek çerçevesi | BLIS, Van Zee–van de Geijn, *ACM TOMS* 41(3) 2015; https://www.cs.utexas.edu/~flame/pubs/blis1_toms_rev3.pdf [D] | Taşıma işi tek mikro-çekirdeğe + blok boyutlarına iner; döngüler/paketleme çerçeveden | Quant çözme = mikro-çekirdek, matvec/GEMM/dikkat iskeleti ortak |
| Öğrenen maliyet modeli + arama | Ansor (TVM), Zheng vd., OSDI 2020; https://www.usenix.org/conference/osdi20/presentation/zheng [D] | Hiyerarşik arama uzayı + evrimsel arama + öğrenen maliyet modeli; alt grafları uçtan uca kazanca göre önceliklendiren görev zamanlayıcı | Önceliklendirme fikri: ayar bütçesi en çok ms kaybettiren işleme |
| Ortak derleyici altyapısı | MLIR, Lattner vd., CGO 2021; https://arxiv.org/abs/2002.11054 [D] | N çerçeve × M donanım için N derleyici yazmak yerine ortak çok seviyeli IR | Bizim ölçekte tam derleyici gereksiz; ders: dönüşümleri tek yerde topla |
| GPU çekirdek ayarlayıcı | Kernel Tuner, van Werkhoven, *FGCS* 90 (2019) 347–358; https://github.com/KernelTuner/kernel_tuner [D] | Çekirdeği izole ölçen, 20+ arama algoritmalı dış ayarlayıcı | Arama motoru tasarımı için örnek |
| Performans modeli (teşhis) | Roofline, Williams–Waterman–Patterson, *CACM* 2009; https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html [D] | İşlem yoğunluğuna göre bellek/hesap tavanı; "kusursuz değil, yol gösterici" | `--roofline` var; işlem başına değil, global kullanıyoruz |
| Hiyerarşik darboğaz teşhisi | Top-Down, Yasin, ISPASS 2014, doi:10.1109/ISPASS.2014.6844459 [D] | Zamanı hiyerarşik kategorilere böl, en büyük kategoriden in | Bizim ablasyon dökümü (RESEARCH 36) bunun elle hali |
| Sessiz optimizasyon hatası | Optimization Coaching, St-Amour–Tobin-Hochstadt–Felleisen, OOPSLA 2012; https://users.cs.northwestern.edu/~stamourv/papers/optimization-coaching.pdf [D]; JS sürümü ECOOP 2015 ("optimizers fail silently") | Derleyici neyi optimize edemediğini ve neden olduğunu söylemeli | Grup 8 → seri dikkat, 256 uzman → yanlış sıralama, hiçbiri haber vermedi |
| Performans uçurumları | JIT performans hataları (arXiv 2603.06551), deopt (arXiv 2203.02340) [D] | Hızlı yol hatasız yavaş yola düşer; ayrıca test edilmeli | Aynı sınıf hata |
| Sürekli performans regresyon tespiti | Daly vd., ICPE 2020 (MongoDB, E-Divisive değişim noktası); https://arxiv.org/abs/2003.00584 [D] | Eşik tabanlı uyarı yetmedi; CI'da değişim noktası tespiti yanlış pozitifi çok düşürdü | Bir modeldeki ayar başka modeli bozabilir; şu an elle fark ediliyor |
| İşlem × arka uç kapsam matrisi | llama.cpp `test-backend-ops` (test / perf / grad modları), `docs/ops.md` (`test-backend-ops support --output csv`) [D, ayna kopyalardan] | Her işlem/şekil için arka uç desteği ve hız ayrı ölçülür, tablo üretilir | `--plan` + kapsam testi fikrinin endüstri örneği |

**İlk uygulama: kayıp ms raporu (ARCHITECTURE 16.4, 2026-12-19) [D] (bu makinede ölçüm).**
- **Boyuta göre okuma tavanı** (RX 6700 XT, her tur daha önce okunmamış bölge, yalıtılmış tek dispatch): 64 KiB
  **9,5**, 256 KiB 34,3, 1 MiB 106, 4 MiB 146, 16 MiB 302, 64 MiB 348, 512 MiB 379 GB/s. Eski "decode tavanı ~200
  tok/s" hesabı yalnız son değeri kullanıyordu; uzman dilimleri (≈ 0,3 MB) 34–106 GB/s bölgesinde.
- **Eski profil yanıltıyordu:** `TOP_OF_PIPE` başlangıç damgası yüzünden 64×2048 Q8_0 matvec çağrı başına 97 µs
  görünüyordu; yalıtılmış ölçümde **7,7 µs**. `moe_route_softmax`'ın 45 µs'si ise gerçek.
- **Qwen4 8K decode, kayba göre ilk sıralar** (adım başına µs; verim = aynı baytın yalıtılmış tavanı / süre):
  `moe_down` 3274 (%25), `moe_proj_up` / `gate` 2731 / 2711 (%27), GDN giriş izdüşümü `linear_q4k_dp4a`
  12288×2048 3624 (%48), **`moe_route_softmax` 1810 (%9)**, `hc_norm` 1248 (%27), `attention_dec_kv8` 349 (%12).
  Dense matvec'ler %58–90. Sonuç: önce MoE uzman çekirdekleri ve yönlendirme softmax'ı (tek iş grubunda 256 uzman için
  sıralama döngüsü), sonra `hc_norm`.

**Ortak sonuç:** literatür sorunu tek bir şeyle değil dört katmanla çözüyor: (1) **ölçülebilir hedef** (işlem başına
performans modeli), (2) **görünür kararlar** (hangi yol seçildi, neden düşüldü), (3) **problem başına saklanan ampirik
arama** (ATLAS/FFTW/MIOpen), (4) **algoritma ile zamanlamanın ayrılması** (Halide/BLIS), artı (5) **çok iş yüküne karşı
sürekli regresyon kontrolü**. Hiçbiri gerçekten yeni bir algoritmayı (QSA gibi) bedavaya getirmiyor; Ansor bile arama
uzayının elle tasarlanmasını gerektiriyor.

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
