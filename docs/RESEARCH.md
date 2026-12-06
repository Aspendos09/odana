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
- **`HeadNormRopeQK`:** dikkat katmanlarında q ve k'nin `head_norm_rope` geçişleri arasında bariyer yok (8 bariyer):
  tg128 103,9 → **104,2**, d1024 101,7 → **102,1**.
- **Negatif: DeltaNet + gated norm birleştirme** (decode, head'i son bitiren iş grubu normu ve Q8_1'i yazar; 24 bariyer
  kalkar): 104,18 → 104,24 / 102,11 → 102,09, fark yok. Geri alındı.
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
