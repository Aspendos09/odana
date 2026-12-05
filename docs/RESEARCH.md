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
