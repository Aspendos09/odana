# Od Ana (`odana`)

> **English summary.** odana is an LLM inference engine written from scratch in C++20, with hand-written Vulkan
> compute shaders and no runtime dependency on ggml or llama.cpp. It runs GGUF models, ships an OpenAI- and
> Anthropic-compatible local server (tool calls, image input, conversation cache), and on an AMD RX 6700 XT it
> measures 1.0-2.3x llama.cpp's speed on the models below. A second target is the browser: WASM + WebGL2 + Web
> Workers from a `file://` page, with nothing installed. The documentation is in Turkish.

Adını Türk mitolojisindeki ateş ve ocak ana tanrıçası Od Ana'dan alır: modelin içinde yanan ateş, her makinede
yakılabilen ocak.

**odana**, sıfırdan yazılmış bir LLM çıkarım motorudur. Tek bir C++20 çekirdekten iki ürün çıkar:

- **Yerel motor:** Vulkan ile GPU'da (AMD, NVIDIA, Intel; Windows ve Linux), komut satırı aracı ve OpenAI/Anthropic
  uyumlu bir sunucu. Hedef, kodlama ajanları gibi uzun promptlu, çok turlu, araç çağıran iş yüklerinde
  `llama-server`'dan **ölçülerek** hızlı olmak.
- **Tarayıcı motoru:** WASM + WebGL2 + Web Worker. Bir HTML dosyası `file://`'dan açılır, hiçbir şey kurulmaz.
  WebGPU ya da `shader-f16` olmayan makinelerde de (Linux + NVIDIA + X11, eski kartlar, uzak masaüstü) GPU'yu ya da
  bütün CPU çekirdeklerini kullanmak için.

Çalışma anında ggml'e ya da llama.cpp'ye bağımlı değildir: GGUF okuyucu, nicemleme çözücüleri, model grafikleri ve
70'ten fazla Vulkan gölgelendiricisi bu depodadır. llama.cpp yalnızca doğruluk ve hız için referans olarak kullanılır.

## Öne çıkanlar

- **Hız llama.cpp'ye karşı ölçülür.** Her optimizasyon donanım tavanına (`odana_vk --roofline`) ve llama.cpp'ye karşı
  ölçülüp doğruluk kapısından geçerek girer; tutmayan denemeler de kayıtlıdır
  ([docs/NEGATIVE_RESULTS.md](docs/NEGATIVE_RESULTS.md)).
- **İki hassasiyet yolu:** `exact` (FP32, CPU referansına karşı `1e-3` içinde test edilir) ve `--fast` (FP16 KV, int8
  DP4A `Q8_1` ve FP16 GEMM; aynı GPU'da çalıştırmadan çalıştırmaya deterministik).
- **Uzun bağlam:** FlashAttention tarzı prompt dikkati, bölünmüş KV ile decode dikkati, `--kv-q8` (Q8_0 KV) ve
  `--kv-turbo` (4,25 bitlik Hadamard + Lloyd-Max KV). Inkling 2 Mini 64K bağlamla 12 GB'a sığar.
- **Yerel sunucu (`odana_server`):** `/v1/chat/completions` (OpenAI) ve `/v1/messages` (Anthropic) uç noktaları,
  araç çağrıları ve onarımı, `image_url` ile görüntü girdisi, düşünme bütçesi, sohbet önbelleği (RAM ve disk; bir
  sohbete dönüldüğünde prompt yeniden işlenmez).
- **Çapraz derleme:** Zig ile tek Linux makinesinden Linux, Windows (`.exe`) ve `aarch64` (Raspberry Pi 5) ikilileri.
- **GPU'suz testler:** pytest takımı Chromium'u `--disable-gpu` ile (WebGL için SwiftShader) ve Vulkan'ı Lavapipe
  ile koşar; sonuçlar her makinede aynıdır.

## Desteklenen modeller

| Mimari (GGUF `general.architecture`) | Örnek model | Yürütücü / Durum |
|---|---|---|
| `qwen3` | Qwen3-1.7B | `GraphModel`: CPU, WebGL2, Vulkan |
| `qwen35` (+ Bonsai / Halos) | Qwen3.5-4B, Qwen3.5-9B, Halos | `GraphModel`: CPU, Vulkan; görüntü girdisi (`--mmproj`) |
| `gemma4` | Gemma 4 | `GraphModel`: CPU, Vulkan |
| `inkling2` (MoE) | Inkling 2 Mini | Özel sınıf + `blocks/`: Vulkan; görüntü girdisi |
| `dory2`, `qwen4exp` | Dory 2.0, Qwen4-35B-A3B | Özel sınıf + `blocks/`: CPU, Vulkan |
| Yeni Transformer / hibrit GGUF | Bilinen bloklardan oluşanlar | `GraphModel`: **0 satır C++** (`tools/onboard.py`) |

Ağırlık türleri: `F32`, `F16`, `BF16`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` ve Inkling dosyalarının kullandığı i-quant'lar
(`IQ2_XXS`, `IQ3_S`, `IQ4_XS`) ile `MXFP4`. Model dosyaları bu depoya girmez; yayıncılarına aittir.

## Hız

AMD Radeon RX 6700 XT (12 GB), Windows, Vulkan. odana `--fast`, llama.cpp b12628 (`llama-bench`, F16 KV, `-fa 0` ve
`-fa 1`'in iyisi). Birim token/s; `pp512` = 512 tokenlik prompt, `tg128` = 128 token üretim, `@ d8192` = 8192 token
bağlamdan sonra. Kaynak ve koşullar: [docs/RESEARCH.md bölüm 33](docs/RESEARCH.md) (2026-12-10).

| Model | Test | odana | llama.cpp | Oran |
|---|---|---:|---:|---:|
| Qwen3.5-4B Q4_K_M | pp512 | 1824 | 1420 | 1,28× |
| | tg128 | 101,5 | 95,9 | 1,06× |
| | pp512 @ d8192 | 1382 | 1177 | 1,17× |
| | tg128 @ d8192 | 94,4 | 82,7 | 1,14× |
| Qwen3.5-9B Q4_K_M | pp512 | 996 | 770 | 1,29× |
| | tg128 | 60,4 | 60,2 | 1,00× |
| | pp512 @ d8192 | 853 | 693 | 1,23× |
| | tg128 @ d8192 | 58,0 | 54,2 | 1,07× |
| Inkling 2 Mini UD-IQ2_XXS | pp512 | 799 | 458 | 1,74× |
| | tg128 | 75,0 | 42,3 | 1,77× |
| | pp512 @ d8192 | 797 | 351 | 2,27× |
| | tg128 @ d8192 | 73,8 | 35,0 | 2,11× |

Kalite: Inkling 2 Mini (UD-IQ2_XXS) `odana_server` üzerinden HumanEval+ pass@1 **0,823** (RESEARCH bölüm 31).
Ölçümler tek bir kartta yapıldı; başka GPU'larda sonuç farklı olabilir.

## Başlarken

Gerekenler: Linux ya da WSL, [Zig 0.17.1](https://ziglang.org/download/) (C++ derleyicisi olarak; varsayılan yol
`~/.local/opt/zig-x86_64-linux-0.17.1/zig`, `ZIG` ortam değişkeniyle değiştirilir), Vulkan derlemesi için
`glslangValidator` (`GLSLANG` ile), testler için Python 3.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt

.venv/bin/python tools/build.py native       # dist/odana, dist/odana_server (CPU)
.venv/bin/python tools/build.py vulkan       # dist/odana_vk (Linux, Vulkan)
.venv/bin/python tools/build.py vulkan-win   # dist/odana_vk.exe, dist/odana_server.exe (Windows, Vulkan)
.venv/bin/python tools/build.py web          # dist/engine_demo.html (tarayıcı motoru, tek dosya)
```

Komut satırından bir soru:

```bash
dist/odana_vk model.gguf "Türkiye'nin başkenti neresidir?" 128 --vulkan --fast
dist/odana_vk model.gguf x --vulkan --fast --bench        # pp512 / tg128 ölçümü
```

Yerel sunucu. GPU'lu sunucu Windows derlemesindedir (`odana_server.exe --vulkan`); Linux'ta `dist/odana_server`
CPU ile çalışır.

```bash
odana_server.exe model.gguf --vulkan --fast --kv-q8 --ctx 65536 --port 8080
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Merhaba!"}]}'
```

### Yeni model ekleme (`tools/onboard.py`)

Yeni bir GGUF geldiğinde elle C++ grafiği yazmadan önce otomatik onboarding çalıştırılır
([docs/ARCHITECTURE.md bölüm 16.8 ve 18](docs/ARCHITECTURE.md)):

```bash
# Başlıktan ModelRecipe çıkarımı (ağırlık baytı okumaz)
./zig-out/odana model.gguf --recipe --json

# Tek komut: recipe → plan → (opsiyonel) tune → süreç-içi KL kapısı → bench
.venv/bin/python -m tools.onboard model.gguf \
  --exe ./zig-out/odana_vk --device-profile rdna2 --ctx 4096 --verify

# Quant türleri / build.zig / vk_select.h tutarlılık denetimi
python3 tools/gen_shaders.py --check
```

`GraphModel` blokları kapsıyorsa **0 satır C++** gerekir. Eksik yöntem (`NEEDS_NEW_OP`) varsa yeni model sınıfı açmak
yerine yalnız o yöntem `core/models/blocks/` altına eklenir.

Bütün bayraklar `odana_server` argümansız çalıştırılınca listelenir. Testler:

```bash
.venv/bin/pytest                                         # GPU'suz; gerçek modelleri okuyan testler hariç
.venv/bin/pytest -m real_models                          # ~/models altındaki GGUF dosyalarıyla
```

## Mimari

```mermaid
flowchart LR
    GGUF["GGUF dosyası"] --> CORE["core/: gguf, ModelRecipe / GraphModel<br/>+ core/models/blocks/, nicemleme, görüntü/ses"]
    CORE --> CPU["CPU arka ucu"]
    CORE --> WGL["WebGL2 arka ucu<br/>(web/)"]
    CORE --> VK["Vulkan arka ucu<br/>(native/vulkan, GLSL compute)"]
    CPU & VK --> CLI["odana / odana_vk (CLI)"]
    CPU & VK --> SRV["odana_server<br/>OpenAI + Anthropic API"]
    CPU & WGL --> WEB["engine_demo.html<br/>(file://, kurulumsuz)"]
```

Model kodu arka ucu bilmez, arka uçlar modeli bilmez. Ayrıntılar
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)'de.

| Klasör | İçerik |
|---|---|
| `core/` | GGUF okuyucu, model grafikleri, nicemleme çözücüleri, görüntü ve ses ön işleme |
| `native/` | CLI, sunucu, Vulkan arka ucu ve gölgelendiriciler, Windows parçaları |
| `web/`, `probe/` | Tarayıcı motoru ve donanım ölçüm sayfası |
| `kernels/` | WASM SIMD ölçüm çekirdeği |
| `tests/` | pytest takımı: CPU referansları, oracle'lar, sunucu testleri |
| `tools/` | Onboarding (`onboard.py`), shader üretici/denetim (`gen_shaders.py`), derleme (`build.py`), sürüm paketi (`make_release.py`), test koşucusu |
| `experiments/negative/` | Ölçülüp geri alınan optimizasyon yamaları ve sonuçları |

## Belgeler

| Doküman | İçerik |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Mimari, modüller, arka uçlar, doğruluk stratejisi |
| [docs/RESEARCH.md](docs/RESEARCH.md) | Ölçümler, araştırma bulguları ve kaynaklar |
| [docs/PERFORMANCE_LIMITS.md](docs/PERFORMANCE_LIMITS.md) | RX 6700 XT'de çekirdek başına donanım tavanları |
| [docs/PERFORMANCE_LIMITS_RPI5.md](docs/PERFORMANCE_LIMITS_RPI5.md) | Raspberry Pi 5 için aynı hesap |
| [docs/NEGATIVE_RESULTS.md](docs/NEGATIVE_RESULTS.md) | Tutmayan optimizasyonlar ve nedenleri |
| [docs/SERVER_TUNING.md](docs/SERVER_TUNING.md) | llama-server ölçüm planı |

## Durum

Erken aşamada ve hızla değişen bir proje. Ölçümlerin çoğu tek bir AMD RDNA2 kartta yapıldı; çekirdek
parametreleri başka mimariler için ayarlanabilir olsa da oralarda henüz ölçülmedi. Tarayıcı motoru deneyseldir.

## Lisans

MIT ([LICENSE](LICENSE)). llama.cpp/ggml'den uyarlanan parçalar ve stb_image kendi lisanslarıyla:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
