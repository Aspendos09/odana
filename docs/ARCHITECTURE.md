# Od Ana: mimari

Durum: **tasarım aşaması (2026-12-04).** Bu dokümanda anlatılanlardan şimdilik yalnızca `kernels/q4.cpp` (ölçüm
çekirdeği, `tests/test_kernels_q4.py` ile test edildi) ve `tools/build.py` (iki WASM derlemesi) yazıldı. Ölçüm sayfası
(`probe/`) ve motorun kendisi önce testleri yazılarak geliştirilecek. Tasarım değiştiğinde önce bu doküman güncellenir. Kod İngilizce, doküman Türkçe.

Motor tek başına bir projedir: web sayfalarına ve yerel uygulamalara derlenmiş çıktısıyla gömülür (bölüm 15).
Kendisini kullanan uygulamaların kodunu bilmez.

## 1. Ne ve neden

Tek bir çekirdekten iki ürün çıkacak:

| Ürün | Nerede | Amaç |
|---|---|---|
| **Tarayıcı motoru** | Bir web sayfasının içinde, `file://`, kurulumsuz | wllama'nın çalışmadığı makinelerde (aşağıda) GPU'yu ya da bütün CPU çekirdeklerini kullanmak |
| **Yerel motor** | Ev kurulumu (Windows + AMD RX 6700 XT 12 GB), şirket (Linux + RTX 4060 8 GB) | Panel iş yükünde (uzun prompt, kısa cevap, çok tur) llama-server'dan daha hızlı olmak; **ölçülürse** |

### 1.1 Tarayıcıda bugün çalışmayan yerler

Tarayıcıda yerel model çalıştırmanın bugünkü yaygın yolu `wllama` (llama.cpp WASM + ggml-webgpu):

| Ortam | WebGPU | `shader-f16` | wllama bugün |
|---|---|---|---|
| Windows + güncel AMD/NVIDIA/Intel, Chrome/Edge/Brave | var (D3D12) | çoğunlukla var | GPU'da çalışır |
| Windows, eski kart (ör. GTX 10xx) ya da dizüstüde tümleşik kart seçilmiş | var | çoğu zaman yok | **sessizce CPU, tek çekirdek** |
| Linux + NVIDIA, X11 ya da 2024-05 öncesi sürücü | **yok** (Chrome engel listesi) | - | **CPU, tek çekirdek** |
| Linux + NVIDIA, Wayland, yeni sürücü, Chrome 155+ | var | var | GPU'da çalışır |
| Linux, Firefox | yalnız Nightly'de | - | **CPU, tek çekirdek** |
| Uzak masaüstü / sanal makine | genellikle yok | - | **CPU, tek çekirdek** |

İki kök neden var, ikisi de bizim kodumuzda değil:
1. ggml-webgpu `shader-f16` olmadan GPU aygıtı kurmuyor (llama.cpp #23844, PR #23879: f32 yolu yok).
2. `file://` sayfası çapraz köken yalıtımlı değil: `SharedArrayBuffer` yok, dolayısıyla WASM iş parçacığı da yok.
   İncelenen bütün motorlar bundan etkileniyor (wllama, ONNX Runtime Web; WebLLM'in ise CPU yolu yok).

Başka motorlar bu boşluğu kapatmıyor. WebLLM'in `q4f32_1` Qwen3.5 modelleri f16 istemiyor, ama WebGPU istiyor ve MLC
biçiminde derlenmiş ağırlık gerektiriyor. ONNX Runtime Web'in WASM yolu `file://`'da tek iş parçacığıyla çalışıyor.
WebGL2 üstünde LLM çalıştıran bakımlı bir motor bulunamadı.

Tarayıcı motoru aynı GGUF dosyasını iki yeni arka uçla çalıştıracak:
- **WebGL2:** WebGPU kapalı olsa da GPU'yu kullanır. WebGL2 her masaüstü tarayıcıda varsayılan olarak açık, Linux +
  NVIDIA + X11 dahil.
- **Çok çalışanlı CPU:** `SharedArrayBuffer` olmadan bütün çekirdekleri kullanır. Ağırlıklar Web Worker'lara bölünür,
  çalışanlar yalnızca küçük vektörleri `postMessage` ile değiş tokuş eder.

wllama'nın WebGPU-f16 yolu çalıştığı yerde en hızlı yol olarak kalır; motor onun yerine değil, **yanına** gelir. Panel
önce WebGPU-f16'yı, sonra WebGL2'yi, en son CPU çalışanlarını dener.

### 1.2 Yerel motorda hedef: ölçülmüş kazanç

llama.cpp genel amaçlı ve çok iyi optimize edilmiş bir motor. Onu her yerde geçmek hedef değil. Bizim iş yükümüze özgü
şu noktalarda kazanç **olabilir**. Her biri önce ölçülecek bir hipotez:

| # | Hipotez | Nasıl ölçülür |
|---|---|---|
| H1 | Hibrit modellerde (Qwen3.5, Bonsai) çok turlu sohbette önek yeniden kullanılmıyor. llama-server'ın `--checkpoint-min-step` varsayılanı 8192 token; bizim promptlarımız 4-16k | Aynı konuşmanın 2. turunun prompt süresi; önce yalnız sunucu bayraklarıyla (`docs/SERVER_TUNING.md`) |
| H2 | Gated DeltaNet prompt işleme Vulkan'da parçalı (chunked) çekirdekle daha hızlı olabilir | `llama-bench -p 4096` ve katman profili |
| H3 | Bonsai'nin üçlü ağırlıkları için yalnız toplama/çıkarma yapan çekirdekler (PrismML kendi çalışma zamanında H200'de 150'ye karşı 109 tok/s diyor) | Aynı dosyayla tg/pp |
| H4 | Panel araçlarının sabit sistem metni ve araç tanımları için kalıcı önek önbelleği (diskten yükleme) | İlk tur prompt süresi |

H1 ve H4, motor yazmadan llama-server bayraklarıyla da test edilebilir; önce öyle test edilir. Yerel motora yalnızca
ölçülmüş bir boşluk için yatırım yapılır. İnternet araştırması (`RESEARCH.md` bölüm 5-6) da bunu destekliyor:
"llama.cpp'den hızlı" iddialarının çoğu toplu iş 1 çözümleme rakamı ve bağımsız doğrulanmamış. Bizim iş yükümüzde en
büyük kayıp, hibrit modellerde her turda promptun baştan işlenmesi (llama.cpp #22384: 12k token ≈ 11 s; denetim
noktasıyla 115 ms). DeltaNet anlık görüntü desteği llama.cpp `b12676`'da geldi; evdeki sürüm `b12628`.

## 2. Hedef model aileleri

Sıra, ürün değerine ve ortak işlemlere göre belirlendi: ana model ince ayarlı bir Qwen3.5-4B; Bonsai aynı `qwen35`
grafiğini kullanıyor; Gemma 4 ayrı bir grafik; Inkling en karmaşığı ve tarayıcıya sığmıyor.

| Sıra | Aile | GGUF mimarisi | Boyut | Tarayıcı | Yerel |
|---|---|---|---|---|---|
| 1 | Qwen3.5 2B / 4B / 9B (ve ince ayarlarımız) | `qwen35` | 1,3 / 2,7 / 5,7 GB | 2B, 4B (9B WebGL2'de belki) | evet |
| 2 | Ternary Bonsai 2.5 27B | `qwen35` (64 blok) + Q2_0 üçlü | 7,25 GB | hayır (bellek) | evet |
| 3 | Gemma 4 E2B / E4B / 12B | `gemma4` | 2,8 / 4,6 / 7,2 GB | E2B, E4B | evet |
| 4 | Inkling 2 Mini | `inkling2_loop` | 8,5 GB (UD-IQ2_XXS) | hayır | evet |

### 2.1 Qwen3.5 (`qwen35`)

Kaynak: `Qwen/Qwen3.5-4B` `config.json`, llama.cpp `src/models/qwen35.cpp` (master, 2026-12-04).

| Alan | 4B değeri |
|---|---|
| Gizli boyut | 2560 |
| FFN ara boyutu | 9216, SwiGLU: `down(silu(gate(x)) * up(x))` |
| Katman | 32 = 8 × (3 Gated DeltaNet + 1 Gated Attention); tam dikkat katmanları 3, 7, ..., 31 |
| Gated Attention | 16 Q başı, 4 KV başı (GQA), baş boyutu 256, RoPE yalnız ilk 64 boyutta, θ = 1e7, MRoPE bölümleri [11, 11, 10] |
| Gated DeltaNet | 16 QK başı, 32 V başı, baş boyutu 128, nedensel konvolüsyon çekirdeği 4 |
| Sözlük | 248 320 (gömme ve çıkış katmanı ortak) |
| RMSNorm ε | 1e-6 |

Her katman: `x += Karıştırıcı(RMSNorm(x))`, sonra `x += FFN(RMSNorm(x))`.

**Gated DeltaNet (doğrusal dikkat) katmanı**, bir token için:
1. `qkv, z = W_qkvz · x` (q, k: 16 × 128; v: 32 × 128; z: 32 × 128), `a, b = W_ba · x` (32 + 32).
2. `qkv` üzerinde 4 uzunluklu nedensel konvolüsyon (son 3 tokenin durumu saklanır), sonra SiLU.
3. q ve k her başta L2 ile normalize edilir (ağırlıksız).
4. `β = sigmoid(b)`, `g = A · softplus(a + dt_bias)` (GGUF'ta `A = -exp(A_log)` olarak saklı), `α = exp(g)`.
5. Her V başı için durum `S` (128 × 128) güncellenir, her k başını iki v başı paylaşır:
   `S ← α·S + β · k ⊗ (v − α·Sᵀk)`, çıktı `o = Sᵀ q`. (q'nun `1/√128` ile ölçeklenip ölçeklenmediği llama.cpp
   `delta-net-base.cpp`'den doğrulanacak.)
6. `o ← RMSNorm(o) · w_norm · SiLU(z)` (baş başına), sonra `W_out · o` (4096 → 2560).

**Gated Attention (tam dikkat) katmanı:**
1. `W_q · x` her baş için 256 q + 256 kapı (`gate`) verir; `W_k`, `W_v` 4 KV başı üretir.
2. q ve k'ye baş başına ağırlıklı RMSNorm, sonra kısmi MRoPE (64 boyut).
3. Nedensel GQA dikkati, ölçek `1/√256`. KV önbelleği yalnız bu 8 katmanda tutulur.
4. `o ← o · sigmoid(gate)`, sonra `W_o · o` (4096 → 2560).

### 2.2 Ternary Bonsai 2.5 27B

Kaynak: `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` model kartı. GGUF mimarisi `qwen35`, 64 blok, yaklaşık %75 doğrusal ve
%25 tam dikkat. Ağırlıklar {-1, 0, +1} ve 128'lik grup başına bir FP16 ölçek; bloklara göre bir **Hadamard tabanında**
saklanıyor, çalışma sırasında etkinleştirmelere aynı dönüşüm (FWHT) uygulanıyor.
- Grafik: Qwen3.5 ile aynı, ek olarak matmul'den önce FWHT işlemi.
- Biçim: llama.cpp `Q2_0` (64 değerlik blok, FP16 ölçek + 16 bayt, 2,25 bit/ağırlık). `PTQ1_0` (1,76 bit/ağırlık) henüz
  llama.cpp'ye girmedi.
- Doğrulanmadı: gizli boyut, sözlük, Gated DeltaNet'in birebir aynı olup olmadığı. Dosya başlığından okunacak.

### 2.3 Gemma 4 (`gemma4`)

Kaynak: `google/gemma-4-E2B`, `-E4B`, `-12B-it` `config.json`; llama.cpp `src/models/gemma4.cpp`.

| Alan | E2B | E4B | 12B |
|---|---|---|---|
| Gizli boyut / katman | 1536 / 35 | 2560 / 42 | 3840 / 48 |
| Q / KV başı | 8 / 1 | 8 / 2 | 16 / 8 (globalde 1) |
| Baş boyutu (kayan / global) | 256 / 512 | 256 / 512 | 256 / 512 |
| Kayan pencere, yerel:global | 512, 5:1 | 512, 5:1 | 1024, 5:1 |
| Katmanlar arası KV paylaşımı | son 20 katman | son 18 katman | yok |
| Katman başına gömme (PLE) | 256 boyut | 256 boyut | yok |
| Sözlük | 262 144 | 262 144 | 262 144 |

Qwen3.5'ten farklı işlemler: GELU-tanh, kayan pencereli dikkat, dikkat ölçeği 1,0, V üzerinde ağırlıksız RMSNorm,
dikkat ve FFN sonrası normlar, katman çıkış ölçeği (`layer_scalar`), gömmenin `√d` ile ölçeklenmesi, çıkışta
`30 · tanh(logit / 30)` sınırlaması, iki ayrı RoPE (yerelde θ = 1e4; globalde θ = 1e6, kısmi 0,25), PLE
(token başına katman başına 256 boyutlu ek girdi: arama tablosu + izdüşüm), KV paylaşımı.

### 2.4 Inkling 2 Mini (`inkling2_loop`)

Kaynak: `thinkingmachines/Inkling-2-Mini` `config.json`, llama.cpp `src/models/inkling2-loop.cpp`.
- 24 fiziksel katman; katman 6-17 arası "döngü çekirdeği" aynı ağırlıklarla 3 kez çalışıyor, toplam 48 katman uygulaması.
  Her uygulama kendi KV ve konvolüsyon durumunu tutuyor. Geçişler arasında öğrenilmiş denetleyiciler
  (`ctrl_down/gain/forget`, `msg_query`) var.
- MoE: 128 uzman, token başına 8 etkin, ara boyut 1152, `route_scale` 8; MLP'de softcap (gate 4, up 25).
- 24 Q / 8 KV başı, baş boyutu 128; 20 kayan pencereli (1024) + 4 global dikkat katmanı; 4 uzunluklu kısa konvolüsyon.
- Doğrulanmadı: yönlendiricinin türü (softmax ya da sigmoid), `attn_res`, `qk_l2_clip`, `log_scaling` alanlarının anlamı.
  **En son ele alınacak**, `inkling2.cpp` okunmadan tasarlanmayacak.

### 2.5 Ortak işlem ve biçim kümesi

| İşlem | Qwen3.5 | Bonsai | Gemma 4 | Inkling |
|---|---|---|---|---|
| Nicemlenmiş matmul | ✓ | ✓ (+FWHT) | ✓ | ✓ (+MoE seçimi) |
| RMSNorm, artık ekleme | ✓ | ✓ | ✓ (+son normlar) | ✓ |
| SiLU / GELU-tanh | SiLU | SiLU | GELU | ? |
| Tam dikkat, GQA, KV önbelleği | ✓ | ✓ | ✓ (+kayan, +paylaşım) | ✓ (+kayan) |
| RoPE | kısmi MRoPE | kısmi MRoPE | iki θ, kısmi | ? |
| Nedensel kısa konvolüsyon | ✓ | ✓ | - | ✓ |
| Gated DeltaNet | ✓ | ✓ | - | - |
| Logit softcap | - | - | ✓ | ✓ |
| PLE, döngü, MoE | - | - | PLE | döngü + MoE |

Nicemleme türleri: `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`/`BF16`/`F32` (hepsi için), `Q2_0` (Bonsai), Unsloth "UD"
karışımı içinde `IQ2_XXS` ve diğer i-quant türleri (Inkling). Her yeni tür bölüm 7'deki gibi eklenir.

## 3. Bir token ne kadar iş (Qwen3.5-4B)

| Kalem | Değer |
|---|---|
| Katman ağırlıkları | ≈ 3,4 milyar parametre |
| Çıkış katmanı (gömme ile ortak) | 0,64 milyar parametre (248 320 × 2560) |
| Q4_K_M dosyası | ≈ 2,7 GB |
| Çözümleme (tek token) | bütün ağırlıklar bir kez okunur: **bellek bant genişliği sınırlı** |
| Prompt işleme | ≈ 8 GFLOP / token: **hesap sınırlı** |
| DeltaNet durumu | 24 katman × 32 baş × 128 × 128 × 4 B ≈ 50 MB (sabit, bağlamdan bağımsız) |
| KV önbelleği | 8 katman × 2 × 4 × 256 × 4 B = 64 KB / token (16k bağlamda ≈ 1 GB f32, 512 MB f16) |

Panel iş yükünde prompt uzun (4-16k token: sistem metni, araç çıktıları), cevap kısa. **Darboğaz prompt işleme.** Bu
yüzden ölçüm sayfası çözümlemeyi ve prompt işlemeyi ayrı ölçer. Motor ayrıca turlar arasında ortak öneki yeniden
hesaplamamak için durum anlık görüntüsü tutar (bölüm 6).

## 4. Katmanlar ve modüller

Çekirdek **C++20** ile yazılır ve iki hedefe derlenir: tarayıcı için `wasm32` (SIMD128), yerel için `x86_64-windows` ve
`x86_64-linux`. Derleyici Zig'in `zig c++`'ıdır (tek arşiv, çapraz derleme; Windows `.exe` Linux'tan üretilir).
WASM'da libc, istisna ve RTTI yok; bellek kendi ayırıcımızla yönetilir. Tarayıcıya özgü kısımlar (çalışanlar, WebGL2,
dosya okuma) ince bir JS katmanında kalır.

```mermaid
flowchart TB
    subgraph Hosts["Ev sahipleri (host)"]
        PANEL["Ev sahibi web sayfası (ör. sohbet paneli)<br/>+ web/ (JS yapıştırıcı)"]
        SERVER["native/ (OpenAI uyumlu yerel sunucu)"]
    end
    subgraph Core["core/ (C++20, wasm32 + native)"]
        API["api: chat completion (wllama/OpenAI biçimi)"]
        CHAT["chat: sohbet şablonu + araç çağrısı ayıklama"]
        TOK["tokenizer: BPE / SentencePiece (GGUF'tan)"]
        SES["session: KV + tekrarlayan durum, önek anlık görüntüleri"]
        SAMP["sampler"]
        MODELS["models/: qwen35, gemma4, inkling2_loop"]
        BE{{"backend arayüzü"}}
        GGUF["gguf: başlık, tensör tablosu, tembel okuma"]
    end
    subgraph Backends["Arka uçlar"]
        CPUB["cpu: C++ SIMD çekirdekleri<br/>(tarayıcıda çalışanlara bölünmüş)"]
        GLB["webgl2: GLSL parça gölgelendiricileri (JS)"]
        VKB["vulkan: hesap gölgelendiricileri (yalnız yerel, H2/H3 ölçülürse)"]
    end
    PANEL --> API
    SERVER --> API
    API --> CHAT --> TOK
    API --> SES --> MODELS --> BE
    API --> SAMP
    GGUF --> TOK
    GGUF --> MODELS
    BE --> CPUB
    BE --> GLB
    BE --> VKB
```

| Modül | Sorumluluğu | Bilmediği |
|---|---|---|
| `gguf` | GGUF v3 başlığı, meta veri, tensör tablosu; tensör baytlarını parça parça verir (tarayıcıda `File.slice`) | Modelin ne olduğu |
| `tokenizer` | GGUF'taki sözlükle BPE (Qwen, Inkling) ya da SentencePiece (Gemma); llama.cpp'nin ön bölme ifadeleri birebir | Sohbet biçimi |
| `chat` | Mesajları modelin şablonuyla metne çevirir, cevaptan araç çağrılarını ayıklar (aile başına bir uygulama) | Tensörler |
| `models/<ad>` | Bir tokenin ya da token grubunun katman katman işlem sırası; boyutlar GGUF'tan | İşlemlerin nasıl hesaplandığı |
| `backend` | `matmul`, `rmsnorm`, `rope`, `attention`, `deltanet`, `conv1d`, `fwht`, `moe_route` gibi işlemler, kendi belleğinde | Model mimarisi |
| `session` | İşlenen tokenler, KV ve tekrarlayan durum, önek anlık görüntüleri | Arka uç ayrıntısı |
| `api` | Tek çağrı sözleşmesi: tarayıcıda wllama'nın `createChatCompletion` biçimi, yerelde OpenAI `/v1/chat/completions` | Ev sahibi |

**Kural:** model kodu arka uç bilmez, arka uç model bilmez. Yeni mimari `models/` altına, yeni donanım yolu `backend/`
altına eklenir; ikisi birbirine dokunmaz.

## 5. Arka uçlar

### 5.1 CPU (tarayıcıda çok çalışanlı)

Tarayıcıda `SharedArrayBuffer` olmadığı için paralellik ağırlıkları bölerek sağlanır (Megatron tarzı tensör paralelliği):
- **Sütun bölmeli** matrisler (`W_qkvz`, `W_ba`, `W_q/k/v`, FFN `gate`/`up`): her çalışan çıktı satırlarının bir kısmını
  hesaplar. Bölme baş sınırlarına göre yapılır; böylece DeltaNet ve dikkat **çalışanın kendi başlarında, yerelde**
  hesaplanır, senkron gerekmez.
- **Satır bölmeli** matrisler (`W_out`, `W_o`, FFN `down`): her çalışan kısmi toplamını üretir, ana iş parçacığı toplar
  (all-reduce).
- Sonuç: **katman başına 2 senkron**, token başına yaklaşık 64 + 1 (çıkış katmanı). Her senkronda 2560 float (10 KB)
  gider gelir; maliyet `postMessage` gecikmesidir (ölçülecek, bölüm 10).
- Her çalışan kendi WASM örneğini ve belleğini taşır; WASM32'nin örnek başına 4 GB sınırı da böylece aşılır.
- Yerelde aynı çekirdekler iş parçacıklarıyla çalışır, bölme aynı kalır (senkron, paylaşılan bellekte bir bariyer olur).
- Tarayıcı "relaxed SIMD" destekliyorsa o derleme seçilir (`i32x4.relaxed_dot_i8x16_i7x16_add`), yoksa temel SIMD128.

```mermaid
sequenceDiagram
    participant M as Ana iş parçacığı
    participant W1 as Çalışan 1 (başlar 0..7, FFN dilimi 1)
    participant W2 as Çalışan N (başlar ..31, FFN dilimi N)
    M->>W1: x (2560 float)
    M->>W2: x
    Note over W1,W2: RMSNorm, W_qkvz/W_ba (kendi satırları),<br/>conv + DeltaNet (kendi başları), W_out kısmi
    W1-->>M: kısmi toplam (2560)
    W2-->>M: kısmi toplam (2560)
    Note over M: topla, artığa (residual) ekle
    M->>W1: x
    M->>W2: x
    Note over W1,W2: RMSNorm, gate/up (kendi dilimi), SiLU, down kısmi
    W1-->>M: kısmi toplam
    W2-->>M: kısmi toplam
    Note over M: topla, artığa ekle → sonraki katman
```

### 5.2 WebGL2 (yalnız tarayıcı)

WebGL2'de hesap gölgelendiricisi yok. Her işlem bir "çizim": her çıktı pikseli bir parça gölgelendiricide hesaplanır,
sonuç kayan noktalı bir dokuya yazılır (`EXT_color_buffer_float`).
- **Ağırlıklar:** `RGBA32UI` dokular; bir doku elemanı (texel) = 16 bayt = bir 4 bitlik blok (32 ağırlık). Ölçekler ayrı
  bir `R32F` dokuda. GGUF blokları yükleme sırasında bu düzene **kayıpsız yeniden paketlenir**: bit düzeni değişir,
  değerler değişmez.
- **Matris-vektör:** çıktı satırı başına bir parça; x vektörü `RGBA32F` dokuda (4 float / texel).
- **Matris-matris (prompt):** bir parça bir satırın 4 tokenini hesaplar (RGBA çıktı); her ağırlık bloğu 4 kez kullanılır.
- **DeltaNet prompt işleme:** durumun her sütunu ayrı güncellenir (`S`'nin j. sütunu yalnız kendine bağlı). İlk sürüm
  token token ilerler, token başına katman başına 2 çizim. Çizim sayısı darboğaz olursa parçalı delta kuralına geçilir.
  En riskli kısım bu (bölüm 12).
- **Okuma geri:** yalnız son logit vektörü CPU'ya okunur.

### 5.3 Vulkan (yalnız yerel, koşullu)

Yalnızca H2 ya da H3 ölçümle doğrulanırsa yazılır. O zamana kadar yerelde GPU işi llama-server'da kalır. Yazılırsa
WebGL2'deki çekirdek düzeni (blok başına bir texel, 4 tokenli matmul) hesap gölgelendiricisine taşınır, üstüne paylaşılan
bellekle döşeme (tiling) eklenir.

### 5.4 Sonra değerlendirilecek: WebGPU f32

WebGPU var ama `shader-f16` yoksa (Windows eski kart, Chrome < 155 Linux) aynı çekirdekler WGSL'de f32 ile yazılabilir.
WebGL2 de bu durumda çalıştığı için öncelik düşük. Karar ölçüm sayfasındaki WebGPU f32 sayısına göre verilir.

## 6. Oturum ve önek önbelleği

Panel her turda bütün konuşmayı gönderir. Tam dikkat katmanlarında KV önbelleği öneki doğrudan yeniden kullanır.
Tekrarlayan katmanlarda (DeltaNet, kısa konvolüsyon) ise durum geri alınamaz: öneki kullanmak için o noktadaki durumun
bir kopyası gerekir.
- `session`, her mesaj sınırında (sistem metni sonu, her araç çıktısı sonu) tekrarlayan durumun anlık görüntüsünü alır.
  Qwen3.5-4B'de yaklaşık 50 MB; bellek sınırı içinde en yeni K tanesi tutulur.
- Yeni istek geldiğinde en uzun ortak öneke ait anlık görüntüden devam edilir. Sonraki turlarda prompt işleme yalnız yeni
  tokenlere iner. Bu, llama-server'daki `--ctx-checkpoints` ile aynı fikir; farkı, sınırların mesaj sınırına
  hizalanması.
- Yerelde sabit önek (sistem metni + araç tanımları) diske yazılıp açılışta yüklenebilir (H4).

## 7. Nicemleme biçimleri

Motor GGUF'u olduğu gibi okur. Her tür için:
- **CPU:** blok düzenini doğrudan okuyan bir `matvec`/`matmul` çifti. Tanımlar llama.cpp'nin `ggml-common.h` ve
  `ggml-quants.c` dosyalarıyla birebir aynı.
- **WebGL2:** yükleme sırasında kayıpsız yeniden paketleme + aynı dokuyu okuyan gölgelendirici.

Etkinleştirmeler blok başına 8 bit nicemlenir (llama.cpp'nin `Q8_K`/`Q8_0` yaklaşımı). Bu bilinen ve ölçülmüş bir
doğruluk kaybı; referansla karşılaştırma bunu ayrıca gösterir (bölüm 8).

`kernels/q4.cpp` şimdilik basitleştirilmiş bir 4 bitlik blok biçimi kullanıyor (Q4_0 benzeri, ayrı f32 ölçek). Amacı
yalnızca hız ölçmek; GGUF türleri motor aşamasında eklenecek.

## 8. Doğruluk stratejisi

Referans **llama.cpp**'dir: aynı GGUF, aynı prompt.
1. **İşlem testleri:** her çekirdek aynı girdide yavaş ama apaçık bir skaler uygulamayla karşılaştırılır. Ölçüm sayfası
   da ölçmeden önce bunu yapar.
2. **Katman testleri:** sabit bir promptta llama.cpp'nin ara tensörleriyle (`llama-eval-callback`) katman katman
   karşılaştırma; tolerans göreli 1e-2.
3. **Uçtan uca:** sabit 20 promptta ilk 64 açgözlü (greedy) tokenin llama.cpp ile aynı olması; olmayanlarda logit farkı
   raporlanır.
4. **Panel kapısı:** `scratch/panel_bench.py` kısa seti (`N1,N3,N8,N11`) motorla koşulur; puan wllama ve llama-server
   ile aynı aralıkta olmalı.

Testler GPU'suz da koşabilmeli. CPU arka ucu her ortamda referans olarak kullanılır. WebGL2 testleri doğruluk için
Chromium'un yazılım WebGL'iyle (SwiftShader) küçük boyutlarda koşar; hız ölçümü yalnız gerçek makinede yapılır.

### 8.1 Geliştirme kuralı: önce test (TDD)

Bu motorda her özellik testle başlar. Sıra şöyle:
1. Özelliğin davranışını anlatan test yazılır; referans, skaler ve apaçık bir uygulama ya da llama.cpp çıktısıdır.
2. Test koşulur ve **doğru nedenle** kırmızı olduğu görülür (eksik fonksiyon, yanlış sonuç).
3. Testi geçiren en sade kod yazılır, sonra okunurluk için düzenlenir; test yeşil kalır.
4. Hız iyileştirmesi ayrı bir adımdır: önce aynı test yeşil kalır, sonra ölçüm.

Testler `tests/` altındadır (pytest). Tarayıcı tarafı Playwright ile GPU'suz Chromium'da (`--disable-gpu`, WebGL için
SwiftShader) koşar; yerel taraf doğrudan derlenmiş test ikilisiyle. Derleme aracı (Zig) yoksa testler nedenini söyleyerek
atlanır. `kernels/q4.cpp` bu kural konmadan önce yazılmıştı; testleri sonradan yazıldı (`tests/test_kernels_q4.py`,
2026-12-04) ve çekirdekte hata bulmadı. Testlerin hata yakaladığı, çekirdeğe bilerek iki hata sokularak (yuvarlama ve
relaxed yolundaki `8 · sum(x)` düzeltmesi) görüldü: 13 test kırmızıya döndü.

Test düzeni:
- `tests/conftest.py`: oturum başına bir kez `tools/build.py` ile derleme (geçici klasöre) ve GPU'suz bir Chromium
  sayfası (`about:blank`).
- `tests/wasm_harness.py`: WASM'ı sayfada örnekler, dizileri belleğe base64 ile yazar/okur. Her test taze bir örnek alır.
- `tests/<modül>_reference.py`: numpy ile apaçık skaler referans. Tamsayı sonuçlar birebir; float toplamlar
  `göreli hata ≤ 1e-5 · Σ|terim|` ile karşılaştırılır (toplam sıfıra yakın olabildiği için hata, terimlerin mutlak
  toplamına göre ölçülür).
- Playwright, `~/.cache/ms-playwright`'taki Chromium ile eşleşen sürüme sabit (`requirements-dev.txt`).

## 9. Başkalarının iddiaları

"Kendi motorumuz llama.cpp'den hızlı" iddiaları `docs/RESEARCH.md` bölüm 5'te. Bir iddia yalnızca donanımı, modeli,
toplu iş (batch) boyutu ve pp/tg ayrımı belli olduğunda ve bizim iş yükümüze (tek kullanıcı, uzun prompt) uyduğunda
dikkate alınır.

## 10. Ölçüm sayfası (karar için)

`probe/` tek dosyalık bir sayfa üretir ve sayfa `file://`'dan açılır. Gerçek model boyutlarıyla şunları ölçer:
- **Ortam:** tarayıcı, çekirdek sayısı, `crossOriginIsolated`, WebGL2 oluşturucusu ve sınırları, WebGPU adaptörü ve
  `shader-f16`.
- **CPU:** tek çalışan ve N çalışan için Q4 matris-vektör bant genişliği (GB/s) ve matris-matris hızı (GFLOP/s). Ayrıca
  32 katmanlık bir tokenin çalışanlar arası senkronla gerçek sürede benzetimi.
- **WebGL2:** Q4 matris-vektör (GB/s), 4 tokenli matris-matris (GFLOP/s), küçük bir çizimin sabit maliyeti (µs).
- **WebGPU (varsa):** f32 matris-vektör (GB/s).
- Her çekirdek ölçümden önce skaler JS referansıyla doğrulanır; sonuç JSON olarak kopyalanır.

## 11. Karar kapısı ve aşamalar

| Aşama | İçerik | Çıkış ölçütü |
|---|---|---|
| 0a. Ölçüm (tarayıcı) | `probe/` | Üç makinede sonuç: Windows + AMD (ev), Linux + NVIDIA X11 (şirket), bir dizüstü |
| 0b. Ölçüm (yerel) | llama-server bayrakları (H1, H4) ve `llama-bench` (H2, H3) | `docs/SERVER_TUNING.md`'deki tablo dolu |
| Karar | Sayılara göre: WebGL2 ve/veya CPU çalışanları; yerel motor gerekli mi | Tahmini 6k token prompt süresi ve çözümleme hızı panel için kabul edilebilir mi |
| 1. Çekirdek | `gguf`, `tokenizer`, `chat`, `models/qwen35`, skaler referans arka uç | llama.cpp ile ilk 64 açgözlü token aynı (Qwen3.5 2B ve 4B) |
| 2. Hızlı arka uç | Karar verilen arka uç(lar), K-quant çekirdekleri | Bölüm 8.1-8.3 |
| 3. Panel | `assistant.js`'te arka uç seçimi, önek anlık görüntüleri | Bölüm 8.4 |
| 4. Aileler | Bonsai (`Q2_0` + FWHT), sonra Gemma 4, en son Inkling | Her aile için bölüm 8.3 |

## 12. Riskler

| Risk | Etki | Önlem |
|---|---|---|
| DeltaNet prompt işleme WebGL2'de çok çizim gerektirir | Prompt süresi | Token token başla, gerekirse parçalı delta kuralına geç; ölçümde çizim maliyeti ayrıca ölçülür |
| WebGL bağlamı bellek baskısında kaybolabilir | Model yeniden yüklenir | `webglcontextlost` dinlenir, kullanıcıya söylenir, CPU'ya geçilir |
| Windows'ta uzun çizim (> 2 s) sürücü zaman aşımına (TDR) yol açar | Bağlam kaybı | İşler küçük çizimlere bölünür |
| CPU'da prompt işleme yavaş (tahmin: 4B'de dakikalar) | Kullanılabilirlik | Önek anlık görüntüleri; CPU'da küçük model önerisi |
| Tokenizer'ın ön bölme kuralı llama.cpp'den farklı olur | Yanlış token | llama.cpp'nin ifadesi birebir; tokenizer testleri |
| Sohbet şablonu / araç çağrısı biçimi farklı olur | Araç çağrıları bozulur | Üretilen metin llama-server'ın `/apply-template` çıktısıyla karşılaştırılır |
| Yerel motor llama.cpp'yi geçemez | Boşa iş | Bölüm 1.2: yalnız ölçülmüş boşluğa yatırım |
| Inkling'in yönlendiricisi ve döngü denetleyicileri yanlış anlaşılır | Yanlış çıktı | `inkling2.cpp` okunmadan tasarlanmaz; katman testleri |

## 13. Klasör düzeni ve genişletme

```
odana/
  README.md            ne, durum, nasıl derlenir
  docs/
    ARCHITECTURE.md    bu doküman
    RESEARCH.md        araştırma bulguları ve kaynaklar
    SERVER_TUNING.md   llama-server ölçüm planı (H1, H4)
  kernels/             C++ çekirdekler (wasm32 + SIMD128 ve yerel), Zig ile derlenir
    q4.cpp             ölçüm çekirdeği: Q4 matvec/matmul, Q8 etkinleştirme
  tools/
    build.py           derleme (bugün: `kernels` hedefi → dist/q4_simd.wasm, dist/q4_relaxed.wasm)
  tests/               pytest; tarayıcı testleri GPU'suz Chromium'da (bölüm 8.1)
  pyproject.toml       yalnız pytest ve ruff ayarları
```
Sırayla eklenecek: `probe/` (ölçüm sayfası), `core/`
(`gguf`, `tokenizer`, `chat`, `models/`, `session`, `sampler`, `api`), `backend/cpu`, `backend/webgl2`, `web/` (JS
yapıştırıcı), `native/` (yerel sunucu), `dist/` (derleme çıktısı, git dışında).

Genişletme:
- **Yeni nicemleme türü:** `kernels/` altına matvec/matmul çifti (aynı imza), WebGL2 için yeniden paketleme ve
  gölgelendirici; skaler referansla işlem testi.
- **Yeni işlem:** `backend` arayüzüne bir metot, her arka uçta bir uygulama, işlem testi.
- **Yeni model mimarisi:** `core/models/<ad>/` altına katman sırası; arka uçlar değişmez (yeni işlem gerekmedikçe).
- **Yeni arka uç:** `backend` arayüzünü uygulayan yeni klasör; işlem testleri olduğu gibi koşar.

## 14. Derleme

Araç: Zig 0.17.1 (`~/.local/opt/zig-x86_64-linux-0.17.1/zig`, resmi arşiv, SHA256 doğrulandı, sistem kurulumu yok).
`ZIG` ortam değişkeni başka bir yol gösterebilir. Son kullanıcı bilgisayarında hiçbir şey derlenmez ya da kurulmaz:
WASM baytları sayfaya gömülü gelir.

```bash
.venv/bin/python tools/build.py kernels   # dist/q4_simd.wasm, dist/q4_relaxed.wasm
python tools/build.py probe               # dist/probe.html (henüz yazılmadı)
```

`kernels` hedefinin çalıştırdığı komutlar (ölçüm çekirdeği, iki sürüm; `build.py` ayrıca `-Werror` ekler):
```bash
ZIG=~/.local/opt/zig-x86_64-linux-0.17.1/zig
$ZIG c++ -target wasm32-freestanding -O3 -msimd128 -fno-exceptions -fno-rtti -nostdlib \
  -Wl,--no-entry -Wl,--max-memory=4294901760 -Wall -Wextra -o dist/q4_simd.wasm kernels/q4.cpp
$ZIG c++ -target wasm32-freestanding -O3 -msimd128 -mrelaxed-simd -DODANA_RELAXED_SIMD -fno-exceptions -fno-rtti -nostdlib \
  -Wl,--no-entry -Wl,--max-memory=4294901760 -Wall -Wextra -o dist/q4_relaxed.wasm kernels/q4.cpp
```
(`--max-memory` 4 GiB'dan bir sayfa eksik: tam 4294967296 bağlayıcıda taşma hatası veriyor.)

## 15. Ev sahibi uygulamalara gömme

Motor kendisini kullanan uygulamalara iki yoldan girer:
- **Tarayıcı:** `dist/` altındaki derlenmiş dosyalar (WASM + JS yapıştırıcı) ev sahibi sayfanın klasörüne sürüm
  kilidiyle (SHA256) kopyalanır ve sayfaya gömülür. Arayüz sözleşmesi wllama'nınki gibi `createChatCompletion`
  olduğu için wllama kullanan bir sayfa arka uç seçimini küçük bir değişiklikle ekler (WebGPU-f16 varsa wllama,
  yoksa bu motor).
- **Yerel:** `native/` OpenAI uyumlu bir sunucu ikilisi üretir; istemciler onu llama-server gibi kullanır (aynı uç
  noktalar).
- Motor hiçbir ev sahibine bağımlı değildir: alana özgü bilgi, araçlar ve doğrulayıcılar ev sahibinde kalır.
- Her ev sahibi içe aktardığı sürümü kendi testleriyle doğrular (panel kapısı, bölüm 8.4).
