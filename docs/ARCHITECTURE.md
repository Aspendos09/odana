# Od Ana: mimari

Durum: **tasarım aşaması (2026-12-04).** Bu dokümanda anlatılanlardan şimdilik yalnızca `kernels/q4.cpp` (ölçüm
çekirdeği), `tools/build.py` (derleme) ve `probe/` (ölçüm sayfası, bölüm 10) yazıldı; hepsi testli. Motorun kendisi
önce testleri yazılarak geliştirilecek. Tasarım değiştiğinde önce bu doküman güncellenir. Kod İngilizce, doküman Türkçe.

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

### 1.2 Yerel motorda hedef: bleeding-edge, ölçülmüş kazanç

Hedef yalnız `llama-server`'a yetişmek değil; her hedef donanımda kuramsal bant genişliği ve hesaplama sınırına
yaklaşarak mevcut motorları **ölçülebilir şekilde geçmektir**. Her agresif optimizasyon hipotezi ölçülerek ve doğruluk
kapısından geçirilerek devreye alınır:

| # | Hipotez | Nasıl ölçülür |
|---|---|---|
| H1 | Hibrit modellerde (Qwen3.5, Bonsai) çok turlu sohbette önek yeniden kullanılmıyor. llama-server'ın `--checkpoint-min-step` varsayılanı 8192 token; bizim promptlarımız 4-16k | Aynı konuşmanın 2. turunun prompt süresi; önce yalnız sunucu bayraklarıyla (`docs/SERVER_TUNING.md`) |
| H2 | Gated DeltaNet prompt işleme Vulkan'da parçalı (chunked) çekirdekle daha hızlı olabilir | `llama-bench -p 4096` ve katman profili |
| H3 | Bonsai'nin üçlü ağırlıkları için yalnız toplama/çıkarma yapan çekirdekler (PrismML kendi çalışma zamanında H200'de 150'ye karşı 109 tok/s diyor) | Aynı dosyayla tg/pp |
| H4 | Panel araçlarının sabit sistem metni ve araç tanımları için kalıcı önek önbelleği (diskten yükleme) | İlk tur prompt süresi |

**Rakip yalnız llama-server değil (2026-12-05 kararı).** Yerelde ölçüt, o donanımda bugün kullanılabilen en iyi
motordur. RTX 4060'ta (Ada, FP8 tensör çekirdekleri var) bu vLLM ya da SGLang + FP8 nicemleme + modele özel spekülatif
çözümleme olabilir; RX 6700 XT'de (RDNA2, FP8/NVFP4 yok, vLLM ROCm desteği [U]) büyük olasılıkla llama.cpp Vulkan
kalır. Her hipotez önce bu motorlarla ölçülür; motor kodu ancak hepsine karşı ölçülmüş bir boşluk varsa yazılır.

H1 ve H4, motor yazmadan llama-server bayraklarıyla da test edilebilir; önce öyle test edilir. Yerel motora yalnızca
ölçülmüş bir boşluk için yatırım yapılır. İnternet araştırması (`RESEARCH.md` bölüm 5-6) da bunu destekliyor:
"llama.cpp'den hızlı" iddialarının çoğu toplu iş 1 çözümleme rakamı ve bağımsız doğrulanmamış. Bizim iş yükümüzde en
büyük kayıp, hibrit modellerde her turda promptun baştan işlenmesi (llama.cpp #22384: 12k token ≈ 11 s; denetim
noktasıyla 115 ms). DeltaNet anlık görüntü desteği llama.cpp `b12676`'da geldi; evdeki sürüm `b12628`.

### 1.3 Öncelikli iş yükü: yerel LLM kullanımı ve kodlama ajanları (2026-12-06 kararı)

Öncelik (sahibinin notu, 2026-12-06): **yerel LLM kullanımı ve kodlama ajanları** (Claude Code; VS Code'da Cline) performans
açısından birincil hedeftir; tarayıcı ve Pi hedeflerinin önünde yer alır. Yerel motor ev (RX 6700 XT 12 GB) ve iş
(RTX 4060 8 GB) makinelerinde kodlama ajanlarına model sunarken `llama-server`'dan hızlı olmalı. Bu iş yükü panelden farklı:

| Özellik | Panel (bölüm 1.2) | Kodlama ajanı |
|---|---|---|
| Prompt | 4-16k token | Sistem metni ve araç tanımları tek başına on binlerce token olabilir; her turda dosya içerikleri ve komut çıktıları eklenir; bağlam 32-128k'ya büyür [U, ölçülecek] |
| Cevap | Kısa | Uzun olabilir (kod, diff); **çözümleme hızı** da önemli |
| Tur sayısı | Az | Çok (araç çağrısı döngüsü); önek neredeyse her turda aynı |
| Arayüz | wllama / OpenAI | Cline: OpenAI uyumlu `/v1/chat/completions` + araçlar; Claude Code: Anthropic Messages API (`ANTHROPIC_BASE_URL` ile yerel uca yönlendirilir) [U, doğrulanacak] |
| Çıktının bağlamla örtüşmesi | Az | Yüksek: düzenlemeler, okunan dosyadan satırları büyük ölçüde tekrarlar |

Hipotezler (bölüm 1.2'deki gibi, önce ölçülür):

| # | Hipotez | Nasıl ölçülür |
|---|---|---|
| H5 | Önek yeniden kullanımı (H1, H4) burada daha da belirleyici: 30k+ tokenlik sabit önek, her turda küçük ek | Gerçek bir ajan oturumunun kaydı (istek dizisi) llama-server'a ve motora yeniden oynatılır; tur başına ilk token süresi |
| H6 | Prompt'tan arama (prompt lookup / n-gram taslak) ile spekülatif çözümleme, kod düzenlemelerinde çözümlemeyi birkaç kat hızlandırabilir; taslak modele gerek yok | Aynı kayıtta tok/s; **çıktının taslaksız çözümlemeyle birebir aynı olduğu** ayrıca doğrulanır (T2 kuralı: llama.cpp'de spekülatif çözümleme sıcaklık 0'da bile metni değiştirmişti) |
| H7 | Uzun bağlamda (64-128k) KV önbelleği bellek ve bant genişliği sınırı olur. Hibrit modellerde (Qwen3.5: 32 katmanın yalnız 8'i KV tutar) bu avantaj; KV nicemleme ek kazanç | Bağlam uzunluğuna göre tok/s ve bellek eğrisi |
| H8 | Araç şeması ve JSON çıktısı için kısıtlı çözümleme (dilbilgisi) maliyeti | Araçlı ve araçsız tok/s |

Sonuçlar:
- `native/` sunucusu iki API'yi de sunar: OpenAI chat completions (araçlarla) ve Anthropic Messages. API katmanı
  bölüm 4.1'deki çalışma ayarı tablosunu kullanır: desteklenmeyen alan hata verir.
- Ölçüm için gerçek ajan oturumlarından **istek kayıtları** tutulur. Panel ölçümleri gibi, karar llama-server'ın aynı
  kayıtla ölçülmüş sayısına karşı verilir; "daha hızlı" iddiası yalnız bu karşılaştırmayla yapılır.
- Kodlama için güçlü aileler (ör. Qwen3.5 9B ya da kod odaklı modeller) bölüm 4.1'deki yoldan, büyük değişiklik
  olmadan eklenebilmeli.

### 1.4 Üçüncü hedef: Raspberry Pi 5 (bütün donanımıyla)

Hedef (sahibinin notu, 2026-12-04): motor sahibinin Raspberry Pi 5'inde, kartın sunduğu her donanımı kullanarak
çalışmalı: CPU, GPU, varsa NPU ve bellek. Aşağıdaki bilgiler henüz doğrulanmadı ([U]). Önce `RESEARCH.md`'ye kaynaklı
yazılacak, sonra Pi'de ölçülecek.

| Birim | Beklenen | Motordaki karşılığı |
|---|---|---|
| CPU | 4 × Cortex-A76, ARMv8.2-A: NEON ve int8 nokta çarpımı (`SDOT`/`UDOT`) var, SVE yok [U] | Yerel `aarch64-linux` derlemesi (Zig çapraz derler). Q4/Q8 çekirdeklerinin NEON + dotprod sürümü, bugünkü SIMD128 çekirdekleriyle aynı imza ve aynı testlerle |
| GPU | VideoCore VII; Mesa `v3dv` ile Vulkan 1.2 (hesap gölgelendiricisi var; f16, int8 dot ve alt grup desteği [U]) | Vulkan arka ucu (bölüm 5.3). Pi'de koşulsuz değil: CPU ile **birlikte** iş bölümü ölçülerek seçilir (zayıf GPU tek başına CPU'dan yavaş olabilir) |
| NPU | Pi 5'te yerleşik NPU yok. İsteğe bağlı AI Kit / AI HAT+ (Hailo-8L / Hailo-8) görüntü modelleri için; LLM çalıştırabilen Hailo-10H'li kart [U] | Ayrı bir arka uç ancak sahibinde kart varsa ve üreticinin çalışma zamanı (HailoRT) bizim işlemlerimizi (matmul, dikkat) dışarıdan verilebilir biçimde sunuyorsa. Kapalı, derlenmiş model biçimi isteyen bir yol GGUF hedefimize uymaz; bu durumda yazılmaz |
| Bellek | 4/8/16 GB LPDDR4X, ~17 GB/s kuramsal bant genişliği [U]; CPU ve GPU aynı belleği paylaşır | Çözümleme bant genişliği sınırlı (bölüm 3): 4B Q4 ≈ 2,7 GB → kuramsal üst sınır birkaç tok/s. Ağırlıklar `mmap` ile, kopyasız; GPU ile CPU aynı tamponu paylaşır (birleşik bellek, kopya yok) |

Sonuçlar:
- **Bant genişliği duvarı:** çözümleme bellek sınırlıdır ve CPU ile GPU aynı LPDDR4X'i paylaşır. Bu yüzden CPU+GPU
  bölmesi çözümlemeyi hızlandıramaz; üst sınır ≈ bant genişliği / model baytı (4B Q4'te ~17 / 2,7 ≈ 6 tok/s [U]).
  Bölmenin kazancı yalnız hesap sınırlı prompt işlemededir. Pi'de çözümleme için asıl kaldıraç daha küçük model ya da
  daha az bit/ağırlık (ölçülmüş bozulmayla, bölüm 8) ve spekülatif çözümlemedir.
- Arka uç arayüzü (bölüm 4) **aynı modelin katmanlarını birden çok arka uca bölmeyi** desteklemeli: Pi'de CPU ve GPU
  birlikte çalışır (ör. GPU prompt matmul'ü, CPU çözümleme). Bu bölme, tarayıcıdaki çok çalışanlı CPU bölmesiyle
  (bölüm 5.1) aynı kavramdır: senkron noktaları ve kısmi toplamlar. Model kodu yine arka ucu bilmez.
- Testler Pi olmadan koşar: `aarch64` çekirdekleri geliştirme makinesinde QEMU kullanıcı kipiyle (`qemu-aarch64`)
  skaler referansa karşı denenir [U: QEMU'nun dotprod desteği doğrulanacak]. Hız yalnız Pi'de, sahibi tarafından ölçülür.
- Ölçüm: `probe/`'un yerel eşi, Pi'de CPU GB/s, GFLOP/s ve Vulkan matvec/matmul sayıları (bölüm 11'deki karar
  kapısına Pi satırı eklenir).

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

**Gated DeltaNet (doğrusal dikkat) katmanı**, bir token için (llama.cpp `src/models/qwen35.cpp`,
`delta-net-base.cpp`, `models.h`, ggml `ssm_conv` / `gated_delta_net` CPU çekirdekleri, 2026-12-05 okundu; GGUF
tensör adları gerçek `Qwen3.5-4B-Q4_K_M.gguf` başlığından):
1. `qkv = attn_qkv · x` (8192: önce q 16 × 128, sonra k 16 × 128, sonra v 32 × 128), `z = attn_gate · x` (32 × 128),
   `a = ssm_alpha · x`, `b = ssm_beta · x` (32'şer; Q8_0). Hepsinin girdisi `attn_norm` ile normalize edilmiş x.
2. `qkv` üzerinde kanal başına 4 uzunluklu nedensel konvolüsyon: `ssm_conv1d` `[4, 8192]`, `w[c][0]` en eski
   tokeni, `w[c][3]` şimdiki tokeni çarpar; önceki 3 tokenin girdisi durum olarak saklanır. Sonra SiLU (q, k, v hepsine).
3. q ve k her başta L2 ile normalize edilir: `x / sqrt(Σx² + ε)`, ε = `layer_norm_rms_epsilon` (karekök içinde).
4. `β = sigmoid(b)`, `g = softplus(a + ssm_dt.bias) · ssm_a` (GGUF'ta `ssm_a = −exp(A_log)` saklı, g < 0).
5. Her V başı `h` için durum `S_h[i][j]` (i: anahtar boyutu 128, j: değer boyutu 128); V başı `h`, K başı
   `h mod 16`'yı kullanır (Qwen3.5'te döşemeli `[k0_v0, k1_v1, k0_v2, …]`; Qwen3Next'te gruplu, karıştırılmamalı).
   Sıra: `S ← exp(g)·S`; `kv[j] = Σᵢ S[i][j]·k[i]`; `δ[j] = (v[j] − kv[j])·β`; `S[i][j] += k[i]·δ[j]`;
   `o[j] = Σᵢ S[i][j]·q[i] / √128`.
6. `o ← RMSNorm(o) · ssm_norm · SiLU(z)` (baş başına; `ssm_norm` 128 değer, bütün başlarda ortak), sonra
   `ssm_out · o` (4096 → 2560) artığa eklenir.

**Gated Attention (tam dikkat) katmanı:**
1. `attn_q · x` her baş için `[256 q | 256 kapı]` verir (baş başına iç içe, önce q); `attn_k`, `attn_v` 4 KV başı.
2. q ve k'ye baş başına ağırlıklı RMSNorm, sonra kısmi RoPE: yalnız ilk 64 boyut (`rope.dimension_count`), NEOX
   eşlemesi (i ile i + 32), `θᵢ = p · base^(−2i/64)`. llama.cpp bunu IMROPE ile yapar; metin tokenlerinde dört
   konum bileşeni de `p` olduğu için sıradan kısmi NEOX RoPE'a eşittir [U: ggml rope çekirdeğinin `theta_scale`
   satırı okunmadı; gerçek model testi doğrular].
3. Nedensel GQA dikkati, ölçek `1/√256`. KV önbelleği yalnız bu 8 katmanda tutulur.
4. `o ← o · sigmoid(kapı)`, sonra `attn_output · o` (4096 → 2560) artığa eklenir.

Katman düzeni: `(i + 1) mod full_attention_interval == 0` ise tam dikkat (4B'de 3, 7, …, 31). FFN'den önceki norm
`post_attention_norm` adını taşır (Qwen3'teki `ffn_norm`). GGUF'taki bütün norm ağırlıkları düz çarpılır (HF'deki `1 + w`
biçimini dönüştürücü dosyaya yazarken çözer; llama.cpp `build_norm` da düz çarpar). Ağırlık türleri: Q4_K, Q5_K (`attn_qkv`, `ssm_out`), Q6_K, Q8_0, F32.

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

**Uygulama tasarımı (2026-12-20):**
- `core/models/gemma4.{h,cpp}` (libc'siz, WASM uyumlu): `gemma4.*` GGUF üstverisini okur; kayan/global dikkat
  döngüsü (`sliding_window_pattern`), çift RoPE tablosu, son `shared_kv_layers` katmanda aynı türdeki son
  paylaşımsız katmanın KV önbelleğini yeniden kullanma, isteğe bağlı PLE (`per_layer_token_embd`,
  `per_layer_model_proj`, `inp_gate`, `proj`, `post_norm`), `layer_output_scale`, `final_logit_softcapping`,
  `EmbeddingInput::bidirectional` ile görüntü token bloklarında çift yönlü dikkat ve tam durum/KV satır anlık
  görüntüleri.
- Ortak arka uç ilkel işlemleri (CPU, `CpuFastBackend`, Vulkan):
  - `AttentionShape`: `window` (kayan pencere), `logit_softcap` (softmax öncesi `cap · tanh(s / cap)`),
    `bidir_start` / `bidir_end` (çift yönlü dikkat aralığı); Vulkan'da `attention.comp` (`kSlots = 4` ile
    `head_dim <= 512`) bu alanlardan biri etkin olduğunda doğrudan kullanılır.
  - `Backend::Clamp(x, count, lo, hi)`: `ClampLinear` için yerinde sınırlama (Vulkan'da `clamp.comp`).
  - Ağırlıksız RMSNorm (`norm.weight.rows == 0`): `RmsNormRows` ve `HeadNormRope` içinde V normu ve
    kodlayıcı normları için (Vulkan'da `has_weight` itme sabiti).
  - `Backend::Softcap`: CPU referans arka ucuna eklendi.

### 2.4 Inkling 2 Mini (`inkling2_loop`)

Kaynak: `thinkingmachines/Inkling-2-Mini` `config.json`, llama.cpp `src/models/inkling2-loop.cpp`.
- 24 fiziksel katman; katman 6-17 arası "döngü çekirdeği" aynı ağırlıklarla 3 kez çalışıyor, toplam 48 katman uygulaması.
  Her uygulama kendi KV ve konvolüsyon durumunu tutuyor. Geçişler arasında öğrenilmiş denetleyiciler
  (`ctrl_down/gain/forget`, `msg_query`) var.
- MoE: 128 uzman, token başına 8 etkin, ara boyut 1152, `route_scale` 8; MLP'de softcap (gate 4, up 25).
- 24 Q / 8 KV başı, baş boyutu 128; 20 kayan pencereli (1024) + 4 global dikkat katmanı; 4 uzunluklu kısa konvolüsyon.
- Ayrıntılı ileri geçiş (llama.cpp `b12628` kaynağından okundu, 2026-12-06): RESEARCH bölüm 13. Özet: yönlendirici
  sigmoid + seçim biası, ağırlıklar normlu × 8; `situ(g, u) = 4·tanh(g/4)·σ(g) · 25·tanh(u/25)`; RoPE yok, konum
  göreli bias + sink ile; q/k satır başına L2 kırpma; her 6 katmanda bir derinlik karışımı (`blocks` üzerinde softmax);
  döngü geçişleri arasında rank-64 denetleyiciler.
- Yeni ağırlık türleri: IQ2_XXS, IQ2_XS, IQ1_S, IQ3_XXS, IQ3_S, BF16, NVFP4 (40), Q2_0 (42; Bonsai ile ortak).
  Her biri bölüm 7'deki gibi önce CPU referansı + test, sonra Vulkan matvec.
- Sıra: Qwen3.5-9B ve kod asistanı sunucusundan sonra.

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
| `config` | Meta veri + `override-kv` → `ModelConfig` (mimari tanımlayıcısıyla); sunucu bayrakları + istek alanları → `RuntimeOptions`; yükleme raporu (bölüm 4.1) | Grafiğin işlem sırası |
| `tokenizer` | GGUF'taki sözlükle BPE (Qwen, Inkling) ya da SentencePiece (Gemma); llama.cpp'nin ön bölme ifadeleri birebir | Sohbet biçimi |
| `chat` | Mesajları modelin şablonuyla metne çevirir, cevaptan araç çağrılarını ayıklar (aile başına bir uygulama) | Tensörler |
| `models/<ad>` | Bir tokenin ya da token grubunun katman katman işlem sırası; boyutlar GGUF'tan | İşlemlerin nasıl hesaplandığı |
| `backend` | `matmul`, `rmsnorm`, `rope`, `attention`, `deltanet`, `conv1d`, `fwht`, `moe_route` gibi işlemler, kendi belleğinde | Model mimarisi |
| `session` | İşlenen tokenler, KV ve tekrarlayan durum, önek anlık görüntüleri | Arka uç ayrıntısı |
| `api` | Tek çağrı sözleşmesi: tarayıcıda wllama'nın `createChatCompletion` biçimi, yerelde OpenAI `/v1/chat/completions` | Ev sahibi |

**Kural:** model kodu arka uç bilmez, arka uç model bilmez. Yeni mimari `models/` altına, yeni donanım yolu `backend/`
altına eklenir; ikisi birbirine dokunmaz.

### 4.1 Yapılandırma: llama.cpp ayarlarından bizim ayarlarımıza

Amaç (sahibinin notu, 2026-12-04): yeni yayınlanan bir modeli ya da mevcut bir modeli başka parametrelerle çalıştırmak
büyük bir yeniden düzenleme gerektirmemeli. llama.cpp'de çalışan bir ayar, motora **tanımlı ve sınanmış bir yoldan**
geçmeli. Bunun için her ayar dört katmandan birine aittir. Her katmanın tek bir eşleme tablosu vardır ve anahtar adları
llama.cpp'deki adların **aynısıdır**; kendi adımızı uydurmayız.

| Katman | Kaynak (llama.cpp adıyla) | Bizdeki karşılığı | Yeni model gelince |
|---|---|---|---|
| Model hiperparametreleri | GGUF meta verisi: `{arch}.block_count`, `{arch}.embedding_length`, `{arch}.attention.head_count`, `{arch}.rope.freq_base` gibi. Adlar llama.cpp `src/llama-arch.cpp` `LLM_KV_*` tablosundan | `ModelConfig` (tipli yapı, mimari başına bir tanımlayıcı tablo) | Bilinen mimaride yeni boyut ya da ince ayar: **kod değişmez**, değerler dosyadan gelir |
| Tensör adları | GGUF tensör tablosu: `blk.{i}.attn_q.weight` gibi (llama.cpp `LLM_TENSOR_NAMES`) | Mimari tanımlayıcısındaki tensör tablosu | Aynı |
| Çalışma ayarları | llama-server bayrakları (`--ctx-size`, `--reasoning-budget`, ...) ve istek alanları (`temperature`, `top_k`, `min_p`, `presence_penalty`, ...) | `RuntimeOptions` | Kod değişmez; profil dosyası değişir |
| Sohbet şablonu | GGUF `tokenizer.chat_template` (Jinja) ya da `--chat-template-file` | `chat` | Yeni şablon biçimi gerekirse `chat` içinde bir uygulama |

```mermaid
flowchart LR
    GGUF["GGUF meta verisi"] --> KV["Anahtar-değer deposu"]
    OVR["Profil: override-kv<br/>(llama.cpp biçimi)"] --> KV
    KV --> DESC["Mimari tanımlayıcısı<br/>core/models/&lt;arch&gt;/config<br/>(anahtar → alan tablosu)"]
    DESC --> MC["ModelConfig"] --> GRAPH["models/&lt;arch&gt; (grafik)"]
    FLAGS["Sunucu bayrakları<br/>(llama-server adlarıyla)"] --> RO["RuntimeOptions"]
    REQ["İstek alanları<br/>(llama-server / OpenAI adlarıyla)"] --> RO
    RO --> SES["session, sampler, chat"]
    MC --> REP["Yükleme raporu:<br/>okunan, varsayılan, bilinmeyen anahtarlar"]
    RO --> REP
```

Kurallar:
1. **Grafik kodu GGUF anahtarı okumaz.** `models/<arch>` yalnız `ModelConfig`'i görür. Anahtar → alan eşlemesi mimari
   başına **bildirimsel bir tablodur**: GGUF anahtarı, alan adı, tür, zorunlu mu ya da varsayılanı ne, kaynak satırı
   (llama.cpp'de hangi dosya). Türetilen alanlar (ör. `head_dim = key_length`, yoksa `n_embd / n_head`) adı konmuş
   küçük fonksiyonlardır, llama.cpp'deki türetmeyle aynı.
2. **Katman deseni de yapılandırmadır.** Hangi katmanın tam dikkat, hangisinin DeltaNet olduğu; kayan pencere ya da
   global olduğu; KV paylaşımı, PLE ve döngü aralığı meta veriden gelir (dizi ya da aralık anahtarları). Grafik kodunda
   katman numarası yazılmaz.
3. **Mimari farkları adla değil bayrakla dallanır.** Bonsai gibi aynı grafiği az farkla kullanan bir model
   (`qwen35` + FWHT) `ModelConfig`'te bir bayrak ve tanımlayıcıda bir satırdır. Grafik `if model == "bonsai"` değil
   `if config.fwht_block > 0` diye dallanır.
4. **Geçersiz kılma llama.cpp biçimindedir.** Profil, llama.cpp'nin `--override-kv KEY=TYPE:VALUE` biçimiyle herhangi
   bir meta veri anahtarını değiştirebilir (ör. düzeltilmiş RoPE ölçeği, farklı bağlam uzunluğu). Değer `ModelConfig`
   kurulmadan önce uygulanır, yani grafik farkı görmez.
5. **Hiçbir şey sessizce varsayılana düşmez.** Eksik zorunlu anahtar hata verir; hata mimariyi ve anahtarı söyler.
   Dosyada olup okumadığımız anahtarlar ile varsayılanı kullanılan alanlar yükleme raporunda listelenir. Çalışma
   ayarlarında her alan üç sınıftan birindedir: **destekleniyor**; **yalnız etkisiz değeri kabul ediliyor** (ör.
   `xtc_probability: 0`); **desteklenmiyor** (hata). Bilinmeyen alan da hatadır; asla yok sayılmaz. Bu kural
   2026-11-25'teki bir ölçüm dersinden gelir (sunucunun eksik alanları kendi
   varsayılanıyla doldurması koşuları bozmuştu).
6. **Öncelik llama.cpp'deki gibidir:** GGUF < profilin `override-kv` satırları < sunucu bayrakları < istek alanları.
   Motor uygulanan değerleri llama-server'ın `/props` uç noktasına benzer bir raporla geri verir. Böylece ev sahibinin
   `preflight` denetimi motoru da doğrulayabilir.
7. **Profil ev sahibindedir.** Hangi modelin hangi ayarla koşacağı (ev sahibinin model profili) motorda değil,
   ev sahibinde durur. Motor, o profilin ürettiği sunucu argümanlarını ve istek gövdesini **değiştirmeden** kabul eder.
   Hedef, aynı profilin hem llama-server'ı hem bu motoru sürmesi.

Yeni bir model geldiğinde ne değişir:

| Durum | Değişen | Değişmeyen |
|---|---|---|
| Bilinen mimaride yeni boyut, ince ayar ya da yeni nicemleme karışımı | Hiçbir kod (yeni nicemleme türüyse bölüm 7) | Her şey |
| Bilinen model, farklı ayar (bağlam, RoPE ölçeği, örnekleme) | Ev sahibindeki profil | Motor |
| Bilinen grafiğe yakın yeni mimari (Bonsai gibi) | Tanımlayıcıya satırlar, `ModelConfig`'e bayrak, grafikte bayrakla dallanan küçük bir dal | Diğer mimariler, arka uçlar |
| Yeni işlemli yeni mimari (Gemma 4 PLE, Inkling döngüsü) | Yeni `models/<arch>`, gerekirse arka uca yeni işlem (bölüm 13) | Mevcut mimariler |

**İlk uygulanan parça: `override-kv` (2026-12-06, yalnız `qwen35`).** İlk kullanıcısı T2 dilimi (bölüm 8.0.1):
`qwen35.block_count=int:4` gerçek dosyanın yalnız ilk 4 katmanını koşturur (sonraki katmanların ağırlıkları okunmaz).

```mermaid
flowchart LR
    TXT["'qwen35.block_count=int:4,...'<br/>(C API / Engine::Load)"] --> P["ParseKvOverrides<br/>(gguf_lookup.h, constexpr)"]
    P -->|"biçim hatası"| E1["Load hatası: 'override-kv: ...'"]
    P --> CHK["Qwen35 tablosunda var mı,<br/>türü alanla uyuşuyor mu?"]
    CHK -->|"hayır"| E2["Load hatası: anahtar adıyla"]
    CHK --> RD["ReadQwen35Config:<br/>önce override, yoksa GGUF"] --> CONS["Consistent()"] --> MC["Qwen35Config"]
```

- Biçim llama.cpp `common/arg.cpp` `--override-kv` ile aynı: `KEY=TYPE:VALUE`, `TYPE` ∈ `int`, `float`, `bool`,
  `str`; birden çok satır virgülle ayrılır. Ayrıştırıcı kopyalamaz: anahtar ve değer, girdi metnine bakan `Str`'lerdir
  (metni `Engine` saklar).
- Kural 5 gereği hiçbir satır sessizce yok sayılmaz: mimarinin tablosunda olmayan anahtar ya da alanla uyuşmayan tür
  (`int` alana `float` gibi; llama.cpp de türü denetler) yüklemeyi hatayla durdurur. Bugün tabloda yalnız sayı alanları
  olduğu için `bool`/`str` satırları ayrıştırılır ama `qwen35` için reddedilir.
- Değer GGUF değerinin yerine `Consistent()` denetiminden **önce** konur; tutarsız bir geçersiz kılma (ör.
  `ssm.inner_size` ile `time_step_rank` uyuşmazlığı) dosyadaki tutarsızlıkla aynı hatayı verir.
- Giriş noktaları: `Engine::Load(path, use_vulkan, fast_math, overrides)` ve C API
  `odana_model_load_override(path, overrides, use_vulkan)`. Qwen3 eski okuyucuyla kaldığından, `qwen3` dosyasına boş
  olmayan geçersiz kılma verilirse yükleme reddedilir.

### 4.2 GGUF okuyucu (`core/gguf/`)

**Biçim:** GGUF v3, `docs/external/gguf_spec.md` (ggml deposundan, commit `cd6d2b7`, MIT). Biçimin uygulamadaki
tanımı llama.cpp'nin okuyucusudur (`ggml/src/gguf.cpp`, commit `8b8de44`). Belge ile okuyucu ayrıştığında okuyucuya
uyarız: **llama.cpp'nin yüklediği her dosyayı yükleriz, reddettiğini aynı nedenle reddederiz.** Farklar:

| Konu | Belge | llama.cpp (bizim davranışımız) |
|---|---|---|
| İç içe dizi | İzinli | Reddedilir (`kNestedArray`) |
| `bool` değeri 0/1 dışında | Geçersiz | 0 dışı her bayt `true` |
| `general.alignment` | 8'in katı | `UINT32` türünde, sıfır olmayan 2'nin kuvveti |
| Tensör ofsetleri | Hizalı | Hizalı **ve** dosya sırasıyla bitişik: `offset_i = Σ pad(nbytes_<i)` |
| Tensör yoksa veri bölümü | Hizalanır | Tensör bilgilerinin hemen sonrası (dolgu yok) |
| Sürüm | 3 | 2 ve 3 okunur; 0 bozuk; düşük 16 biti 0 olan sürüm = ters bayt sırası; 1 ve > 3 desteklenmez |
| Sınırlar | — | Dize ≤ 1 GiB, dizi ≤ 2³⁰ eleman, tensör adı < 64 bayt ve NUL'suz, anahtar boş değil ve NUL'suz, en çok 4 boyut, eleman sayısı int64'e sığar, ilk boyut blok boyunun katı, yinelenen anahtar ve tensör adı yok |

**Arayüz.** Ayrıştırma iki adımdır, ikisi de `constexpr`'dir (derleme zamanında sınanabilir):
1. `ReadCounts(bytes)`: ilk 24 bayttan sürüm ve sayaçlar; arayanın ne kadar yer ayıracağını söyler.
2. `ParseInto(bytes, file_size, kvs, tensors, hash_slots, &file)`: arayanın verdiği dizilere anahtar-değer ve tensör
   kayıtlarını yazar. Kayıtlar arabelleğe **ofset** tutar, kopya yapmaz. Değerler `GetUint`/`GetInt`/`GetFloat`/
   `GetBool`/`GetString` ve dizi görünümüyle okunur; tamsayı genişletme (u32 → u64) okuyucunun işidir, çünkü belge
   "sayaçlar çoğunlukla uint64 ama uint32 de olabilir" diyor.

Çalışma zamanı sarmalayıcısı `Parse(bytes, size, file_size, allocator, &file)` dizileri ayırıcıdan alıp `ParseInto`'yu
çağırır. **Artımlı okuma:** arabellek başlığın tamamını içermiyorsa sonuç `kNeedMore` olur ve `file.need` kaç bayt
gerektiğini söyler. Tarayıcıda JS `File.slice` ile o kadarını okuyup yeniden çağırır. Başlık birkaç MB, ayrıştırma
milisaniyeler sürer; yeniden başlamak artımlı durum tutmaktan basittir. `need > file_size` ise sonuç `kTruncated` olur.
Hata durumunda `file.error_offset` ve `file.error_index` hatanın yerini gösterir.

**Hazır ayrıştırıcı mı, kendimiz mi? Karar: kendimiz yazıyoruz; gguf-py yalnız test referansı.**

| Seçenek | Uygun mu | Neden |
|---|---|---|
| llama.cpp `gguf.cpp` | Hayır | `std::string`/`vector`/`unordered_set`, `FILE*`, istisnalar ve ggml bağlamı ister. WASM'da libc ve standart kütüphane yok (`wasm32-wasi` + libc++ ile 915 KB ve WASI içe aktarmaları geliyor, denendi). Her değeri kopyalar |
| gguf-py (resmi Python paketi) | Yalnız test | Python; 12 yerel dosyada başlık başına **5-16 s** (sözlükteki her dize için ayrı nesne); 0.19.0 tür 42'yi (`Q2_0`) tanımıyor, Bonsai ve Inkling'de hata veriyor |
| JS ayrıştırıcıları (ör. `@huggingface/gguf`) | Hayır | Yerel motor da aynı okuyucuyu kullanacak; çekirdek C++ |
| **Kendi `constexpr` okuyucumuz** | **Evet** | Libc'siz ve kopyasız; artımlı (`File.slice`); hem WASM'da hem yerelde aynı kod; derleme zamanı testleri; ~400 satır |

Hız gerekçesi: okuyucu tensör verisine dokunmaz. Başlık tek geçişte okunur. İş, başlık boyutuyla doğrusaldır (en büyük
yerel başlık 15,8 MB, Gemma 4). Yinelenen anahtar ve tensör adı denetimi, arayanın verdiği yuvalarda FNV-1a karma
tablosuyla O(n) yapılır. Ölçülen süreler bölüm 4.2.1'e işlenir; hedef, en büyük başlıkta tek basamaklı milisaniye.

**Tür tablosu** (`core/gguf/ggml_types.h`): her `ggml_type` için blok boyu ve blok baytı, `constexpr` dizi. Sıra ve
değerler `static_assert` ile derleme anında denetlenir. Kaynak: gguf-py `GGML_QUANT_SIZES`; onda olmayan 42 (`Q2_0`:
64 değer, 18 bayt) ve 43 (`F8_E4M3`: 1, 1) için llama.cpp `ggml-common.h`/`ggml.c`. Kaldırılmış türler (4, 5, 31-33,
36-38) blok boyu 0'dır ve reddedilir. Tablonun bilmediği yeni bir tür `kBadTensorType` verir; yeni tür eklemek tabloya
bir satırdır (bölüm 7).

Testler (`tests/test_gguf.py`):
- **Referans 1, gguf-py yazıcısı:** bütün skaler türler uç değerleriyle, bütün dizi türleri, boş dizi, tensörler
  (1-4 boyut, birkaç tür), özel hizalama, tensörsüz dosya. Okuduğumuz her değer bayt bayt aynı olmalı.
- **Referans 2, gguf-py okuyucusu:** `~/models/` altındaki gerçek dosyalarda (yalnız başlık okunur;
  yoksa test atlanır) bütün anahtar-değerler ve tensör tablosu aynı. gguf-py'nin tanımadığı türler için okuyucunun
  bayt düzeyindeki ayrıştırması kullanılır (son türe çevirme adımı atlanır). Bu testler yavaştır (gguf-py yüzünden
  dosya başına ~10 s); `real_models` işaretiyle seçilebilir.
- **Referans 3, llama.cpp kuralları:** testte bayt bayt kurulan bozuk dosyalar. Yukarıdaki tablodaki her kural için bir
  dosya, beklenen hata koduyla.
- **Artımlı okuma:** küçük bir dosyanın her öneki için `kNeedMore` ve `need > önek`; gerçek dosyalar 1 MB'tan başlayıp
  `need` ile büyütülerek okunur.
- **WASM = yerel:** aynı testler yerel paylaşılan kitaplıkta (ctypes) ve Chromium'daki WASM'da koşar; gerçek dosyada iki
  derlemenin çıktısı aynı.
- **Derleme zamanı:** küçük el yapımı GGUF dizileri üzerinde `static_assert` testleri (`core/gguf/gguf_static_tests.cpp`).
  Her derlemede koşar.

#### 4.2.1 Ölçülen başlık okuma süreleri

(Testler yazıldıktan sonra doldurulur.)

Testler (motor aşamasında, önce yazılır):
- **Tanımlayıcı testi:** testte üretilen sahte GGUF başlığı → beklenen `ModelConfig`; eksik zorunlu anahtar → anahtarı
  adlandıran hata; `override-kv` uygulanıyor; bilinmeyen anahtar raporda.
- **llama.cpp eşdeğerliği:** gerçek model dosyalarında (`~/models/`, yalnız başlık okunur; dosya yoksa
  test atlanır) `ModelConfig`, llama.cpp'nin yüklerken yazdığı hiperparametre satırlarıyla karşılaştırılır. Satır adları
  (`print_info:` çıktısı) tanımlayıcıda her alanın yanında tutulur. Kayıtlar sahibinin bir kez koştuğu llama.cpp
  çıktısından alınır.
- **Çalışma ayarı kapsamı:** ev sahibinin ayar dosyasındaki her sunucu bayrağı ve istek alanı üç sınıftan birinde
  (ev sahibinin ayar sınıflandırma denetiminin motordaki karşılığı). Sınıflanmamış alan testi kırmızıya çevirir.

### 4.3 En küçük çalışan sürüm (2026-12-05): `native/engine/`

Amaç: gerçek bir modelle uçtan uca metin üretmek, hız ikinci planda. Kapsam bilerek dar:
- **Model:** `qwen3` mimarisi (`~/models/qwen3-1.7b`, Q4_K_M). Tensör türleri Q4_K, Q6_K, F32. Qwen3.5
  (DeltaNet), Gemma 4 ve diğerleri sonraki adımlardır.
- **Yalnız yerel (x86_64-linux), tek iş parçacığı, skaler.** Dosya `mmap` ile açılır; matvec satır satır açılıp
  (dequantize) float32 nokta çarpımıyla yapılır. KV önbelleği float32. Libc ve libm kullanılır; bu yüzden kod
  `core/`'da değil `native/engine/`'de durur (`core/` WASM'da da derlenir).
- **Parçalar:** `quants` (Q4_K, Q6_K, Q8_0, F16, F32 satır açma; tanımlar `ggml-quants.c` ile aynı), `tokenizer`
  (GPT-2 bayt düzeyi BPE; `tokenizer.ggml.pre` üzerinden `qwen2` veya `inkling2`/`gpt-4o`/`o200k` ön bölme kuralları,
  `native/engine/unicode_cat.h` Unicode kategori aralık tablosu, `ignore_merges` desteği — `inkling2` için varsayılan
  açık ve `tokenizer.ggml.ignore_merges` ile geçersiz kılınabilir — ve `kTokenTypeUnused` atlaması; özel tokenler
  bütün olarak eşlenir), `qwen3` (RMSNorm, q/k başına RMSNorm, NEOX RoPE, GQA dikkat, SwiGLU, ortak çıkış katmanı),
  açgözlü seçim. Hiperparametreler GGUF anahtarlarından okunur (bölüm 4.1'in ilk, küçük hali).
- **C arayüzü:** `odana_model_load`, `odana_tokenize`, `odana_token_text`, `odana_model_step` (bir token işler,
  açgözlü sonraki tokeni verir); `native/cli.cpp` bunlarla `odana MODEL "prompt" N` komutunu sunar.
- **Doğrulama:** satır açma gguf-py `gguf.quants.dequantize` ile gerçek tensörlerde karşılaştırılır; tokenizer gidiş
  dönüşü ve özel tokenler; uçtan uca "The capital of France is" → "Paris" (açgözlü). llama.cpp ile token token
  karşılaştırma ve tam ön bölme ifadesi sonraki adımdır (bölüm 8).

### 4.4 İlk GPU çıkarımı: WebGL2 arka ucu (2026-12-05)

Amaç: aynı `qwen3` grafiğini tarayıcıda GPU ile koşmak (bölüm 11 aşama 2'nin ilk adımı). Bölüm 4'teki kural burada
somutlaşır: **model kodu arka ucu bilmez.**

```mermaid
flowchart LR
    G["core/models/qwen3<br/>(grafik, libc'siz C++)"] --> B{{"Backend arayüzü<br/>Matvec · Row · F32"}}
    B --> CPU["native/engine: CpuBackend<br/>(mmap + core/quants satır açma)"]
    B --> JSB["web/wasm: JsBackend<br/>(WASM içe aktarmaları)"]
    JSB --> GL["web/engine.js: WebGL2<br/>Q4_K / Q6_K dokuları"]
```

- **`core/backend/backend.h`:** `Matvec(ağırlık, x, y)` (y = W·x, float32), `Row(ağırlık, satır, out)` (gömme satırı),
  `F32(ağırlık)` (norm ağırlıkları, CPU'da). Ağırlık = GGUF tensör sırası + tür + boyutlar.
- **`core/models/qwen3`:** bölüm 4.3'teki grafik, `std` ve libm olmadan (`core/base/math.h`: kendi `Exp`, `Sin`,
  `Cos`, `Log`; `constexpr`, `static_assert` testli). Yerel ve WASM derlemesi aynı matematiği kullanır.
- **`core/quants`:** satır açma (F32, F16, Q8_0, Q4_K, Q6_K) çekirdeğe taşınır; yerelde CpuBackend, tarayıcıda gömme
  satırı için kullanılır.
- **Tarayıcı (`web/`):** JS, GGUF başlığını `File.slice` ile artımlı okuyup WASM'a verir (`core/gguf`). Her Q4_K/Q6_K
  tensörü okunur, bölüm 5.2'deki düzene yeniden paketlenir ve dokuya yüklenir. Ağırlıklar WASM belleğine girmez;
  yalnız F32 normlar ve istenen gömme satırı girer. Matvec: x `RGBA32F` dokuya, satır başına bir parça, sonuç
  `readPixels` ile geri. İlk sürüm her matvec'te geri okur (doğruluk önce; katmanı GPU'da tutmak sonraki hız adımı).
  Bayt adresleri kaydırma ve maskeyle (doku genişliği 4096).
- **Test (GPU'suz):** gguf-py ile yazılan küçük bir rastgele `qwen3` dosyası (gizli boyut 256, 2 katman, Q4_K/Q6_K)
  yerel CpuBackend'de ve Chromium'da WebGL2 (SwiftShader) ile koşulur. Logitler `≤ 1e-3 · max|logit|` içinde ve
  açgözlü tokenler aynı olmalı. Gerçek GPU'da Qwen3-1.7B koşusunu sahibi `dist/engine_demo.html` ile başlatır.
- Sınırlar: tokenizer tarayıcıda yok (sayfa yerel `odana` ile aynı token kimliklerini alır ya da metin yerine kimlik
  girilir); Qwen3.5/DeltaNet yok; WebGPU yolu yok.
- **Durum (2026-12-05):** `tests/test_gpu_inference.py` yeşil. Küçük modelde WebGL2 (SwiftShader) logitleri yerel CPU ile
  tolerans içinde, açgözlü tokenler aynı. Gölgelendiriciye sokulan bir hatayı yakaladı.
- **Gerçek GPU'da (2026-12-05):** Qwen3-1.7B Q4_K_M, AMD RX 6700 XT (WSLg, Mesa d3d12, ANGLE GL), "The capital of
  France is" → " Paris"; yerel CPU motoruyla aynı token. Yükleme 1 GB için ~7 s, token başına ~310 ms (~3 tok/s;
  her matvec'te `readPixels` geri okuması yüzünden yavaş, beklenen). Bu koşu iki hatayı ortaya çıkardı: başlık
  okuması her öğe için yeniden okuyordu (artık ikiye katlanan okuma; `test_large_header_is_read_in_few_requests`)
  ve yükleme ilerlemesi yoktu (`onProgress`; `test_load_reports_weight_progress`).

### 4.5 Katmanlar GPU'da: aygıtta yaşayan tensörler (2026-12-05)

Sorun: 4.4'te arka uç yalnız `Matvec` biliyordu. Etkinleştirmeler WASM belleğinde duruyor, her matvec'te x GPU'ya
gidiyor, sonuç `readPixels` ile geri geliyordu (Qwen3-1.7B'de token başına 197 matvec = 197 geri okuma, ~310 ms).
Çözüm: etkinleştirmeler ve KV önbelleği **arka ucun belleğinde** yaşar; grafik yalnız tutamak (`Tensor`) taşır.
Token başına tek geri okuma kalır: logitler.

```mermaid
flowchart LR
    G["core/models/qwen3<br/>(sıra: hangi işlem, hangi tensör)"] --> B{{"Backend: Tensor işlemleri"}}
    B --> CPU["core/backend/cpu_backend<br/>(başvuru uygulaması, ana bellek)"]
    B --> JSB["web/wasm: JsBackend"] --> GL["engine.js: WebGL2<br/>her işlem bir gölgelendirici,<br/>tensörler R32F doku"]
    GL -. "token başına 1 readPixels (logitler)" .-> JSB
```

**Arayüz (`core/backend/backend.h`).** `Tensor = {id, size}`: arka ucun belleğinde `size` float. İşlemler:

| İşlem | Anlamı | Not |
|---|---|---|
| `Allocate(n)` | sıfırlı n float | Init'te; adım sırasında ayırma yok |
| `Upload(t, host)` / `Read(t, host)` | ana bellek ↔ aygıt | Upload: RoPE tablosu; Read: yalnız logitler |
| `Embed(w, satır, out)` | gömme satırı | WebGL2: WASM satır açar, tek satır yüklenir |
| `Matvec(w, x, y)` | y = W·x | |
| `RmsNorm(x, w, eps, y)` | `w.cols`'luk gruplar halinde RMSNorm | Başa göre q/k normu da bu; y = x olabilir |
| `Rope(x, baş_boyu, tablo, konum)` | NEOX RoPE, yerinde | cos/sin tablosu Init'te `core/base/math` ile (double) hesaplanır, yüklenir: iki arka uç aynı açıları kullanır |
| `Copy(src, dst, ofset)` | KV önbelleğine yazma | |
| `Attention(q, K, V, şekil, uzunluk, out)` | GQA nedensel dikkat | WebGL2: iki geçiş (puanlar, sonra softmax·V) |
| `Add(x, y)` / `SwiGlu(g, u)` | x += y / g = silu(g)·u | yerinde |

**Kurallar.** Yerinde işlemler arayüzde serbesttir. WebGL2 bir dokuyu aynı anda okuyup yazamadığı için arka uç
sonucu yedek dokuya yazar ve tensörün dokusunu yedekle değiştirir; grafik bunu bilmez. CPU başvuru uygulaması
`core/backend/cpu_backend`'e taşınır (libc'siz, `Allocator` ile). Yarın tarayıcıdaki CPU çalışanları da onu
kullanabilir. Sayısal fark: GPU float toplar, CPU RMSNorm toplamını double tutar; bu yüzden test toleransı (4.4)
aynı kalır.

**WebGL2 düzeni.** Her tensör 4096 genişlikte `R32F` dokudur (i. öğe `(i & 4095, i >> 12)`); her işlem çıktı öğesi
başına bir parça (fragment) çizer. RMSNorm her parçada grubunun karesel toplamını yeniden hesaplar: basit ama
gereksiz iş (grup 2048 iken 2048 kat). Ölçüm gösterirse iki geçişli indirgemeye geçilir. Logitler `RGBA/FLOAT`
ile okunur (`RED` okuması her sürücüde yok).

**Test.** (1) 4.4'teki küçük model karşılaştırması (logitler ve tokenler CPU ile aynı) bütün işlemleri uçtan uca
kapsar. (2) Yeni: bir `Step` en fazla **bir** `readPixels` yapar (`test_step_reads_back_once`). (3) Yerel Paris
testi CPU başvuru uygulamasını doğrular.

**Literatürden sonra eklenen kararlar (RESEARCH bölüm 7-8, 2026-12-05).**
- **n token tek girişte:** `Forward(tokens, ilk_konum)` hem prompt'u (en çok `max_batch` tokenlik parçalar) hem
  tek adımı işler; işlemler `n` satır üzerinde çalışır. Yarın prompt-lookup ve spekülatif doğrulama aynı yolu kullanır.
  Logit yalnız son token için hesaplanır.
- **Argmax GPU'da:** iki geçiş (256'lık parçaların kazananı, sonra genel kazanan), tek piksel geri okuma. Logitler
  yalnız istenince (`Logits()`) okunur.
- **Birleştirilmiş işlemler** (dispatch sayısı batch 1'de belirleyici): girdi RMSNorm'u `Linear`/`GateUp` içinde,
  artık bağlantı `Linear(kAdd)` ile, V doğrudan önbelleğe, K norm+RoPE ile önbelleğe. Katman başına 9 geçiş
  (önce ~20 işlem).
- **Hibrit CPU+GPU:** bugünkü hedeflerde çözümlemede kazanç yok (RESEARCH 8). Gerekirse işlemi tensörün aygıtına
  yönlendiren bir "bileşik arka uç" `Backend`'i uygular; grafik değişmez.
- **Kod biçimi:** arayüzde ham işaretçi yok (`Span`, `Rows`, `Norm::With`, `enum class Output`); işaretçiler yalnız
  WASM ABI sınırında (`engine_api.cpp`).

**Durum (2026-12-05).** `test_gpu_inference.py` 6/6 yeşil (küçük modelde prefill ve adım adım WebGL2 = CPU; adım
başına tek `readPixels`). Gerçek GPU (RX 6700 XT, Qwen3-1.7B Q4_K_M): çözümleme **310 → 136 ms/token** (~7,4 tok/s),
5 tokenlik prompt tek geçişte 195 ms, sonraki token yine CPU ile aynı; 16 token " Paris. The capital of Germany is
Berlin. The capital of Italy is Rome." Hâlâ bant genişliği sınırının çok altında (1 GB ağırlık, ~384 GB/s → ~3 ms
kuram).

**Çekirdek ayarı (2026-12-05).** Ölçüm (her çizimden sonra 1 piksel okuyarak zorla eşzamanlama; Chrome'da
`gl.finish()` beklemiyor): sürenin ~%90'ı `Linear` ve `GateUp`. İki değişiklik:
- **Girdi paketleme geçişi:** `Linear`/`GateUp` girdisini önce ayrı bir geçişte (isteğe bağlı RMSNorm uygulanmış
  olarak) `RGBA32F`'ye paketler; aynı girdi değişmedikçe (sürüm sayacı) yeniden paketlenmez, q/k/v tek paketi
  paylaşır. Arayüzdeki "birleştirilmiş norm" anlamı aynı kalır; yalnız WebGL2 içinde iki geçiş olur. Böylece her
  çıktı satırının normu yeniden hesaplaması ve float başına okuma kalkar.
- **Texel başına okuma:** Q4_K/Q6_K nokta çarpımı 16 baytlık texel'i bir kez okur, 4'lü baytları `vec4` girdiyle
  `dot()` eder; Q4_K'de `Σ(d·q − m)·x = d·dot(q,x) − m·Σx`.

Sonuç: **136 → 36,6 ms/token (~27 tok/s)**, 5 tokenlik prompt 195 → 47 ms; çıktı aynı, CPU ile eşleşiyor.

**İkinci tur (2026-12-05).** Ölçüm yöntemi: işlem türünü atlayıp (çizmeyip) adım süresinin ne kadar düştüğüne bakmak
(ablasyon); 1 piksellik eşzamanlama okuması her çizime ~1-2 ms ekleyip farkları bastırıyordu. 36 ms'nin dağılımı:
`linear` 16,8, `pack` 8,3, `gateUp` 5,0 ms. Üç değişiklik:
- **İki aşamalı norm:** satır başına 16 kısmi kareler toplamı (`NORM_PARTS`), pack yalnız 16 sayıyı toplar
  (pack 8,3 → 1,4 ms).
- **Split-K:** `Linear`/`GateUp` satırı süper blok aralıklarına böler, parça sayısı `targetFragments`'a (16384)
  ulaşana kadar; sonra indirgeme geçişi toplar (artık eklemeyle). k/v gibi 1024 satırlık çarpımlar artık GPU'yu
  doldurur. Testte `targetFragments` çok büyük verilerek bölme her yerde zorlanır
  (`test_split_k_products_match_native_cpu`).
- **Satır serpiştirmeli ağırlık düzeni:** satır r'nin j. texel'i `j·satır_sayısı + r`'ye yüklenir; komşu parçalar
  (komşu satırlar) aynı adımda komşu texel'leri okur (birleşik okuma; RESEARCH 7). Kısmi toplamlar da segment
  öncelikli: komşu parçalar komşu satırlar.
- Yüklemenin sonunda tek tokenlık ısınma geçişi: sürücünün ilk tek-token geçişindeki bir kerelik ~190 ms'si
  kullanıcının ilk tokenına düşmez.

Sonuç: **36,6 → 15 ms/token (~67 tok/s)**, ilk token 14,8 ms, 5 tokenlik prompt 25 ms; çıktı aynı. İlk sürümden
(310 ms) 20 kat.

**Üçüncü tur (2026-12-05): doğal `RGBA32F` + `QkvNormRope` birleştirme.** Ablasyon, 15 ms'de 621 draw/adım ve 3,3 ms
JS/GL yükü ile darboğazın geçiş sayısında (~24 µs/draw) olduğunu gösterdi. Dört kalıcı kazanç:
- **Doğal `RGBA32F` aktivasyonlar ve grup-şerit ağırlık düzeni (`interleave4`):** `r = 4g + l` satırının `j.` texel'i
  `(4j + l)·(satır/4) + g` konumunda; komşu parçalar hem split-K (`splits > 1`) hem doğrudan `RGBA32F` (`splits = 1`)
  yolunda %100 stride-1 birleşik okuma yapar. `NO_NORM` girdileri (`o_proj`, `ffn_down`) doğrudan okunur (-56 `pack`
  geçişi); `norm_parts`, `norm_rope`, `scores`, `attend` ve `argmax` 4'lü vektörle çalışır.
- **`Q6_K` ve `Q4_K` çekirdek temizliği:** `DotQ6_K`'da 4 kat gereksiz `ql`/`qh`/`s` doku okuması kaldırıldı;
  `DotQ4_K`'da alt-blok ölçek/min çarpımı döngü dışına alındı; `gateUp` Q4_K+Q4_K tek döngüde `X4` okumasını paylaşır.
- **GL durum önbelleği + sıkı viewport:** VAO ve sampler birimleri tek seferde bağlanır, değişmeyen program/FBO/doku
  çağrıları atlanır, tek satırlık yazımlarda viewport genişliği `count`'a daraltılır (JS/GL yükü 3,3 → 2,4 ms).
- **Birleştirilmiş `Backend::QkvNormRope`:** Q, K, V tek split-K geçişinde hesaplanır (`q_rows4/k_rows4/v_rows4` 64'ün
  katı → sıfır dal sapması), Q ve K'nın `reduce + NormRope` işlemi tek geçişte birleşir, V doğrudan önbelleğe indirgenir
  (katman başına 8 → 4 draw; toplam **621 → 453 draw/adım**).

Sonuç: **15,45 → 13,20 ms/token (~75,8 tok/s)**, ilk token 13,6 ms, çıktı CPU ile birebir aynı.

**Ölçülüp reddedilen adaylar (RX 6700 XT, ANGLE D3D12):**
- *Tek geçişli `vec4` RMSNorm:* 57 `norm_parts` geçişini kaldırsa da 512 parça × 512 `vec4` okuma yüzünden 4,0 ms'ye
  çıktı (+1,1 ms yavaş; 2 aşamalı `vec4` `norm_parts` korundu).
- *Stride-4 `Dot4` Q6_K:* VGPR yazmaç taşması + önbellek çizgisi israfı (`lm_head_q6k` 1,3 → 2,9 ms; grup-şerit
  `interleave4` ile düzeltildi).
- *`EXT_float_blend` + `drawArraysInstanced` split-K:* 140 `linear_reduce` geçişini kaldırdı (425 draw), ama üst üste
  binen 8-16 örneğin ROP renk birleştiricisinde sıralanması yüzünden 15,65 ms'ye çıktı (+1,75 ms yavaş).
- *Tek geçişli Flash-Attention (online softmax):* 28 `scores` geçişini kaldırdı (425 draw), ama `head_dim/4 = 32`
  parçanın `Q·K` nokta çarpımını tekrarlaması yüzünden 15,00 ms'ye çıktı (+1,80 ms yavaş).

Kuramsal bant genişliği sınırı (~2,5-3 ms) hâlâ ~4-5 kat aşağıda; WebGL2'de 453 draw × ~20 µs ≈ 9 ms ANGLE/D3D12
komut tabanına yaklaşıldı. Bundan sonraki en büyük sıçramalar: (1) WebGL2'de kalan geçişleri daha da birleştirme
(`gateUp` + `norm` / MRT), (2) yerel motorda sıfır ANGLE yüküyle **Vulkan Compute** + sabit komut tamponları (bölüm 5.3)
ve (3) Qwen3.5 + parçalı Gated DeltaNet.

**Mimari modele özgü mü? (sahibinin sorusu, 2026-12-05)** Hayır, ama iki zayıf nokta var:
- Modele özgü olan yalnız `core/models/qwen3` (bölüm 4: her mimari kendi grafik dosyası). `gguf`, `quants`, `backend`,
  WebGL2 arka ucu ve `engine.js` model bilmez. Arka uç yalnız `Matvec`/`Row`/`F32` görür.
- **Zayıf nokta 1: ortak katman parçaları grafiğin içinde.** RMSNorm, NEOX RoPE, GQA dikkati ve SwiGLU şimdilik
  `qwen3.cpp`'de. İkinci mimari (Qwen3.5'in gated attention katmanı aynı parçaları kullanır) gelmeden önce bunlar
  `core/layers/` altına ayrı, testli fonksiyonlar olarak çıkarılır; grafik dosyaları yalnız sırayı tarif eder.
- **Zayıf nokta 2: hiperparametreler doğrudan `qwen3.*` anahtarlarından okunuyor.** Bölüm 4.1'deki bildirimsel
  `config` tanımlayıcısı (anahtar → alan tablosu, `override-kv`) henüz yazılmadı. Qwen3.5'ten önce yazılır ve
  `Qwen3::Init` onu kullanır.
- Demo sayfasındaki `<|im_end|>` kimliği ve yerel araçtaki ChatML sarmalayıcısı modele özgü; bunlar `chat` modülüne
  (bölüm 4) taşınacak.

### 4.6 Qwen3.5 grafiği: `core/models/qwen35` (2026-12-05)

Matematik bölüm 2.1'de. Bu bölüm kodun nasıl bölündüğünü anlatır. İlk sürüm yalnız **CPU başvuru arka ucunda**
çalışır (skaler, token token DeltaNet); Vulkan ve WebGL2 sonraki adımlardır, parçalı DeltaNet (bölüm 5.2) de.

```mermaid
flowchart TB
    CFG["Qwen35Config<br/>(bildirimsel anahtar tablosu: qwen35.* → alan)"] --> G["core/models/qwen35<br/>katman düzeni: (i+1) mod aralık"]
    G -->|"DeltaNet katmanı"| D["Linear ×4 (qkv, z, α, β)<br/>CausalConvSilu → GatedDeltaNet<br/>→ GatedRmsNorm → Linear(+x)"]
    G -->|"tam dikkat katmanı"| A["Linear (q|kapı, k, v→KV)<br/>HeadNormRope ×2 → Attention<br/>→ SigmoidGate → Linear(+x)"]
    G --> F["GateUp → Linear(+x)<br/>(Qwen3 ile aynı)"]
    D & A & F --> B{{"Backend (backend.h)"}}
    B --> CPU["cpu_backend: hepsi"]
    B --> VK["vk_backend / WebGL2:<br/>Supports(kRecurrent) = false → Init reddeder"]
```

**Yeni arka uç işlemleri** (CPU başvurusu anlamı tanımlar; diğer arka uçlar `Supports(Feature::kRecurrent)`
`true` diyene kadar Qwen3.5'i yüklemez, sessizce yanlış hesap yapmaz):

| İşlem | Anlamı |
|---|---|
| `HeadNormRope(Heads x, n, norm, head_dim, rope_dims, table, p0, out)` | Adımlı (strided) başlardan oku, baş başına RMSNorm, ilk `rope_dims` boyutta NEOX RoPE, başları bitişik yaz. Qwen3'ün `NormRope`'u bunun `rope_dims = head_dim`, adım = `head_dim` hâli |
| `HeadNormRopeQK(q, q_norm, q_out, k, k_norm, k_out, n, ...)` | q ve k için iki `HeadNormRope`; bağımsız olduklarından arka uç aralarına bariyer koymayabilir (varsayılan: iki çağrı) |
| `SigmoidGate(y, n, Heads gate, head_dim)` | `y_h ← y_h · sigmoid(kapı_h)` |
| `CausalConvSilu(x, n, kernel, state, out)` | Kanal başına nedensel konvolüsyon + SiLU; `state` son `K−1` girdiyi (en eskisi önce) tutar ve güncellenir |
| `GatedDeltaNet(qkv, α, β, n, dt_bias, a, shape, state, out)` | Bölüm 2.1 adım 3-5, token sırayla; `state` satırı = bir V başı, `S[i][j]` `i·v_dim + j`'de |
| `GatedRmsNorm(x, n, norm, head_dim, z)` | Yerinde: `x_h ← RMSNorm(x_h) · w · SiLU(z_h)` |

`Heads = {tensor, offset, stride}`: satırda baş `h`, `offset + h·stride` sütununda başlar. Böylece `attn_q`'nun iç içe
`[q | kapı]` çıktısı kopyalanmadan okunur.

**Durum ve konumlar.** DeltaNet katmanı başına iki kalıcı tensör: konvolüsyon durumu (3 × 8192) ve özyineli durum
(32 × 16384 ≈ 2 MB; 24 katmanda 48 MB). Özyineli durum geri alınamaz: `Forward(tokens, p0)` yalnız `p0 = 0` (durum
sıfırlanır) ya da `p0 = sonraki konum` kabul eder, aksi `kInvalidInput`. Önek anlık görüntüsü (bölüm 6) bu kısıtı
kaldıracak.

**Yapılandırma.** Bölüm 4.1'in ilk parçası: `Qwen35Config` alanları, `{GGUF anahtarı, üye işaretçisi, zorunlu}`
satırlarından oluşan `constexpr` bir tablodan okunur; eksik zorunlu anahtar `kMissingKey` verir. `override-kv` ve
yükleme raporu sonraki adımdır. Qwen3 şimdilik eski okuyucuyla kalır.

**Motor.** `native/engine` mimariyi `general.architecture`'dan seçer; iki model ortak küçük bir arayüz
(`models::Model`: `Forward`, `Logits`, `vocab`) üzerinden çağrılır.

### 4.7 Yerel sunucu: `native/server` (taslak, 2026-12-06)

Amaç (sahibinin önceliği): evde çevrimdışı sohbet ve kod asistanı (Cline, Open WebUI) için
llama-swap'teki `llama-server` profillerinin yerine geçmek. Ölçüt, aynı istek dizisinde tur başına ilk token süresi
ve tok/s (bölüm 1.3, H5).

```mermaid
flowchart LR
  C[İstemci: Cline / Open WebUI] -->|HTTP JSON, SSE| H[http: tek iş parçacığı, 127.0.0.1]
  H --> A[api: OpenAI chat + models]
  A --> T[chat_template: modele göre C++ şablonu]
  A --> S[sampler: temp, top_k, top_p, min_p, cezalar, seed]
  T --> P[prefix_cache: en uzun ortak önek]
  P --> E[engine: Forward / Step / Logits]
  E --> M[models: qwen35, qwen3, ...]
  A --> X[tool_parser: XML tool_call → OpenAI tool_calls]
```

- **http** (`native/server/http.*`): bağımlılıksız HTTP/1.1, POSIX/Winsock soketleri, `Content-Length` gövdeleri ve
  SSE akışı; aynı anda tek istek (`-np 1` gibi), sırada bekleyen sonraki.
- **api**: `GET /v1/models`, `GET /health`, `POST /v1/chat/completions` (`stream`, `tools`, `max_tokens`,
  `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `repeat_last_n`, `presence_penalty`,
  `frequency_penalty`, `seed`, `stop`). Desteklenmeyen alan açık hata verir (bölüm 4.1 ilkesi).
  Anthropic Messages (`/v1/messages`) ikinci adım.
- **chat_template**: Jinja motoru yok; her mimarinin şablonu C++'ta (Qwen3.5: GGUF'taki şablonun birebir karşılığı:
  `<tools>` JSON satırları, XML `tool_call`, `<think>` blokları, `enable_thinking`). Test: aynı mesaj listeleri için
  çıktı, llama-server `/apply-template` çıktısıyla bayt bayt aynı.
- **tool_parser**: üretilen metindeki `<tool_call><function=ad><parameter=p>…</parameter></function></tool_call>`
  bloklarını OpenAI `tool_calls`'a çevirir (parametre değeri JSON olarak ayrıştırılabiliyorsa JSON, değilse metin).
- **sampler**: logitlerden; `repeat_penalty`, `frequency_penalty`, `presence_penalty` (llama.cpp anlamıyla, son
  `repeat_last_n` token üzerinden: `repeat_penalty` pozitif logit'i böler / negatif logit'i çarpar; ardından
  `count * frequency_penalty + presence_penalty` çıkarılır) ve ardından `top_k -> top_p -> min_p -> temperature -> draw`.
  Ceza etkinken açgözlü (`temperature = 0`) yol da host logit'lerini okuyup cezayı uygular. `temperature = 0` ve ceza
  yokken açgözlü (bugünkü yol, testlerle aynı).
- **prefix_cache** (bölüm 6): istek token'ları ile önbellekteki dizinin en uzun ortak öneki. Dikkat katmanlarının KV'si
  konumla kesilir; DeltaNet/conv durumu geri alınamadığı için mesaj sınırlarında alınan anlık görüntülerden en yakını
  yüklenir, gerisi yeniden işlenir.
- **Bellek:** 9B + 128K bağlamda KV yalnız 8 dikkat katmanında (Qwen3.5); FP16 KV ≈ 8 × 2 × 4 × 256 × 2 B ×
  131 072 ≈ 4,3 GB, model 5,7 GB: 12 GB'a sığar. `--kv-q8` (`ODANA_KV_Q8=1`) ile Q8_0 KV ≈ 2,42 GB (`1,125 B/öğe`).

**İlk sürüm (2026-12-06): `odana_server` yürütülebiliri.**

| Dosya | İş |
|---|---|
| `http.h/.cpp` | `HttpServer::Listen(host, port)`, `Serve(handler)`: tek iş parçacığı, istek başına bir bağlantı (`Connection: close`), `Content-Length` gövdesi; `Responder` ile düz yanıt ya da SSE (`text/event-stream`, `data: …\n\n`). POSIX ve Winsock. Tüm yanıtlarda `Access-Control-Allow-Origin: *`; `OPTIONS` → 204. |
| `chat_api.h/.cpp` | `ChatApi(Engine&, model_id)`: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`. Şablon → `Encode` → önek önbelleği → `Forward` → döngü (`Sampler`, `Step`) → `ParseQwen35Reply`. |
| `main.cpp` | `odana_server MODEL.gguf [--host H] [--port P] [--vulkan] [--fast] [--ctx N] [--alias AD] [--max-tokens N]`; hazır olunca `listening on http://H:P` yazar. `--max-tokens` (2026-12-10): `max_tokens` vermeyen isteklerin cevap sınırı (düşünme döngüsüne giren model bağlam sonuna kadar üretmesin); isteğin kendi değeri önceliklidir. `--temp T --top-p P --top-k K --min-p P --repeat-penalty R --repeat-last-n N --presence-penalty P --frequency-penalty F --no-thinking` (2026-12-10/11): llama-server biçimli varsayılanlar (ocak'ın llama-swap profilleri bunları geçer); isteğin kendi örnekleme alanları ve `enable_thinking` / Anthropic `thinking` önceliklidir. Kayıt (2026-12-10): her istek stdout'a bir satır yazar, `request id=.. route=chat|messages prompt=N cached=N gen=N finish=.. prefill_ms=N decode_tps=X`; park olayları `park ..`, `park extend ..`, `resume ..`; döngü durdurma `loop id=.. kind=exact|ngram period=N repeats=N gen=N` (llama-swap bu çıktıyı gösterir). Aşama süreleri, token arası süre dağılımı ve `GET /metrics`: bölüm 4.7.3. |

- **İstek alanları:** `messages`, `tools`, `stream`, `stream_options.include_usage`, `max_tokens` /
  `max_completion_tokens`, `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `repeat_last_n`,
  `presence_penalty`, `frequency_penalty`, `seed`, `stop` (metin ya da dizi),
  `chat_template_kwargs.enable_thinking` (varsayılan: şablonunki, açık). Anlamı sessizce bozulacak alanlar açık 400
  hatası verir: `n > 1`, `logprobs: true`, `response_format` (`text` dışı). Diğer bilinmeyen alanlar (`user`,
  `parallel_tool_calls`, `tool_choice: auto` …) yok sayılır.
- **Önek önbelleği ve durum kontrol noktaları (bölüm 6):** yalnızca sıkı önek eşleşmesini (`consumed_`) değil, eski
  asistan `<think>` blokları soyulsa bile öneki koruyan GPU/CPU durum kopyalarını (`Backend::ReadBytes`/`UploadBytes`,
  `Model::StateBytes`/`SaveState`/`RestoreState`) kullanır: sabit `system + tools` sınırında kalıcı `sticky_cp_` ve
  son 3 isteğin **geçmiş sınırında** dönen `rolling_cps_`.
- **Geçmiş sınırı (2026-12-09):** kayan checkpoint, prompt'un sonunda değil, son mesajın bittiği ve üretim başlığının
  (`<|im_start|>assistant\n` + düşünme açılışı; Inkling'de model mesajı başlığı) başladığı yerde alınır. Şablon bu
  sınırı `history_bytes` ile bildirir. Neden: şablon, geçmişteki asistan turunu üretim başlığından farklı yazar (boş
  `<think>` bloğu, düşünme soyma). Bu yüzden prompt sonundaki checkpoint bir sonraki turun öneki olmaz ve ajan
  turlarında hiç kullanılmıyordu (ölçüm: `scratch/cache_probe.py`, 3. turda `cached_tokens = 0`). Geçmiş sınırındaki
  checkpoint'ten sonraki tur yalnız asistan cevabını ve yeni mesajları işler. Sınır en fazla prompt'un son
  token'ından bir önce olur (2026-12-10): üretim başlığı olmayan şablonda (Inkling; Qwen'de
  `add_generation_prompt: false`) geçmiş prompt'un sonunda biter, ve aynı prompt tekrar geldiğinde (yeniden deneme)
  son token'ın logit'leri için en az bir token işlenmelidir. Önce bu checkpoint kullanılamıyordu: 33K'lık aynı prompt
  yalnız 22 token önbellekle baştan işlendi (~59 sn).
- **Benzersiz kimlikler (2026-12-10):** yanıt kimliği `chatcmpl-<başlangıç>-<n>` / `msg_<başlangıç>-<n>` (başlangıç:
  sunucunun açıldığı an, unix ms, 36 tabanında); araç çağrısı kimlikleri bundan türer: `call_<başlangıç>-<n>_<i>`,
  `toolu_<başlangıç>-<n>_<i>`. Neden: istemci kimlikleri geçmişte geri gönderir ve Inkling şablonu araç adını
  `tool_call_id` ile arayıp **her eşleşmeyi birleştirir**. Her yanıtta `call_0` verildiğinde Cline'ın geçmişinde araç
  mesajı `<|message_tool|>run_commandsrun_commands` oldu; istem önceki turdan ayrıldı ve önbellek kaçtı (kayıtta
  `diverge` satırıyla bulundu). Sunucu yeniden başlasa da (llama-swap) kimlikler tekrar etmez.
- **Örnekleme hızı (2026-12-10):** `Sampler` yalnız zincirin tutabileceği token'ları sıralar: min_p varsa en iyinin
  `-ln(min_p)` logit altına kadar olanlar; top_p varsa top_p'ye ulaşan en iyi önek (64'ten 4 katla büyür). Pencere
  toplamı yalnız top_p için tek doğrusal geçişte hesaplanır. Önce 40 logit'lik pencerenin tamamı (gerçek satırlarda
  neredeyse tüm sözlük, ~200K) her token'da sıralanıyordu: 20,6 ms/token, Inkling'de 35K derinlikte 63 → 32 t/s.
  Hiç filtre yokken (`top_k 0`, `top_p 1`, `min_p 0`; Inkling yayıncı ayarı) sıra gerekmez: `DrawRow` satırın
  tek geçişinde `exp((l - best) / T)` ağırlıklarıyla id sırasında çeker (2026-12-11). Önce bu ayarda da tüm pencere
  sıralanıyordu: 23,6 ms/token (Cline kaydında 48K'da 14,5 t/s'nin ~üçte biri), sonra < 1 ms.
  Satır üzerindeki döngüler (en büyük logit, ağırlıklar, 512'lik blok toplamları) dallanmasız `exp` ve yan yana
  şeritlerle derleyicinin vektörleştirebileceği biçimdedir; çekiliş önce blokları, sonra tek bloğu yürür
  (2026-12-12, WSL, 201K satır): 0,87 → 0,20 ms/token. Sunucu kaydındaki `sample_ms` (2,07 ms/token) bunun yanında
  logit'lerin karttan ayrı bir gönderimle okunmasını da içerir; o kısım duruyor.
- **Geçerlilik: KV satırları kimde? (2026-12-09)** Checkpoint'ler yalnız özyinelemeli durumları ve kayan pencere
  KV'sini tutar; global dikkatin KV satırları konumsaldır ve checkpoint'te yoktur. Araya giren başka bir istek (ör.
  ajanın başlık üretme çağrısı) bu satırların üzerine yazar. Sunucu `kv_tokens_` ile her KV satırında hangi token'ın
  durduğunu izler (son yazılan dizi; bilinmiyorsa boş). Bir checkpoint ancak token'ları `kv_tokens_`'ın önekiyse
  geri yüklenir; değilse atlanır ve daha kısa bir geçerli checkpoint (genellikle `sticky_cp_`) ya da baştan işleme
  seçilir. Yanlış çıktı yerine yavaş ama doğru yol. Birden çok sohbetin KV'sini aynı anda tutmak (ör. yan istekler
  için ayrı yuva) sonraki iş.
- **Mimari seçimi (`Engine::architecture()`):** Qwen3.5 yanında `inkling2_loop` mimarisi (`RenderInkling2` /
  `odana_chat_render_inkling2`, `<|message_system|>` / `<|content_invoke_tool_json|>` / `Thinking effort level:` ve
  `ParseInkling2Reply` / `odana_chat_parse_inkling2`, `<|content_model_end_sampling|>` durdurucu) tam desteklenir.
- **Durma:** EOS ya da mimariye göre `<|im_end|>` / `<|content_model_end_sampling|>` token'ları, `stop` metinleri
  (metin kesilir), `max_tokens` (`finish_reason: length`), bağlam sonu, ve **iki katmanlı döngü koruması**
  (`DetectRepetitionLoop`): (1) üretilen yanıtta aynı token döngüsü `period ∈ [1, 256]` en az `kLoopMinRepeats = 4`
  kez tekrar edip toplamda en az `kLoopMinTotalTokens = 128` token kaplarsa (`kind=exact`); (2) son `512` token
  penceresinde benzersiz `4`-gram sayısı toplam `4`-gram sayısının üçte birini geçmiyorsa (`unique * 3 <= total`,
  `kind=ngram`, küçük ifade değişiklikleriyle süren gürültülü düşünme döngülerini de yakalar), üretimi durdurur,
  `finish_reason: length` döner ve `loop` satırı yazar.
  Araç çağrısı varsa `finish_reason: tool_calls`.
- **Akış:** metin UTF-8 sınırında ve olası etiket/`stop` öneki tutularak ilerler; her adımda güvenli metin
  mimariye göre `ParseQwen35Reply` veya `ParseInkling2Reply` ile ayrıştırılır, `reasoning_content` ve `content` önceki
  gönderilenin uzantısıysa fark yollanır. Araç bloğu görülünce içerik akışı durur; çağrılar sonda tek parçada (`index`,
  `id: call_N`). Son parça `finish_reason`, istenirse `usage`, sonra `data: [DONE]`.
- **Testler:** `tests/test_server_chat.py` (Qwen3.5 + `tests/golden/inkling2_chat_template.jinja` Jinja2 bayt-bayt
  eşleşmesi), `tests/test_server_tool_parser.py` ve `tests/test_server_http.py` (44/44; düşünme soyulmuş çoklu tur
  checkpoint geri yükleme dahil).

- **Giden istemci (2026-12-12):** bağlantı kapanınca (sohbette "durdur", kapatılan sekme, ölen ajan) iş bırakılır.
  Önce cevap sonuna kadar üretiliyordu: 12.000 token'lık bir düşünme kartı 3,5 dakika tuttu, sıradaki istek bekledi.
  Bağlantı her token'dan önce ve prompt okunurken her `kAbortCheckTokens` (2048) token'da yoklanır (veri beklemeden
  okuma: kapalı bağlantı 0 bayt verir). Okunan kısım `consumed_`'da kalır; aynı istem yeniden gelirse oradan sürer.
  Yazma yönünü kapatıp cevabı bekleyen (half-close) istemci gitmiş sayılır; bilinen istemciler bunu yapmıyor.

#### 4.7.1 Anthropic Messages: `POST /v1/messages` (2026-12-10)

Amaç: Claude Code (ve Anthropic SDK'sı kullanan araçlar) `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` ile doğrudan
bağlansın. Şablon, araç ayrıştırma, önek önbelleği ve örnekleme aynı kalır. Yalnız giriş ve çıkış biçimi çevrilir:

```mermaid
flowchart LR
  R[POST /v1/messages] --> T[anthropic_api: AnthropicToChat]
  T -->|OpenAI biçimli istek Value| G[ChatApi::Generate]
  O[POST /v1/chat/completions] --> G
  G -->|ReplyWriter arayüzü| W1[OpenAiWriter: chat.completion / chunk]
  G --> W2[AnthropicWriter: message / SSE olayları]
```

- **Çekirdek:** `ChatApi::Generate(request, options, writer)`: bugünkü `Chat`'in şablon → token → prefill → döngü
  gövdesi. Biçime özgü her şey `ReplyWriter`'da: `Begin()`, `Delta(reasoning, content)` (akışta yeni metin),
  `Finish(message, finish, usage)`, `Fail(status, message)`. OpenAI yolu davranışını değiştirmez (mevcut testler).
- **İstek çevirisi (`native/server/anthropic_api.*`, `AnthropicToChat`):**
  - `system` (metin ya da `text` blokları) → ilk `system` mesajı.
  - `messages[].content`: metin; `text` blokları birleşir; `image` (`source.type = base64`) → `image_url` data URL;
    asistandaki `tool_use` → `tool_calls` (`id`, `function.name`, `arguments` = `input`'un JSON'u); kullanıcıdaki
    `tool_result` → ayrı `role: tool` mesajı (`tool_call_id`, içerik metni ya da `text` blokları); `thinking` /
    `redacted_thinking` blokları atlanır (şablonlar eski düşünceyi zaten soyar).
  - `tools[]` (`name`, `description`, `input_schema`) → OpenAI `function` araçları.
  - `max_tokens` (Anthropic'te zorunlu; yoksa 400), `temperature`, `top_p`, `top_k`, `stop_sequences` → `stop`.
  - `thinking.type`: `enabled` → düşünme açık, `disabled` → kapalı, yoksa modelin varsayılanı (açık).
  - Yok sayılanlar: `cache_control` (önbellek zaten otomatik), `metadata`, `tool_choice: auto`, `model` (tek model).
- **Cevap (`AnthropicWriter`):** blok sırası `thinking` → `text` → `tool_use`.
  - Akışsız: `{id: msg_N, type: message, role: assistant, model, content: [...], stop_reason, stop_sequence,
    usage}`.
  - Akış (`event: <tür>` + `data:` satırları; `Responder::Event(name, data)`): `message_start` →
    `content_block_start` / `content_block_delta` (`thinking_delta`, `text_delta`) / `content_block_stop` →
    araç çağrıları sonda `tool_use` bloğu + tek `input_json_delta` → `message_delta` (`stop_reason`, `usage`) →
    `message_stop`.
  - `stop_reason`: `end_turn` (EOS), `stop_sequence` (+ `stop_sequence` alanı), `max_tokens`, `tool_use`.
  - `usage`: `input_tokens` = prompt − önbellekten gelen, `cache_read_input_tokens` = önbellekten gelen,
    `output_tokens`.
  - Hata: `{type: error, error: {type: invalid_request_error | api_error, message}}`.
- **`POST /v1/messages/count_tokens`:** aynı çeviri + şablon + tokenize; `{input_tokens}`.
- **Test:** `tests/test_server_messages.py` (küçük model, `test_server_http.py` düzeneği): akışsız ve akışlı metin,
  araç tanımı + `tool_use` / `tool_result` turu, `stop_reason`, olay sırası, `count_tokens`, `max_tokens` yokken 400.

#### 4.7.2 Yan istekte ana sohbeti park etmek (taslak, 2026-12-10)

Sorun: kodlama ajanları ana sohbetin arasına kısa yan istekler sokar (başlık, özet, Claude Code'un küçük model
çağrıları). Tek dizi tutan motorda yan istek global dikkatin KV satırlarını `[d, d + m)` aralığında ezer (`d` ortak
önek, `m` yan isteğin uzunluğu). Sonraki ana tur `kv_tokens_` kontrolüne takılır ve baştan işlenir: 30K bağlamda
~50 s (Inkling, ~600 tok/s).

Çözüm (ikinci tam KV yuvası yerine, 64K'da ~GB'larca VRAM yerine): **park edilmiş dizi**.
- Yeni istek mevcut dizinin devamı değilse ve mevcut dizi uzunsa (politika: `ShouldPark`), ezilecek KV satırları
  `[d, min(e, n))` (`e`: yeni prompt + `max_tokens` sonu, `n`: eski uzunluk) ve özyinelemeli/kayan durum (checkpoint)
  host belleğine kopyalanır: `parked_ = {tokens, state, kv_first, kv_rows}`.
- Sonraki bir istek `parked_.tokens`'ın devamıysa: o satırlar ve durum geri yüklenir, `consumed_ = parked_.tokens`,
  prefill kaldığı yerden sürer.
- Maliyet: satır başına KV baytı × ezilen satır sayısı. Yan istek kısa olduğu için (~1–3K satır) kopya MB düzeyinde,
  PCIe'de ms'ler. Baştan işlemeye göre 3–4 büyüklük mertebesi ucuz.
- Motor arayüzü: `Model::KvRowBytes()`, `SaveKvRows(first, count, dst)`, `RestoreKvRows(first, count, src)`.
  Backend tarafı: tensörün bayt aralığını okuma/yazma (`ReadBytesAt` / `UploadBytesAt`). Hem CPU hem Vulkan.
- **Birden çok park (2026-12-12; önceki "tek park yeri" kararının yerine).** Kodlama ajanları alt ajan açar: ana
  oturum ile alt ajan sırayla istek gönderir. Tek yerde kural "uzun olan kalır" idi; OpenCode + Inkling ölçümünde
  özetlemeden önceki ölü 38K token'lık ana sohbet yeri tuttu, sonraki her istek `cached=0` ile baştan işlendi
  (adım 5 s → 60–160 s). Şimdi `parked_` bir liste:
  - En çok `kMaxParked = 4` sohbet, toplamı `--cache-ram` MB (varsayılan 4096; llama-server ile aynı ad; 0 = park
    yok). Aşılınca en uzun süredir kullanılmayan atılır. Uzunluk artık ölçüt değil.
  - Aşağıdaki değişmez her park için ayrı ayrı geçerli: cihazdaki `[0, lo)` satırları onun token'larıdır. `start`'tan
    itibaren yazmadan önce `lo > start` olan her park `[start, lo)` ile uzatılır.
  - Geri dönüşte yeni isteğin en uzun devam ettiği park seçilir; mevcut sohbet ve öteki parklar önce korunur.
  - Bir park, yeni parkın öneki ise (aynı sohbetin eski turu) atılır.
  - Park (ve disk) sohbetin **son iki** checkpoint'ini tutar (`kKeptCheckpoints = 2`). Open WebUI uzun sohbeti
    "sohbet + özetle" istemiyle özetler: en uzun checkpoint o isteğindir ve sohbetin sonraki sorusunun öneki
    değildir. Yalnız en uzunu tutulduğunda sohbet özetten sonra baştan işleniyordu (ev senaryosu ölçümü,
    `scratch/home_scenario.py`).
  - Park, sohbetin **son durumunu** da (üretilen metin dahil, `live_state`) taşır. Araç döngüsü cevabı aynen geri
    yollar; yalnız geçmiş checkpoint'iyle üretilen metin her geçişte yeniden işleniyordu (Inkling alt ajanında
    9235 token'lık cevaptan sonra 21 s). Maliyeti park başına bir durum kopyası (Inkling 139 MB, ~0,1 s).
- **Diske taşırma (2026-12-12; tasarım bölüm 4.7.4).** Ölçüm (`scratch/disk_swap_probe.ps1`, E: = Samsung
  870 EVO SATA, 1,5 GB ≈ 75K token'lık Inkling sohbeti, Q8 KV ~20 KB/token tahmini):

  | Yol | Süre |
  |---|---|
  | Baştan işleme (~550 tok/s) | ~136 s |
  | RAM'den geri yükleme (park kopyası 89,9 MB / 28 ms'den) | ~0,5 s |
  | Diskten okuma (498 MB/s, önbelleksiz) | 3,0 s |
  | Diske yazma (341 MB/s, write-through) | 4,4 s |

  Disk, baştan işlemeden ~45 kat, RAM disk'ten ~6 kat hızlı. Karar: RAM birinci kat, disk yalnız **RAM sınırından
  atılan** sohbetler için ikinci kat (her parkta yazmak hem turu 4 s uzatır hem SSD'yi boşuna yıpratır). Sonradan
  boşta kalınca kaydetme de eklendi (4.7.4): hiçbir isteği bekletmez, yalnız yeni satırları yazar.
  4096 MB RAM iki tam 75K sohbet tutar; ana oturum + tek alt ajan sığar, birkaç uzun alt ajanda disk gerekir.
  İşletim sisteminin takas dosyasına bırakmak (sınırsız RAM ayırmak) seçilmedi: hangi sayfanın ne zaman yazıldığı
  denetlenemez ve PC'deki öteki programları da takasa iter.
- Uygulamada (2026-12-10) iki inceltme:
  - Kaydedilen satırlar her zaman parkın sonuna kadar: `[lo, n)`. `e` sınırı yok; bunun yerine yan isteklerin her biri
    `lo`'nun altına yazacaksa, o an hâlâ parkın token'larını tutan `[start, lo)` satırları ayrı bir parça olarak
    eklenir. Böylece art arda gelen yan istekler parkı geçersiz kılmaz. Değişmez: cihazdaki `[0, lo)` satırları parkın
    token'larıdır.
  - Park, sohbetin en uzun rolling checkpoint'ini (özyinelemeli durum) yanında taşır: `kMaxRollingCheckpoints = 3`
    olduğu için yan istek dalgası onu `rolling_cps_`'ten düşürebilir. Geri dönüşte checkpoint listeye geri konur.
  - Geri dönüşte canlı özyinelemeli durum yan isteğindir: `consumed_` satırlar için geri yüklenir ama "kaldığı
    yerden devam" yolu kapatılır; başlangıç yalnız checkpoint'ten seçilir.
  - `Unpark`, yalnızca yeni istem park edilmiş dizinin anlamlı bir devamıysa (`parked_shared * kContinuationShare >=
    parked_.tokens.size()` ve `parked_shared > current_shared`) geri yükler; böylece ana sohbetin ilk birkaç token'ını
    tesadüfen paylaşan ilgisiz yan istekler ana sohbeti gereksiz yere geri yükleyip hemen yeniden park etmez.
  - Hangi dizinin park edileceği (mevcut mu, zaten parktaki mi) `ShouldPark` politikası.
- Test: sunucu testinde ana sohbet → yan istek → ana sohbetin sonraki turu: `cached_tokens` ana sohbetin uzunluğuna
  eşit, çıktı baştan işlenmiş çalıştırmayla aynı.

#### 4.7.3 Performans kaydı ve metrikler (2026-12-11)

Amaç: gerçek ajan oturumunda (Cline, Claude Code) bir yavaşlığın **nerede** olduğunu sunucuyu yeniden derlemeden ve
GPU profiline girmeden kayıttan okumak; uzun süreli toplamları da `GET /metrics` ile almak. Kural: ölçüm sıcak yolu
yavaşlatmaz. Token başına yalnız birkaç `steady_clock::now()` (her biri ~20–50 ns; token ≥ ~10 ms) ve bir `float`
eklenir; sistem çağrısı, kilit, bellek ayırma (amorti dışında) ve GPU okuması yoktur. Yüzdelikler istek sonunda bir kez
hesaplanır (`n log n`, birkaç bin token için mikro saniyeler).

```mermaid
flowchart LR
  R[istek geldi<br/>ReplyWriter kuruldu] -->|parse_ms| P[ReadOptions + şablon + tokenize<br/>prep_ms, image_ms]
  P --> F[Prefill<br/>restore_ms, park_ms, ckpt_ms, forward_ms]
  F -->|ilk token: ttft_ms| D[decode döngüsü<br/>sample_ms, stream_ms, step_ms<br/>token başına süre → tpot_*]
  D --> E[son ayrıştırma + yanıt<br/>total_ms]
  E --> L[request satırı<br/>stdout]
  E --> M[ServerMetrics toplamları<br/>GET /metrics]
```

- **Modül:** `native/server/metrics.h/.cpp` (C API'ye de girer, testler için). `SummarizeLatencies(ms) -> {p50, p90,
  p99, max, mean}` (NumPy `percentile` varsayılanıyla aynı doğrusal ara değer), `RequestStats` (bir isteğin sayıları ve
  süreleri), `FormatRequestLine(stats)` (kayıt satırı) ve `ServerMetrics` (toplamlar + Prometheus metni). `ChatApi`
  zamanları toplar; biçim ve toplama `metrics`'tedir.
- **`request` satırı:** mevcut alanlar aynı sırada ve aynı anlamda kalır (`prompt cached gen finish prefill_ms
  decode_tps`); yenileri sona eklenir:
  - `prefill_tps`: `(prompt - cached) / forward_ms` (yalnız ileri geçiş; llama.cpp'nin pp t/s'siyle karşılaştırılır).
  - `ttft_ms`: istek gövdesi okunduktan ilk token örneklenene kadar (parse + hazırlık + prefill + ilk örnekleme).
  - `total_ms`: istek gövdesi okunduktan son bayt yazılana kadar.
  - `prep_ms`: `ReadOptions` + şablon + tokenize + görüntüler; `image_ms` bunun görüntü çözme/kodlama payı.
  - `cache=prefix|ckpt|disk|none` ve `resumed=0|1`: prefill nereden başladı (doğrudan önek, durum checkpoint'i, baştan) ve
    park edilmiş dizi geri yüklendi mi. `restore_ms` (checkpoint + park geri yükleme), `park_ms` (park kopyası),
    `ckpt_ms` (checkpoint kaydı), `forward_ms` (token/görüntü ileri geçişi). `prefill_ms` bunların toplamına yakındır.
  - Decode: `decode_ms`; döngüdeki paylar `sample_ms` (logit okuma + örnekleyici; açgözlüde ~0), `stream_ms` (akışta
    yanıtı ayrıştırma + SSE yazma), `step_ms` (motor `Step`, yani GPU/CPU ileri geçişi ve bekleme). Kalan host işi
    (`decode_ms - sample - stream - step`) token çözme, durdurma ve döngü kontrolüdür.
  - `tpot_p50_ms tpot_p90_ms tpot_max_ms`: token arası süre dağılımı (tek bir yavaş token ile genel yavaşlığı ayırır).
  - `stream=0|1 greedy=0|1 gone=0|1`: akış mı, açgözlü yol mu, istemci yanıt bitmeden gitti mi.
- **Başlangıç satırı:** `start model=.. arch=.. ctx=N load_ms=N device_mb=X kv_row_bytes=N state_bytes=N`
  (`[backend: ..]` ve `listening on ..` satırları aynen kalır; testler ve betikler onları bekler).
- **`GET /metrics`** (Prometheus metin biçimi, llama-server'ın `/metrics`'i gibi; sayaçlar `_total`, süreler saniye):
  `odana_requests_total`, `odana_requests_failed_total`, `odana_prompt_tokens_total`, `odana_cached_tokens_total`,
  `odana_prefill_tokens_total`, `odana_prefill_seconds_total`, `odana_generated_tokens_total`,
  `odana_decode_seconds_total`, `odana_loops_total`, `odana_parks_total`, `odana_resumes_total`; anlık değerler
  `odana_context_tokens` (motorun tuttuğu dizi), `odana_parked_sequences`, `odana_parked_tokens`,
  `odana_disk_chats`, `odana_disk_bytes`, `odana_disk_loads_total`, `odana_context_max`, `odana_cache_host_bytes`
  (checkpoint + park kopyalarının host belleği), `odana_uptime_seconds`. Ortalama prefill hızı =
  `prefill_tokens_total / prefill_seconds_total`.
- **Yapılmayanlar (bilerek):** GPU zaman damgaları (`EnableProfiling` ayrı bir mod, sıcak yolu yavaşlatır; `odana_cli
  --profile` işi); token başına kayıt satırı (stdout yazımı); Vulkan host bekleme sayaçları (`Engine::HostWaits`)
  GPU testi gerektirdiği için sonraki adım.
- **Test:** `tests/test_server_http.py` (kayıt satırının alanları ve tutarlılığı: `prompt - cached` ve `gen` usage ile
  aynı, paylar toplamı aşmıyor, `tpot_p50 <= p90 <= max`; `/metrics` toplamları istek usage'larının toplamı;
  başlangıç satırı) ve `tests/test_server_sampler.py` (`odana_latency_summary`'nin NumPy `percentile` ile karşılaştırması).

#### 4.7.4 Sohbetleri diskte tutmak (2026-12-12)

Amaç: (1) RAM sınırından taşan sohbet kaybolmasın; (2) model bellekten atılınca (llama-swap `ttl`, Oyun Modu, çökme,
PC'nin kapanması) ajan oturumu kaldığı yerden sürsün. Yalnız `--cache-disk DIR` verilirse açıktır.

**Kapanışa bağımlı değil.** llama-swap Windows'ta süreci `taskkill` ile durduruyor; kapanırken yazmaya zaman kalacağı
garanti değil. Bunun yerine sunucu **boşta kalınca** yazar: son istekten `kIdleDelayMs` (2 s) sonra, parça parça.
Her parçadan sonra yeni bağlantı var mı diye bakılır; varsa yazma bırakılır, sonraki boşlukta sürer.

```mermaid
flowchart LR
  R[istek biter] --> I{2 s boşta?}
  I -- evet --> S[1024 satırlık parçayı diske yaz]
  S --> C{yeni bağlantı?}
  C -- yok, parça var --> S
  C -- yok, bitti --> M[meta dosyası: token'lar + durum<br/>tmp yaz, yeniden adlandır]
  C -- var --> P[isteği işle]
  N[yeni istem] --> U{RAM'deki parklar}
  U -- daha kısa --> D{diskte tam önek?}
  D -- evet --> L[satırları + durumu yükle, cache=disk]
```

- **Ne saklanır:** sohbetin son iki checkpoint'inin her biri için token'ları `T` (n tane), özyinelemeli durum ve KV
  satırları `[0, n)` (satır parçaları ortaktır; ikincisi yalnız bir durum kadar yer tutar). Checkpoint'ten sonraki satırlar saklanmaz: durum olmadan kullanılamazlar.
- **Artımlı:** yeni `T`, diskteki `T₀`'ın devamıysa yalnız `[n₀, n)` satırları yeni parça olarak eklenir. Bir ajan turu
  ~2K token = ~40 MB yazar, sohbetin tümünü değil.
- **Dosyalar** (`native/server/chat_store`): `<model özeti>-<sohbet>.meta` (başlık, parça listesi, token'lar, durum) ve
  `<model özeti>-<parça>.rows` (en çok 1024 satır, motorun `SaveKvRows` düzeni). Parça yazıldıktan sonra değişmez;
  aynı başlayan sohbetler parçaları paylaşır. Inkling'de durum 139 MB, satır 18 KB (2026-12-12, sunucu günlüğü):
  2K token'lık turun kaydı ~175 MB. Önce parçalar, en son meta `tmp` +
  yeniden adlandırma ile: yarım kalan kayıt hiç görünmez. Açılışta sahipsiz parçalar silinir.
- **Model özeti:** biçim sürümü, dosya boyu, GGUF başlığı ve dosyaya yayılmış örnek bloklar, arka uç bilgisi, satır ve
  durum baytı (64 bit özet, `HashBytes`). Başka model, başka KV biçimi ya da başka GPU'nun dosyası hiç yüklenmez. Durumun ya da
  satırın anlamı değişirse `kMagic` sürümü artırılır.
- **RAM ile ilişki:** RAM sınırından atılan park diske yazılır (istek içinde, ~4 s; baştan işleme ~136 s). `--cache-ram 0`
  ile her park doğrudan diske gider.
- **Yükleme:** diskteki `T` yeni istemin tam öneki olmalı ve RAM'deki en iyi başlangıçtan en az `kMinParkTokens` uzun
  olmalı. Üzerine yazılacak satırlar önce `ProtectRows` ile korunur. Okuma hatasında kayıt silinir, istem baştan işlenir:
  cevap hiçbir zaman bozuk satırlarla üretilmez.
- **Sınır ve gizlilik:** dosyalar konuşma içeriğinden türer. Toplam `--cache-disk-mb` (varsayılan 8192) aşılınca en eski
  kullanılan sohbet silinir; 7 günden eskiler açılışta silinir. Görüntü içeren sohbetler saklanmaz (token yerine
  sürece özgü sahte kimlik taşırlar).
- **Ölçüm (2026-12-12, RX 6700 XT, Inkling UD-Q2_K_XL, 96K Q8 KV, `scratch/disk_resume_probe.py`):** 35,7K
  token'lık sohbetten sonra süreç öldürüldü, yeni süreçte ikinci tur soruldu. Diskle 3,0 s (yükleme 766 MB /
  0,89 s; dosyalar işletim sistemi önbelleğindeydi), disksiz 64,4 s. İki kolda da cevap doğru. İlk kayıt 3,1 s
  sürdü (2 s bekleme dahil), ikinci turun kaydı yalnız yeni satırları ekledi.
- **Bilinen sınır:** sohbet başına iki checkpoint saklanır. İstemci geçmişin daha eski bir yerini yeniden yazarsa (ör.
  uzun bir araç döngüsünden sonra şablon eski düşünmeleri atarsa) ikisi de önek olmaktan çıkar, istem baştan işlenir.
- **Test:** `tests/test_server_cache_disk.py` (küçük model, CPU): öldürülen sunucudan sonra sürdürme, artımlı ekleme,
  başka model, bozuk dosya, boyut sınırı, RAM'den taşma. Her cevap baştan işlenmiş çalıştırmayla aynı olmalı.

#### 4.7.5 Aynı anda birden çok sohbet (taslak, 2026-12-12; kod yok)

Amaç (sahibinin isteği): bellek yettiğinde birden çok istek sırayla değil **birlikte** yürüsün; ör. Inkling planlar,
yerini 6 küçük Qwen alt ajanına bırakır, onlar bitince geri gelir. Bugün sunucu tek istek işler; alt ajanlar sırada
bekler, yani hızlandırmaz.

**Kazanç nereden gelir?** Decode'da sürenin çoğu ağırlıkları bellekten okumaktır. `S` sohbetin birer token'ı tek
adımda işlenirse ağırlıklar bir kez okunur. Sohbete özel kalanlar (dikkat, DeltaNet durumu) paylaşılmaz.

```mermaid
flowchart LR
  Q[istek kuyruğu] --> Z{boş yuva ve KV yeri var mı?}
  Z -- yok --> Q
  Z -- var --> P[prompt parçası: tek yuva, n satır]
  P --> D[ortak decode adımı: S yuva, yuva başına 1 satır]
  D --> O[yuva başına örnekleme ve akış]
  O --> D
```

- **Yuva (slot):** kendi KV aralığı, özyinelemeli durumu, konumu, örnekleyicisi ve akışı olan sohbet. Bugünkü motor
  tek yuvalı durumdur.
- **Arka uç:** satır bazlı işlemler (`Linear`, `GateUp`, `Embed`, normlar) satırların hangi sohbetten geldiğini
  bilmez; S satırla olduğu gibi çalışır. Yuva bilmesi gerekenler: RoPE konumu, KV yazma, `Attention`, `CausalConvSilu`,
  `GatedDeltaNet`. İlk sürümde bunlar yuva başına birer çağrıdır; birleştirme ölçüme göre sonra.
- **Çözülecekler:** S küçükken (2–8) `Linear`'ın decode ve prompt çekirdeklerinden hangisi hızlı; uzun bir prompt
  parçasının diğer yuvaları ne kadar beklettiği; park / disk önbelleğinin yuvalarla paylaşımı; tek sohbetteki hızın
  düşmemesi (`S = 1` bugünkü yoldan geçer).
- **Sınır:** Inkling'de tam boy ikinci sohbet ~1,4 GB KV ister (80K × 17,5 KB) ve 12 GB'a sığmaz; hedef küçük modeller.
- **Test:** S sohbet birlikte yürürken her birinin `exact` logit'leri tek başına koşudakiyle 1e-3 içinde aynı.
- **Ölçülen tavan (2026-12-12, `scratch/parallel_ceiling.py`: llama-server b12628, Qwen3.5-4B Q4_K_M, RX 6700 XT,
  yuva başına ~2,5K istem + 300 token; tek koşu):**

  | Yuva | Decode, hepsi birlikte | Yuva başına |
  |---|---|---|
  | 1 | 87,9 t/s (1,00x) | 87,9 t/s |
  | 2 | 147,8 t/s (1,68x) | 73,9 t/s |
  | 4 | 199,9 t/s (2,27x) | 50,0 t/s |
  | 6 | 202,7 t/s (2,31x) | 33,8 t/s |

- **Orkestra için sonuç:** kazanç var ama küçük Qwen'ler hata bulma görevine yetmiyor (dosya başına
  inceleme tablosu). Paralel çalışma önce aynı anda soran ev halkı ve yan istekler (başlık, özet) için değerli.

#### 4.7.6 Ajan döngü koruması, düşünme bütçesi ve gözlem maskeleme (2026-12-13)

Amaç: OpenCode gibi kodlama ajanlarında (özellikle 64K pencereli ve uzun `<think>` üreten yerel modellerde)
bağlam şişmesi, compaction sonrası amnezi ve tekrarlı araç/düşünme döngülerini **modelden ve API biçiminden
(`/v1/chat/completions`, `/v1/messages`) bağımsız** olarak sunucu katmanında durdurmak.

```mermaid
flowchart LR
  R["İstek (messages, tools)"] --> P["PreparePrompt"]
  P --> N["Aşama 1: Soft Nudge<br/>(sondaki tekrarlı tool sonucuna uyarı)"]
  N --> M["Sabit Filigranlı Gözlem Maskeleme<br/>(--mask-tool-outputs, >= %70 bağlam)"]
  M --> G["Generate (Prefill + Step)<br/>(--reasoning-budget N düşünme kapatma)"]
  G --> D["DetectRepetitionLoop<br/>(compaction'da allow_ngram=false)"]
  G --> H["Aşama 2: DetectToolCallLoop<br/>(birebir, IoU>=0.70, ping-pong, LRU)"]
```

- **İki aşamalı araç-çağrı döngü koruması (`tool_parser.*`, `chat_api.*`):**
  1. **Aşama 1 — Soft Nudge (`AnnotateRepeatedTailToolResult` + `AppendLoopNoticeToToolMessage`):**
     `PreparePrompt` sırasında (compaction dışı isteklerde) son `assistant` turunun çağrısı aynı kullanıcı
     turundaki önceki salt-okunur bir çağrıyla (birebir ya da `IoU ≥ 0,70` aralık örtüşmesiyle)
     çakışıyorsa, yalnızca **en sondaki `role: tool`** mesajının sonuna `[odana loop notice: ...]` notu
     eklenir ve `tool_nudge` loglanır. Önceki uyarı indeksleri (`nudged_msg_indices`) oturum içinde
     saklanıp istemci tarafından uyarısız geri gönderilen turlarda da yeniden uygulanarak KV önbellek
     sürekliliği korunur; maskeleme (`new_wm`) bu indeksleri geçince temizlenir.
  2. **Aşama 2 — Hard Stop (`DetectToolCallLoop` + oturum LRU'su):** Model yine de aynı veya örtüşen
     (`sed -n` / `read` `IoU ≥ 0,70`) ya da `A→B→A→B` salınımlı araç çağrısı üretirse (ardışık 2. ya da tur içi 3.),
     `tool_calls` temizlenir, `finish = "stop"` yapılır, `[odana loop guard]` mesajı dönülür ve `tool_loop`
     loglanır. `edit`/`write`/`patch` gibi mutating araçlar okuma geçmişini sıfırlar (düzenleme sonrası okuma
     serbesttir), ancak **birebir aynı mutating çağrı** arka arkaya tekrarlanırsa 2. denemede Aşama 1 (`tool_nudge`),
     3. denemede Aşama 2 (`tool_loop`) devreye girer (`CountTrailingIdenticalMutatingTurns`).
     `ChatApi::session_tool_history_` (en fazla 8 oturum, 64 tur) `pre_compaction_turns` ve `current_turns` olarak
     compaction öncesi/sonrası turları ayrı tutar (compaction kontrolü yalnız `role == "user"` mesajlarında
     `IsCheckpointMsg` ile yapılır; kaynak kod okuma çıktıları yanlışlıkla checkpoint sayılmaz).
- **Araç ayrıştırma dayanıklılığı (`tool_parser.cpp`):** `ParseInkling2Reply` ve Qwen3.5 `ParseCall` katmanlarında
  büyük/küçük harf ve `_`/`-` duyarsız **araç adı normalizasyonu** (`NormalizeToolName`), şemaya göre **tip
  zorlama** (`CoerceArgsToSchema`: ör. `"100"` → `100`, `"true"` → `true`) ve **hafif JSON onarımı**
  (`RepairAndParseJsonObject`: kod çiti/sondaki virgül temizliği ve eksik kapanış ayracı tamamlama) uygulanır;
  katı GBNF dilbilgisi kısıtlaması bilinçli olarak uygulanmaz.
- **Compaction-güvenli token tekrar koruması (`DetectRepetitionLoop(tokens, allow_ngram)`):** `IsCompactionRequest`
  compaction özet isteklerinde gürültülü 4-gram kontrolünü kapatır (`allow_ngram = false`), böylece dosya/adres
  listeleri `finish_reason: length` ile kesilmez; kesin döngü (`exact`) koruması açık kalır.
- **Düşünme bütçesi ve çaba varsayılanı (`--reasoning-budget N`, `--reasoning-effort E`):** Düşünme token'ı
  `N`'ye ulaşınca sunucu `</think>\n\n` (Qwen3.5) veya `<|end_message|>` (Inkling) enjekte edip `reasoning_budget`
  loglar ve modelin yanıt/araç üretimine geçmesini sağlar. `--reasoning-effort`, Inkling istekleri kendi alanını
  göndermediğinde varsayılan çabayı (`low` vb.) uygular.
- **Sabit filigranlı gözlem maskeleme (`--mask-tool-outputs`, `--mask-keep-recent 4`, `--mask-trigger-pct 70`):**
  İstem uzunluğu `max_context_ × trigger_pct / 100` eşiğine ulaştığında, sondan `keep_recent` adet `role: tool`
  mesajı hariç eski büyük (`> 1024` karakter) araç çıktıları `[observation masked: N chars omitted; head: ...]`
  biçimine indirgenir. `mask_up_to_msg` filigranı oturumda sabit tutulur; sonraki turlar aynı maskelenmiş öneki
  paylaştığı için KV önbellek isabeti korunur ve yalnız yeni eşik aşıldığında filigran ileri sıçrar (`obs_mask` logu).
- **Testler:** `tests/test_server_tool_parser.py` (`odana_detect_tool_loop`, `odana_mask_tool_outputs`,
  `odana_nudge_repeated_tool`), `tests/test_server_sampler.py` (`odana_detect_loop_ex`), `tests/test_server_http.py`
  (`--reasoning-budget`, `--reasoning-effort`, `--mask-tool-outputs` önbellek sürekliliği, kaynak dosya `tool`
  çıktısında yanlış `tool_nudge` önleme ve `nudged_msg_indices` KV önbellek korunumu).

### 4.8 Görüntü ve ses girdisi (taslak, 2026-12-07)

Karar (sahip, 2026-12-07): yeni model ailelerinden önce elimizdeki modellerin görüntü ve ses yetenekleri, donanım
tavanında. Önce görüntü (Qwen3.5 4B / 9B ve ince ayarları), sonra Gemma 4 görüntü ve ses, Inkling ve Bonsai görüntü.
Kodlayıcı bilgileri: RESEARCH 25.

**Dosyalar.** Kodlayıcı ağırlıkları ayrı bir GGUF'ta (`mmproj`, `general.architecture = clip`), dil modelinin
yanında aynı klasörde durur. `clip.projector_type` hangi kodlayıcı grafiğinin çalışacağını söyler (Qwen3.5:
`qwen3vl_merger`).

```mermaid
flowchart LR
  img[RGB8 görüntü] --> prep[core/vision/image_prep<br/>yeniden boyut, normalize, yama sırası]
  prep --> enc[core/models/qwen35_vision<br/>ViT + birleştirici]
  mm[(mmproj GGUF)] --> enc
  enc -->|n × dim float, host| llm[Qwen35::ForwardEmbeddings<br/>M-RoPE konumları]
  txt[metin tokenleri] --> llm2[Qwen35::Forward]
  llm --> kv[(KV + durumlar)]
  llm2 --> kv
```

**Kodlayıcı kendi arka uç örneğinde çalışır.** `Backend::Weight` bir GGUF dosyasının tensör tablosuna işaret eder,
mmproj ise ayrı bir dosya. Bu yüzden kodlayıcı için ikinci bir arka uç örneği açılır (CPU ya da Vulkan, dil modeliyle
aynı tür). Kodlayıcının çıktısı (`n × dim` float, 4B'de 768 token için 7,9 MB) bir kez hosta okunur ve dil modeline
yüklenir. Görüntü başına bir kopya, kodlayıcının işine göre önemsiz. İleride aynı Vulkan cihazında paylaşılan bir
tampon bunu da kaldırabilir.

**Görüntü ön işleme** (`core/vision/image_prep`, modelden bağımsız; Qwen için HF `Qwen2VLImageProcessor` ile aynı):
1. `SmartResize`: yükseklik ve genişlik `factor = patch × merge = 32`'nin katına yuvarlanır, alan
   `[min_pixels, max_pixels]` aralığına ölçeklenir (en-boy oranı korunur). `max_pixels` motor ayarıdır; varsayılan
   1024 birleşik token (1 048 576 piksel), bellek ve süre sınırı için.
2. Yeniden boyut: PIL tarzı ayrılabilir bikübik (a = -0,5), küçültmede çekirdek ölçek kadar genişler (antialias).
   Değerler float, [0, 255].
3. Normalize: `(v / 255 − mean) / std` (Qwen: 0,5 / 0,5, GGUF `clip.vision.image_mean/std`).
4. Yama sırası: yamalar 2 × 2 birleştirme bloklarına göre sıralanır (blok satır sırası, blok içi satır sırası),
   her yama `[c][y][x]` sırasında `3 × 16 × 16 = 768` değer. Böylece birleştirici art arda 4 satırı tek satır olarak
   okur.
5. Her yama için `(satır, sütun)` (RoPE için) ve konum gömmesinin 4 komşu indeksi ve ağırlığı (aşağıda).

**Qwen3.5 ViT** (`clip.projector_type = qwen3vl_merger`; HF `modeling_qwen3_5.py` ve gerçek mmproj başlığı):
- Yama gömmesi: Conv3d (2 × 16 × 16, adım aynı). Tek görüntüde iki zaman dilimi aynı olduğundan
  `x = W₀ p + W₁ p + b` (`v.patch_embd.weight`, `.weight.1`, `.bias`). İki `Linear` (ikincisi `kAdd`) ve `AddBias`.
- Konum gömmesi: `v.position_embd.weight` 48 × 48 ızgara (2304 satır). Yama ızgarasına (h × w) çift doğrusal
  aradeğerleme, `linspace(0, 47, h)` ile (align_corners = True). Her yama 4 tablo satırının ağırlıklı toplamı:
  yeni işlem `EmbedBlend`.
- 24 blok: `x += out(Attn(LN1(x)))`, `x += down(gelu_tanh(up(LN2(x))))`. LayerNorm ağırlık ve bias'lı, ε 1e-6.
  Dikkat: birleşik `attn_qkv` (bias'lı; satır `[q | k | v]`, 16 baş × 64), q ve k'ye 2D RoPE, nedensel olmayan tam
  dikkat, ölçek 1/8, sonra `attn_out` + bias.
- 2D RoPE (baş boyutunun tamamı, NEOX çiftleri i ile i + 32): `f_k = 10000^(−2k/32)`, k < 16. Çift i < 16'nın açısı
  `satır · f_i`, i ≥ 16'nın açısı `sütun · f_{i−16}`. Token başına bir açı satırı (`cos 32 | sin 32`).
- Birleştirici: `v.post_ln` (LayerNorm, 1024), art arda 4 satır tek satır (4096), `mm.0` + bias, GELU (erf),
  `mm.2` + bias → 2560 (dil modelinin gizli boyutu).

**Yeni arka uç işlemleri** (`Feature::kVision`; önce CPU referansı, sonra Vulkan):

| İşlem | Anlamı |
|---|---|
| `LayerNorm(x, n, w, b, eps, out)` | satır başına `(x − ort) / sqrt(var + eps) · w + b` |
| `AddBias(y, n, bias)` | `y[r] += bias` |
| `Gelu(x, n, kind)` | yerinde GELU, `kTanh` ya da `kErf` |
| `EmbedBlend(table, idx, wts, taps, out)` | `out[r] = Σₖ wts[r·taps+k] · table[idx[r·taps+k]]` |
| `Rope(x, n, head_dim, rope_dims, table, table_first, out)` | normsuz `HeadNormRope` |
| `FullAttention(q, k, v, n, shape, out)` | n satır içinde nedensel olmayan dikkat (q, k, v `Heads`) |

`Reshape(t, rows, cols)` (aynı boyut) yeni bir işlem değil: tensörler satır sıralı tutulduğundan aynı kimlikli bir
tanıtıcıdır.

**Dil modelinde görüntü tokenleri** (`Qwen35::ForwardEmbeddings`, `Model` arayüzünde sanal, varsayılanı
`kInvalidInput`):
- İstem `… <|vision_start|> <|image_pad|> × n <|vision_end|> …` (id 248053, 248056, 248054). Motor istemi parçalara
  böler: metin `Forward`, görüntü `ForwardEmbeddings`, metin `Forward`.
- KV önbelleğinde her görüntü tokeni bir satır alır. RoPE konumu ise ayrı: M-RoPE (`mrope_section [11, 11, 10]`,
  iç içe). 64 döndürülen boyutun 32 çiftinden i'ninci çift `i mod 3`'e göre t, h ya da w bileşenini kullanır
  (`i < 3 · section`), kalanlar t'yi. Metinde üç bileşen eşit, bu yüzden bugünkü tablo aynen geçerli.
- Görüntü tokenleri: `t = p₀`, `h = p₀ + y`, `w = p₀ + x` (birleşik ızgarada). Görüntüden sonra metin
  `p₀ + max(gh, gw)`'den devam eder. Model `rope_offset_ = RoPE konumu − önbellek satırı` tutar (anlık görüntüye
  dahil, `Forward(…, 0)` sıfırlar). Metin tokenleri tablonun `satır + rope_offset_` satırını kullanır.
- Görüntü parçasında model token başına açı satırlarını hostta hesaplar ve `max_batch × rope_dims`'lik bir tabloya
  yükler; `HeadNormRopeQKV` tablonun `first_position`'ından okur, önbelleğe `k_out.first`'e yazar.
  Bugün Vulkan çekirdeği tablo satırını `k_out.first`'ten alıyor; ayrı bir `table_first` itme sabiti eklenecek.
- Görüntü tokenleri dil modelinde nedensel (Qwen; llama.cpp da öyle). Gemma 4 görüntü bloğunda çift yönlü dikkat
  ister (ayrı iş).

**Görüntü dosyası çözme.** `core/vision/image_decode` PNG ve ikili PPM (P6) dosyalarını WASM/yerel ortak olarak libc'siz çözer. Yerel CLI ve sunucuda (`native/engine/image_file`, `native/third_party/stb_image.h`, yalnızca `STBI_ONLY_JPEG`) buna ek olarak JPEG de çözülür.

**Ses (sonra, Gemma 4).** Ön uç `core/audio/mel`: 16 kHz mono PCM, 320 örneklik pencere, 160 adım, FFT 512, 128 HTK
mel, büyüklük, `log(max(x, 0.001))`. WAV (PCM16) okuyucu. Kodlayıcı (Conformer, 12 katman) Gemma 4 görüntüsünden
sonra.

**Testler.** Önişleme: numpy referansıyla karşılaştırma (yeniden boyut, normalize, sıra, konum indeksleri). Kodlayıcı:
küçük rastgele bir mmproj (`tests/tiny_qwen35_vision.py`, 2 blok, küçük boyutlar) ve float64 numpy referansı
(`tests/qwen35_vision_reference.py`). M-RoPE: küçük `qwen35` modelinde gömme girdisi ve konumlar, oracle ile.
Gerçek model testi (bir resim hakkında soru) GPU'da.

**Durum (2026-12-07).** Hepsi testli (CPU ve Lavapipe), gerçek GPU'da henüz denenmedi:
- `core/vision/image_prep`, `image_decode` (PNG / PPM);
- `core/models/qwen35_vision` ve `native/engine/vision` (`VisionEngine`, C API `odana_vision_*`);
- `Feature::kVision` (CPU + Vulkan exact; Vulkan çekirdekleri `layer_norm`, `bias_gelu`, `full_attention`,
  `head_norm_rope -DNO_NORM`);
- `Qwen35::ForwardEmbeddings` (Vulkan'da `head_norm_rope_kv` `table_first`);
- CLI `--mmproj --image`;
- `core/audio/audio_input` (WAV, Gemma 4 log-mel).

**Gemma 4 görüntü ve ses kodlayıcıları (2026-12-20 tasarımı):**
- `core/models/gemma4_vision.{h,cpp}` (`clip.projector_type`: `gemma4v` / `gemma4uv`, libc'siz): yama gömme +
  2D konum enterpolasyonu (`EmbedBlend`), isteğe bağlı `ClampLinear` (`Backend::Clamp`), pre/post RMSNorm,
  Q/K RMSNorm + ağırlıksız V RMSNorm, 2D RoPE, nedensel olmayan `FullAttention`, GeGLU (`Gelu(kTanh)`),
  `merge × merge` uzamsal ortalama havuzlama, isteğe bağlı `mm.soft_emb_norm` ve `mm.input_projection`.
  `VisionEngine::Load` ile entegre edilir.
- `core/models/gemma4_audio.{h,cpp}` (`clip.projector_type`: `gemma4a` / `gemma4ua`, libc'siz):
  `core/audio/audio_input` (16 kHz WAV → 128 mel log-spektrogram) üzerinde 2 katmanlı 2×2 adımlı Conv2D
  alt örnekleme (`GELU-tanh` + doğrusal izdüşüm) → Conformer blokları (0,5× FFN1 GeGLU, MHSA + 1D RoPE,
  derinlik yönlü nedensel Conv1D modülü [GLU → DW conv → RMSNorm → SiLU → PW], 0,5× FFN2, son blok normu) →
  `a.post_norm` + `mm.a.proj` ses→LLM izdüşümü.
- `native/engine/audio.{h,cpp}` (`AudioEngine`), C API (`odana_audio_load`, `odana_audio_error`,
  `odana_audio_encode_mel`, `odana_audio_encode_wav`) ve CLI `--audio-mmproj` / `--audio` ile `Gemma4::ForwardEmbeddings`
  (`bidirectional = false`) bağlantısı.

Eksikler:
- `rope_offset_` anlık görüntüye girmiyor;
- sunucu `image_url`, JPEG;
- kodlayıcı hızı;
- Gemma 4, Inkling kodlayıcıları.

**Hız planı.** 1024 × 768 görüntü: 3072 yama, 4B'de ~2,8 TFLOP. Bu, 768 tokenlik bir prompt'un yarısı kadar iş.
Kodlayıcı GEMM'leri prompt GEMM yolunu (BF16/F16 ağırlık, satır blokları) kullanır. Tam dikkat FlashAttention
çekirdeğinin nedensel olmayan sürümüyle yapılır. Hedef: GEMM tavanının en az %80'i. Çekirdek parametreleri (karo,
iş grubu) sabit değil, ayarlanabilir tutulur (taşınabilir ayar hedefi).

### 4.9 Yeni modeller ve mimari: devir notları (2026-12-07)

Bağlam bitmeden alınmış notlar. Sıra sahibin kararı: önce mevcut modellerin bütün özellikleri donanım tavanında,
sonra hızlı model ekleme yöntemi, en son başka GPU mimarileri.

**A. Sunucuda görüntü (`image_url`): yapıldı (commit 4c82a5f, `tests/test_server_image.py`).** Tasarım aşağıda. Fark: yer tutucu token yerine metinde bir işaretçi (`kImageMarker`) kullanılıyor; istem işaretçilerden bölünüp parça parça tokenize ediliyor. Base64 çözücü `chat_api.cpp` içinde. Bir önbellek noktası görüntünün ortasına düşerse istek 500 ile reddediliyor (bugünkü sabit noktalarda olmaz):
- `server/chat_template` `RenderContent` bugün görüntü parçasını reddediyor. `{"type": "image_url", "image_url":
  {"url": "data:image/png;base64,..."}}` parçası istemde `<|vision_start|><|image_pad|><|vision_end|>` olur;
  görüntünün baytları ayrı bir listeye çözülür (base64 çözücü gerekli).
- `ChatApi` tokenizasyondan sonra her `<|image_pad|>` (id 248056) tokenini kodlayıcının n çıktısıyla değiştirir.
  Önek önbelleği token dizilerini karşılaştırdığı için bu n konum negatif sahte id'lerle doldurulur:
  `-(1 + hash(görüntü baytları) mod 2^30)`. Böylece farklı görüntüler önbellekte ayrışır.
- `Prefill` diziyi parçalara böler: normal tokenler `Forward`, negatif id'lerin oluşturduğu blok `ForwardEmbeddings`
  (görüntünün satırları ve ızgara konumları). `rope_offset_` anlık görüntüde artık saklanıyor (commit 290b8e4).
- Sunucu bayrağı `--mmproj`. Kodlayıcı dil modeliyle aynı arka uç türünde çalışır, ikinci bir `VkBackend` açılır;
  iki Vulkan arka ucunun aynı süreçte çalıştığı Lavapipe'ta denendi.
- JPEG: `native/engine/image_file` (`native/third_party/stb_image.h`, `STBI_ONLY_JPEG`) ile eklendi (`tests/test_server_image.py`, `tests/test_qwen35_vision.py`). PNG ve PPM çözücümüz `core/vision/image_decode`'da.
- **Sağlamlaştırma (2026-12-08, `tests/test_server_image.py`):**
  - URL listesi şablondan parametreyle gelir (global yok). Her görüntü yalnız bir kez, istem sırasıyla toplanır:
    `LastQueryIndex` ve sistem mesajı artık toplamaz. Eskiden son sorgunun görüntüsü iki kez ve sırası bozuk
    ekleniyordu; iki turda iki görüntü olunca ilk yere ikinci görüntü konuyordu.
  - `ChatApi`, istem metnindeki işaretçi sayısının URL sayısına eşit olduğunu denetler. Herhangi bir metin alanında
    (düz içerik, araç argümanı/çıktısı, akıl yürütme) geçen işaretçi 400 döner. Eskiden `image_urls` dışına
    okunuyordu.
  - Görüntü önbelleği en çok `kMaxCachedImages = 16` görüntü tutar (o anki isteğin görüntüleri hariç). En eskisi
    atılır, ardından o sahte id'yi içeren `consumed_` ve kontrol noktaları da silinir. Sahte id çakışırsa dosya
    baytları karşılaştırılır; farklı bir görüntü sıradaki boş id'yi alır.
  - Görüntülü isteklerde sistem+araçlar öneki (yapışkan kontrol noktası) da artık kullanılır. Sınır görüntünün
    ortasına düşemez: önek tokenleri metindir, görüntü tokenleri ise negatif sahte id'dir.
    `usage.prompt_tokens_details.cached_tokens` yeniden kullanılan token sayısını bildirir (OpenAI alanı).

**B. Kodlayıcı hızı (4.8 "Hız planı"nın ayrıntısı — tamamlananlar, 2026-12-07).** Gerçek GPU (RX 6700 XT) ölçümleri ve doğrulaması tamamlandı (`RESEARCH.md` 26):
- **Çekirdek güvenlik düzeltmeleri:** `bias_gelu.comp`'ta `tanh` girdisi `[-15, 15]` aralığına kırpıldı (AMD sürücüsünde `exp(2x)` kaynaklı `Inf/Inf = NaN` taşmasını önler), `full_attention.comp`'ta ilk bloktaki `-Inf` aritmetiği kaldırıldı, `head_norm_rope.comp` `-DNO_NORM` dalında kullanılmayan RMS toplamı atlandı.
- **BF16 GEMM varsayılan:** `mul_mm_bf16.comp` (FP32 birikimli 64×64 döşeme) RX 6700 XT'de `linear_bf16`'ya karşı dönüşümlü A/B'yi kazandı ve varsayılan oldu (`ODANA_VK_BF16_GEMM=0` ile kapatılabilir). `--fast`'ta `mul_mm_bf16_f16.comp` (8×4 bitişik kayıt döşemesi, 8,7 KB LDS'de paketli FP16 çiftleri, FP32 birikimli `v_dot2_f32_f16`; eski FP16 kısmi toplam 65504'te taşıyordu, `RESEARCH.md` 26.5) ve `patch0`/`patch1` F32 ağırlıkları için aynı çekirdeğin `-DW_F32` türevi (`mul_mm_f32_f16`) çalışır.
- **Döşemeli FlashAttention-2 (`full_attention.comp` ve `full_attention_f16[_d64].comp`):** nedensel olmayan tam dikkat için 32×32 döşeme (`kBq=32, kBk=32`). `--fast`'ta `dot2` + altgrup indirgemesi; `HEAD_DIM=64` özelleştirmesi (`full_attention_f16_d64`, 16,9 KB LDS) RDNA2'de doluluğu artırır.
- **Satır aktarımları (`UploadRows` / `ReadRows`):** `Backend::UploadRows` ve `ReadRows` eklendi; `Qwen35Vision::Encode` artık tüm 16384 satır yerine yalnız `n` satır (`patches` doğrudan, `patch_host_` kaldırıldı) yükler ve `tokens` çıkış satırını tek `Flush` ile okur.
- **Standart görüntü ölçümü (`--bench --mmproj FILE [--profile]`):** metindeki `--bench` gibi sabit çözünürlük kovalarında (`512x512`, `1024x768`, `1024x1024`, 5 tekrar) ayrı ayrı `encode ms`, `prefill ms` ve `ttft ms` basar.
- **Kalan küçük iyileştirmeler:** `EmbedBlend` hâlâ hostta hesaplanıyor (1024×768'de ~78 ms toplam host işi içinde; ileride GPU çekirdeği yapılabilir). `full_attention_f16_d64` 4,55 TFLOPS, `mul_mm_bf16_f16` 7,5–8,7 TFLOPS ölçüyor (`RESEARCH.md` 26).

**C. Gemma 4 ve Inkling kodlayıcıları (RESEARCH 25'teki başlık bilgileri).**
- E2B görüntü (`gemma4v`): 16 blok, 768 gizli, RMSNorm, q/k normu, 3 × 3 havuzlama, 2D RoPE θ 100, mean 0 / std 1,
  `mm.input_projection` 768 → 1536. Her doğrusal katmanda giriş ve çıkışa skaler kırpma uygulanıyor
  (`input_min/max`, `output_min/max`): yeni `ClampLinear` işlemi ya da `Linear`'a seçenek. Dil modelinde görüntü
  bloğu çift yönlü dikkat ister: `Attention`'a blok maskesi gerekli.
- E2B ses (`gemma4a`): log-mel hazır (`core/audio/audio_input`). `conv1d.0/1` 3 × 3 alt örnekleme (128 → 32 kanal),
  12 Conformer bloğu (FFN yarım adım × 2, parça başına dikkat 12 / sol 13, `attn_k_rel` göreli konum,
  `per_dim_scale`, derinlemesine konvolüsyon 5, `conv_pw1/pw2` GLU), `mm.a.input_projection`. 25 token/s, en çok
  30 s.
- 12B (`gemma4uv` / `gemma4ua`): blok yok. 48 × 48 piksellik yama → tek matmul (3840) + X/Y konum gömmesi; ses 640
  örneklik çerçeve → doğrusal izdüşüm. En ucuz kodlayıcı; llama.cpp kaynağından birebir okunmalı.
- **Inkling (`inkling2v`, 2026-12-07; kaynak `ggml-org/llama.cpp` `tools/mtmd/models/inkling2v.cpp`, `mtmd-model.cpp`, `mtmd-subcontext.cpp`, `mtmd-graph.cpp`):**
  - Ön işleme: yama 20, birleştirme 2 (`factor = 40`), ortalama/std `0,5`, `MergedPatches` sırası.
  - Konum gömmesi: 32 × 32 `v.position_embd.weight` tablosuna `align_corners = false` çift doğrusal aradeğerleme (`src = (dst + 0,5) · side / n − 0,5`, `[0, side − 1]`'e kırpılmış).
  - Sınıf tokeni: `v.class_embd + v.class_position_embd.weight` yamaların sonuna (`n_patches` satırına) konur (nedensel olmayan `FullAttention` satır sırasından bağımsızdır; böylece 23 bloktan sonra CLS'i atmak kopyasızdır).
  - Giriş ve 23 blok: `v.pre_ln` (LayerNorm, ε 1e-5) → bloklarda `LN1` → ayrı `attn_q`/`k`/`v` (+ bias) → normal çiftli 2D RoPE (`(2j, 2j+1)`: ilk yarı `pos_w`, ikinci yarı `pos_h`; CLS `(0,0)`, yamalar `(x+1, y+1)`, θ = 10000) → `FullAttention` (16 baş × 64) → `attn_out` (+ bias) → LayerScale `ls1` artık toplamı (`x += ls1 · h`, `AddScaled`) → `LN2` → `ffn_up` (+ bias) → `Gelu(kErf)` → `ffn_down` (+ bias) → LayerScale `ls2` artık toplamı.
  - Projektör: 2 × 2 birleşik satır (`4096`) → `mm.1` (`4096`, biassız) → `Gelu(kErf)` → `mm.2` (`2304`, biassız).
  - Yeni `Feature::kVision` işlemleri: `AddScaled(x, n, scale, y)` (`y[r][c] += scale[c] * x[r][c]`) ve `Rope(..., bool normal_pairs = false)` (normal çiftler `(2j, 2j+1)`).
  - Dil modeli (`Inkling2::ForwardEmbeddings`): gömmeleri `max_batch_` parçalarıyla `UploadRows(x_, 0, ...)` ile yükler ve `Layers(...)` çalıştırır (konumlar 1B göreceli önyargı kullandığından 3D M-RoPE tablosu gerekmez).
  - İstem biçimi (`chat_template.jinja` / `processor_config.json`): `<|message_user|><|content_image|>` + görüntü gömmeleri + `<|end_message|><|message_user|><|content_text|>` + metin + `<|end_message|><|message_model|>`.
- Her biri için aynı yol: başlıktan tensör listesi, HF `modeling_*.py`'dan numpy oracle, küçük rastgele mmproj
  yazıcı, CPU, Lavapipe, gerçek model.

**D. Yeni model adayları (RESEARCH 24) ve gereken yeni işler.**
- Qwen3.6-35B-A3B: Gated DeltaNet ve gated attention bizde var. MoE 256 uzman, 8 + 1 paylaşılan, ara boyut 512;
  Inkling MoE çekirdeklerine yakın. IQ2 ile VRAM'e sığar, IQ4'te katman bölmesi (VRAM + RAM) gerekir.
- Qwen4-35B-A3B: 1'in üstüne Qwen Sparse Attention (indexer MQA + blok seçimi, 512 blok ya da 2048 token bütçe)
  ve 2. katmanda 10 M girdili n-gram gömme tablosu. Tablo RAM'de ya da SSD'de tutulur, token başına birkaç satır
  okunur. GGUF mimari adı `qwen4exp`, 2 B'lik MTP başı.
- Gemma 4 26B-A4B: 128 uzman, kayan pencere + global; IQ3_S 11,3 GB.
- Ortak eksikler: VRAM'e sığmayan modeller için katman ya da uzman bölmesi ("ReBAR / uzman katmanlama" borcu: sıcak
  uzmanlar VRAM'de, ılıklar RAM'de, soğuklar SSD'de, önden getirme ile); MTP / spekülatif çözme; GPU örnekleme.

**E. Hızlı model ekleme yöntemi (sahibin hedefi: günler değil saatler).**
- Mimari başına bildirimsel tablo: GGUF anahtarı → yapılandırma alanı (`Qwen35Config` deseni) ve tensör adı →
  katman alanı. Yeni bir model çoğunlukla yeni bir tablo olur, yeni kod az olur.
- İşlem kataloğu: her işlemin CPU referansı ve Vulkan çekirdeği bir kez yazılır (`backend.h`). Yeni model önce
  eksik işlemlerin listesini çıkarır (başlık + llama.cpp `src/models/<arch>.cpp`), sadece onları ekler.
- Oracle üretimi: HF `modeling_*.py` ya da llama.cpp grafiğinden numpy oracle, küçük rastgele GGUF yazıcı
  (`tests/tiny_*.py` deseni), sonra gerçek ağırlıklarla dilim testi (8.0.1 T2). Bu üçlü için şablon dosyalar
  yazılmalı.
- Kontrol listesi: başlık, işlem farkı, oracle, küçük GGUF, CPU testi, Lavapipe testi, gerçek model doğruluğu (KL),
  hız (tavanın %80'i).

**Neden şimdi yapılmadı (2026-12-07):**
- B (hız): hız kararları yalnız gerçek GPU'da dönüşümlü A/B ile verilir; sahip oyundayken yapılamaz.
- C (Gemma 4 kodlayıcıları): motorda henüz Gemma 4 dil modeli yok; önce o gerekir.
- C (Inkling `inkling2v`): llama.cpp kaynağından grafik ve istem düzeni araştırması gerekir.

**F. Başka GPU mimarileri (en son).**
- Cihaz profili: wave boyutu, LDS, int8 dot, cooperative matrix, ölçülen bant genişliği ve FLOPS tavanı
  (`--roofline`).
- Çekirdek parametreleri (karo, iş grubu başına satır, wave32/64) sabit değil, özelleştirme sabiti olur. İlk
  açılışta kısa bir otomatik ayar çalışır, sonuç cihaz kimliğine göre önbelleğe yazılır.
- Ölçüm: Vulkan zaman damgası profili her yerde; RGP yalnız AMD için. Üreticiden bağımsız bir dispatch zamanlama
  özeti gerekli.
- Yeni çekirdekler şimdiden parametreli yazılıyor (sahibin isteği).

### 4.10 Qwen4-35B-A3B (`qwen4exp`): tasarım (taslak, 2026-12-13)

**Durum: yeniden açıldı (2026-12-16, `qwen4exp` dalı).** Sahip 2026-12-13'te vazgeçmişti; 2026-12-16'da
"Qwen4 UD-IQ2_XXS ve UD-IQ1_S'i uygula ve hızlandır" dedi. Dosyalar ve uygulama kararları: 4.10.1. Aşağıdaki
tasarım (2026-12-13, UD-Q4_K_M için yazıldı) geçerli; 4.10.1 farkları söyler.

Sahibin isteği (2026-12-13): Qwen4-35B-A3B evdeki PC'de (RX 6700 XT 12 GB, 32 GB RAM) **odana ile** çalışsın,
OpenCode'un goal modunda (`/goal <hedef>`) uzun görevlerde döngüye girmesin; ikisi de ölçülsün. Dosya: unsloth
`UD-Q4_K_M` (iki parça, 35,2 GB; `E:\local-llm\models\qwen4-35b-a3b`). Başlık `scratch/gguf_head.py` ile okundu;
grafik llama.cpp b12628 `src/models/qwen4exp.cpp`'den (RESEARCH 29'daki model kartıyla birlikte) çıkarıldı.

**Başlıktan gelen yapı.** 40 gövde katmanı + 1 MTP katmanı (`block_count = 41`, `nextn_predict_layers = 1`),
gizli boyut 2048. Katman düzeni `3 × DeltaNet → 1 × QSA` (`full_attention_interval = 4`). Her katmanda FFN 256 uzmanlı
MoE (8 yönlendirilen + 1 paylaşılan, ikisi de ara boyut 512, paylaşılanın sigmoid kapısı `ffn_gate_inp_shexp`).
DeltaNet katmanları Qwen3.5 ile aynı: `attn_qkv_gate` [2048 → 12288] (qkv 8192 + z 4096), `ssm_beta_alpha`
[2048 → 64], conv 4, durum 128, 16 grup, 32 değer başı. Dikkat katmanları Qwen3.5'in kapılı dikkati: 16 Q / 2 KV başı,
baş boyutu 256, q/k normu, IMRoPE (bölümler 11/11/10, 64 boyut, θ 1e7).

**Yeni olan dört parça:**

1. **Hyper-connections (HC, `hyper_connection.count = 4`, `low_rank = 256`).** Artık akış tek vektör değil,
   4 × 2048'lik bir tablo (`res_hc`, başta gömmenin 4 kopyası). Her blok (dikkat ve FFN ayrı) önce **karıştırır**:
   akış başına RMSNorm (`hc_*_norm` [2048 × 4], ağırlık `1 + w` olarak katlanmış) → `hc_*_down_inject` [8192 → 260]
   matmul, sonuç `1/4` ile ölçeklenir; ilk 256 satır `lo`, son 4 satır `inject` → `silu(lo)` → `hc_*_up`
   [256 → 8192] = `gate` → `mixed = mean_s(xn_s · sigmoid(gate_s))` [2048]. Blok `mixed` üzerinde çalışır. Sonra
   **birleştirir**: `res_hc[s] += 2·sigmoid(inject_s) · blok_çıkışı` (4 akışın her biri kendi ağırlığıyla).
   Çıkışta ayrı bir norm yok: son karıştırıcı (`output_hc_norm/down/up`, inject'siz) norm görevini görür, sonra
   `output`. Yeni işlemler: `HcMix` (grouped RMSNorm + iki matmul + kapılı ortalama) ve `HcCombine`.
2. **PLE n-gram gömmesi (`ple.*`, yalnız 1. katman).** Her token için `(ngram_size − 1) × heads_per_ngram = 16`
   satır tablodan okunur. `ctx[0]` token, `ctx[1]`, `ctx[2]` önceki tokenler; önceki tokenlerden biri yoksa ya da
   EOS ise o ve daha eskiler EOS sayılır. `n = 2, 3` için `mixed = XOR_{j<n} (u64) ctx[j] · mult[j]` (u64 taşmalı
   çarpım), bu n-gramın 8 başı için `satır = mixed mod vocab[h] + offset[h]` (`h = (n−2)·8 + g`). Toplam ~80 M
   satır × 128; tablo ikinci parçada (~10 GB). Kaynak: llama.cpp `llm_graph_input_qwen4exp_ple::set_input`. 16 × 128 = 2048'lik vektör `ple_key` / `ple_value` [2048 → 8192 / 2048] ile
   izdüşülür. Akış başına `key · query` (grouped RMSNorm'lu), `1/√2048`, işaretli karekök, sigmoid = kapı;
   `gated = value · kapı` (4 akış), `ple_norm_conv` normu, **genişlemeli nedensel derinlemesine conv** (çekirdek 4,
   genişleme 3 = n-gram boyu; geçmiş `(4−1)·3 = 9` token, sohbet başına durum) ve `silu`.
   `res_hc += gated + conv`. Karma kuralı birebir referanstan alınır (llama.cpp `llm_graph_input_qwen4exp_ple`);
   oracle testi bu kuralın kendisini sınar.
   **Yer:** tablo GPU'ya hiç yüklenmez. Host belleğe eşlenir (mmap); token başına 16 satır CPU'da okunur, FP32'ye
   açılır ve 8 KB olarak yüklenir. Prefill'de satırlar parça başına toplu okunur.
3. **Qwen Sparse Attention (QSA, 11 katman: 10 gövde + MTP).** Önbellekte her hücre için indexer anahtarı da
   tutulur (`indexer.k_proj` [2048 → 128], normsuz, döndürmesiz "ham" anahtar). `compress_ratio = 4` hücrelik her
   tam blok için **havuzlanmış anahtar** = ham anahtarların ortalaması → `indexer.k_norm` → bloğun ilk hücresinin
   konumuyla RoPE. Sorgu: `indexer.q_proj` [2048 → 4 × 128] → norm → RoPE. Blok puanı
   `Σ_baş relu(q_h · k_blok) / √128` (ağırlıksız lightning indexer). Seçim: en yüksek puanlı
   `min(n_blok, 2048 / 4 = 512)` blok + henüz dolmamış kuyruk (en çok 3 hücre). Dikkat yalnız seçilen hücrelere
   bakar (maske). Sonuç: bağlam ≤ 2048 + kuyruk iken seçim her şeyi kapsar, yani dikkat yoğun dikkatle aynıdır; uzun
   ajan bağlamında (20-60K) dikkat hücre sayısı 2051'de sabit kalır.
   Yeni işlemler: `IndexerKeys` (ham anahtar yazımı + yeni tamamlanan blokların havuzlanması), `IndexerTopK`
   (puan + seçim, GPU'da; decode'da 1 satır, prefill'de satır başına), `SparseAttention` (FA çekirdeğine seçim
   listesi; maske yerine dizin listesi daha ucuz).
4. **MTP başı (41. katman).** `[enorm(e) ; hnorm(h)_s] → eh_proj` akış başına, bir QSA katmanı, `hc_head` karıştırıcı.
   İlk sürümde yüklenmez (MTP ayrı iş, 4.9 D "ortak eksikler"); doğruluk ve hız MTP'siz ölçülür.

**12 GB'a sığdırma: uzman bölmesi (4.9 D "ortak eksik").** Tahmini bütçe (UD-Q4_K_M):

| Parça | Boyut | Yer |
|---|---|---|
| Yönlendirilen uzmanlar (40 katman) | ~19 GB | ilk `N` katman VRAM, kalanı RAM (mmap) |
| PLE tablosu | ~10 GB | RAM (mmap), token başına 16 satır |
| Yoğun kısım (DeltaNet, dikkat, HC, paylaşılan uzman, gömme, çıkış) | ~2,5 GB | VRAM |
| KV + indexer önbelleği (10 QSA katmanı, 64K, Q8) + DeltaNet durumları | ~0,7 GB | VRAM |

Masaüstü programları ~2 GB VRAM tuttuğu için (5.3.8 notu) uzmanlara ~6 GB kalır: yaklaşık 12-13 katmanın uzmanları
VRAM'de, 27-28 katmanınki RAM'de. Sayı bayrakla verilir (`--moe-gpu-layers N`, llama.cpp `--n-cpu-moe`'nun tersi)
ve varsayılanı açılışta boş VRAM'den hesaplanır.

```mermaid
flowchart LR
  subgraph GPU["GPU (Vulkan, her token)"]
    E[gömme + PLE kapısı] --> M1[HcMix] --> L[DeltaNet / QSA] --> C1[HcCombine]
    C1 --> M2[HcMix] --> R[yönlendirici top-8 + paylaşılan uzman]
    R -->|katman < N| XG[uzmanlar VRAM'de]
    XG --> C2[HcCombine]
  end
  subgraph CPU["CPU (katman ≥ N)"]
    XC[8 uzman matvec<br/>AVX2, çok iş parçacığı]
  end
  R -->|"katman ≥ N: 2048 float + 8 id/ağırlık"| XC
  XC -->|2048 float| C2
  T[(PLE tablosu<br/>mmap)] -->|16 satır| E
```

- **Decode:** RAM'deki katmanlarda GPU, karıştırılmış girdiyi ve top-8 seçimini host'a okur; CPU 8 uzmanı
  hesaplar (iş parçacığı başına uzman ya da satır dilimi), sonuç yüklenir, paylaşılan uzmanla toplanır. Katman
  başına bir GPU ↔ CPU turu (~27 tur/token). Bu yüzden ölçüm önce tur maliyetini verir (`--profile`); ilk sürüm
  eşzamanlı, sonra sonraki katmanın yoğun işiyle örtüşme denenir.
- **Prefill:** çok token varken uzmanları CPU'da hesaplamak yavaştır. RAM'deki katmanın uzman ağırlıkları parça
  başına GPU'ya akıtılır (çift tampon, PCIe 4.0 x16) ve mevcut MoE GEMM çekirdekleriyle hesaplanır; eşik
  (`kMoeStreamMinTokens`) ölçümle seçilir.
- **CPU uzman çekirdekleri:** Q4_K, Q5_K, Q6_K, IQ4_XS ile Q8_1 nicemli girdi arasında nokta çarpımı (dosyada bu dört
  tür var). Native derlemede AVX2. WASM yolu değişmez.

**Grafik kodu nerede.** `core/models/qwen4/` (Qwen3.5'in DeltaNet ve dikkat parçalarını çağırır, model arka ucu
bilmez). Yeni arka uç işlemleri (`backend.h`): `HcMix`, `HcCombine`, `PleGate` + `PleConv`, `IndexerKeys`,
`IndexerTopK`, `SparseAttention`, `MoeExpertsHost` (CPU uzmanları). Her birinin CPU referansı ve Vulkan çekirdeği
var. Sunucu: `Engine::architecture()` → `qwen4exp`. Sohbet şablonu Qwen3.5'inkine yakın, farkı
`Reasoning effort is set to <xhigh|high|low|off>.` sistem satırı: `reasoning_effort` isteğe alan olarak eklenir,
varsayılan `high`.

**Test sırası (8.1 TDD, 8.0.1):**
1. Başlık → `Qwen4Config` testi (gerçek başlık + küçük sahte başlık).
2. Her yeni işlem için numpy oracle, CPU ve Lavapipe testi (`tests/test_qwen4_ops.py`). PLE karması için
   referanstan elle hesaplanmış birkaç satır numarası.
3. Küçük rastgele `qwen4exp` GGUF yazıcısı (`tests/tiny_qwen4.py`); uçtan uca CPU = oracle, Vulkan `exact` = CPU
   (`1e-3`). İçinde bağlamı bütçeyi aşan bir dizi de olur (küçük `top_k` ile), böylece seçim yolu sınanır.
4. Gerçek model: ilk tokenlerin logit'leri llama.cpp ile (`llama-server` `n_probs`) karşılaştırılır, `fast` için
   KL < 0,01.
5. Hız: `llama-bench` aynı dosya ve aynı `--n-cpu-moe` ile; odana ondan hızlı olmalı (sahibin kapısı).

**Goal modu döngü ölçümü.** OpenCode v2.5.1'in `/goal` komutu (`opencode/goal` eklentisi): model her turdan sonra
bir "goal reviewer" isteğiyle hedefin karşılanıp karşılanmadığını sorar, karşılanmadıysa hatırlatıp devam eder.
Döngü iki düzeyde olur:
- *Token düzeyi:* aynı metnin tekrarı. odana'da `DetectRepetitionLoop` keser (4.7). Ama kesilen yanıt goal modunda
  yeniden denenir; bu yüzden sayılır (`odana_loops_total`).
- *Ajan düzeyi:* aynı araç çağrısının (aynı ad + argüman) tekrarı, ya da reviewer'ın hiç "tamam" dememesi.
  Ölçüm `oc_stress.sh` düzeneğinin goal sürümüyle yapılır. Kayıt: tur sayısı, aynı çağrının en uzun tekrar zinciri,
  reviewer kararları, bitiş nedeni, süre, `odana_loops_total`.
Karşı önlemler, ölçüm sırasıyla: modelin önerdiği örnekleme (düşünme: temp 1,0, top-p 0,95, top-k 20; düşünmesiz:
temp 0,7, top-p 0,8, `presence_penalty` 1,5), `reasoning_effort`, ajan kurallarında (`opencode_AGENTS.md`) ilerleme
notu. Her önlem tek tek ve önce/sonra olarak ölçülür.

#### 4.10.1 Uygulama: UD-IQ2_XXS ve UD-IQ1_S (2026-12-16)

**Dosyalar** (`unsloth/Qwen4-35B-A3B-GGUF`, `E:\local-llm\models\qwen4-35b-a3b\`; başlıklar HTTP Range ile okundu):

| Dosya | 1. parça | 2. parça | Uzman türleri | Gövdenin geri kalanı |
|---|---|---|---|---|
| UD-IQ2_XXS (sahibin seçimi: "daha zeki olan") | 11,88 GB | 11,52 GB | gate/up IQ2_XXS · IQ2_XS · IQ2_S · Q4_K; down IQ2_XS · IQ2_S · IQ3_XXS · Q4_K | Q8_0, Q4_K, Q6_K, Q5_K (çıkış), BF16 (indexer), IQ4_NL (gömme) |
| UD-IQ1_S | 9,75 GB | aynı dosya (aynı SHA256) | gate/up IQ1_S · IQ1_M · IQ2_XXS · Q4_K; down IQ2_XXS · IQ2_XS · Q4_K | Q4_K, Q5_K, Q8_0, BF16, IQ4_NL |

- 2. parça iki quant'ta aynı: yalnız `per_layer_token_embd.weight` (IQ4_NL, 128 × 160 003 584 satır). PLE tablosu
  hiç GPU'ya gitmez (4.10 madde 2).
- Mimari başlıkta 2026-12-13 tasarımıyla aynı; ek olarak `ple.image_token_id`, `rope.dimension_count = 64`,
  `ple.layers = [1]` (2026-12-13 notundaki "2. katman" 0 tabanlı sayımda **1. katman**dır).
- Tüm türler Vulkan'da var (5.3.8), tek istisna **IQ1_M** (IQ1_S dosyası, 16 uzman tensörü): `linear_iq` /
  `moe_iq` / `moe_dec`'e yeni bir `Decode8` dalı ve CPU dequant (4.10.1 adım 6).

**Referanstan netleşen ayrıntılar** (llama.cpp `master` `src/models/qwen4exp.cpp`, `llama-graph.cpp`
`build_moe_ffn`; 2026-12-16 okundu):
- DeltaNet'in tek farkı: kapılı norm `RMSNorm(o) · w · sigmoid(z)` (Qwen3.5'te `silu(z)`). `attn_qkv_gate` birleşik
  ağırlık: ilk `2·16·128 + 32·128 = 8192` satır qkv, son 4096 satır z; `ssm_beta_alpha` ilk 32 satır beta, son 32
  alpha.
- MoE: yönlendirici softmax (256), en büyük 8, ağırlıklar seçilenlerin toplamına bölünür (toplam `6,1e-5`'e
  kırpılır), `expert_weights_scale` yok (0 → ölçek yok), aktivasyon SiLU (`silu(g)·u`). Paylaşılan uzman:
  `sigmoid(ffn_gate_inp_shexp · x)` ile çarpılıp eklenir.
- HC karıştırıcı: `xn = RMSNorm_akış(x) · γ` (γ `[2048 × 4]`, `1 + w` katlanmış), `[lo | inject] = (down_inject ·
  xn) / 4`, `gate = up · silu(lo)`, `mixed = (1/4) Σ_s xn_s · sigmoid(gate_s)`. Birleştirme:
  `res_s += 2·sigmoid(inject_s) · blok`. Çıkış karıştırıcısı inject'siz.
- QSA seçimi: blok = sıradaki 4 token; blok son üyesinden itibaren görünür. Puan
  `Σ_h relu(q_h · k_blok) / √128`; en çok `min(n_blok, 512)` görünür blok + kuyruk (tokenin kendi henüz dolmamış
  bloğu, kendisi dahil, en çok 3 hücre; blok dolunca kuyruk boş, çünkü blok görünür olur). **Görünür blok ≤ 512 iken
  (bağlam ≤ 2051) seçim bütün geçmişi kapsar: QSA = yoğun nedensel dikkat.** Havuzlanmış anahtar: ham anahtarların
  ortalaması → `indexer.k_norm` → bloğun ilk üyesinin konumuyla RoPE (128 boyutun ilk 64'ü, NEOX). Sorgu:
  `q_proj` → baş başına `q_norm` → tokenin konumuyla RoPE.
- PLE: `ple_key` / `ple_value` girdisi 16 baş × 128 = 2048 float; `res_hc` PLE katmanında karıştırıcıdan **önce**
  güncellenir. Conv çekirdeği F16 `[4 × 8192]`, genişleme 3, geçmiş 9 satır (sohbet durumu).

**Uygulama kararları:**
1. **RAM'deki uzmanlar GPU'dan okunur, CPU'da hesaplanmaz.** 2026-12-13 tasarımındaki CPU uzman çekirdekleri
   (AVX2, beş i-quant türü) ve katman başına GPU ↔ CPU turu yerine: VRAM'e sığmayan katmanların uzman tensörleri
   Vulkan'da **host-görünür sistem belleğine** (`HOST_VISIBLE`, cihaz yerel olmayan yığın) konur, mevcut
   `moe_iq` / `moe_dec` çekirdekleri onları PCIe üzerinden doğrudan okur. Yeni çekirdek yok, senkronizasyon yok;
   decode'da RAM katmanı başına seçilen 8 uzmanın ~7 MB'ı okunur (PCIe 4.0 x16 ~25 GB/s → ~0,3 ms). Prefill'de
   uzman başına okuma tekrarlanır; ölçülür, gerekirse parça başına VRAM'e kopya (4.10 "Prefill") sonra.
   Bayrak `--moe-gpu-layers N` (ilk N katmanın uzmanları VRAM'de); varsayılan boş VRAM'den hesaplanır.
   UD-IQ2_XXS ~11,6 GB cihaz verisi ister (gömme hariç), UD-IQ1_S ~9,5 GB.
2. **Bölünmüş GGUF.** `Engine` `split.count > 1` görürse `-0000k-of-0000N` kardeşlerini de eşler. Model ikinci
   parçadan yalnız host tarafında okunan tensörleri (PLE tablosu) alır; arka uca yalnız 1. parça gider.
3. **Yeni arka uç işlemleri** (`Feature::kQwen4`, her biri CPU referansı + Vulkan çekirdeği):
   - `HcNorm(x, n, hc, norm, out)`: akış başına RMSNorm · γ_s.
   - `HcLowRank(lo_inject, n, low_rank, hc, lo, weights)`: `lo = silu(v/hc)`, `weights = 2·sigmoid(v/hc)`.
   - `HcMixMean(xn, gate, n, hc, out)`: `out = (1/hc) Σ_s xn_s · sigmoid(gate_s)`.
   - `HcCombine(res, block, weights, n, hc)`: `res_s += weights_s · block`.
   - `PleGate(key, query, value, n, hc, out)`: akış başına `s = key_s·query_s/√dim`, kapı
     `sigmoid(sgn(s)·√max(|s|,1e-6))`, `out_s = value · kapı_s` (key/query HcNorm'lu gelir).
   - `DilatedConvSiluAdd(x, n, kernel, dilation, state, add, out)`: derinlemesine nedensel conv + SiLU,
     `out += add + conv` (geçmiş `(K−1)·dilation` satır).
   - `GatedRmsNorm` kapı türü parametresi (SiLU / sigmoid).
   - `MoeShape`: yönlendirme (sigmoid / softmax) ve aktivasyon (SITU / SiLU) alanları; `ScaleRowsSigmoid` (paylaşılan
     uzman kapısı).
   - `IndexerPool` (blok anahtarı), `IndexerSelect` (puan + top-k + kuyruk → hücre listesi), `SparseAttention`
     (listedeki hücrelere dikkat). İlk sürüm: bağlam ≤ 2051 iken QSA katmanı mevcut `Attention`'ı çağırır (yukarıdaki
     eşdeğerlik); seçim yolu ayrı adım.
   - **Vulkan seçim yolu (2026-12-17):** `qsa_score.comp` (satır × 32 blokluk iş grupları, blok başına 8 iş parçacığı
     vec4 okur; decode'da tek iş grubu yerine onlarcası) → `qsa_select.comp` (radix seçim, satır başına bir iş grubu)
     → prompt satırları için `qsa_attention.comp` (iş grubu = bir KV başı + 8 sorgu başı + bir satır; 32 hücrelik K/V
     karoları paylaşımlı bellekte, GQA başları aynı karoyu paylaşır) ya da tek decode satırı için `qsa_gather.comp`
     (seçili K/V satırlarını önbellek biçiminde bitişik tampona kopyalar) + mevcut yoğun decode dikkati (split-KV).
     Eski çekirdek (pozisyon başına bir iş parçacığı, küresel bellekten seri nokta çarpım) decode'da katman başına
     2,3 ms tutuyordu; 512 satırlık parçada GPU'yu Windows zaman aşımına (TDR → `VK_ERROR_DEVICE_LOST`) götürüyordu.
   - **Ayrık uzman prompt GEMM'i (2026-12-17):** n ≥ 8 tokende `moe_sort` (256 uzmana büyütüldü) → `moe_mm.comp`
     `MOE_MM_PROJ` gate (H = u) ve up (H = silu(H)·u) → `MOE_MM_DOWN` → `moe_combine`; uzman ağırlıkları 64 girişlik
     karo başına bir kez okunur (önce her token için). pp512 351 → 547 t/s (RX 6700 XT, 8K).
   - **Prompt gönderim sınırı:** satır > 1 olan adımlar her 64 bariyerde bir gönderilir (`kBatchSubmitEvery`); host
     bellekteki uzmanlarla 512 satırlık parça ~2,6 s sürüyor, tek gönderim 2 s TDR sınırını aşıyordu.
   - **Ölçülen (2026-12-17, RX 6700 XT, UD-IQ2_XXS, `--fast`, `--bench`):**

     | Ayar | pp512 d0 | tg128 d0 | pp512 d1024 | tg128 d1024 |
     |---|---:|---:|---:|---:|
     | 8K, tüm uzmanlar VRAM'de | 1342 | 83,7 | 1395 | 82,5 |
     | 64K F16 KV (6 katman host) | 1194 | 73,2 | 1282 | 72,8 |
     | **64K varsayılan: Q8 KV** (3 katman host) | 1312 | 78,6 | 1378 | 78,6 |
4. **Hibrit (VRAM + Host RAM) KV önbelleği (2026-12-20):** Qwen4 gibi 1M bağlamlı modellerde KV önbelleği tek başına
   VRAM bütçesini aştığında (`--kv-gpu-layers N` / `ODANA_KV_GPU_LAYERS` ya da otomatik `EnginePolicy::kv_vram_budget_bytes`),
   ilk `N` tam-dikkat katmanının K/V tamponları `DEVICE_LOCAL` VRAM'de kalır; taşan katmanların K/V tamponları
   `HOST_VISIBLE | HOST_COHERENT` (`avoid_device_local = true`) sistem belleğinde ayrılır ve PCIe üzerinden mevcut
   dikkat çekirdekleriyle şeffaf olarak okunur/yazılır. `SaveKvRows` / `RestoreKvRows` ve önbellek biçimleri (F32/F16/Q8/Turbo4)
   aynen çalışır. `VkBackend::kv_host_bytes()` ve `odana_kv_host_bytes()` taşan bayt miktarını raporlar.
     | 128K F16 (12 katman host) | 1028 | 66,2 | 1126 | 65,6 |
     | 128K Q8 KV (8 katman host) | 1161 | 70,9 | 1270 | 71,0 |
     | 256K Q8 KV (17 katman host) | 976 | 61,1 | 1102 | 61,6 |
     | 512K Q8 KV (39 katman host) | 882 | 47,3 | 1015 | 47,3 |
     | llama.cpp (aynı dosya, FA açık) | 127 | ~32 | - | - |

     8K'da d4096: pp512 1141, tg128 78,0. 5488 tokenlik needle prompt'u 64K'da doğru cevap.
   - **Qwen4 `--fast` varsayılanı Q8 KV (2026-12-17):** engine `SetKvQ8Default(qwen4)`; `ODANA_KV_Q8=0` F16'ya döner.
     Decode dikkati grup > 4 için 4'lük dilimlerle çalışıyor (`AttentionDecPC::kv_split`); önce Q8 seri çekirdeğe
     düşüp d1024'te 37,9 tok/s veriyordu, şimdi 84. KL(exact‖fast+Q8) cevap boyunca ≤ 0,0035 (RESEARCH 36).
   - **Bağlam sınırı:** model 1M token eğitimli; 12 GB'ta KV VRAM'de kaldığı için en çok ~512K (KV 9,4 GB). Varsayılan
     64K (tüm modellerde ortak `kMaxContextVulkanFast`); daha uzun bağlam `ODANA_MAX_CONTEXT` ile, uzmanlar otomatik
     host belleğe kayar. 1M için KV'nin bir kısmını host belleğe taşımak gerekir (açık iş).
4. **Sıra (TDD):** (a) `Qwen4Config` + tensör bulma; (b) numpy oracle `tests/qwen4_reference.py` + küçük GGUF
   `tests/tiny_qwen4.py`; (c) CPU arka ucu uçtan uca = oracle (`odana_eval`); (d) Vulkan `exact` = oracle; (e) uzman
   yerleşimi + bölünmüş GGUF, gerçek UD-IQ2_XXS ilk tokenler llama.cpp (`E:\local-llm\bin`, `qwen4exp` destekli)
   ile; (f) IQ1_M + UD-IQ1_S; (g) seçim yolu (uzun bağlam); (h) hız: `llama-bench` ile aynı dosya.

### 4.11 Spekülatif çözümleme: Sıfır-RAM SuffixDecoding ve MTP başı (2026-12-20)

Amaç: bellek bant genişliği duvarını (`LPDDR4X` / `GDDR6` / tek kullanıcı) **açgözlü (greedy) çıktıyı bit-özdeş
koruyarak** aşmak. İki taslak üretici aynı doğrulayıcı döngüyü paylaşır:

- **Sıfır-RAM n-gram / `SuffixProposer` (`native/engine/speculative.{h,cpp}`):** ek model/RAM istemez; geçmiş
  token dizisinde en uzun sonek eşleşmesini (3–16 token, eşitlikte en son oluşum) sınırlı tarama penceresiyle
  (< 20 µs, §16.10) bulup sonraki `K` tokeni taslaklar. Kodlama ajanı tekrarlarında ve Pi 5 deterministik `SDOT`
  yolunda doğrudan kazanç sağlar.
- **MTP (NextN) başı (`--spec-mtp`, `Qwen35` ve `Qwen4`):** `nextn_predict_layers >= 1` taşıyan dosyalarda
  `blk.<trunk>` bloğu yüklenir (`--spec-mtp` kapalıyken VRAM'e alınmaz). Her taslak adımı:
  `h_in = eh_proj([RMSNorm(embed(t_next), enorm) | RMSNorm(h_trunk, hnorm)])` (önce `enorm(e)`, sonra `hnorm(h)`)
  → tek dikkat + FFN bloğu (kendi küçük KV önbelleğiyle) → `shared_head_norm` → ortak `output_` başı → argmax.

```mermaid
flowchart LR
  H["Token geçmişi / h_trunk"] --> P["Taslak üretici<br/>SuffixProposer veya MtpProposer"]
  P -->|"d_1..d_K (K=0..N)"| V["Model::ForwardGreedyAll<br/>[t_base, d_1..d_K]"]
  V --> A{"En uzun eşleşen önek a"}
  A -->|"a == K veya StateBytes == 0"| E["Emit d_1..d_a, out[a]<br/>pos += a + 1"]
  A -->|"a < K ve StateBytes > 0"| R["RestoreState(pos)<br/>ForwardNoHead([t_base, d_1..d_a])"]
  R --> E
```

- **Model arayüzü (`core/models/model.h`):**
  - `ForwardGreedyAll(tokens, first_position, out_tokens)`: `tokens.size <= max_batch_` iken tek `Chunk` geçişi
    yapıp her satır için `output_` + `Argmax` sonucunu `out_tokens`'a yazar. Varsayılan uygulama token token
    `Step` çağırır.
  - `ForwardNoHead(tokens, first_position)`: özyinelemeli durum geri sarıldığında (`a < K && StateBytes() > 0`)
    `output_` izdüşümü olmadan `Chunk` oynatıp KV ve DeltaNet durumlarını tam `pos + a + 1` konumuna taşır.
  - `HasMtp()` / `MtpDraft(next_token, position)` / `ResetMtpCache(position)`: MTP bloğu aktifse sonraki taslak
    tokenini döndürür.
- **Doğruluk sözleşmesi:** `StateBytes() == 0` olan modellerde (Qwen3) KV satırları `pos + a + 1`'den sonra
  üzerine yazılacağı için geri alma maliyeti 0'dır. Özyinelemeli modellerde (Qwen3.5, Inkling, Qwen4) her doğrulama
  öncesi `SaveState`, kısmi kabulde (`a < K`) `RestoreState` + `ForwardNoHead` zorunludur.
- **Sunucu ve CLI:** `--spec-ngram`, `--spec-draft N`, `--spec-mtp`. Sunucu yalnızca açgözlü (`temperature == 0`)
  isteklerde devreye alır; örneklemeli isteklerin dağılımı değişmez.

### 4.12 Düşünürken not alma: KV'den aralık silme ve ölçüm oturumu (2026-12-22, Aşama 0)

Amaç ve literatür: RESEARCH 43. Model düşünürken not yazar, ham düşünme bağlamdan çıkar, düşünme notla sürer. Düşünme
uzunluğuna sınır konmaz. Bu bölüm yalnız **ölçüm** aşamasını tanımlar; sunucu davranışı değişmez.

**Aralık silme (`engine::DropPositions(first, count, end, earlier)`, `native/engine/drop_positions.h`).** `[first, first + count)`
konumları unutulur, sonrakiler `count` kadar öne kayar; notun KV'si, ham blok görülürken hesaplandığı hâliyle kalır
(RESEARCH 43.3, B yolu).
- *Global dikkat:* kuyruk satırları `SaveKvRows` / `RestoreKvRows` ile `first`'e taşınır. Inkling'de RoPE yok; göreli
  bias yeni uzaklıktan, `τ` yeni konumdan hesaplanır.
- *Kayan pencere:* katman kendi son penceresini görmeye devam eder. Halkada konum `p`, `p % satır` satırındadır; konumlar
  kayınca halka `count` satır döndürülür: `Model::ShiftState(state, count)`, `SaveState` kopyası üzerinde, yalnız ana
  bellekte. Pencere içinde kalan ham blok kuyruğu görünür kalır (yeni token'larla kendiliğinden çıkar). `earlier`
  (`first` anında alınmış `SaveState`) verilirse `Model::SpliceState` o kuyruğun yerine `first`'ten önceki satırları koyar.
- *Konvolüsyon durumları* değişmez: son token'lar aynıdır.
- `ShiftState` vermeyen model (ör. RoPE'lu Qwen3.5) açıkça reddeder, hiçbir şey değişmez.

**Ölçüm oturumu (`odana_eval MODEL --session`, `native/eval_session.h`).** Satır başına bir JSON istek, bir JSON
yanıt (stdin / stdout): `tokenize`, `decode`, `render`, `feed`, `generate`, `save`, `restore`, `drop`, `logits`. `save`
durumu, KV satırlarını ve logit'leri birlikte tutar; böylece bütün kollar **aynı** kesme noktasından başlar. Deney mantığı
Python'dadır (`tools/thinking_notes/`), motor kolları bilmez.

**Hızlı ölçüm (`tools/thinking_notes/replay.py`).** Kolların düşünmeyi sonuna dek sürdürmesi cevap başına 12 000 token'a
varıyor. Bu yüzden önce daha dar soru ölçülür: *kesme anında bilinenler bağlamda kaldı mı?* Düşünme bir kez kaydedilir,
sonra ~2K / 4K / 8K token'daki paragraf sonlarında yeniden oynatılır (prefill, üretimden ~10× hızlı). Her kolda düşünme
hemen kapatılıp cevap istenir (birkaç yüz token). `full` kolunun bildiğini not kolu da söylüyorsa not yeterlidir. Uzun
devam yalnız bu elemeyi geçen biçim için ölçülür; araç çağırma ya da bitirememe gibi arızalar ancak orada görülür.
- *İskeletli not:* başlıkları çalışma zamanı besler (`Findings`, `Ruled out`, `Next`), model yalnız satırları yazar;
  sınır satır başınadır. Bitince `raw` yedeğine dönülür ve not tek parça işlenir; atılan satırların izi kalmaz.
- `generate` için `break_on` (hangi metinde durulacağı) ve `ban_ids` (hiç seçilmeyecek token'lar: not yazarken mesaj
  sonu, araç tanımlanmamış istekte araç çağrısı).

**Fikir ölçümleri (`tools/thinking_notes/variants.py`, RESEARCH 43.7).** `reasoning_context_ideas.md`'deki fikirler aynı
kesim noktalarında, aynı "hemen cevapla" sorusuyla ölçülür. Üç deney:
- `kv`: notsuz ve KV düzeyindeki yollar. `windows` (ham blok silinir, not yok: kayan pencerelerin tek başına taşıdığı,
  bütün `keep-kv` kollarının tabanı), `anchors` (entropisi sıçrayıp düşen cümlelerin özgün KV'si kalır), `pool` (ham
  satırlar yuva ve kafa başına k-means ile azaltılır), `stride` (aynı sayıda satır, kümelemesiz: `pool`'un kontrolü).
- `slots`: `recompute` bağlamında notun KV satırları, seçilen global yuvalarda `keep-kv`'ninkiyle değiştirilir. Metin ve
  konumlar aynı kalır, bu yüzden fark yalnız o yuvaların taşıdığı bilgidir.
- `chain`: üst üste katlama. `append` (notlar birikir), `overwrite` (tek not yeniden yazılır), `table` (model yalnız
  değişikliği yazar, tabloyu çalışma zamanı tutar ve yeniden işletir).

Oturum bunun için iki işlem kazanır: `read_kv` / `write_kv {path, first, count}`, global KV satırlarının ham baytları
(`SaveKvRows` düzeni: yuva başına anahtar, sonra değer; her tensörün satırları ardışık). `pool` satırların sayısal
değerini istediği için `ODANA_KV_Q8=0` (FP16) ile koşar. Satır içeriğini değiştirmek yalnız ölçüm içindir; sunucu yolu
bunu kullanmaz.

**Görev türleri ve yöntem seçimi (`tasks.py`, `choose.py`).** Tek görev türü tek yöntemi kayırır. Üç tür üretilir, üçünün
de cevabı düşünmeden bilinemez:
- `registers`: çok sayıda bağımsız sonuç; hepsi gerekli.
- `chain`: tek uzun işlem zinciri; yalnız son adım ve değeri gerekli.
- `audit`: çoğu doğru kayıtlar; yalnız hatalılar ve nereye kadar bakıldığı gerekli.

Yöntemi model adı ya da istem kelimeleri değil, katlama anındaki durum seçer: ham düşünme görünürken "kaybetmemem gereken
şey" sorusu üç şıkla sorulur ve yalnız A / B / C harflerinin olasılığı okunur (üretim yok; şık sırası döndürülerek harf
yanlılığı giderilir). Tür → not biçimi eşlemesi ölçümden gelen veridir (`BEST`). En olası tür `SURE`'un altındaysa
varsayılan biçim kullanılır; seçim ve olasılığı her satıra yazılır, sessiz geçiş yoktur.

```mermaid
flowchart LR
  R["ham düşünme<br/>(kesme noktası)"] --> Q["üç şıklı soru,<br/>3 sıralama, yalnız logit"]
  Q -->|"olasılık >= SURE"| T["BEST[tür]"]
  Q -->|"kararsız"| D["varsayılan biçim (kayda yazılır)"]
  T --> N["not"]
  D --> N
```

**Tam devam sınavı (`drive.py`).** Hızlı ölçüm yalnız hatırlamayı ölçer. Burada model görevi baştan sona çözer, katlama
ürünün yapacağı yerde ve sayıda olur:
1. Düşünme `chunk` token'ı geçince ilk paragraf sonunda katlanır. Görünür cevap asla katlanmaz.
2. *Uyku notu:* ham parça ve görev, düşünme kapalı ve sıcaklık 0 olan ayrı bir istekte aynı modele okutulur
   (`notes.asleep`). Not, ham parça hâlâ KV'deyken bağlama işlenir; sonra ham parça silinir (`keep-kv` / `splice`).
3. *Biriktirme (`Folder`):* `append` (notlar birikir), `overwrite` (eski not + yeni parçadan tek not), `table` (model
   yalnız değişiklik satırı yazar, tabloyu çalışma zamanı tutar ve tamamını yeniden işler).
4. *Döngü:* `DetectRepetitionLoop` düşünmede tetiklenirse cevap kesilmez; o parça `splice` ile katlanır. En çok
   `MAX_LOOPS` kez.

Şablon görev sınıfına göredir: çok sonuçlu işte sonuç listesi, tek hedefli işte `EXPECTED -> SAW`, elenen varsayım ve
nedeni, sıradaki adım. Ölçülen: doğruluk, bitirme nedeni, toplam token (uyku dahil), duvar saati, tepe bağlam (uyku isteği
ayrı yazılır), katlama ve döngü sayısı, nota geçmiş bir sonucun yeniden hesaplanma oranı.

```mermaid
stateDiagram-v2
  [*] --> Dusunme
  Dusunme --> Katlama: chunk doldu, paragraf sonu
  Dusunme --> Katlama: döngü (splice)
  Katlama --> Dusunme: not + (keep-kv ya da splice)
  Dusunme --> Cevap: mesaj sonu
  Cevap --> [*]: yanıt sonu
  Dusunme --> [*]: emniyet sınırı (bitmedi sayılır)
```

**Geri çağırma (`recall.py`, C hattı).** Düşünmede adı geçen ama bağlamda metni olmayan şey, kısa blok olarak düşünmenin
içine beslenir ve o parçayla birlikte katlanıp gider. İki kaynak, tek düzenek: *tanımlar* (başka dosyadaki fonksiyon,
`[REF yol:Lx-Ly]`) ve *arşiv* (`archive:K` kipi: bağlamda son K not kalır, eskiler satır satır arşive geçer, etiketi
anılınca `[NOTE]` olarak döner). Arama tam ad eşleşmesidir; üretim `STEP` token'da bir durup yeni metne bakar.

**Paralel dallar (`branches.py`, B hattı).** İstem bir kez işlenir; aynı yedekten `count` kısa dal, farklı tohum ve
bakış açısı cümlesiyle düşünür. Sonra iki seçim ölçülür: *hakem* (aynı model, düşünme kapalı, dalların kayıtlarını ve
görevi okuyup son cevabı yazar) ve *doğrulayıcı* (yalnız istemdeki görünür örnekler çalıştırılır, geçen ilk dal alınır).
Gizli testle seçim yapılmaz; "dallardan herhangi biri doğru mu" yalnız tavan olarak yazılır.

```mermaid
flowchart LR
  P["istem (bir kez)"] --> B1["dal 1"] & B2["dal 2"] & B3["dal 3"]
  B1 & B2 & B3 --> H["hakem: uyku isteği"] --> C1["cevap"]
  B1 & B2 & B3 --> V["görünür örnekler"] --> C2["geçen ilk dal"]
```

**Döngü geçişlerini karşılaştıran kod çözme (LoopCD, arXiv 2610.02185; yalnız ölçüm).** Döngülü modelin ilk geçişinin
çıktısı `h_1`, son geçişininki `h_R`. `Model::SetLoopContrast(kip, ω)`; döngüsü olmayan model reddeder, sunucu kullanmaz.
- `hidden`: `h' = h_R + ω (h_R − h_1)`, sonra çıkış katmanları ve baş bir kez koşar. Inkling'de `h`, akış satırı ile döngünün
  yığına koyduğu blokların tamamıdır (çıkış katmanları ikisini de okur). İşlem `Backend::Axpby`, ana belleğe gidiş yok.
  Çıkış katmanlarının KV'si ve konvolüsyon durumları `h'`den oluşur.
- `logits`: `z' = z_R + ω_a (z_R − z_1)`, `ω_a = ω [1 − (p₁ − p₂)]`; `p₁`, `p₂` `softmax(z_R)`'nin en büyük iki değeri.
  **Seyrek kapı (`sure`):** `p₁ − p₂ > sure` olan token olduğu gibi kalır (`ω_a < ω (1 − sure)`), ikinci çıkış koşusu yapılmaz;
  `sure = 1` her token'ı karşılaştırır. Sıra bu yüzden: 1. geçişin akış satırı ve blokları saklanır → gerçek geçişler, çıkış ve baş →
  `z_R` ana bellekte okunur → yalnız kararsızsa çıkış + baş `h_1` üzerinde bir kez daha koşar. O ikinci koşu gerçek akışın izini
  bozar, sonra geri konur: konvolüsyon durumları kopyadan, o konumun KV satırları ise saklanan `k`, `v` girdisi `ClipQKV`'den
  yeniden geçirilerek (önbellek biçiminden bağımsız: FP32, FP16, Q8 aynı yol). Geçmiş token'ların KV'si hep gerçek akışındır.
- Yalnız tek token'lık `Forward`'da (üretim) çalışır; istem işlerken kapalıdır. Açıkken zincirli adım (`ChainStep`) kapalıdır.
- Oturumda `contrast {mode, omega, sure}`; `drive.py`'de `--contrast KİP:ω[:sure]`, satır adına `+KİP-ω[-sure]` eklenir.

**Ek kollar (`docs/research/reasoning_context_experiments.md`, E1–E6).** Hepsi aynı araçlara veri olarak eklenir:

| Kol | Yer | Ne yapar |
|---|---|---|
| `close:N` | `drive.py` | N token'da düşünme kapatılır, cevap istenir (katlamanın yenmesi gereken basit çözüm) |
| `tonic` | `drive.py` | `splice`; döngüde başladığı yere geri sarılır, nota "bu yol döngüydü" yazılır, 128 token 1,05 sıcaklıkla üretilir |
| `pbwm` | `drive.py` | 4 kısa yuva; model her yuva için KEEP, MERGE ya da OVERWRITE der, yuvaları çalıştırıcı tutar |
| `sleep-method` | `notes.py` | uyku notu kuralı ve bir çözülmüş örneği de yazar; `table` ile birlikte tabloya `how` ve `example` girer |
| `--midflight` | `branches.py` | dallar yarıda kesilir, uyku isteği ortak durumu yazar, tek düşünme oradan sürer |
| `shadow` | `variants.py` | notun önünde 64 ya da 128 kümelenmiş KV satırı kalır |
| `label` | `variants.py` | aynı not metni tek başına, "bunlar bulunmuş sonuçlar" etiketiyle ve ilgisiz bir cümleyle yeniden işlenir |
| `scaffold-cases` | `notes.py` | `scaffold-method`, ama tek örnek yerine kuralın her koşulunu iki yönüyle de gösteren en çok 2 çözülmüş parça |
| `tailN` | `drive.py` | `keep-kv`, ama son N ham token da kalır; bir sonraki katlamada yenisiyle değişir (nasıl yapıldığının örnekleri) |
| `pause:N` | `drive.py` | N token'da bir "dur ve toparla" cümlesi, hiçbir şey silinmez: not almanın kazancını durmanın kazancından ayırır |
| `allergy` | `drive.py` | `tonic` gibi geri sarar, ısıtmak yerine döngüdeki token'lara 128 token boyunca sönen logit cezası verir (2.5) |
| `sleep-cursor` | `notes.py` | `sleep-hunt`, önce tek satır `Cursor: checked_up_to = X, next = Y`; temiz kayıtlar listelenmez |
| `check:N` | `drive.py` | N token'da bir deneme cevabı yazılır; token başına ortalama en yüksek olasılık `SURE`'u geçerse cevap verilir, geçmezse deneme silinir ve düşünme sürer (DEER'in ölçütü) |
| `probe:N:P:K` | `drive.py`, `probes.py` | **kısa** deneme cevabı: sonuca götüren sözleri çalıştırıcı besler (`\boxed{`, `LINE `), yalnız ardından gelen sonuç token'ları okunur. Son K cevap aynıysa ve her biri ortalama ≥ P ise düşünme kapanır. Katlayan bir kolun arkasına `+probe:N:P:K` olarak da eklenir |
| `probe:N:P:K:R` | `drive.py` | aynısı, ama R token içinde oturmayan (ya da döngüye giren) düşünme atılır ve istem yeni tohumla baştan düşünülür; kalan bütçe R'den azsa son deneme sonuna kadar gider. Katlamayla birleşmez (atılan düşünmenin notu olmaz) |
| `turns:N:P:K:Q` | `drive.py` | aynısı, ama Q token'da oturmayan düşünme atılmaz: KV'si saklanır, sıra başka tohumun düşünmesine geçer (`TURNS` tane), hepsi birer tur dönünce ilki kaldığı yerden sürer. İlk oturan cevap verir; döngüye giren atılır, yerine yenisi başlar |
| `look:N:P:K:R` | `drive.py`, `probes.fresh_look` | `probe:N:P:K:R`, ama oturan cevap önce **taze gözle** denetlenir: düşünmenin görmediği yeni bir istemde yalnız ilgili parça (`Task.look`: iddia edilen satırın çevresi), en çok `LOOK_TOKENS` token düşünme, sonra evet/hayır. Bakış kendiliğinden bitmezse "hayır" sayılır. "Hayır" ise cevap elenir ve düşünme baştan başlar; bütçe biterse cevap `Task.empty` ("yok") olur |
| `pressure:N:S` | `drive.py` | uyku baskısı: N token'dan sonra düşünmeyi bitirme işaretinin logitine her 1000 token'da S eklenir (en çok `PRESSURE_MAX`). Kesmez; nerede biteceğini ve ne diyeceğini model seçer, "hata yok" da diyebilir |
| `sleep-done` | `notes.py` | `sleep-cursor`, ama imleç satırının başını çalıştırıcı besler; not `next = none` diyorsa düşünme kapatılır ve cevap istenir ("devam ediyorum" denmez) |
| `oracle-N` | `variants.py` | notsuz; sonuçların kendisini taşıyan cümlelerin KV'si kalır. Cümle seçen her yöntemin (1.3, 2.3, 3.1) tavanı |
| `--refs` | `drive.py` | ekili hatalı dosyada düşünürken projenin öteki dosyalarındaki tanımlar `[REF]` ile gelir (E6b, gerçek proje) |
| `refeed` | `drive.py` | her modelde çalışan katlama: present kısmın başındaki yedeğe dönülür, not metni yeniden okutulur. Konum kaydırma ve pencere birleştirme istemez (RoPE, özyinelemeli durum, kayan pencere fark etmez) |
| lehçe | `dialect.py` | düşünmenin nasıl açılıp kapandığı: Inkling mesajları, `<think>` etiketleri (Qwen, Bonsai), Gemma kanalları. Model adına göre değil, sözlükte tek token olan işarete göre seçilir |

**Ucuz geri dönüş (`Model::Mark` / `Rewind`, oturumda `mark {within}` / `rewind`).** Yoklama birkaç token işleyip geri alır. `save` bunun
için pahalıdır: bütün KV satırları, kayan pencere halkaları ve ~270 ayrı okuma ana belleğe gider. Oysa halka `pencere + yığın` satırdır:
`p` konumundan sonra en çok `yığın` token yazılırsa ezilen satırlar `p`'nin penceresinin dışındadır, global satırlar da yerindedir.
Saklanması gereken yalnız konvolüsyon durumlarıdır (yuva başına 4 × 3 satır); onlar da ekran kartında, tek tensöre kopyalanır, ana belleğe
gidiş yok. İşaretler yığındır (iç içe en çok `kMarks`); `within`'i aşan, ya da öncesindeki satırları değişen işaret unutulur. Bunu vermeyen
model ya da daha uzun `within` için oturum `SaveState` kopyasına döner (yine KV satırsız).

**Kısa deneme cevabı (`probes.py`).** Serbest deneme cevabının güveni kelime seçimini de ölçer ve türetme yazan cevap sınır
içinde sonuca varmaz; bu yüzden görev, cevabının en kısa biçimini verir (`Task.probe`: giriş, bitiş, geçerli cevabın deseni).
Liste cevaplarının (audit) kısa biçimi yoktur, yoklama onları reddeder. Aynı program kayıtlı düşünmeyi yeniden oynatır (prefill)
ve her durma kuralının o koşuda ne kazandıracağını hesaplar: kural seçmek için yeniden düşündürmek gerekmez.

```mermaid
flowchart LR
  T["düşünme, N token"] --> S["save"] --> L["giriş beslenir:<br/>LINE , \boxed{"] --> A["1-4 token, açgözlü"]
  A -->|"son K cevap aynı ve emin"| C["düşünmeyi kapat,<br/>aynı girişle cevap"]
  A -->|"değil"| R["restore, düşünmeye devam"] --> T
```

```mermaid
flowchart LR
  P["istem (bir kez)"] --> D1["dal 1, 2K"] & D2["dal 2, 2K"] & D3["dal 3, 2K"]
  D1 & D2 & D3 --> M["uyku: ortak durum<br/>(en çok 200 kelime)"] --> T["tek düşünme, ~5K<br/>(istem + ortak durum)"] --> C["cevap"]
```

```mermaid
flowchart LR
  P["istem + ham düşünme<br/>(kesme noktası)"] --> S["save"]
  N --> F["noted: ham düşünme + not, hiçbir şey silinmez"]
  S --> N["not yazılır<br/>(ham blok görünürken)"]
  N --> A["recompute: düşünme başına dön,<br/>notu yeniden işle"]
  N --> B["keep-kv: drop(ham blok)"]
  N --> C["splice: drop + pencereyi<br/>düşünme başındaki yedekle birleştir"]
  S --> T["tail: başa dön, son m token"]
  S --> D["none: başa dön, not yok"]
```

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
- **Çalışan sayısı KV başı sayısını aşınca:** baş sınırına göre bölme en çok KV başı kadar çalışana yayılır (Qwen3.5-4B
  tam dikkat katmanlarında 4, Gemma 4 E2B/E4B'de 1-2). Fazla çalışanlarda dikkat katmanının K/V izdüşümü ve önbelleği
  **çoğaltılır** (her çalışan kendi kopyasını hesaplar, Q başları bölünür); FFN ve DeltaNet bölmesi değişmez. Çoğaltma
  maliyeti küçük (K/V matrisleri Q'nun 1/4'ü) ama KV önbelleği belleği çalışan sayısıyla artar; ölçülerek seçilir.
- **Prompt işlemede senkron token grubu başınadır:** 64 tokenlik bir grup için katman başına 2 senkron (64 × 2560 float),
  token başına değil; böylece `postMessage` maliyeti prompt'ta önemsizleşir.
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
    M->>W1: RMSNorm, gate/up (kendi dilimi), SiLU, down kısmi
    W1-->>M: kısmi toplam
    W2-->>M: kısmi toplam
    Note over M: topla, artığa ekle → sonraki katman
```

### 5.1.1 Yerel hızlı CPU arka ucu (`native/cpu/`, ARM64 NEON/SDOT + x86-64, 2026-12-19)

`core/backend/cpu_backend` tek iş parçacıklı, `libc`'siz **tam referans** (WASM ve doğruluk kâhini) olarak kalır.
Yerel `--fast` (Vulkan'sız) yolu ise `native/cpu/` altındaki **`CpuFastBackend`**'dir: çok iş parçacıklı, çalışma
zamanı ISA algılamalı, bölüm 16 (model bağımsız seçici + boyuta göre tavan + kayıp ms raporu) uyumlu ve Raspberry Pi 5
(8 GB RAM, Cortex-A76 `SDOT` + `FP16`) için hem **en yüksek hız** hem **en geniş bağlam** hedefiyle tasarlanmıştır.

```mermaid
flowchart LR
  M["Model grafiği<br/>(arka uçtan habersiz)"] --> B["CpuFastBackend<br/>(--fast, Vulkan'sız)"]
  B --> S["CpuSelect<br/>(saf constexpr, Eligibility,<br/>perf fallback günlüğü)"]
  F["CpuFacts<br/>çekirdek, sayfa, hwcap<br/>(DOTPROD/FP16/AVX2)"] --> S
  S --> K["Çekirdekler<br/>ARM64 SDOT matvec /<br/>karo GEMM (128 token) /<br/>ortak bloklu dikkat /<br/>NEON GDN + genel yedek"]
  K --> P["CpuPool<br/>(düşük gecikmeli spin+futex bariyer)"]
  B --> R["CpuRoofline<br/>(64 KiB..64 MiB okuma eğrisi,<br/>FP32/FP16/SDOT, bariyer ms)"]
  B --> PMU["CpuPmu (isteğe bağlı)<br/>Linux perf_event_open(2)<br/>yetkisiz Cortex-A76 PMU"]
  R --> LM["Kayıp ms raporu<br/>(LostCsv / PrintLost)"]
  B --> KV["Talep üzerine sayfalanan<br/>mmap KV önbelleği<br/>(FP32 / FP16 / Q8_0)"]
```

- **Modüller:**
  - `cpu_pool.{h,cpp}`: yeniden kullanılabilir işçi havuzu (`--threads N` / `ODANA_THREADS`, varsayılan donanım çekirdek
    sayısı). Kısa aktif bekleme (`spin`) + uyku geri çekilmesi ile bariyer gecikmesini düşük tutar.
  - `cpu_pmu.{h,cpp}`: Linux `perf_event_open(2)` (`SYS_perf_event_open`, `exclude_kernel=1`, `exclude_hv=1`) ile
    `sudo` gerektirmeden süreç içi donanım sayaçları (`cycles`, `instructions`, `stall_backend`, `l1d_cache_refill`,
    `ll_cache_miss_rd`, `dtlb_walk`). Yalnız `ODANA_CPU_PMU=1` iken açılır; diğer işletim sistemlerinde boş işlemdir.
  - `cpu_select.{h,cpp}`: Vulkan'daki `vk_select` tasarımının (bölüm 16.2) CPU karşılığı. Saf `constexpr`, `CpuOpKey`,
    `CpuVariant` sınıfı (`kFast`, `kGeneric`, `kFallback`), `Eligibility` + gerekçe, `static_assert` testleri ve
    anahtar başına bir kez `perf fallback:` günlüğü. Model adı içermez.
  - `cpu_roofline.cpp`: `VkBackend` ile **aynı CSV ve tablo şemasında** (bölüm 16.4) `RooflineCsv()`,
    `RoofTimeUs(bytes, flops)`, `LostCsv()`, `PrintLost()`, `PrintProfile()`: çok iş parçacıklı boyuta göre okuma eğrisi
    (64 KiB … 64 MiB, her tekrarda taze bölge, monoton eğri), FP32/FP16/`SDOT` hesap tavanları ve paralel bariyer maliyeti
    (`roof_barrier`).
  - `cpu_fast_backend.{h,cpp}`: `backend::Backend` uygulaması; `AllocateKv`, işlem başına süre/bayt/FLOP profili,
    isteğe bağlı ağırlık yeniden paketleme (`Q4_K`/`Q6_K` 4-satır şeritli düzen).
  - `cpu_attention.{h,cpp}`: bütün mimarilerin kullandığı önbellek bloklu dikkat (2026-12-24, RESEARCH 44). Promptta iş birimi
    (KV başı, 32 sorgu satırı); satırlar 64 konumluk K/V bloğunu L1'deyken paylaşır. 512 konumdan uzun tek token çözümünde
    iş parçacıkları konumları böler (bölme iş parçacığı sayısına bağlı, zamana değil: sonuç tekrarlanır). Kayan pencere,
    çift yönlü aralık ve yumuşak sınır aynı yoldan geçer. Mimariye özgü olan yalnız en içteki çekirdektir (nokta çarpımı,
    karışım, softmax).
  - `cpu_gemm_arm64.{h,cpp}`: karo GEMM. Ağırlık bloğu 128 tokenlik karo başına bir kez açılır, `SDOT` şerit indeksiyle
    çarpılır, iki 4-satır şeridi birlikte işlenir. Karo ve L2 bütçesi `cpu_select.h`'dedir (`kGemmTilePanels`,
    `kGemmL2Bytes`, `GemmChunkBlocks`). Q8_0 KV'nin tam sayılı dikkat çekirdekleri de buradadır.
  - `cpu_kernels_arm64.{h,cpp}` / `cpu_kernels_generic.{h,cpp}`: çalışma zamanında `getauxval(AT_HWCAP)` ile
    `ASIMDDP` (`SDOT`) ve `FPHP`/`ASIMDHP` (`FP16`) algılanır; ikili genel `aarch64` kalır, hızlı çekirdekler ayrı
    hedef bayrağıyla derlenir.
- **8 GB RAM'de maksimum bağlam ve düşük bellek izi:**
  1. **Talep üzerine sayfalanan KV önbelleği:** Linux'ta `AllocateKv` anonim `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` kullanır
     ve **baştan sıfırlamaz**. 64K–128K bağlam ayırmak ilk yazıma kadar ≈ 0 MB RSS ve ≈ 0 ms açılış maliyeti tutar.
     `TensorBytes` / `ReadBytesAt` / `UploadBytesAt` önek kontrol noktalarıyla tam uyumludur.
  2. **Sıkıştırılmış KV biçimleri (`FP16` ve `Q8_0`):** `--kv-q8` / `ODANA_KV_Q8=1` ile KV önbelleği `Q8_0`
     (32 değerde 34 bayt = **1,0625 B/değer**, FP32'den ~3,76× küçük) saklanır; çözümlemede Q anlık `Q8_0`'a
     nicemlenip `Q × K^T` doğrudan **`SDOT` (`vdotq_s32`)** ile hesaplanır. Varsayılan `--fast` KV biçimi `FP16`
     (2 B/değer); `Q8_0` ancak KL < 0,01 doğrulaması `docs/quality.md`'ye işlendikten sonra varsayılan adayı olur.
  3. **Belleğe duyarlı dinamik bağlam politikası (bölüm 16.6):** Sabit 4096 sınırı yerine `CpuFastBackend`, GGUF
     başlığındaki KV bayt/token değeri + `/proc/meminfo` `MemAvailable` − sabit güvenlik rezervi hesabından (model adı
     olmadan) `context_length`'e kadar en büyük sığan bağlamı seçer. `--ctx` / `ODANA_MAX_CONTEXT` her zaman önceliklidir.
  4. **Yeniden paketlemede `MADV_DONTNEED`:** `Q4_K`/`Q6_K` 4-satır şeritli kopya oluşturulduktan hemen sonra kaynak
     `mmap` sayfaları `madvise(MADV_DONTNEED)` ile bırakılır; böylece RSS ≈ **1× model boyutu** kalır (2× değil).
     Yeniden paketleme süresi ve bellek kazancı yükleme anında raporlanır (bölüm 16.10).
- **Hassasiyet ve seçim kuralı (bölüm 8):**
  - `--fast` yok → `CpuBackend` (tam FP32 referans, mevcut testlerle birebir aynı).
  - `--fast` var (Vulkan'sız) → `CpuFastBackend` (`Q8_K`/`Q8_0` aktivasyon + `SDOT` + `FP16`/`Q8_0` KV). Gerçek
    modellerde KL < 0,01 kapısı `docs/quality.md`'de tutulur.
  - Toplu iş sınırı `CpuFastBackend` için 512 (`pp512` tek geçişte 4×4 `SDOT` GEMM'e gider); referans `CpuBackend` 64
    kalır.

### 5.2 WebGL2 (yalnız tarayıcı)

WebGL2'de hesap gölgelendiricisi yok. Her işlem bir "çizim": her çıktı pikseli bir parça gölgelendiricide hesaplanır,
sonuç kayan noktalı bir dokuya yazılır (`EXT_color_buffer_float`).
- **Ağırlıklar:** `RGBA32UI` dokular; bir doku elemanı (texel) = 16 bayt = bir 4 bitlik blok (32 ağırlık). Ölçekler ayrı
  bir `R32F` dokuda. GGUF blokları yükleme sırasında bu düzene **kayıpsız yeniden paketlenir**: bit düzeni değişir,
  değerler değişmez. Bu düzen yalnız ölçüm çekirdeğinin Q4_0 benzeri bloğuna uyar.
- **K-quant düzenleri (gerçek modeller için zorunlu):** bir süper blok (256 değer) 16 baytlık texel'lere bölünür ve
  ölçekler ayrı dokuda açılmış float olarak tutulur:
  | Tür | Blok baytı | Nicem dokusu (`RGBA32UI`) | Ölçek dokusu |
  |---|---|---|---|
  | Q4_K | 144 | 8 texel (128 B `qs`) | `RG32F`: 8 alt blok için (d·sc, dmin·m) çiftleri |
  | Q5_K | 176 | 8 texel `qs` + 2 texel `qh` | `RG32F`, Q4_K gibi |
  | Q6_K | 210 | 8 texel `ql` + 4 texel `qh` | `R32F`: 16 alt blok için d·sc |
  | Q8_0 | 34 | 2 texel (32 B) | `R32F` |
  Ölçeklerin yüklemede açılması float32 çarpımını önceden yapar; değerler değişmez (aynı float32 işlemleri). Her düzen
  için CPU çekirdeğine karşı öz test (bölüm 10.2 gibi).
- **Matris-vektör:** çıktı satırı başına bir parça; x vektörü `RGBA32F` dokuda (4 float / texel). Sıcak döngüde bölme
  ve mod yok: doku genişliği 2'nin kuvveti, adres kaydırma ve maskeyle hesaplanır.
- **Matris-matris (prompt):** bir parça bir satırın 4 tokenini hesaplar (RGBA çıktı). Çoklu çizim hedefiyle
  (`drawBuffers`, en az 4 hedef) bir parça 16 token hesaplar; her ağırlık bloğu bir kez açılıp 16 kez kullanılır.
  Dokular `texStorage2D` ile değişmez ayrılır.
- **DeltaNet prompt işleme: parçalı delta kuralı zorunlu.** Token token yol 6k promptta 24 katman × 2 çizim × 6000 ≈
  288 bin çizim demektir; sürücü zaman aşımına (TDR) ve sayfanın donmasına yol açar. Bu yüzden ilk sürümden itibaren
  64 tokenlik parçalar WY/UT biçimiyle matris çarpımlarına çevrilir (`RESEARCH.md` bölüm 6, madde 2); token token yol yalnız
  çözümlemede (1 token) kullanılır. En riskli kısım bu (bölüm 12).
- **Okuma geri:** yalnız son logit vektörü CPU'ya okunur.

### 5.3 Vulkan (yerel GPU)

Yerel GPU'da (RX 6700 XT, RTX 4060, Pi 5 v3dv) kuramsal bant genişliği sınırına inmek için doğrudan **Vulkan 1.1+
Compute** arka ucu (`native/vulkan/`) kullanılır. Tek C++20 ikilisi hem Linux (`libvulkan.so.1`) hem çapraz derlenmiş
Windows (`vulkan-1.dll`) üzerinde çalışır; dinamik yükleme (`dlopen`/`LoadLibraryA`) sayesinde derleme veya çalışma
zamanında hiçbir satıcı SDK'sı (CUDA/ROCm/oneAPI) gerekmez.

```mermaid
flowchart LR
    G["core/models/qwen3"] --> B{{"Backend (backend.h)"}}
    B --> VK["native/vulkan: VkBackend<br/>tek komut tamponu (1 submit/token)"]
    VK --> MEM["ReBAR/SAM bellek seçici<br/>DEVICE_LOCAL|HOST_VISIBLE (>256 MiB)<br/>yoksa DEVICE_LOCAL + staging"]
    VK --> SPV["GLSL 4.50 → SPIR-V (glslang)<br/>subgroup Q4_K/Q6_K, fused QKV/GateUp,<br/>1-pass Flash-Attention, GPU Argmax"]
```

- **Dosyalar ve işlev tablosu (2026-12-08):** `VkBackend` bir sınıf, beş çeviri birimi:

  | Dosya | İçerik |
  |---|---|
  | `vk_backend.cpp` | RAII sahipleri, yükleyici, örnek/cihaz, bellek ve tamponlar, komut kaydı ve gönderim, tensörler (`Allocate`/`Upload`/`Read`/`Argmax`), profil damgaları |
  | `vk_pipelines.cpp` | SPIR-V'den boru hatları (`CreatePipelines`, `CreateMoeDecPipelines`), ISA/istatistik dökümü; `vk_shaders.h` yalnız burada |
  | `vk_ops.cpp` | Dil modeli işlemleri: `Linear`/`GateUp`/dikkat/MoE/Inkling/Qwen3.5 yinelemeli katmanlar ve girdi hazırlığı |
  | `vk_vision_ops.cpp` | Görüntü kodlayıcı işlemleri: `LayerNorm`, `AddBias`, `Gelu`, `EmbedBlend`, `Rope`, `FullAttention` |
  | `vk_roofline.cpp` | `RooflineCsv` tavan ölçümü (5.3.3) |

  Ortak itme sabiti yapıları ve sabitler `vk_internal.h` içinde (`odana::vulkan::internal`), yalnız bu dosyalar içerir.
  Vulkan işlev tablosu (`VkFns`, `vk_fns.h`) **her `VkBackend`'in üyesidir**. RAII sahipleri (`VkBufferAlloc`,
  `VkPipelineObj`) onu oluşturan tabloyu işaretçiyle tutar. Eskiden tek bir global tablo vardı ve ikinci `Init`
  (aynı süreçte `--mmproj` görüntü kodlayıcısı) ilk cihazın işlev işaretçilerinin üstüne yazıyordu. Aynı sürücüde
  adresler aynı olduğu için sorun görünmüyordu; farklı sürücülerde (ör. dGPU + Lavapipe) yanlış sürücüye
  çağrı giderdi. `tests/test_vk_two_backends.py` iki backend'in yaşam döngüsünü sınar.
- **ReBAR / SAM bellek yönetimi (`RESEARCH.md` bölüm 10):** `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` yığını
  > 256 MiB ise ağırlıklar ve küçük okuma/yazma tamponları ara staging tamponu olmadan doğrudan VRAM'e `memcpy` ile
  yüklenir. Kapalı sistemlerde (≤ 256 MiB veya Lavapipe) saf `DEVICE_LOCAL` + yeniden kullanılabilir staging tamponu
  kullanılır (Windows WDDM `ErrorOutOfDeviceMemory` tuzağından kaçınır).
- **Tek gönderimli komut tamponu:** Her `Backend` işlemi komutları açık bir `VkCommandBuffer`'a kaydeder; yalnız
  `Argmax` ve `Read` kuyruğu gönderip bekler (**token başına 1 `vkQueueSubmit`**).
- **İki ayrı hassasiyet modu (`exact` vs `--fast`):**
  - **`exact` (varsayılan, T2 determinizmi):** Tüm aktivasyonlar, KV önbelleği (`attention.comp`, `attention_split.comp`,
    `norm_rope.comp`), decode matvec (`4-wave32/WG` bariyersiz `linear_q4k`/`linear_q6k`/`gate_up_q4k`/`qkv_q4k`) ve
    döşemeli prefill GEMM (`mul_mm_q4k`/`mul_mm_q6k`, `BM=64, BN=64, BK=32`) tam **FP32** hassasiyetinde çalışır.
    CPU başvuru uygulamasıyla `1e-3` toleransı içinde birebir aynı açgözlü tokenleri üretir.
  - **`--fast` (`ODANA_VK_FAST=1`, yerel kodlama ajanı profili):** Paketli FP16 KV önbelleği (`qk_norm_rope_kv16.comp`,
    `attention_f16.comp`, `attention_split_f16.comp`), donanım DP4A (`VK_KHR_shader_integer_dot_product` + `Q8_1`
    aktivasyon + birleşik `rms_norm_q8_1.comp`) ve 2× hızlı FP16 döşemeli GEMM (`VK_KHR_shader_float16_int8`:
    `mul_mm_q4k_f16.comp`, `mul_mm_q6k_f16.comp`) etkinleşir. Yaklaşık hesaptır; varsayılan yapılmadan önce bölüm 8'deki
    BF16 referansına göre KL ıraksaması ölçütüyle doğrulanır.
- **Arka uca özgü yığın boyutu (`engine.h`):** `kMaxBatchCpu = 64` (CPU ve WebGL2 bellek bütçesi değişmez);
  `kMaxBatchVulkan = 512` (Vulkan döşemeli GEMM tek geçişte 512 prompt tokeni işler; ~26 MB ek VRAM).
- **Tanımlayıcı kümesi önbelleği ve paralel `argmax`:** Sabit boyutlu (`4096` girişli, yığın ayırmasız) açık adreslemeli
  önbellek tokenler arası `vkAllocateDescriptorSets`/`vkUpdateDescriptorSets` çağrılarını sıfırlar; `argmax.comp`
  en çok 256 çalışma grubuyla paralel tarar (`141 → 5,3 µs`).
- **Doğrulama ve ölçülen hız (2026-12-05):** `tests/test_vulkan_inference.py` Linux'ta **Lavapipe** (`ODANA_VK_DEVICE=cpu`)
  üzerinde GPU'suz koşar (5/5 yeşil): varsayılan `exact` modda adım adım çözümleme, döşeme katı olmayan 67 tokenlik
  prompt, 320+ konumlu 27-parçalı Flash-Decoding ve `kMaxBatchVulkan` (512) sınırını aşan 520 tokenlik çok parçalı
  prompt `GPU_TOLERANCE = 1e-3` ile CPU'ya eşleşir; `--fast` modu ayrıca sınanır. Gerçek **RX 6700 XT** üzerinde
  `llama-bench.exe` (`b12628`, `-fa 1`) ile başa baş ölçüm (`Qwen3-1.7B-Q4_K_M.gguf`, `r = 5`, `RESEARCH.md` 11.2):
  - `exact` (FP32): yükleme **0,77 s**, `pp512 @ d0` **2041,8 t/s**, `tg128 @ d0` **206,0 t/s** (p50: 4,86 ms),
    `pp512 @ d1024` **1440,6 t/s**, `tg128 @ d1024` **178,6 t/s**.
  - `--fast` (FP16/DP4A): yükleme **0,76 s**, `pp512 @ d0` **2613,3 t/s** (`llama-bench` 2767,2), `tg128 @ d0`
    **229,9 t/s** (p50: 4,36 ms; `llama-bench` 234,4), `pp512 @ d1024` **1740,2 t/s** (`llama-bench -fa 1` 753,1),
    `tg128 @ d1024` **198,0 t/s** (`llama-bench` 217,1).
  - **Düzeltme (`RESEARCH.md` 11.3):** llama.cpp bu GPU'da prompt işlemede `-fa 0` ile çok daha hızlı (`pp512 @ d0`
    3509, `pp512 @ d1024` 2715 ± 888 t/s). En iyi ayarına göre prompt işlemede `--fast` %64-74, `exact` %53-58;
    decode'da `--fast` %91-96. "2,31× hızlı" sonucu geçersiz.

### 5.3.1 Ölçüm altyapısı ve iyileştirme planı (2026-12-05)

Durum (RESEARCH 11.3): llama.cpp'nin en iyi ayarına göre decode'da `--fast` %91-96, prompt işlemede %64-74. Kaba
hesap: `pp512` ≈ 1,76 TFLOP; llama.cpp ~12 TFLOPS (`-fa 0`), biz `exact` ~7, `--fast` ~9 TFLOPS → prompt **hesap**
sınırlı, açık GEMM verimliliğinde. Decode ~230 GB/s (384'ün %60'ı; `lm_head` 347, `gate_up` ~290 GB/s) → açık matvec
verimliliğinde. Uzun bağlamda prompt −%29 (dikkatin ek işi ana işin ~%10'u) → dikkatin prompt yolu verimsiz.

**Kural: önce ölçüm, sonra optimizasyon.** Sıra:

```mermaid
flowchart TD
    P["1. Çekirdek profili<br/>(ad, şekil, FLOP, bayt → TFLOPS, GB/s)"] --> R["2. Tavanlar<br/>(okuma GB/s, FP32/FP16/int8 tepe)"]
    R --> L["3. llama.cpp aynı şekillerde<br/>(test-backend-ops perf, llama-bench taraması)"]
    L --> G["4. Prompt GEMM"] --> A["5. Dikkat prompt yolu"] --> D["6. Decode matvec"]
```

1. **Çekirdek profili:** her dispatch bir kayıt: çekirdek adı, şekil (satır × sütun × n), kuramsal FLOP ve okunan
   bayt. GPU zaman damgalarıyla süre; rapor (ad, şekil) başına toplanır, TFLOPS ve GB/s hesaplanır. C API'den CSV
   (`odana_profile_report`) → Lavapipe'ta test edilir: bir `Forward(n)` için raporlanan matris FLOP toplamı,
   kullanılan ağırlıkların `2·n·Σ(satır·sütun)` değerine (lm_head yalnız son token) **tam** eşit olmalı. `odana --bench
   --profile` her bench testinin profilini basar.
2. **Tavanlar (roofline):** Vulkan mikro testleri: salt okuma bant genişliği; FP32/FP16 FMA ve int8 dot tepe değeri.
   Hedefler kuramsal değil ölçülen tavana göre konur.
3. **Rakip, aynı şekillerde:** llama.cpp `test-backend-ops perf -o MUL_MAT` bizim şekillerimizde (n = 1 ve 512);
   `llama-bench` taraması (`-fa 0/1`, `-ub 128..1024`, gürültülü testlerde `-r 10`). Kodlama ajanı boyutları
   (`pp2048/4096`, `d4096+`) için önce `kMaxContext` büyütülür.
4. **İyileştirme sırası** (ölçümle değişebilir): prompt GEMM (şekil başına TFLOPS'u llama.cpp'ye çıkarmak) → dikkatin
   prompt yolu → decode matvec (`gate_up`/`linear_q4k` → `lm_head` düzeyi).
5. **`--fast` doğruluk ölçütü:** gerçek metinde `exact`'e (ve BF16'ya) karşı KL < 0,01 ölçen araç
   (hassasiyet kuralı, bölüm 8); `--fast` varsayılan olmadan önce.

**Durum (2026-12-05):** Adım 1 yapıldı: `VkBackend` her dispatch'i (çekirdek, tür, satır, sütun, n, FLOP, bayt)
olarak damgalar; `odana_profile_enable/report` (CSV), `odana --bench --profile`. Test:
`test_vulkan_profile_reports_every_kernel_with_its_work` (matris FLOP toplamı şekillerden tam hesaplanır). İlk profil
(RESEARCH 11.4) iyileştirme sırasını şöyle netleştirdi:
0. **Ölçüm araçları:** çekirdek profili (`--profile`) ve sürücü istatistikleri (`ODANA_VK_PIPELINE_STATS=1`: VGPR,
   SGPR, LDS, scratch; RESEARCH 11.6). Her çekirdek değişikliği ikisiyle ölçülür.
1. **Prompt GEMM çekirdeği:** llama.cpp aynı şekillerde 9-13 TFLOPS (Q4_K), biz 2-6 (RESEARCH 11.5). Üç küçük yama
   (vec4 LDS, dolgu, yazmaç önyüklemesi) yavaşlattı (11.6); yeni döşeme tasarımı gerekli. Birleştirme
   yapmayan llama.cpp 1024 satırda bile 9,4 alıyor, yani asıl iş çekirdeğin kendisi: döşeme boyutu, paylaşılan bellek
   yerleşimi, küçük m'de GPU'yu dolduran döşeme seçimi. q+k+v / gate+up birleştirmesi ikincil.
2. **Prompt dikkati:** d0'da llama.cpp ~10,5 ms, biz 24 ms; d1024'te bizde sürenin %28'i. Sorgu bloğu başına K/V
   döşemesi paylaşan çekirdek.
3. **Decode:** çekirdek toplamı llama.cpp'ye eşit (RESEARCH 11.5). Açıklar: Q6_K matvec (v 2,4×, down %28 yavaş) ve
   duvar süresi; her dispatch sonrası tam bariyer yerine yalnız gerçek bağımlılıklarda bariyer (hipotez, ölçülecek).

Kıyas çerçevesi: llama.cpp içeride FP16 ve nicemlenmiş etkinleştirme kullanır; elmayla elma kıyas `--fast` ↔
llama.cpp'dir. **Hedef donanım tavanıdır, llama.cpp değil** (sahibi, 2026-12-05): her çekirdek ölçülen tavanın
(int8/FP16 tepe, bant genişliği; adım 2) yüzdesi olarak raporlanır, llama.cpp ikinci sütundur. llama.cpp'yi geçmek
alt sınırdır, bitiş çizgisi değil. `exact` daha katı moddur.

### 5.3.2 `--fast` prompt GEMM'i: int8 MMQ (`mul_mmq_q4k`, `mul_mmq_q6k`, `mul_mmq_q8_0`) (2026-12-05)

llama.cpp coopmat'sız RDNA2'de prompt GEMM'ini FP16 ile değil, aktivasyonu Q8_1'e nicemleyip int8 nokta çarpımıyla
yapıyor (RESEARCH 11.7). `--fast` decode'da Q8_1 + DP4A'yı zaten kullandığından, prompt GEMM'i de aynı yola alınır.

- **Yönlendirme:** `n ≥ 4`, `has_int_dot_` (yalnız `--fast`) ve `cols % 256 == 0` (Q8_0 için `cols % 128 == 0`) ise `DispatchMulMm` →
  `mul_mmq_*`. Öncelik: MMQ > FP16 `mul_mm_*_f16` > FP32 `mul_mm_*`. Girdi `PrepareInputQ8` / `QuantizeInputQ8`
  ile üretilen Q8_1 tampondur (blok başına 9 uint: `half2(d, d·Σq)` + 8 × int8x4; token `t` için blok
  `t·(cols/32) + kb`). Q8_0 yalnız prompt GEMM'inde (`n ≥ 4`) Q8_1 okur; decode matvec'i FP32 girdiyle kalır.
- **Matematik (32'lik blok `kb`, satır `r`, token `t`):**
  - Q4_K: `w = d·sc·q − dmin·m` (q ∈ 0..15) → `Σ w·x = (d·sc)·d_x·Σ(q·q_x) − (dmin·m)·(d_x·Σq_x)`; ikinci terim
    Q8_1'in hazır `d·Σq` alanından gelir. Biriktirme int32 (`dotPacked4x8EXT`), ölçekleme FP32.
  - Q6_K: `w = d·sc_j·(q − 32)` (16'lık alt blok `j`) → blok başına iki alt toplam: `d_x·d·(sc_0·Σ_0 + sc_1·Σ_1)`;
    `q − 32` işaretli int8 olarak paylaşılan belleğe yazılır.
  - Q8_0 (`mul_mmq_q8_0`, Inkling dikkat projeksiyonları): 34 baytlık bloklar 2 bayt hizalı yüklenir (`LoadHalf` +
    `LoadWords8`); blok başına tek `d` ölçeği (`shAsc`) ve iki 16'lık alt toplam `dx·d·(q0 + q1)`.
- **Döşeme (ölçümle seçildi, RESEARCH 11.8):** iş grubu 128 iş parçacığı (wave32 istenir,
  `VK_EXT_subgroup_size_control`), `BM = 128` satır × `BN = 32` token, bariyer başına 4 blok (128 k). İş parçacığı
  başına 4 satır (32 aralıklı: paylaşılan bellek okumaları çakışmaz) × 8 token = 32 FP32 biriktirici; Q4_K'de
  107 VGPR, taşma yok. İş grupları token karosu en hızlı değişecek sırada dağıtılır (komşular aynı ağırlık karosunu
  önbellekte paylaşır). Paylaşılan bellek: A `4 × 128` blok (Q4_K: paketli q + `(d·sc, dmin·m)`; Q6_K: işaretli
  q + iki ölçek). B (aktivasyon): Q6_K'da `32 × 4` Q8_1 bloğu olduğu gibi kopyalanır; Q4_K ve Q5_K'da LDS'e hiç
kopyalanmaz: bir wave32'nin 32 iş parçacığı aynı 8 token'ı okur, her B kelimesi dalga içinde yayın olur ve doğrudan
global bellekten (L0) okunur (2026-12-06, pp512 1695 → 1782, RESEARCH 11.12). Q6_K'da aynı değişiklik nötr: çekirdek
zaten 228 VGPR'da, B yükleri taşmaya (672 B scratch) yol açtı; taşma giderilince de kazanç yok. Daha büyük iş parçacığı döşemeleri (4×16, 4×32,
  8×8, 8×4) 170-230 VGPR'a çıkıp taştı ve yarı hızda kaldı.
- **Sınırlar:** satır ve token kenarları sıfırla doldurulur; `Output::kAdd` artık bağlantısını korur.
- **Test (önce):** `test_vulkan_fast_prompt_gemm_uses_mmq_and_matches_decode[67/200]` — Lavapipe'ta `--fast`: profil
  `mul_mmq_q4k` ve `mul_mmq_q6k` içerir; son token logitleri, aynı tokenları tek tek işleyen decode yolunun (aynı Q8_1
  nicemlemesi + DP4A matvec) logitlerine `MMQ_TOLERANCE = 2e-2` içinde eşit (ölçülen ≤ 9e-3; dikkat yollarındaki
  küçük farklar int8 yuvarlamasını çevirebilir; karo/indeks hatası 1e-1 düzeyinde iz bırakır). `tests/test_vk_q8_0_mmq.py`
  `mul_mmq_q8_0`'ı `3072×2304` ve `300×2304` (70 token, `--fast` + `exact`) üzerinde sınar (`PackHalf2x16` SPIR-V'de
  RTZ veya RTE olabildiğinden her iki FP16 ölçek yuvarlamasına karşı ≤ 4,4e-7). FP16 çekirdekleri
  artık yalnız DP4A'sız cihazlarda çalışır; testleri `ODANA_VK_NO_INT_DOT=1` ile onları zorlar.
- **Ayarlar (ayar/deney için):** `ODANA_VK_MMQ_SUBGROUP` (0 = sürücü seçer; varsayılan 32), `ODANA_VK_NO_INT_DOT=1`.
- **Ölçüm:** `odana --bench --profile --fast` ile şekil başına TFLOPS ve `ODANA_VK_PIPELINE_STATS=1` ile VGPR/LDS.
  Sonuç (RESEARCH 11.8): pp512 3752 t/s, llama.cpp 3512 (+%7); 2048 satırlık şekillerde 13 TOPS (llama.cpp düzeyi).
  Kalan açıklar: `gate_up` 6144×2048 10,4 TOPS, 1024 satırlık k/v 3-4 TOPS (az iş grubu), Q6_K 7,8; uzun bağlamda
  prompt dikkati (pp512 @ d1024: biz 2180, llama.cpp 3107).

### 5.3.3 Tavan ölçümü (roofline): `odana_vk --roofline` (2026-12-05)

Hedefler llama.cpp'ye değil, bu GPU'nun **ölçülen** tavanına göre konur (5.3.1). Dört mikro çekirdek, her biri tek bir
kaynağı doyurur; süre profil altyapısının zaman damgalarıyla ölçülür (5 tekrar, en kısası alınır, önce bir ısınma):

| Çekirdek | Ölçtüğü | İş birimi | Sağlama |
|---|---|---|---|
| `roof_read` | VRAM okuma bant genişliği (Infinity Cache'i aşan tampon, GPU'da 512 MB) | bayt | tampon 1,0 ile dolu: kısmi toplamların toplamı = eleman sayısı |
| `roof_fp32` | FP32 FMA tepe | 2 FLOP / FMA | `x = fma(x, a, b)`, `a = 1, b = 0` push constant'tan (derleyici katlayamaz); sonuç başlangıç değerleri |
| `roof_fp16` | paketli FP16 FMA tepe (`f16vec2`, yalnız FP16 varsa) | 4 FLOP / `v_pk_fma` | aynı |
| `roof_mix` | FP16 çarpım + FP32 toplam (`fma(w.y, v.y, fma(w.x, v.x, acc))` → `v_dot2_f32_f16`; FP16 dikkatin iç işlemi) | 4 FLOP / dot2 | aynı |
| `roof_int8` | DP4A tepe (`dotPacked4x8AccSatEXT(acc, b, acc)`, yalnız DP4A varsa) | 8 işlem / dot4 | `b = 0` → acc değişmez; bağımlılık acc üzerinden olduğundan döngüden çıkarılamaz |

- Hesap çekirdekleri iş parçacığı başına 8 bağımsız biriktirici taşır (gecikmeyi örter) ve sonucu `out[gid]`'e yazar
  (ölü kod elenmesin; yazma işi ihmal edilir). Host her değeri beklenenle karşılaştırır → `ok`. Zincirler `b·gid`
  (= 0) ile iş parçacığına bağlanır: tek tip zincirlerde AMD derleyicisi her FMA'ya `readfirstlane` + `mov` ekleyip
  hızı 1/3'e düşürdü (RESEARCH 11.9). İşlenenler (`a`, `b`) de iş parçacığına bağlanır: iki skaler (SGPR) işlenenli
  FMA ~%75 hızda kaldı. Her mikro çekirdeğin döngüsü ISA dökümüyle doğrulandı (aşağıda).
- Boyutlar cihaza göre: GPU'da hesap 4096 iş grubu × 256 iş parçacığı × 32768 tur, okuma 512 MB; CPU cihazında
  (Lavapipe, testler) küçük boyutlar.
- **ISA dökümü:** `ODANA_VK_PIPELINE_STATS=1 ODANA_VK_PIPELINE_ISA=<pipeline adı>` sürücünün ürettiği makine kodunu
  (AMD'de GFX10 assembly) stderr'e basar (`VK_KHR_pipeline_executable_properties`, iç gösterimler). Çekirdek ayarında
  komut karışımı (ör. `v_dot4_i32_i8`'in biriktirici işleneni) buradan okunur.
- **Arayüz:** `VkBackend::RooflineCsv()` (`vk_roofline.cpp`), `Engine::RooflineCsv()`,
  C API `odana_roofline_report(out, cap)`, CLI `odana_vk MODEL x --vulkan --fast --roofline`. CSV:
  `kernel,unit,work,us,rate,ok` (`rate = work / us / 1e3`: GB/s veya G-işlem/s).
- **Test (önce):** `test_vulkan_roofline_reports_checked_ceilings` — Lavapipe'ta `--fast` + `ODANA_VK_FORCE_FP16=1`:
  beş satır, hepsi `ok = 1`, `work, us > 0`, `rate = work / us / 1e3`.
- **Kullanım:** her çekirdek profili bu tavanların yüzdesiyle okunur (GEMM → `roof_int8`, decode → `roof_read`,
  FP16 dikkat → `roof_mix`).

### 5.3.4 Uzun bağlam ve `--fast` prompt dikkati: FlashAttention (`attention_fa_f16`) (2026-12-05)

**Durum:** `kMaxContext = 2048` (kodlama ajanı için yetersiz). Prompt dikkati (`attention_f16`) her (kafa, token) için
bir dalga açıp anahtarları tek tek dolaşıyor, her anahtarda bir alt grup indirgemesi yapıyor: `v_dot2_f32_f16`
tavanının (25,6 TFLOPS, RESEARCH 11.9) %6'sı. Hedef: tavanın en az %80'i (~20 TFLOPS).

**Uzun bağlam ve kodlama hedefleri (32K / 64K / 128K, 2026-12-06 revizyonu):**
- Arka uç varsayılanları: CPU `4096` (FP32 KV, ~0,9 GB), Vulkan `exact` `16384` (FP32 KV), Vulkan `--fast` **`65536`**
  (FP16 KV). Hepsi modelin `context_length`'i ile sınırlanır; `--ctx` / `ODANA_MAX_CONTEXT` üzerine yazar.
- Kodlama ajanı bağlam basamakları (FP16 KV):
  - **32K (`32768`) — 8 GB GPU basamağı** (RTX 4060): Qwen3.5-4B (~2,6 + 1,0 = ~3,6 GB) ve Qwen3.5-9B (~5,3 + 1,0 = ~6,3 GB) sığar.
  - **64K (`65536`) — 12 GB GPU varsayılanı** (`kMaxContextVulkanFast`, RX 6700 XT): Qwen3.5-9B (5,3 + 2,1 = 7,4 GB;
    64K'da decode 42,6 t/s) ve Inkling-2-Mini (7,9 + 2,1 = 10,0 GB; 8 global yuva × 32 KB/token) rahat sığar.
  - **128K (`131072`, `--ctx 131072`) — büyük depo kodlama basamağı:** Qwen3.5-4B (~2,6 + 4,0 = ~6,6 GB) ve Qwen3.5-9B
    (~5,3 + 4,3 = ~9,6 GB FP16 KV; **`~8,5 GB` Q8_0 KV**) 12 GB'a sığar. Inkling-2-Mini FP16 KV ile 7,9 + 4,3 = 12,2 GB
    olduğu için varsayılan `65536` korunur; **`--kv-q8` (`ODANA_KV_Q8=1`) ile 128K (~2,56 GB KV → ~11,1 GB toplam)** 12 GB RX 6700 XT'de doğrulanmıştır.
- `odana_vk --bench` için `--depth N` (varsayılan 1024): `pp512 @ dN`, `tg128 @ dN`; kodlama ajanı eğrileri için hedef
  ölçüm derinlikleri `1024`, `8192`, `32768`, `65536` ve `131072`.
- **Q8_0 KV önbelleği (`KvFormat::kQ8`, `--kv-q8`):** `cols % 128 == 0` için 128 boyutluk her blok **9 `uvec4` (144 B =
  1,125 B/öğe)**: `uvec4[0]` 4 alt-blok FP32 ölçeği, `uvec4[1..8]` 32 adet `packSnorm4x8` 8-bit kelime içerir; `cli`,
  `odana_server` ve `kernel_check` üzerinde `--kv-q8` ile etkinleşir (`StateBytes`/`SaveState`/`RestoreState` aynı tampon
  boyutunu doğrudan taşır).
- **TurboQuant 4-bit KV önbelleği (`KvFormat::kTurbo4`, `--kv-turbo` / `ODANA_KV_TURBO=1`):** `cols % 128 == 0` için 128
  boyutluk her blok **17 `uint` (68 B = 0,53125 B/öğe = 4,25 bit/öğe; Q8_0'ın 2,12× küçüğü)**: `uint[0]` FP32 RMS
  ölçeği ($\sigma$), `uint[1..16]` ise rastgele işaretli 128'lik Walsh-Hadamard dönüşümü (`kv_turbo.glsl`) sonrası her
  kelimede 8 × 4-bit $\mathcal{N}(0,1)$ Lloyd-Max kuantize indeks tutar. Katman-duyarlı karma hassasiyet: `ODANA_KV_TURBO=1`
  (ve `--kv-turbo`) ile kısa kayan pencereli katmanlar (`rows <= 2048`) hız ve küçük ayak izi için `kQ8`'de kalır, küresel
  tam-dikkat katmanları (`rows > 2048`) `kTurbo4` alır (`ODANA_KV_TURBO=all` tümünü zorlar). Önceki `Q` da aynı dikey
  dönüşümle döndürüldüğünden iç çarpım korunur; hızlı yol `attention_fa_turbo` / `rel_attention_fa_turbo` (FlashAttention-2)
  ve `attention_dec_turbo` / `rel_attention_dec_turbo` (Split-KV decode) çekirdekleri çıktı `O`'yu yazdıktan sonra tek bir
  yerinde `turbo_unrotate.comp` ters-WHT geçişiyle uzayı geri çevirir. RX 6700 XT (12 GB) doğrulaması: `Inkling-2-Mini-UD-Q2_K_XL`
  `131072` bağlamda taşmasız `device_mb = 1402,8 MB` (`kv_row_bytes = 8704`), kısa decode **68,0 t/s**, 73,5K
  Needle-in-a-Haystack **480,7 t/s prefill / 50,7 t/s decode**; `Qwen3.5-9B-Q4_K_M` `262144` bağlamda `device_mb = 2407,4 MB`,
  kısa **61,1 t/s**, 32K prefill **763,0 t/s / 52,7 t/s decode**.

**FlashAttention-2 (yalnız `--fast`, FP16 KV, `head_dim = 128`; diğer durumlar eski çekirdeğe gider):**

```mermaid
flowchart LR
    Q["Q karosu: R = 64 satır<br/>(Bq token × grup kafası)<br/>FP16, ölçek·log2e katlı, LDS"] --> S
    K["K karosu: 32 anahtar<br/>LDS"] --> S["S = Q·Kᵀ<br/>v_dot2_f32_f16<br/>iş parçacığı 4×4"]
    S --> M["çevrimiçi softmax<br/>satır max/toplam: 8 şeritlik küme"]
    M --> P["P (FP16, anahtar çiftleri)<br/>LDS"]
    V["Vᵀ karosu: boyut × anahtar çifti<br/>LDS"] --> O
    P --> O["O = α·O + P·V<br/>v_dot2_f32_f16<br/>iş parçacığı 4 satır × 16 boyut, FP32"]
```

- **İş grubu:** 128 iş parçacığı (wave32 istenir), bir KV kafası ve `Bq = 32 / group` sorgu token'ı: GQA'da aynı KV
  kafasını paylaşan `group` sorgu kafası aynı K/V karosunu kullanır (`R = 32` satır, ölçümle seçildi: 64 satır 218
  VGPR + 41 KB LDS ile CU başına tek iş grubuna düştü; satır `r` → token `r / group`,
  kafa `kvh·group + r % group`). Anahtar karosu `Bk = 32`. Nedensel maske: anahtar konumu > sorgu konumu → p = 0;
  karonun son sorgusundan sonraki anahtar karoları hiç işlenmez.
- **Paylaşılan bellek:** Q 32 × 64 kelime (çekirdek boyunca), K 32 × 64, Vᵀ 128 × 16 (anahtar çiftleri yan yana:
  P·V'de `v_dot2` iki anahtarı birden toplar), P 32 × 16; satırlar bank çakışmasın diye 4 kelime dolgulu: 30 KB.
- **S:** iş parçacığı `tid / 8` → 2 satır, `tid % 8` → 4 anahtar; 64 boyut çifti üzerinde 16 skor ×
  `v_dot2_f32_f16` (FP32 toplam). Q önceden `scale · log2(e)` ile çarpılır, softmax `exp2` kullanır.
- **Softmax:** satır max ve toplamı satırı paylaşan 8 ardışık şerit arasında `subgroupClustered{Max,Add}(·, 8)`;
  `m`, `l` ve `α = exp2(m_eski − m_yeni)` her iş parçacığında kendi 4 satırı için tutulur.
- **O:** aynı 2 satır × 16 boyut (`tid % 8` → boyut grubu) = 32 FP32 biriktirici; her anahtar karosunda `O *= α`, sonra
  16 anahtar çifti üzerinde `v_dot2_f32_f16`. Sonunda `O / l` FP32 olarak yazılır.
- **Sayılar:** anahtar karosu başına iş parçacığı başına 512 (S) + 512 (O) dot2, ~8 `exp2`; paylaşılan bellek
  okuması dot2 başına ≤ 0,5 kelime. İlk sürüm doğruluk içindir; sonra profil + ISA ile çift tamponlama, karo
  boyutları ve doluluk ayarlanır (%80 çıtası).
- **Testler (önce):**
  - `test_vulkan_long_context_matches_cpu` — `exact`, küçük model, 3000 konum (eski 2048 sınırının üstü): prompt
    parçalar hâlinde + 8 decode adımı; logitler CPU'ya `1e-3` içinde (hassasiyet kuralı), açgözlü tokenlar aynı.
  - `test_vulkan_flash_attention_matches_serial_kernel` — Lavapipe `--fast`, 70 token sonra 150 token (karo kenarları,
    `first_position > 0`, GQA grup 2): profil `attention_fa_f16` içerir; logitler `ODANA_VK_ATTN=serial` (eski çekirdek)
    koşusuna `FA_TOLERANCE = 5e-3` içinde eşit. Dikkati yalıtmak için DP4A kapalı (`ODANA_VK_NO_INT_DOT=1`, akış
    sonrası Q8_1 yuvarlaması küçük farkları int8 adımlarına büyütüyordu: 3,5e-2) ve FP16-güvenli küçük model;
    ölçülen fark ≤ 2e-3 (Q ve P'nin FP16 yuvarlaması). Lavapipe'ta FP16 matematiği `ODANA_VK_FORCE_FP16=1` ister.
- **Durum (RESEARCH 11.10):** 32 satır + vektör K/V yüklemesiyle çekirdek d0'da 6,4, d1024'te 7,0 TFLOPS (tavanın
  %25-27'si); `pp512` 4510, `pp512 @ d1024` 3933 t/s. Döngüde komutların ~%60'ı dot2, kalan kayıp LDS gecikme
  beklemeleri (WGP başına 4 iş grubu). Sıradaki: K/V'yi yazmaçta önyükleme (çift tampon), LDS'yi küçültme, d0 için
  sorgu karolarını KV boyunca bölme (%80 çıtası).

### 5.3.5 Uzun bağlamda decode dikkati: `attention_dec_f16` (2026-12-05)

**Ölçüm (RESEARCH 11.11):** `tg128 @ d16384` 74 t/s, llama.cpp 107 (−%31); dikkat adım süresinin %69'u, 205 GB/s
(okuma tavanının %54'ü). Token başına okunan: KV `28 × 2 × konum × 2 KB` + ağırlıklar 1,03 GB → d16384'te ~2,9 GB,
tavan ~131 t/s, %80 çıtası ~105 t/s. Eski çekirdek (`attention_split_f16`) her **sorgu** kafası için bir dalga açıyor
(GQA'da aynı K/V'yi `group` kez okuyor), anahtarları tek tek dolaşıyor ve her anahtarda alt grup indirgemesi yapıyor.

**Yeni çekirdek (yalnız `--fast`, FP16, `n = 1`, `head_dim = 128`, `group ≤ 4`):**
- **İş grubu:** 128 iş parçacığı, bir KV kafası × bir anahtar dilimi (bölme `s`). KV kafasının `group` sorgu kafası
  birlikte işlenir: K ve V her konum için **bir kez** okunur.
- **Geçiş 1 (skorlar):** dört şerit bir anahtar (şerit başına 32 boyut = 4 × `uvec4`), yinelemede 32 anahtar. Q
  (`scale · log2 e` katlı, FP16) yazmaçta: `group × 16` kelime. Kısmi `v_dot2_f32_f16` toplamları 4 şeritlik küme
  indirgemesiyle tamamlanır; skorlar LDS'ye (`group × dilim` float).
- **Softmax:** dilim üzerinde kafa başına max ve toplam (iş grubu indirgemesi); `p = exp2(s − m)` LDS'ye.
- **Geçiş 2 (P·V):** 16 şerit bir V satırını okur (şerit başına `uvec4` = 8 boyut, satır başına birleşik 256 B), turda 8
  satır, iki tur önden yüklenir; 8 satır yuvasının toplamı LDS'de (artık boş olan skor tamponunda) birleşir. Geçiş 1
  de iki anahtar turunu önden yükler. İlk sürüm (şerit başına 4 bayt, önden yüklemesiz) eski çekirdekten yavaştı
  (192 GB/s): bant genişliği sınırlı çekirdekte uçuştaki bellek isteği sayısı belirleyici.
- **Çıktı:** eski biçimde kısmi sonuç `(Σp·v, m, l)` bölme başına; `attention_reduce` birleştirir.
- **`attention_reduce` iki geçiş:** önce her iş parçacığı `tid, tid + 32, …` bölmelerinin `(m, l)`'sini aynı anda okur,
  iş grubu `M = max m` alır; sonra ağırlıklar `w = 2^(m − M)` paylaşımlı bellekten okunur ve `Σp·v` yükleri 8 bölmelik
  gruplar hâlinde birbirini beklemeden uçar. Eski çevrimiçi döngü bölme başına iki bağımlı bellek turu bekliyordu
  (RESEARCH 21: 16 bölmede çağrı başına 6,7 → 2,6 µs; Inkling decode 53,54 → 54,29 tok/s). Subgroup işlemi yok:
  Lavapipe'ın subgroup'ları 32'den dar.
- **Bölme sayısı:** GPU'yu doldurmak için `kv_heads × bölme ≈ 320` iş grubu, dilim ≥ 64 anahtar, dilim ≤ 1024 (LDS):
  `bölme = max(⌈konum / 1024⌉, min(⌈konum / 64⌉, ⌈320 / kv_heads⌉))`.
- **Durum (RESEARCH 11.11):** d16384'te 347 GB/s (okuma tavanının **%91**'i), d8192'de 335 (%88), d1024'te 216 (%57:
  kısa dilimler). `tg128 @ d16384` 74 → 100, `@ d8192` 111 → 137 t/s (llama.cpp 107 / 140). Kalan açık dikkat dışında:
  matvec'ler ve küçük çekirdekler (decode adımının ~%44'ü).
- **Test (önce):** `test_vulkan_long_decode_matches_serial_kernel` — Lavapipe `--fast` (FP16 zorlanmış, DP4A kapalı,
  FP16-güvenli model): 300 token prompt + 5 decode adımı (birden çok dilim, 32'nin katı olmayan dilim sınırları);
  profil `attention_dec_f16` içerir; her adımın logitleri `ODANA_VK_ATTN=serial` koşusuna `FA_TOLERANCE` içinde eşit.

### 5.3.6 Qwen3.5 Vulkan'da: önce `exact` (2026-12-06)

Hedef: bölüm 4.6'daki `Feature::kRecurrent` işlemlerini Vulkan'da önce **`exact` (FP32) yolda** doğru çalıştırmak,
sonra `--fast`'a açmak (bölüm sonunda).

| İşlem / tür | Gölgelendirici | Düzen |
|---|---|---|
| Q5_K matvec | `linear_q5k.comp` | `linear_q4k` ile aynı: iş grubu 4 satır, satır başına bir wave32; 5. bit `qh`'den; n < 4 |
| Q8_0 matvec | `linear_q8_0.comp` | 34 baytlık bloklar 4 bayta hizalı değil: baytlar kelimeden kaydırılarak okunur (yalnız 32 satırlık α/β) |
| `HeadNormRope` | `head_norm_rope.comp` | `norm_rope` + giriş adımı/ofseti + `rope_dims`; (baş, token) başına bir wave32; yerinde değil |
| `SigmoidGate` | `sigmoid_gate.comp` | eleman başına bir iş parçacığı |
| `CausalConvSilu` | `causal_conv_silu.comp` | kanal başına bir iş parçacığı, tokenler sırayla; durum aynı iş parçacığında güncellenir (yarış yok) |
| `GatedDeltaNet` | `gated_delta_net.comp` | İş grubu = (V başı, 32 sütun), 32 × 4 iş parçacığı: iş parçacığı (x, y), `S`'nin `j` sütununun 32 anahtar satırını (dilim `y`) bütün tokenler boyunca **yazmaçta** tutar; durum çağrı başına bir kez okunur/yazılır (`i·v_dim + j`: komşu iş parçacıkları komşu adresler). q/k L2 normları toplamların dışına alınır; dilim toplamları (normlar, `Sᵀk`, `Sᵀq`) LDS'de birleşir, token başına 3 bariyer. Tokenler sırayla (RESEARCH 11.12: decode 259 µs, okuma+yazma tavanında) |
| Q5_K GEMM | `mul_mm_q5k.comp` | `mul_mm_q4k`'nın FP32 döşemesi (64 × 64, BK 32) + `qh` biti; n ≥ 4 |
| `GatedRmsNorm` | `gated_rms_norm.comp` | (baş, token) başına bir wave32, yerinde |

Dikkat çekirdekleri (`attention`, `attention_split`, `attention_reduce` ve FP16 eşleri) tek wave32: her şerit
`lane + 32·c` (c < 2) 4'lük boyut gruplarını işler, head_dim ≤ 256. (İlk sürüm şerit başına tek grup veriyordu, 128'de
kalıyordu; testlerin 128'lik başı bunu gizledi: RESEARCH 11.13. Testler artık 128 ve 256 ile.) **Test (önce):** `tests/test_vulkan_qwen35.py`, Lavapipe (`ODANA_VK_DEVICE=cpu`), minik `qwen35` modeli:
64'ü aşan prompt + decode adımları, logitler numpy oracle'ına karşı ölçülmüş bir toleransla (politika üst sınırı
`1e-3`) ve açgözlü tokenler aynı.

**`--fast` Qwen3.5'te (2026-12-06, ikinci adım).** Kazanç matmul'lerden gelir (RESEARCH 11.12: prompt'un %90'ı):
Q4_K/Q6_K için var olan DP4A matvec ve int8 MMQ GEMM'i aynen kullanılır; Q5_K için `linear_q5k_dp4a` ve
`mul_mmq_q5k` eklendi (5 bitlik değerler LDS'te bayt başına; iç döngü Q4_K MMQ ile aynı); Q8_0 (yalnız α/β) FP32
kalır. **KV biçimi tensör başına izlenir:** `TensorRecord.half_kv`, yalnız Qwen3'ün
`qk_norm_rope_kv16` ile yazdığı önbelleklerde `true`; `Attention` FP16 çekirdeklerini (`attention_f16`,
FlashAttention, `attention_dec_f16`) yalnız `half_kv` önbelleklerde seçer, diğerlerinde FP32 çekirdekleri. Böylece
Qwen3.5 `--fast`'ta önce FP32 KV ile doğru çalıştı (dikkat payı d1024'te ~%1); FP16 KV aşağıda. `Supports(kRecurrent)` `--fast`'ta da `true`. **Test (önce):** aynı minik model `ODANA_VK_FAST=1`,
oracle'ın `q8_activations` kipine karşı (aynı Q8_1 yuvarlaması, FP16 blok toplamı `s` dahil; ölçülen ~2e-7)
`exact` ile aynı `1e-4` toleransla, **kısa ufukta** (12 token prompt + 3 adım) ve profilde `mul_mmq_q4k/q5k/q6k`
ile `linear_q5k_dp4a` görünür.
- **Ders: Q8_1 oracle'ı kaotik.** Yuvarlama süreksiz olduğu için 1e-7'lik bir kayan nokta farkı, uzun bir dizide bir
  değeri `.5` sınırının öbür yanına iter ve logitler ~1e-2 sıçrar; oracle kendi çıktısına 1e-7 gürültü eklenince de
  aynısını yapıyor (`scratch/q8_chaos.py`). Bu yüzden `--fast` uzun ufukta yalnız KL kuralıyla (bölüm 8.0) yargılanır,
  dar tolerans kısa ufukta kalır.
- **Ders: düz oracle'a göre %2-4 fark hata değildir.** Çoğu, Q4_K/Q5_K `min` teriminin FP16'ya yuvarlanmış blok
  toplamıyla (`s = fp16(d·Σq)`) hesaplanmasından geliyor (llama.cpp'nin Q8_1'i de aynı); sıfır ortalamalı küçük
  modelde büyük ve birbirini götüren `min`'ler bunu büyütür.
- **Q8 norm önbelleği:** `PrepareInputQ8` aynı (tensör, sürüm, norm) için `q8_scratch_`'i yeniden kullanır
  (DeltaNet'te qkv ve z aynı girdiyi Q8_1'e çevirir); `QuantizeInputQ8` ve tampon büyümesi önbelleği geçersiz kılar.
- **Karalama tamponu büyümesi kayıt sırasında:** `Ensure*Scratch` eski tamponu ve tanımlayıcı kümelerini bırakmadan
  önce bekleyen kaydı gönderir (`Flush`); önceden kaydedilmiş dispatch'ler serbest bırakılmış tamponu bağlıyordu
  (tanımsız davranış; büyüme yalnız ilk büyük partide).

**Qwen3.5 `--fast` FP16 KV (2026-12-06, üçüncü adım).** Uzun bağlamda dikkat baskın (9B d16384: prompt'un ~%56'sı
seri çekirdekte), ve FlashAttention ile `attention_dec_f16` yalnız FP16 KV okur. V eskiden `LinearMany` ile doğrudan
önbellek satırına yazılıyordu; backend önbellek biçimini seçemiyordu. Değişiklik:

```mermaid
flowchart LR
  LM[LinearMany q_gate, k, v] --> QKV[HeadNormRopeQKV]
  QKV -->|q FP32| A[Attention]
  QKV -->|K, V önbellek: exact FP32 / --fast FP16| A
```

- Arayüz: `HeadNormRopeQK` → `HeadNormRopeQKV(q, q_norm, q_out, k, k_norm, k_out, v, v_out, ...)`: q ve k önceki
  gibi; V satırları (`v`, n satır) `v_out` satırına taşınır. Sözleşme: K ve V bir dikkat önbelleğine gider; backend
  onları kendi önbellek biçiminde saklayabilir, yeter ki `Attention` aynı biçimi okusun. Model (`qwen35.cpp`) V'yi
  `v_` ara tensörüne yazar; backend'i bilmez.
- CPU ve Vulkan `exact`: q, k `HeadNormRope` + V'nin FP32 kopyası (CPU `memcpy`, Vulkan `vkCmdCopyBuffer`).
- Vulkan `--fast`: tek dispatch `head_norm_rope_kv16.comp` — iş grupları q başları (FP32, `head_norm_rope` ile
  aynı), sonra K başları (norm + kısmi RoPE, FP16 çiftleri önbelleğe), sonra V başları (FP16 paket). Önbellek
  tensörleri `half_kv` işaretlenir; `Attention` FA (n > 1) ve split/decode FP16 çekirdeklerini seçer.
- **Test (önce):** oracle'a `fp16_kv` kipi (K ve V saklanırken FP16'ya yuvarlanır); `--fast` testi seri FP16
  çekirdekle (`ODANA_VK_ATTN=serial`) bu kipe karşı aynı `1e-4`; ayrı bir test Qwen3.5'te FA'yı seri çekirdeğe
  karşı `FA_TOLERANCE` ile karşılaştırır (head_dim 128 ve 256) ve profilde `head_norm_rope_kv16` ile
  `attention_fa_f16` görünür.

**`LinearMany` (2026-12-06).** Aynı girdiye birden çok ağırlık (DeltaNet: qkv, z, α, β; dikkat: q, k, v) tek
çağrıda: `Backend::LinearMany(weights, x, n, norm, outputs)`. Varsayılan uygulama `Linear`'ı sırayla çağırır (CPU ve
WebGL2 değişmez, anlam aynı); Vulkan girdiyi bir kez hazırlar, dispatch'leri **ara bariyer olmadan** kaydeder ve sonda
tek bariyer koyar (çıktılar ayrı, girdiler salt okunur: bariyer gerekmez). Decode'da token başına ~90 bariyer kalkar.
İki girdi biçimi (Q8_1 ve float norm) önce birlikte hazırlanır, tek bariyerle.

**Bariyer bütçesi (2026-12-07).** RX 6700 XT'de bir bariyer ~4,7 µs (ölçüm: RESEARCH 11.12); decode'da tavanla farkın
çoğu bu. Bu yüzden `--fast` decode'da bir matvec girdisini üreten çekirdek, Q8_1 biçimini de kendisi yazar:

```mermaid
flowchart LR
  GN[gated_rms_norm] -->|float + Q8_1| SO[ssm_out DP4A]
  GU[gate_up DP4A] -->|float + Q8_1| DN[down DP4A]
```

- **Q8 gölge** (`q8_shadow_`, anahtar: tensör kimliği + sürümü + n): üretici yazar, `PrepareInputQ8` eşleşirse
  `quantize_q8_1` geçişini ve bariyerini atlar. Nicemleme `quantize_q8_1.comp` ile aynı işlemler: bit-aynı sonuç.
- `gated_rms_norm`: bir iş grubu = bir head; lane `tid` her 32'lik bloğun `tid`. değerini tutar, blok paylaşımlı
  bellekte nicemlenir.
- `gate_up_q4k_dp4a` 4 satır/iş grubu kalır (32 satır/1024 iş parçacığı denendi: %3 yavaş). Bir Q8_1 bloğunun 8 iş
  grubu atomik sayaçla sayılır; sonuncusu bloğu nicemler ve sayacı sıfırlar ("son biten indirger").
- **Denendi, geri alındı: `GatedDeltaNetNorm`** (decode'da head'i son bitiren `gated_delta_net` iş grubu, head başına
  atomik sayaçla, gated RMSNorm + Q8_1'i de yazar): doğru, ama tg128 104,2 → 104,2 (bariyer kazancını kuyruk işi
  yiyor). Yan bulgu, tutuldu: pipeline oluşturma `kMaxBindings`'i (8) aşan bağlama sayısını artık reddediyor (önce
  dizileri taşırıp çöküyordu).
- **Parçalı DeltaNet (prompt, n > 1).** `gated_delta_net_chunk.comp`: iş grubu (değer head'i h, 32 değer sütunu) ×
  4 anahtar dilimi, C = 16 token'lık parçalar. Parça başına: k, q (L2 normlu; q ölçekli) ve g = log(decay), β LDS'e;
  G = parça içi kümülatif g; `A[t][s] = β_t e^{G_t−G_s} (k_t·k_s)` (s < t), `P[t][s] = e^{G_t−G_s} (k_s·q_t)` (s ≤ t);
  dilim başına S₀ᵀk_t ve S₀ᵀq_t kısmi toplamları; sütun başına ileri yerine koyma
  `u_t = β_t (v_t − e^{G_t} S₀ᵀk_t) − Σ_{s<t} A[t][s] u_s`, çıktı `o_t = e^{G_t} S₀ᵀq_t + Σ_{s≤t} P[t][s] u_s`, state
  `S ← e^{G_C} S + Σ_s e^{G_C−G_s} k_s u_sᵀ`. Parça başına ~5 bariyer (sıralı çekirdekte token başına 3). Decode
  (n = 1) bant genişliği için sıralı `gated_delta_net.comp`'ta kalır. **Denendi, geri alındı (2026-12-07):** exact
  kahinle 1e-4 içinde doğru, ama pp512'de 21 ms → 128 ms (C = 16, 37 KB LDS: 128 iş grubu 2–3 turda) ve 73 ms
  (C = 8, ~18 KB). Parça içi seri aşamalar (norm, A/P nokta çarpımları, ileri yerine koyma) kazanılan bariyerlerden
  pahalı; kârlı olması için parça içi matris çarpımlarının paralel (alt grup / karo) yazılması gerekir. Çekirdek
  `scratch/gated_delta_net_chunk.comp.experiment`'te.
- **Denendi, geri alındı: conv epilogu.** qkv matvec'inin (Q5_K DP4A) her satır dalgasının o kanalın konvolüsyonunu
  da yapması (kanal başına tek yazıcı, yarış yok) bir geçiş ve bir bariyer kaldırdı, ama decode 103,8 → 103,0
  (yükler sonda) / 101,7 (yükler başta: yazmaç baskısı) t/s. Bellek-bağlı matvec'e iş eklemek bariyerden pahalı.

### 5.3.7 Erken gönderim: CPU kaydı GPU ile örtüşür (2026-12-06)

RGP (RESEARCH 11.14): 9B decode'da token 17,7 ms, GPU yalnız ~15 ms çalışıyor; iki token arasında ~2,7 ms GPU boş,
çünkü CPU bir token'ın ~410 dispatch'ini tek komut tamponuna kaydedip ancak sonunda gönderiyor ve bekliyor. Çözüm:

```mermaid
sequenceDiagram
  participant CPU
  participant GPU
  CPU->>GPU: tampon 0 (ilk N bariyer)
  CPU->>CPU: tampon 1'i kaydet
  GPU->>GPU: tampon 0'ı çalıştır
  CPU->>GPU: tampon 1
  CPU->>GPU: son tampon + Flush (bekle)
```

- Komut tamponu halkası (`kCmdRing` = 3): her birinin kendi havuzu ve fence'i. `Barrier()` her
  `ODANA_VK_SUBMIT_EVERY` bariyerde (varsayılan 0 = kapalı; ölçülen net kazanç yok, RESEARCH 11.14) mevcut tamponu **beklemeden** gönderir ve sıradakini açar;
  çağıran kayda kesintisiz devam eder. Sıradaki yuva hâlâ uçuştaysa önce onun fence'i beklenir.
- Doğruluk: bir pipeline bariyerinin ilk kapsamı aynı kuyrukta gönderim sırasına göre önceki tüm komutları içerir;
  bariyerler tampon sınırını aşar, senkronizasyon değişmez. `Flush()` uçuştaki tüm tamponları bekler (okuma,
  argmax, tampon büyümesi, tanımlayıcı havuzu sıfırlama öncesi).
- **Adım başına tek erken gönderim (`ODANA_VK_SUBMIT_FIRST=k`, varsayılan 64, 2026-12-06):** adımın ilk `k`
  bariyerinden sonra bir kez gönderilir, kalanı kaydedilirken GPU çalışır. Adım başına yalnız bir ek tampon sınırı
  vardır. Gerekçe (RESEARCH 21):
  - Inkling decode'da CPU tokenin ~1830 dispatch'ini ~0,8 ms'de kaydediyor ve GPU bu sürede boş bekliyordu.
  - `SUBMIT_EVERY=n` (sık gönderim) boşluğu azalttı, ama tampon sınırlarının maliyeti kazancı yedi.
  - Dönüşümlü ölçüm (3 tur): Inkling 51,30 → 52,72 tok/s; Qwen3.5-9B 57,58 → 57,76 tok/s.
  - `k` = 16, 32, 160 ve 400 daha yavaştı.

  `Flush` sayacı sıfırlar.
- Profil (`--profile`) açıkken zaman damgası sorguları tek tampona bağlı olduğundan erken gönderim kapalı.
- **Test:** `ODANA_VK_SUBMIT_EVERY=1` (her bariyerde gönderim) ile `=0` (kapalı) bit düzeyinde aynı logitleri verir
  (minik Qwen3.5, exact ve `--fast`, head_dim 128 ve 256). `ODANA_VK_SUBMIT_FIRST=1` ve `=3` ile `=0` de bit
  düzeyinde aynıdır.
- **Host zamanlayıcıları:** `ODANA_VK_HOST_TIMING=1` kapanışta flush başına kayıt, `vkQueueSubmit` ve fence bekleme
  sürelerini basar.

### 5.3.8 Inkling 2 Mini Vulkan'da: yeni ağırlık türleri, MoE, döngü (taslak, 2026-12-06)

Sahibinin kararı (2026-12-06): Bonsai'den önce Inkling; CPU yalnız asgari, çekirdekler **gerçek GPU'da** denenir.
Model ayrıntısı RESEARCH bölüm 13, özet bölüm 2.4. Sıra:

```mermaid
flowchart LR
    T["1. Ağırlık türleri<br/>linear_iq.comp × 8 tür"] --> M["2. MoE matvec<br/>(seçilen 8 uzman)"]
    M --> O["3. Inkling'e özgü işlemler<br/>göreli bias + sink, L2 kırpma, situ, derinlik karışımı"]
    O --> G["4. core/models/inkling2<br/>döngülü grafik, minik model + oracle"]
    G --> R["5. Gerçek dosya: llama.cpp ile<br/>açgözlü token + hız"]
```

**1. Ağırlık türleri.** IQ2_XXS, IQ2_XS, IQ1_S, IQ3_XXS, IQ3_S (256 değerlik süper blok), NVFP4 (64), Q2_0 (64;
Bonsai ile ortak), BF16. Tek kaynak `linear_iq.comp`, her tür `-DQTYPE_<TÜR>` ile ayrı SPIR-V. Bloğu açan
`Decode8(blok, grup)` işlevleri `quant_decode.glsl`'de toplanır: bir dalga bir satır, her şerit 8'lik değer grupları
alır (IQ türlerinin ızgara satırı 8 değer). Dağıtım ve itme sabitleri `linear_q4k` ile aynı (`LinearPC`), yani
`Linear`/`LinearMany` türe göre yalnız boru hattı seçer. İlk sürüm exact (X float32); DP4A ve MMQ sonra, ölçümle.
- **MXFP4 (39, 2026-12-10):** unsloth UD-Q2_K_XL'de bir katmanın `ffn_down_exps`'i. Blok 32 değer, 17 bayt: E8M0 ölçek
  baytı `e` + 16 bayt (alt nibble değer `j`, üst `j + 16`). Değer tablosu NVFP4'ünkü (iki katı E2M1), ölçek
  `2^(e − 128)` (`ggml_e8m0_to_fp32_half`). Slot 11: `linear_iq`, `moe_iq`, `moe_mm` (FP32/FP16), `moe_dec` (NVFP4'ün
  bayt tablosu `s_fp4` ortak). 17 baytlık bloklar hizasız: kelimeler `U32At` ile. Test: `test_vk_quant_types`
  (`mxfp4`), `test_vk_moe` (`16-39-*`), referans gguf-py.
- **IQ4_NL (20, 2026-12-12):** unsloth UD-IQ3_XXS'te 4 katmanın `ffn_down_exps`'i (ISTA-DASLab dosyalarında 9-18).
  Blok 32 değer, 18 bayt: fp16 `d` + 16 bayt; alt nibble'lar değer 0-15, üst nibble'lar 16-31 (MXFP4 ile
  aynı düzen). Değer tablosu IQ4_XS'inki (`kvalues_iq4nl`, int8 −127..113). Slot 12, MXFP4 ile aynı çekirdekler;
  `moe_dec` bayt başına iki int8'lik LDS tablosu (`s_nl`) kullanır. Test: `test_vk_quant_types` (`iq4_nl`),
  `test_vk_moe` (`16-20-*`), referans gguf-py.
- **Izgara tabloları** (iq2xxs 256×8, iq2xs 512×8, iq1s 2048×8, iq3xxs 256×4, iq3s 512×4 değer, ksigns 128 bayt)
  bir depolama tamponunda (bağ 3), `Init`'te bir kez yüklenir. Kaynak `core/quants/iq_grids.h`;
  `tools/gen_iq_grids.py` bunu gguf-py'nin tablolarından üretir (MIT; llama.cpp `ggml-common.h` ile aynı).
  Neden tampon: büyük sabit diziler AMD derleyicisinde scratch belleğe düşebiliyor; tablo en çok 16 KB, L1/L2'de
  kalır. Ölçümde yavaş çıkarsa llama.cpp gibi iş grubu başında LDS'e kopyalanır.
- **Test: `odana_kernel_check`** (yeni küçük araç, `native/kernel_check.cpp`). Girdi: içinde `w` tensörü olan bir GGUF
  ve n × cols float32 `X`. Çıktı: n × rows `Y = W·X`. Linux sürümü CPU ya da Lavapipe ile, Windows sürümü gerçek GPU ile
  koşar. `tests/test_vk_quant_types.py` her tür için rastgele ama geçerli bloklar üretir (ölçekler sınırlı).
  Beklenen değer gguf-py `dequantize` (Q2_0 için ggml-quants.c'den yazılmış numpy) ile float64 `W·X`'tir, tolerans
  göreli 1e-5. Testler WSL interop varsa Windows exe ile gerçek GPU'da koşar (`ODANA_TEST_DEVICE=gpu`, varsayılan),
  yoksa Lavapipe'ta (`=lavapipe`). Bu, bölüm 8.0'daki "pytest GPU'suz" kuralına sahibinin istediği istisna: çekirdek
  testleri küçük ve deterministik, CPU'yu kilitlemiyor.

**2. MoE (`MoeFfn`).** Uzman ağırlıkları 3B tensör `[uzman][satır][sütun]`. Üç dağıtım, CPU'ya dönüş yok:
1. `Linear(router)` (F32; `linear_iq` F32 kipi) → `[n, 128]` logit.
2. `moe_route.comp`: token başına bir dalga; `p = σ(logit)`, `top8(p + bias)`, ağırlık `p/(Σp + 1e-20)·8` →
   `ids [n, 8]`, `weights [n, 8]`.
3. `moe_gate_up_<tür>`: iş grubu `(satır bloğu, yuva, token)`; bir dalga uzmanın gate satırı `r` ile up satırı
   `r + 1152`'yi aynı anda okur, `situ`'yu uygular (uzman ölçeği `scale[e]` çarpılır) → `h [n, 8, 1152]`.
4. `moe_down_<tür>`: bir dalga bir çıkış satırı, 8 uzmanın `w_e·scale_e·down_e[row]·h_e` toplamı (indirgeme kerneli
   gerekmez); çıkış `kAdd` ile artığa da yazılabilir.
Bu decode biçimi (token başına uzman satırlarını yeniden okur). **Prompt yolu** (`n ≥ kMoeGemmMinTokens` = 8):
5. `moe_sort.comp` (tek iş grubu): `(token, yuva)` girdilerini uzmana göre gruplar; uzman ve 64'lük karo
   ofsetleri + sıralı girdi listesi.
6. `moe_mm_<tür>` (`moe_mm.comp`, `MOE_MM_GATE_UP` / `MOE_MM_DOWN`): iş grubu (satır karosu, genel karo); genel karo
   ikili aramayla uzmana eşlenir. 64 satır × 64 girdi × 32 sütun karo (`MmqSubgroupSize()` ile Wave32 istenir);
   ağırlıklar `Decode8` ile paylaşılan belleğe bir kez çözülür, yani uzmanın ağırlığı 64 girdide bir okunur (decode
   biçiminde her tokende). `exact` yolda FP32 karo (`16 896 B` LDS); `--fast` (`has_fp16_`, `-DMOE_MM_F16`) yolda
   ağırlıklar ve girdiler `packHalf2x16` ile `uint` LDS'e (`8 704 B` LDS, 71–73 VGPR, 0 taşma) yazılır ve iç döngü
   `Dot2Acc` (`v_dot2_f32_f16`) ile FP32'de biriktirir (FP16 biriktiricili deneme taşma/sapma yüzünden adım 0'da
   KL = 0,119 üretmişti; FP32 biriktirmeyle KL = 0,00005). gate_up evresi 32 gate + 32 up satırını aynı karoda tutup
   situ'yu uygular; down evresi girdi başına ham satır yazar. `tests/test_vk_moe.py` hem `exact` (`≤ 3e-6`) hem
   `--fast` (`≤ 2e-3`) prompt yollarını sınar.
7. `moe_combine.comp`: token başına yuvaları 0..7 sırasıyla `w·scale·D` toplar (deterministik; atomik sıra sonucu
   etkilemez).

```mermaid
flowchart LR
    R["moe_route<br/>ids, weights"] --> S["moe_sort<br/>uzmana göre girdiler"]
    S --> G["moe_mm gate_up<br/>H = situ(g, u)"]
    G --> D["moe_mm down<br/>D[girdi]"]
    D --> C["moe_combine<br/>Σ yuva w·scale·D"]
```

**3. Inkling'e özgü işlemler** (`Feature::kInkling`, model `Supports` ile ister; CPU arka ucu desteklemez, test
gerçek GPU'da): `RmsNormRows` (gömme normu), `DepthMix` (blokların normlu durumları üzerinde sorgu başına softmax
toplamı, en çok 5 durum), `ShortConv` (kanal başına 4 dokunuşlu nedensel konvolüsyon + artık + dinamik dallar,
yuva başına geçmiş durumu), `ClipQKV` (Q/R ölçek + L2 kırpma, global katmanda τ; K kırpma ve V RMS normu doğrudan
KV önbelleğine), `RelAttention` (`q·k/√128 + B[h, idx] − t_h`, sıfır logitli sink, kayan pencere; B sorgu başına
`rel_bias·R`'den hesaplanır), `LoopControl` (`[rms(x); rms(m)]` → rank 64 → `tanh` kapıları), `Softcap`.
- **KV önbelleği:** 48 katman uygulamasının her biri ayrı önbellek. 40 kayan yuva **halka tampon**: pencere 1024 +
  en büyük toplu iş satırı, konum `p` satır `p mod R`'de; 8 global yuva tam bağlam. `--fast`'ta FP16: 64K varsayılanında
  global KV ~2,1 GB (toplam ~10,0 GB, 12 GB'a sığar); **`--kv-q8`** (`144 B / 128 boyut`) ile 128K küresel + kayan KV
  ~2,56 GB'a iner (~11,1 GB toplam ile 12 GB'a sığar).
- **Prompt dikkati (`--fast`, `n > 1`):** `rel_attention_fa.comp` (`-DKV16` / `-DKV8`): `attention_fa_f16`'nın Inkling
  türevi (`kRows = 32`, `group = 3 → bq = 10` token/iş grubu, 30 etkin satır; FP16 paketli `shR` + `shSink`, sıfır
  logitli sink başlangıcı `m = 0, l = 1`, kayan pencere halka adresleme ve `d < extent` bağıl bias).
- **Decode dikkati (`--fast`, `n = 1`):** `rel_attention_dec.comp` (`-DKV16` / `-DKV8`) + `attention_reduce` (`-DWITH_SINK`).
  Eski seri çekirdek (`rel_attention.comp`, exact/FP16/KV8) exact yolda ve `ODANA_VK_ATTN=serial` ile kalır.
  Test: `tests/test_vk_rel_attention.py` (`odana_kernel_check --rel-attention [--batch 64] [--kv-q8]`).
  Sorgu başı döngülerinde `if (g >= group) continue;` (`break` değil): sabit tur sayılı döngü tamamen açılır, `q8[g]`
  dinamik indekslenmez (RESEARCH 21: 143 → 95 VGPR, 1024 anahtarlı kayan katmanda 29,3 → 19,4 µs/çağrı; aynısı
  `attention_dec_f16`'da). Dilim en az `kRelDecMinSlice = 128` anahtar (iş grubunun sabit maliyeti 64 anahtardan
  büyük: 19,4 → 15,2 µs). Inkling decode 54,16 → 56,80 tok/s; Qwen3.5-4B 96,63 → 98,03.
- **`DepthMix` iki geçiş:** `depth_mix.comp` `-DDEPTH_PARTIAL` / `-DDEPTH_APPLY`, ızgara (dim / 256 dilim, token).
  Kısmi geçiş her dilim için durum başına kare toplamı ve sorgu başına ham nokta çarpımı yazar
  (`[token · dilim][8 · (1 + 4)]` karalama tensörü); uygulama geçişi tüm dilimleri sırayla toplar, softmax'ı alır ve
  kendi dilimini yazar. Tek token için tek CU yerine ~dim / 256 CU çalışır (RESEARCH 21: çağrı başına 22 → 13 µs tek
  iş grubuyla; iki geçişle Inkling decode 52,73 → 53,54 tok/s). Test: `tests/test_vk_depth_mix.py`
  (`odana_kernel_check --depth-mix`, dim 1100 = 5 dilim, son dilim yarım).
- **`LoopControl` iki dispatch:** eskiden beş dispatch vardı: `norm_pair`, `down` / `gain` / `forget` için üç F32 `Linear` ve `control_mix`. Bunlar ikiye iner (RESEARCH 23.2: token başına ~96 denetleyici çağrısı, ~480 dispatch, ~2,2 ms):
  - `loop_ctrl.comp -DCTRL_DOWN`
    - Izgara: (rank satırı, token), 256 iş parçacığı.
    - `down` satırını x ve m ile çarparken kare toplamlarını aynı geçişte toplar. RMS normu ölçek olarak dışarı çıkar: `g = (d_x·x)/rms(x) + (d_m·m)/rms(m)`. Ara `[rms(x); rms(m)]` satırı yazılmaz.
  - `loop_ctrl.comp -DCTRL_APPLY`
    - Izgara: (dim / 16 satır, token).
    - 16 şeritlik grup bir çıkış sütununun `gain` ve `forget` satırlarını `g` ile çarpar, sonra `out = x − tanh(F)·x + tanh(G)·m` yazar.
    - `out = x` güvenli: her eleman yalnız kendi iş parçacığınca okunup yazılır.
  - Rank sınırı yok: `g` küresel bellekten okunur.
  - Exact yol: aynı FP32 aritmetik, yalnız toplama sırası değişir.
  - Test: `tests/test_vk_loop_control.py`, şu komutla: `odana_kernel_check --loop-control [--profile]`. Test hem değerleri hem çağrı başına dispatch sayısını (2) denetler.
  - Sonuç (dönüşümlü A/B, 5 tur): Inkling decode 59,54 → 62,04 tok/s (+%4,2). Üretilen metin aynı.
  - **`--fast`'ta BF16 ağırlık:** `LoopControl` F32 `down` / `gain` / `forget` ağırlığını ilk kullanımda GPU'da bir kez BF16'ya çevirir (`f32_to_bf16.comp`, en yakına yuvarlama, çift sayı). Kopya `ctrl_bf16_` önbelleğinde ağırlık indeksiyle tutulur.
    - Arka uç modelin adlarını bilmez: çeviriyi işlem ister.
    - F32 asıl kalır (exact yol ve diğer okuyucular için). Inkling'de bu ~57 MB ek VRAM demek.
    - Çekirdek: `loop_ctrl.comp -DCTRL_BF16`. Değişen tek şey ağırlık yüklemeleri: kelime başına iki BF16, düşük yarı çift indeks.
    - Token başına okunan denetleyici verisi ~265 MB'den ~133 MB'ye iner.
    - Eleman sayısı tek olan ağırlık F32 yolda kalır.
    - Test: `--fast` durumu. Referans, ağırlıkları numpy'da aynı yuvarlamayla BF16'ya indirir, böylece tolerans dar kalır (`1e-5`).
    - Sonuç: Inkling decode 63,10 → 64,56 tok/s (+%2,3; dönüşümlü A/B, 5/5).
    - Inkling'de dönüşüm kayıpsız: GGUF'taki F32 kontrol ağırlıklarının alt 16 biti hep sıfır, yani değerler zaten BF16. Logit'ler bit bit aynı (KL 0).
  - **Birden çok denetleyici tek çağrıda (`LoopControlMany`):** Q, K ve V denetleyicileri birbirinden bağımsız (girdi `x_` / `mixed_` satırları, mesajlar `messages_`, çıkış `ctl_`). Model üçünü tek iş listesiyle ister.
    - Arka uç arayüzü: `ControlJob{x, m, down, gain, forget, out}` dizisi. Varsayılan uygulama `LoopControl`'ü sırayla çağırır, böylece başka arka uçlar değişmez.
    - Vulkan: en çok `kMaxCtrlJobs = 3` iş için iki dispatch. Izgaranın z boyutu iş indeksidir.
      - Satır başlangıçları push constant dizilerindedir.
      - Ağırlıklar 3 + 3 + 3 ayrı bağlamadır; iş grubu kendi işininkini `switch` ile seçer (dal iş grubu içinde tek tip).
    - Koşullar: işler aynı x, m ve çıkış tensörlerini ve aynı dim / rank'ı kullanmalı. Birden çok işte çıkış tensörü x ya da m tensörü olamaz (bir iş diğerinin girdisini ezebilir). Uymayan liste tek tek çalışır.
  - **Dikkat izdüşümleri `LinearMany` ile (2026-12-10):** aynı girdi satırını ve aynı normu okuyan izdüşümler tek çağrıda istenir; Vulkan girdiyi bir kez hazırlar (norm + Q8_1) ve matvec'leri aralarında bariyer olmadan kaydeder, küçük matrisler (sink, rel, k/v) birbiriyle örtüşür. Kayan pencereli katmanda (üç girdi aynı satır, normlar `attn_norm`, denetleyici yok) altı izdüşüm (q, rel, sink, gate, k, v) tek çağrı; diğerlerinde üç grup: {q, rel, sink, gate} `in[0]`, {k, k_conv_proj} `in[1]`, {v, v_conv_proj} `in[2]`.
    - Tek iş `LoopControl` da aynı yoldan gider.
    - Token başına 96 → 48 denetleyici çağrısı, ~96 dispatch eksik.
    - `kMaxBindings` 9 → 10 (apply geçişi: x, m, g, 3 gain, 3 forget, out).
    - Test: `--loop-control` ile `ctrl.jobs = 3`; değerler ve iki dispatch denetleniyor.
- **lm_head DP4A (`--fast`, IQ4_XS):** `linear_iq4_xs_dp4a.comp`, `linear_q6k_dp4a` ile aynı dağılım (iş grubu başına
  4 satır, satır başına bir wave32, token = iş grubu z) ve Q8_1 aktivasyon. Süper blok (256 değer, 136 B) başına her
  şerit bir alt bloğun (32 değer) bir `qs` kelimesini alır: 8 nibble → iki paketli int8 dörtlüsü (düşük nibble'lar
  değer `4w..4w+3`, yüksekler `16+4w..`), seviyeler `kvalues_iq4nl` 256 girişli LDS tablosundan (bayt →
  iki seviye), iki `dotPacked4x8EXT`, ölçek `d·(ls − 32)·d_x`. Exact yol `linear_iq.comp` (FP32) olarak kalır.
  Test: `tests/test_vk_quant_types.py::test_vulkan_iq4_xs_fast_matvec_uses_q8_1_input`. Ölçüm (2026-12-07): lm_head
  1,42 → 0,67 ms (369 GB/s, okuma tavanı); Inkling decode 57,38 → 59,95 tok/s.
- **Çıkış:** `output` yalnız son tokenin satırı için koşar; argmax ilk 200 058 logit üzerinde (dolgu satırları
  sıfırdır ve negatif logitleri yenebilirdi).

**4. Test aracı `odana_eval`** (`native/eval.cpp`): `odana_eval MODEL.gguf IDS STEPS OUT.bin [--vulkan] [--fast]`;
virgüllü token kimlikleriyle prompt, sonra STEPS açgözlü adım; her adımın logitleri `OUT.bin`'e. Minik Inkling
modeli (`tests/tiny_inkling.py`) ve bağımsız numpy oracle'ı (`tests/inkling_reference.py`) ile T1 testi
(`tests/test_vk_inkling.py`) Windows exe üzerinden gerçek GPU'da koşar. Durum (2026-12-06): yeşil; 16 katman
uygulamalı minik modelde logit hatası ≤ 6,6e-5 (parça boyutları 1, 4, 5, 6, 512). Test, `Embed`'in ortak staging
tamponunu önceki parçanın henüz gönderilmemiş kopyası okurken ezdiğini buldu (3+ parçalı promptlar; aynı yol Qwen'de
de vardı): `Embed` ve `Upload` artık staging'e yazmadan önce `Flush` eder.

### 5.3.9 MoE decode: DP4A uzman matvec'i `moe_dec` (`--fast`, taslak 2026-12-06)

**Neden:** RGP ve `--profile` (RESEARCH 19) Inkling decode'unun bant genişliğiyle sınırlı olmadığını gösteriyor: L2
miss 121 GB/s (tavanın %31'i), L0 istek hızı 4,1 TB/s. Decode GPU süresinin %39'u `moe_gate_up` (65 GB/s) ile
`moe_down`'da (82 GB/s). Bugünkü `moe_iq.comp`:
- satır başına bir dalga kullanıyor;
- lane başına 8 değeri FP32'ye çözüyor (`Decode8`: hizasız `U32At`/`ByteAt`, grid'den bayt bayt okuma);
- her değer için bir FMA ve bir `X` float okuması yapıyor.

Bu yüzden komut sayısıyla sınırlı. Hedef, `roof_read` tavanının (366 GB/s) **≥ %80'i**. Inkling'de token başına
uzman baytı ~1,1 GB'tır; buna göre `moe_*` ≈ 3,7 ms/token, bugün ≈ 12,9 ms.

**Tasarım (yalnız `--fast` + DP4A; `exact` yol `moe_iq.comp` ile kalır):**
1. **Girdi Q8_1.** `X` (normlu) `quantize_q8_1` ile 32'lik bloklara çevrilir (`[d, d·Σq]` yarım hassasiyet + 8 kelime
   int8). Down'un girdisi `H` (`[t][yuva][ff]`) de gate_up'tan sonra aynı çekirdekle Q8_1'e çevrilir.
2. **Lane başına 32 değerlik alt blok.** Her alt blok için:
   - Ağırlık baytları birkaç kelimelik okumayla alınır.
   - Tür başına tamsayı çözme yapılır (paketli int8 × 4). Grid ve işaret maskeleri ile işaretler bit hilesiyle
     uygulanır: `m = ((s·0x204081) & 0x01010101)·0xFF`, değer `(v ^ m) + (m & 0x01010101)`. Grid baytları
     ≥ 1 olduğu için taşma olmaz.
   - 8 `dotPacked4x8EXT` çağrısı yapılır.
   - Sonuç `scale_w · d_x · Σ` olur. Sabit kayma içeren türlerde düzeltme terimi `Q8_1`'in `d·Σq` alanından
     gelir: IQ1_S'nin `delta`'sı ve Q2_0'ın `−1`'i.
3. **Satır başına `L` lane, dalga başına `32/L` satır.** Alt blok döngüsü `sb = lane; sb < cols/32; sb += L`'dir.
   Toplama `subgroupClusteredAdd(·, L)` ile yapılır (deterministik sıra).
   - **gate_up:** `L = 8`. Bir küme çıkışın `r` satırı için hem gate (`r`) hem up (`r + ff`) satırını hesaplar ve
     aynı `x` kelimelerini iki kez kullanır. İş grubu `(16 satır, yuva, token)`'dır.
   - **down:** `L = 4`. İş grubunun 4 dalgası aynı 8 satırı işler; dalga `y`, `y` ve `y + 4` yuvalarını hesaplar.
     Kısmi toplamlar LDS'de sabit sırayla toplanır (atomik yok, determinizm 8.0 korunur).
4. **Türler ilk adımda Inkling'inkiler:** IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S (gate_up); NVFP4, Q2_0 (down). Desteklenmeyen
   tür `moe_iq.comp`'a düşer. Sonra gelecek MoE modelleri için Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/MXFP4 eklenir; bunlar
   bugün `IqSlot` dışında olduğu için hiç çalışmıyor.

**Test (önce):** `tests/test_vk_moe.py`'ye `decode-fast` durumu eklenir (3 token, `--fast`). Q8_1 girdi hatası için ayrı
`FAST_DECODE_TOLERANCE` konur, ölçülen değerle. Çekirdeğin gerçekten koştuğu, kasıtlı bozma (mutasyon) ile
doğrulanır.

**Ölçüm:** gerçek Inkling'de üretim kipi `--profile` (`moe_gate_up`/`moe_down` µs ve GB/s), `roof_read`'e oranla. RGP
yakalaması yalnız hedef süreç ayaktayken alınır (RESEARCH 19).

### 5.3.10 Zincirli greedy decode: token GPU'da kalır (2026-12-07)

**Sorun (RESEARCH 23):** Inkling decode'da token başına ~1,4 ms GPU boş. Sıra şöyle:

1. Adım t argmax ile biter, host `Flush` ile bekler.
2. Host argmax parçalarını indirger.
3. Host gömme satırını CPU'da çözer.
4. `Embed`'in kendi `Flush`'ı çalışır.
5. Host adım t+1'in ilk 64 bariyerini kaydedip gönderir.

Bu sürenin tamamında GPU boştur.

**Neden komut tamponu yeniden oynatma değil:** adımlar arasında grid boyutları (dikkatin dilim sayısı derinlikle
büyür) ve push constant'lar (konum) değişiyor. Tam yeniden oynatma, indirect dispatch ve GPU'da tutulan konum
sayaçları gerektirir. Burada aynı boşluğu daha küçük bir değişiklikle kapatıyoruz. Yeniden oynatma, CPU kayıt yükünü
de kaldırmak için ileride üstüne kurulabilir.

**Tasarım:** greedy decode'da token hiç host'a gitmeden bir sonraki adımın girdisi olur. Host bir adım önden kaydeder.

```mermaid
sequenceDiagram
  participant H as Host
  participant G as GPU
  H->>G: adım t (gömme ← jeton[t-1] GPU'da, …, argmax → jeton[t])
  H->>G: adım t+1 kuyrukta (gömme ← jeton[t], henüz hesaplanmadı)
  G-->>H: fence(t): host jeton[t]'yi okur, yazar, durmayı denetler
  H->>G: adım t+2 kuyrukta
  Note over G: adımlar arası boşluk yok: t+1 zaten kuyrukta
```

- **Arka uç (`core/backend/backend.h`, `Feature::kDeviceTokens`):**
  - `ArgmaxToDevice(t, row)`: argmax parçaları, ardından `argmax_final.comp` (tek iş grubu) seçilen indeksi cihazdaki
    jeton halkasına yazar (`kTokenRing = 4` yuva, host-görünür).
  - `EmbedFromDevice(w, out)`: son yazılan jetonun satırını GPU'da çözüp `out` satır 0'a yazar
    (`embed_iq.comp`, `quant_decode.glsl`'in `Decode8`'i; şimdilik IQ4_XS: Inkling `token_embd`).
    `CanEmbedFromDevice(type)` türü sorar.
  - `SubmitStep()`: kaydedileni beklemeden gönderir, bir bilet döner (komut yuvası + gönderim seri numarası).
  - `WaitToken(bilet)`: yalnız o gönderimin fence'ini bekler ve jetonu okur. Yuva bu arada yeniden kullanıldıysa
    gönderim zaten tamamdır.
  - `HostWaitStats()`: gerçekten bekleyen host beklemeleri ve bunların kaçında daha sonraki bir adımın zaten
    gönderilmiş olduğu ("örtüşen"). Testler zincirin gerçekten örtüştüğünü bununla doğrular.
  - Komut halkası 3 → 6 yuva: adım başına 2 tampon (erken gönderim) × 2 adım uçuşta.
- **Model (`core/models/model.h`):**
  - `CanChain()`, `ChainStep(position)`: girdisi son seçilen cihaz jetonu olan bir decode adımını kuyruğa koyar,
    beklemez.
  - `ChainWait()`: en eski kuyruktaki adımın jetonunu döner.
  - `Forward` da sonunda `ArgmaxToDevice` ile biter, böylece prompt'un seçtiği jeton GPU'da kalır.
  - İlk uygulayan Inkling2; diğer modeller `CanChain() = false` ile eski yolda kalır.
- **Döngü:**
  - Ortak yardımcı `GenerateGreedy` (`native/engine`), CLI üretimi ve `--bench` tg için. Host jeton i'yi
    beklemeden önce i+1'in adımını kuyruğa koyar; en fazla 2 adım uçuşta.
  - Durma koşulu (EOS, sınır) en fazla bir fazladan adıma mal olur. Bu adımın KV ve özyinelemeli durum yazımı
    sonraki konuma aittir ve kullanılmaz. Bu yüzden zincir yalnız durumu yeniden kullanmayan yollarda açılır: CLI,
    bench, `odana_eval --chain`. Sunucu (örnekleme ve durum yeniden kullanımı) eski yolda kalır. Sunucuda GPU
    örneklemesi ayrı iş.
- **Doğruluk:**
  - Aynı kuyrukta gönderim sırası ve bariyerler adımlar arası bağımlılığı korur (5.3.7).
  - Adım sırasında host'un GPU tamponuna yazdığı bir şey yok. Gömme artık GPU'da; prompt ve `Upload` yolları
    `Flush`'lı kalır.
  - `argmax_final` host okuması için compute → host bariyeri kaydeder.
  - Profil açıkken `SubmitStep` tam `Flush` yapar (zaman damgaları gönderim başına okunur), yani zincir örtüşmez.
- **Test:** `tests/test_vk_inkling.py`'de zincir durumu (`odana_eval --chain`).
  - Jetonlar oracle'ın argmax'ına eşit olmalı.
  - Host bekleme sayısı adım sayısına eşit olmalı (gizli `Flush` yok).
  - Bekleme halkayı dolaşmalı (adım sayısı > `kTokenRing`).
  - Bekleme sayısı ≥ adım − 1 olmalı (zincir gerçekten önden kaydediyor).

### 5.3.11 Taşınabilirlik: cihaz profili, ayar tablosu, alt grup kuralları (2026-12-08)

Bugüne kadar her çekirdek RX 6700 XT (RDNA2, wave32) üzerinde ayarlandı ve bazı değerler (`kMmqSubgroupSize = 32`)
kodun içine gömülü. Hedef: başka bir mimariye (RDNA3/4, GCN, NVIDIA, Intel Xe, Mali, Adreno, Raspberry Pi 5'in V3D'si,
Apple/MoltenVK, Lavapipe) geçerken (1) **doğruluk** hiçbir zaman sessizce bozulmasın, (2) **RX 6700 XT'de hız
değişmesin**, (3) yeni bir mimari için ayar **tek bir tabloda** ve **çalışma anında** (yeniden derlemeden) yapılabilsin.

```mermaid
flowchart LR
  A[VkPhysicalDevice\nözellikleri] --> B[DeviceFacts\nsaf veri]
  B --> C[ClassifyFamily\nconstexpr]
  B --> D[TuningFor\nconstexpr tablo]
  C --> D
  E[ODANA_VK_TUNE\nanahtar=değer] --> F[ApplyTuneOverrides]
  D --> F
  F --> G[Tuning]
  G --> H[CreatePipelines:\nalt grup isteği]
  B --> I[PickSubgroup\nconstexpr kural]
  H --> I
  I -->|olmuyor| J[çekirdek yok:\nyedek yol / Init hatası]
```

- **`native/vulkan/vk_device_profile.h` (saf, Vulkan başlığı yok):**
  - `DeviceFacts`: vendor/device kimliği, CPU mu, alt grup boyu ve `[min, max]` (subgroup size control varsa),
    paylaşımlı bellek, FP16 ve tam sayı nokta çarpımı desteği. `CreateDevice` bir kez doldurur.
  - `ClassifyFamily(facts)`: ailenin kaba sınıfı. **Kimlik tablosu yerine yeteneklerden** çıkarılır (AMD +
    `[32, 64]` alt grup → RDNA, AMD yalnız 64 → GCN; NVIDIA, Intel, ARM, Qualcomm, Broadcom, Apple, Imagination;
    CPU aygıtı → yazılım). Yeni bir kart kimliği tabloya eklenmeden doğru aileye düşer.
  - `TuningFor(family, facts)`: aile başına ayar. Bugün tek alan `wave`: "wave32 için ayarlı" çekirdeklerin istediği
    alt grup boyu (RDNA/NVIDIA/Apple 32, GCN/Adreno 64, Intel/Mali/V3D 16, yazılım 0 = sürücünün seçimi). RDNA2
    değerleri bugünkü sabitlerle aynıdır, yani RX 6700 XT'de davranış değişmez.
  - `ApplyTuneOverrides(text, tuning)`: `ODANA_VK_TUNE="wave=64"` gibi virgülle ayrılmış `anahtar=değer`; bilinmeyen
    anahtar hata döner (yazım hatası sessizce yutulmaz). `ODANA_VK_MMQ_SUBGROUP` geriye uyumluluk için `wave` olarak
    okunur.
  - `PickSubgroup(want, min_needed, facts)`: bir boru hattı için istenecek alt grup boyunu ve **çalışıp
    çalışamayacağını** verir. Kural: `want` aralıktaysa istenir; değilse `min_needed`'i karşılayan en küçük
    desteklenen boy istenir; boy kontrolü yoksa cihazın sabit boyu `min_needed`'den küçük olmamalı. Karşılanamıyorsa
    boru hattı **oluşturulmaz**: isteğe bağlı çekirdeklerde (ör. `moe_dec`) mevcut yedek yol çalışır, zorunlu
    çekirdeklerde `Init` açık bir hata verir. Sessiz yanlış sonuç yerine ret (bölüm 4'teki `Supports()` ilkesi).
- **Alt grup alt sınırları (`min_needed`):** kümeli indirgemeler (`subgroupClustered*(x, L)`) alt grup ≥ `L` ister.
  Bugünkü en büyük küme 8 (`attention_fa_f16`, `full_attention_f16`, `rel_attention_fa`, `clip_qkv`,
  `head_norm_rope_kv8`, `moe_dec`, `attention_dec_f16` d256; `rel_attention_dec` ve `attention_dec_f16` d128 için 4),
  bu yüzden bu çekirdekler `kClusterSubgroup = 8` ile işaretlenir; `loop_ctrl`'ün 16 kanalı paylaşımlı bellekle
  toplandığından sınır yoktur. Paylaşımlı `s_part[]` dizileri iş grubu / 4'e kadar yeter. Pratikte: Lavapipe (8),
  Mali / V3D (16), Intel (8–32), AMD/NVIDIA (32/64) hepsini çalıştırır; 4 ya da 1 kanallı alt grup bildiren sürücülerde
  (bazı PowerVR) bu çekirdekler oluşturulmaz: DP4A / FP16 grubundakilerde grup kapanır ve `exact` yol çalışır;
  temel listedekilerde (`clip_qkv*`, `head_norm_rope_kv8`) `Init` açık bir hatayla durur
  (denetim: `scratch/subgroup_audit.sh`).
- **Ölçüm:** RX 6700 XT'de istenen alt grup boyları değişmedi (RDNA `wave = 32`, eski `kMmqSubgroupSize`); hız etkisi
  beklenmez, GPU'da doğrulaması bekliyor.
- **Test:** `vk_device_profile.cpp` içindeki `static_assert`'ler sınıflandırmayı, tabloyu, geçersiz kılma ayrıştırmasını
  ve `PickSubgroup`'u derleme anında sınar; `odana_kernel_check --device-profile` profili yazdırır ve
  `tests/test_vk_device_profile.py` bunu (ve `ODANA_VK_TUNE`'u) gerçek sürücüde denetler.
- **Ayarın shader'a inmesi: specialization constant.** `CreateComputePipeline(..., spec)` bir `uint32` dizisini
  0, 1, ... kimlikli sabitler olarak verir (`VkSpecializationInfo`, en çok `kMaxSpecConstants`). İlk kullanan:
  `bias_gelu.comp` (`add_bias`, `add_scaled`, `gelu`) `layout(local_size_x_id = 0)` ile iş grubu boyunu
  `Tuning::element_threads`'ten alır; ana makine ızgarayı (`ElementGrid`) aynı değerle hesaplar. Varsayılan her
  ailede 256 (bugünkü değer), cihazın `maxComputeWorkGroupInvocations`'ına kırpılır (Vulkan yalnız 128'i garanti
  eder); `ODANA_VK_TUNE=element_threads=N` ile değişir, ikinin kuvveti olmayan ya da sınır dışı değer `Init` hatası
  (`TuningValid`). Bir çekirdeği ayarlanabilir yapmak: sabiti `layout(constant_id = k) const uint ... = <bugünkü
  değer>;` yap, `Tuning`'e alan + `TuningFor` + `ApplyItem` anahtarı ekle, `Spec`'e `spec` dizisini ver, ana makinedeki
  ızgara hesabını aynı alana bağla, `static_assert` + `ODANA_VK_TUNE` ile bir test koşusu ekle.
- **CPU mimarisi:** C++ kodunda ISA'ya özgü intrinsic yok (`immintrin` / NEON yok; SIMD yalnız WASM `simd128`'de).
  Linux `native` ve `vulkan` derlemeleri `-Dlinux-arch=aarch64` ile Raspberry Pi 5 için çapraz derlenir
  (`tools/build.py` `arch="aarch64"`); `tests/test_build_arm64.py` çıktıların AArch64 ELF olduğunu denetler. Pi'de
  çalıştırma ve V3D Vulkan ölçümü bekliyor.
- **KURAL (2026-12-08, sahibinin kararı): sayılar specialization constant, yapı makro.** Bir çekirdekte döşeme boyu,
  iş grubu iş parçacığı sayısı, iş parçacığı başına satır/token, sorgu satırı sayısı gibi **saf sayılar**
  `layout(constant_id = k) const uint ... = <RX 6700 XT değeri>;` (iş grubu boyu `local_size_x_id`) olur; türetilmiş
  değerler (`kBN = kTN * ...`, paylaşımlı dizi boyları, yerel dizi boyları, döngü sınırları) bu sabitlerden ifadeyle
  yazılır. **Makro** (`#ifdef` / `-D`, ayrı SPIR-V) yalnızca kodun yapısı değişiyorsa: veri türü (BF16/F32 ağırlık,
  FP16/FP32 birikim), farklı algoritma ya da yükleme düzeni, gereken eklenti (subgroup, tamsayı nokta çarpımı, cooperative
  matrix). Gerekçe: tek SPIR-V her cihaza her değeri verir (llama.cpp Vulkan'ın `warptile` düzeni), exe şişmez,
  ayar yeniden derlemesiz çalışma anında yapılır. glslang'ı `-s -V` ile, `spirv-opt` olmadan çalıştırıyoruz; yani
  döngü açma ve sabit katlama zaten sürücüde yapılıyordu ve specialization sabitleri sürücüde, boru hattı
  oluşturulurken sabite dönüşür. Bu yüzden hız kaybı beklenmez, yine de her dönüşüm RX 6700 XT'de eski/yeni A/B ile
  ölçülür. Ölçüm kayıp gösterirse o çekirdek sabit değerine geri döner ve bulgu buraya yazılır.
  Ana makine her sabit kümesini `constexpr` bir `...Valid()` işleviyle denetler (shader'daki eski `#error`'ların
  yerine), varsayılan için `static_assert` yazılır, ızgara hesabı aynı `Tuning` alanından gelir. Yeni çekirdekler bu
  kurala göre yazılır; gözden geçirmede (review) sabit gömülü sayı bulunursa düzeltilir.
- **Geçici ilke (makro değişkeleri, 2026-12-08 öğleden önce):** GPU yasakken "RDNA2'de hız değişmez" ancak
  varsayılan SPIR-V'nin `main` ile bayt bayt aynı kalmasıyla GPU'suz kanıtlanabiliyordu; bu yüzden ilk değişkeler
  ayrı makro derlemeleriydi (`scratch/spirv_compare.sh REF WORKTREE`, `main`'in 181 shader'ı aynı). Ana makine
  tarafındaki `static_assert`'ler (`SameAsOld`, `kDefaultGemmTile == kBf16GemmTile`) kalır. Yukarıdaki kural bu
  değişkeleri specialization sabitleriyle değiştirir.
- **`Tuning::gemm_tile` (FP16 GEMM `mul_mm_bf16_f16` / `mul_mm_f32_f16`):** sabitler 0 = iş parçacığı
  (`local_size_x_id`), 1 = döşeme (satır = token), 2 = log2(token yönünde iş parçacığı); geçerlilik
  `GemmTileValid()`: 16–128 arası ikinin kuvveti, iş parçacığı = 2 × döşeme, paylaşımlı bellek
  `GemmSharedBytes()` cihazın `maxComputeSharedMemorySize`'ına sığmalı (128 döşeme 16,9 KB; Vulkan yalnız 16 KB'ı
  garanti eder, V3D'de 128 reddedilir). Varsayılan 64 her ailede; küçük döşemeler küçük iş grubu / LDS cihazları,
  128 büyük GPU'lar için aday. `tests/test_vk_f16_gemm.py::test_fast_gemm_tile_variants` 64, 16 ve 128'i 150
  tokende (tam + kısmi döşemeler) sınar; Lavapipe'ta mutasyon denetimi (`scratch/gemm_mutation.sh`: ana makine
  ızgarası 64'e zorlanınca 16 durumu düşüyor) değerin shader'a gerçekten indiğini gösterdi. `bias_gelu.comp` da
  tek SPIR-V (`local_size_x_id = 0`, varsayılan 256). Aile başına seçim ölçümle yapılacak.
- **`Tuning::mmq_threads / mmq_tm / mmq_tn` (int8 MMQ `mul_mmq_q4k/q5k/q6k/q8_0`):** sabitler 0 = iş parçacığı =
  iş grubu başına satır (her iş parçacığı bir ağırlık satırı yükler), 1 = iş parçacığı başına token (`kTN`),
  2 = iş parçacığı başına satır (`kTM`); iş grubu `threads × (tm · tn)` döşemesini hesaplar. `MmqTileValid()`:
  `threads` 32–256 arası ikinin kuvveti, `tm` ≤ 8 ikinin kuvveti, `tn` ≤ 16, q6k/q8_0'ın Q8_1 hazırlama döngüsü
  tam bölünür (`tm·tn·36 % threads == 0`); `MmqSharedBytes()` (en kötü q6k: 128×32'de 25 KB) cihaza sığmalı.
  Varsayılan RX 6700 XT değeri (128 × 32, 4 × 8; RESEARCH 11.8). **Bulgu:** bu varsayılan, Vulkan'ın garanti ettiği
  16 KB paylaşımlı belleğe sığmıyor; böyle cihazlarda (Pi 5 V3D dahil) MMQ boru hattı oluşamıyor ve tüm DP4A grubu
  kapanıyordu. `TuningFor` artık 16 KB cihazlara 64 × 16 (4 × 4, ~12 KB) verir. Lavapipe'ta (32 KB) 256 satır
  reddedilir. Test: `tests/test_vk_q8_0_mmq.py::test_vulkan_q8_0_mmq_tile_values` (64 × 16 ve 128 × 64, 300 satır ×
  70 token) ve `tests/test_vulkan_qwen35.py::test_vulkan_fast_mmq_tile_values` (Q4_K/Q5_K/Q6_K, 128 × 64).
  `scratch/mmq_mutation.sh`: ana makine ızgarası 128 × 32'ye zorlanınca 64 × 16 durumu düşüyor (128 × 64'te fazladan
  iş grubu yalnız aynı değeri yazdığından o durum geçer, beklenen).
- **`Tuning::matvec_rows` (decode matvec'leri: `linear_q4k/q5k/q6k/q8_0`, `linear_iq` türleri, bunların `_dp4a`
  sürümleri, `linear_iq4_xs_dp4a`, `gate_up_q4k[_dp4a]`, `qkv_q4k[_dp4a]`, `moe_iq`):** iş grubu başına satır,
  sabit 0 (`local_size_y_id`); satır başına 32 kanal yapısal olduğundan sabit kalır. `MatvecRowsValid()`: 1–16 arası
  ikinin kuvveti (`gate_up_q4k_dp4a`'nın Q8_1 bloğu başına iş grubu sayacı için 32'yi bölmeli), `32 × satır` cihaz
  sınırında; ızgara `MatvecGroups()`. Varsayılan 4 (eski `(rows + 3) / 4`). Test:
  `tests/test_vk_quant_types.py::test_vulkan_matvec_rows_per_workgroup` (1 ve 8, IQ4_XS) ve
  `tests/test_vulkan_qwen35.py::test_vulkan_fast_tuned_tiles` (DP4A matvec'ler, `matvec_rows=1`);
  `scratch/matvec_mutation.sh`: ızgara 4 satıra zorlanınca 1 durumu düşüyor.
- **`Tuning::mulmm_tile` (K-quant prompt GEMM `mul_mm_q4k/q5k/q6k` ve `mul_mm_q4k_f16/q6k_f16`; DP4A yokken ya da
  Q5_K `--fast` dışı):** FP16 GEMM ile aynı iş parçacığı düzeni (sabit 0 = 2 × döşeme, 1 = döşeme; `GemmTileValid`),
  paylaşımlı bellek `MulMmSharedBytes()` = 2 × 32 × (döşeme + 1) × 4. **Bulgu:** varsayılan 64 döşeme 16,6 KB ister,
  Vulkan'ın garantisi olan 16 KB'ı aşar; `mul_mm_q4k` zorunlu boru hattı olduğundan böyle bir cihazda `Init`
  tümden düşüyordu. `TuningFor` 16 KB cihazlara 32 verir. Test: `tests/test_vk_mul_mm_tiles.py` (döşeme 16; üç FP32
  ve iki FP16 çekirdek, 100 satır × 70 token); `scratch/mulmm_mutation.sh`: ızgara 64'e zorlanınca düşüyor.
- **`Tuning::fa_rows` (FlashAttention `attention_fa_f16[_d256]`, `attention_fa_kv8[_d256]`, `rel_attention_fa`):**
  iş grubu başına sorgu satırı, sabit 0; `FaRowsValid()`: 16, 32 ya da 64 (128 iş parçacığı = 16 satır grubu × 8
  kanal). Varsayılan 32. Ana makine `tokens_per_group = fa_rows / group` ve `group <= fa_rows` denetimini aynı
  alandan alır. Test: `tests/test_vulkan_inference.py::test_vulkan_flash_attention_rows16_matches_serial`.
- **Çekirdek başına paylaşımlı bellek denetimi (isteğe bağlı büyük çekirdekler):** `Spec::shared_bytes`, shader'daki
  `shared` dizilerinden hesaplanır (`FaSharedBytesD128/D256`, `RelFaSharedBytes`, `kDecSharedBytes`;
  `static_assert`'ler shader yorumlarındaki toplamlarla eşleşir). Cihaza sığmayan çekirdek **tek başına** atlanır
  (boru hattı boş kalır, `UseFlashAttention` / `dec_pipe_ready` / rel yolları yedek yola düşer). Önceden sığmayan bir
  çekirdek ya tüm FP16/DP4A grubunu kapatıyordu ya da sürücüye tanımsız davranış veriyordu. **Bulgu:**
  FlashAttention (~30 KB, satır 16'da bile > 16 KB) ve decode dikkati (`attention_dec_f16`, 16,5 KB: skor tamponu V
  ara toplamları için yeniden kullanıldığından 4 × 8 × 128 float sabit; saf sayı değil, yapı) 16 KB cihazlara
  (Pi 5 V3D) sığmaz; orada bölünmüş (`attention_split_f16`) ve seri yollar çalışır. Bunları 16 KB'a sığdırmak ayrı
  yapı işi (K/V döşemesi `kBk`'yı küçültmek, ara toplamları iki geçişte toplamak).
- **`Tuning::shared_limit` (bayt; 0 = cihazınki):** cihazı daha küçük paylaşımlı belleğe sahipmiş gibi gösterir:
  varsayılanlar (`TuningFor`) o boya göre yeniden seçilir, sonra geçersiz kılmalar yeniden uygulanır
  (`ApplyDeviceTuning`). Böylece 16 KB'lık bir cihaz (Vulkan alt sınırı, V3D) Lavapipe'ta taklit edilir:
  `tests/test_vulkan_inference.py::test_vulkan_small_shared_memory_falls_back_per_kernel` 300 token + decode'u
  `shared_limit=16384` ile koşar; FA ve decode dikkati çalışmaz, FP16 GEMM çalışır, logit'ler seri çekirdekle aynı.
  `scratch/fa_mutation.sh`: FA ızgarası 32'ye zorlanınca satır 16 testi, sığma denetimi kapatılınca 16 KB testi düşer.
- **Henüz sabit sayılı kalanlar (sıradaki dönüşümler):** `full_attention_f16` satır sayısı (`main`'deki deney
  bitince), `rel_attention_dec` / `attention_dec_f16` dilim boyu (yapı işiyle birlikte), `mul_mm_bf16` (FP32 BF16 GEMM),
  `moe_mm`, `moe_dec` (`WAVES` makrosu), `gated_delta_net`, normlar ve eleman bazlılar
  (`rms_norm`, `layer_norm`, `silu_mul`, `softcap`, ... 256 iş parçacığı). Envanter: `local_size_x = <sayı>` geçen
  her shader.
- **GCN3 / Polaris (`gfx803`, RX 580) ön hazırlığı:**
  - **Donanım hızlandırmalı DP4A denetimi (`AllowIntDot`):** Vulkan 1.3 sürücüleri (ör. GCN3/Polaris üzerinde Mesa
    RADV) `VK_KHR_shader_integer_dot_product` özelliğini yazılımsal öykünmeyle `VK_TRUE` bildirebilir. Gerçek
    GPU'larda (`!is_cpu`) `VkPhysicalDeviceShaderIntegerDotProductProperties::integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE`
    şartı aranır; böylece GCN3 (RX 580) yavaş öykünmüş DP4A/MMQ yerine yerel FP16/FP32 yolunu kullanır.
    `ODANA_VK_FORCE_INT_DOT=1` ile A/B ölçümü için zorlanabilir; `ODANA_VK_NO_INT_DOT=1` kapatır; CPU aygıtları
    (Lavapipe) test kapsamı için öykünmüş DP4A'ya izin vermeye devam eder.
  - **Wave64 matvec indirgemesi (`subgroupClusteredAdd(..., 32u)`):** 14 matvec çekirdeği (`linear_*`,
    `gate_up_q4k*`, `qkv_q4k*`, `moe_iq`) `gl_SubgroupSize == 32u` iken `subgroupAdd`, `gl_SubgroupSize >= 32u`
    (GCN3 wave64) iken bariyersiz ve LDS'siz `subgroupClusteredAdd(..., 32u)` (GCN3 DPP / `ds_swizzle`), `< 32`
    alt gruplarda (Lavapipe / V3D / Intel) ise mevcut paylaşımlı bellek yedeğini kullanır. RDNA2 (wave32) kod
    üretimi değişmez.
  - **Yapay `gcn3` / `polaris` / `amd-gcn` profili (`vk_plan.cpp`):** `--plan` ve `tools/onboard.py` için sabit
    wave64, 32 KB LDS, `fp16=true` (GCN3 yerel 1× paketsiz FP16 VALU), `int_dot=false`, 256 GB/s (RX 580 GDDR5)
    nominal bant genişliği profili.
- **Sonraki adımlar (bu bölümün uzantısı):** kalan büyük çekirdeklerin döşeme boyları (`mul_mm_bf16_f16`, `mul_mmq_*`,
  `full_attention_f16` satır sayısı) aynı yolla `Tuning`'e; ölçüm düzeneklerinden (`fa_vision_bench.py`, `--bench`)
  otomatik ayar (autotune) ile aile tablosunun doldurulması.

### 5.3.12 Tembel bariyer: bağımsız dispatch'ler örtüşür (2026-12-10)

**Sorun:** her işlem kendi dispatch'inden sonra tam bir compute→compute bariyeri kaydediyordu (`Barrier()`), işlemler
birbirinden bağımsız olsa bile (Inkling'de k ve v kısa konvolüsyonları, mesaj ve dikkat `DepthMix`'leri, ...).
Bariyer GPU'yu boşaltır; küçük dispatch'lerde süre bundan oluşur. `LinearMany` (5.3.8) aynı fikrin elle yapılmış hâli
ve Inkling decode'unu %7,7 hızlandırdı (RESEARCH 30.1).

**Tasarım (yalnız Vulkan arka ucu; model ve arayüz değişmez):**
- `Barrier()` bariyeri hemen kaydetmez, **bekleyen** olarak işaretler (`barrier_pending_`).
- Her dispatch tamponlarını kaydedilmeden hemen önce `BindBuffers`'ta bağlar. Orada: bekleyen bir bariyer varsa ve
  bu dispatch, son kaydedilen bariyerden beri bağlanmış bir tampona (`touched_`) dokunuyorsa bariyer kaydedilir
  (`EmitBarrier`, `touched_` boşalır). Dokunmuyorsa bariyer atlanır ve iki dispatch örtüşebilir.
- Okuma/yazma ayrımı yapılmaz: ortak herhangi bir tampon bariyer ister (RAW, WAR, WAW hepsi kapsanır; aynı ağırlığı
  okuyan iki dispatch gereksiz yere bekler, bu nadir).
- Dispatch dışındaki her komut ve sınır bekleyen bariyeri önce kaydeder: `SubmitCurrent` (komut tamponu sonu; bariyer
  gönderim sırasıyla sonraki tampona da etki eder), `HostReadBarrier`, `TransferBarrier` (kendisi tam bariyer;
  bekleyeni ve `touched_`'ı siler). Kopyalar zaten `Flush` ya da `TransferBarrier` arasında kaydediliyor.
- Erken gönderim (5.3.7) **istenen** bariyerleri sayar, ritmi değişmez.
- Profil açıkken kapalıdır (zaman damgaları dispatch başına); `ODANA_VK_LAZY_BARRIER=0` kapatır (hata ayıklama, A/B).
- Ortak ara tampon örtüşmeyi engeller: `DepthMix` kısmi toplamları dönüşümlü iki tampon (`depth_partials_[2]`), böylece
  ardışık bağımsız karışımlar (Inkling'de mesaj ve dikkat) örtüşür.

**Doğruluk:** aynı tamponu paylaşmayan iki dispatch arasında veri bağımlılığı olamaz (tüm erişim bağlı tamponlardan);
bariyerin yalnız bu durumda atlanması sonucu değiştirmez. Testler: tüm Vulkan testleri tembel bariyerle (varsayılan)
geçmeli; ölçüm, Lavapipe'ta küçük Inkling decode'unda istenen bariyerlerin ~%21'inin atlanabildiğini gösterdi
(`scratch/barrier_count_run.sh`).

### 5.4 Sonra değerlendirilecek: WebGPU f32

WebGPU var ama `shader-f16` yoksa (Windows eski kart, Chrome < 155 Linux) aynı çekirdekler WGSL'de f32 ile yazılabilir.
WebGL2 de bu durumda çalıştığı için öncelik düşük. Karar ölçüm sayfasındaki WebGPU f32 sayısına göre verilir.

## 6. Oturum ve önek önbelleği

Panel her turda bütün konuşmayı gönderir. Tam dikkat katmanlarında KV önbelleği öneki doğrudan yeniden kullanır.
Tekrarlayan katmanlarda (DeltaNet, kısa konvolüsyon) ise durum geri alınamaz: öneki kullanmak için o noktadaki durumun
bir kopyası gerekir.
- `Backend::{TensorBytes, ReadBytes, UploadBytes}` (`CpuBackend` + Vulkan `VkBackend`) ve
  `Model::{StateBytes, SaveState, RestoreState}` (`Qwen35`: DeltaNet `conv_state` + `state`; `Inkling2`: tüm döngü
  yuvalarındaki `k/v/attn/ffn_state` + kayan KV halkaları) uygulanmıştır. `ChatApi`, `system + tools` sınırında bir
  `sticky_cp_` ve yanıt öncesi konumlarda en fazla 3 adet `rolling_cps_` tutar.
- Yeni istek geldiğinde en uzun ortak öneke ait anlık görüntü geri yüklenir (`Engine::RestoreState`), yalnız yeni/değişen
  son tokenler işlenir. Böylece OpenAI istemcileri eski `<think>` bloklarını mesaj geçmişinden çıkarsa bile önek
  yeniden baştan işlenmez.
- Yerelde sabit önek (sistem metni + araç tanımları) diske yazılıp açılışta yüklenebilir (H4):
  - **Model başına disk önbelleği:** sabit önekler (`system + tools`) ve isteğe bağlı son 1–2 oturum `model_hash + prompt_hash` anahtarıyla diske kaydedilir (`0..pos` KV satırları + tekrarlayan durum); toplam alan LRU kota ile sınırlanır (ör. `--cache-max-gb`).
  - **On-the-fly sıkıştırma:** SATA SSD (~500 MB/s) + çok çekirdekli CPU (~4–5 GB/s açma) için **CPU `zstd -1`** fazlasıyla yeterli ve basittir (yazma arka plan thread'inde, okuma SSD okumasının gölgesinde kalır; GPU sıkıştırmaya gerek yok). Gerekirse sıkıştırma oranını artırmak için öncesinde GPU'da küçük bir **`scale-split`** (`kQ8` ölçeklerini `int8` yükünden ayırma) / **`byte-shuffle`** (FP32/FP16 üst baytlarını yan yana dizme) geçişi eklenir; uygulamadan önce gerçek bir Qwen3.5 checkpoint dökümünde ham vs düzenlenmiş `zstd -1` oranı ölçülür.
  - **Görsel isteklerde önek:** `ChatApi` içinde görsel içeren isteklerde `prefix_bytes = 0` yapmak yerine ilk görüntüye kadar olan önek (`system + tools`) önbelleklenmelidir.

## 7. Nicemleme biçimleri

Motor bugün GGUF'u olduğu gibi okur. GGUF bir kap dosyasıdır; kaliteyi nicemleme yöntemi ve uygulamanın doğruluğu
belirler (bölüm 8). Model yükleme `config` katmanından (bölüm 4.1) geçtiği için başka bir kap (ör. safetensors ile
FP8/AWQ ağırlıkları) ileride yeni bir okuyucu ve tür eklemekle gelir; grafik kodu değişmez. Hangi nicemlemenin
dağıtılacağı ölçümle seçilir (BF16'ya karşı KL ıraksaması + panel puanı). Her tür için:
- **CPU:** blok düzenini doğrudan okuyan bir `matvec`/`matmul` çifti. Tanımlar llama.cpp'nin `ggml-common.h` ve
  `ggml-quants.c` dosyalarıyla birebir aynı.
- **WebGL2:** yükleme sırasında kayıpsız yeniden paketleme + aynı dokuyu okuyan gölgelendirici.

Etkinleştirmeler blok başına 8 bit nicemlenir (llama.cpp'nin `Q8_K`/`Q8_0` yaklaşımı). Bu bilinen ve ölçülmüş bir
doğruluk kaybı; referansla karşılaştırma bunu ayrıca gösterir (bölüm 8).

`kernels/q4.cpp` şimdilik basitleştirilmiş bir 4 bitlik blok biçimi kullanıyor (Q4_0 benzeri, ayrı f32 ölçek). Amacı
yalnızca hız ölçmek; GGUF türleri motor aşamasında eklenecek.

## 8. Doğruluk stratejisi

Referans **llama.cpp**'dir: aynı GGUF, aynı prompt. **Ama tek referans değildir (2026-12-05 kararı):** yeni
mimarilerde llama.cpp'nin kendisi hatalı olabilir; o zaman onun hatasını kopyalarız. Bu yüzden:
- Küçük modellerde Hugging Face transformers ile CPU'da **BF16 referans** çıktısı alınır; nicemlenmiş model ona karşı
  **KL ıraksaması ve perplexity** ile ölçülür (özellikle Qwen3.5 DeltaNet).
- Hangi nicemlemenin kullanılacağı ölçümle seçilir: her aday dosya için BF16'ya karşı bozulma ve panel puanı.
1. **İşlem testleri:** her çekirdek aynı girdide yavaş ama apaçık bir skaler uygulamayla karşılaştırılır. Ölçüm sayfası
   da ölçmeden önce bunu yapar.
2. **Katman testleri:** sabit bir promptta llama.cpp'nin ara tensörleriyle (`llama-eval-callback`) katman katman
   karşılaştırma; tolerans göreli 1e-2.
3. **Uçtan uca:** sabit 20 promptta ilk 64 açgözlü (greedy) tokenin llama.cpp ile aynı olması; olmayanlarda logit farkı
   raporlanır.
4. **Panel kapısı:** `scratch/panel_bench.py` kısa seti (`N1,N3,N8,N11`) motorla koşulur; puan wllama ve llama-server
   ile aynı aralıkta olmalı.

### 8.0 Hassasiyet ve determinizm kuralı (2026-12-05 kararı)
- **Test / CI kapısı (değişmez):** `exact` (tam FP32) yolu CPU referansına karşı `1e-3` toleransı ve birebir açgözlü
  token şartıyla sınanır; amacı indeks, sınır ve döşeme hatalarını yakalamaktır. Test gevşetilmez.
- **Üretim varsayılanı:** `fast` yolu (FP16 KV + DP4A `Q8_1` + FP16 GEMM — aynı GPU'da koşular arası bit-bit
  tekrarlanabilir) gerçek modelde `exact`/BF16 referansına karşı **KL ıraksaması (`< 0,01`)** ve `panel_bench.py`
  puanından geçtikten sonra varsayılan olur; `exact` ise hata ayıklama ve doğrulama bayrağı (`--exact`) olarak kalır.

Testler GPU'suz da koşabilmeli. CPU arka ucu her ortamda referans olarak kullanılır. WebGL2 testleri doğruluk için
Chromium'un yazılım WebGL'iyle (SwiftShader) küçük boyutlarda koşar; hız ölçümü yalnız gerçek makinede yapılır.

### 8.0.1 Büyük modellerde doğrulama: CPU'da uçtan uca koşmak yetmez (2026-12-05 kararı)

Sorun (sahibi): model büyüdükçe skaler CPU referansında tam modeli koşmak hem yavaşlar (4B'de token başına saniyeler)
hem de üretimde koşan GPU yolunu sınamaz. CPU referansı **küçük girdilerin** hakemidir; büyük modelin doğruluğu
başka katmanlarda kanıtlanır:

| Katman | Ne | Hakem | Nerede koşar |
|---|---|---|---|
| T1 Minik sentetik model | Gerçek mimarinin bütün tensör adları, türleri ve katman düzeni; minik boyutlar, rastgele ağırlık (`tests/tiny_<arch>.py`) | Bağımsız numpy oracle'ı (`tests/<arch>_reference.py`, float64, gguf-py ile açılmış ağırlıklar) | Her arka uç; CI'da saniyeler |
| T2 Gerçek ağırlık dilimi | Gerçek GGUF'un ilk `L` katmanı (Qwen3.5'te `L = 4`: üç DeltaNet + bir dikkat) + çıkış katmanı; `block_count` geçersiz kılınarak | Aynı numpy oracle'ı, gerçek ağırlıklarla | CPU ve GPU; dakikanın altında |
| T3 Uçtan uca altın çıktı | Tam model, sabit promptlar | llama.cpp'den bir kez alınmış altın dosyası: ilk 64 açgözlü token + her konumda ilk 20 logit (`tests/golden/`, küçük JSON; model dosyası değil) | Yalnız hızlı arka uç (Vulkan `exact`), `real_models` işaretli |
| T4 Kalite | KL `< 0,01` ve panel puanı (bölüm 8.0) | BF16 / `exact` | Gerçek GPU, elle |

- T1 indeks, sınır ve formül hatalarını yakalar; T2 gerçek dağılımları (aykırı aktivasyonlar, gerçek nicem türleri)
  ekler ama tam model maliyetini ödemez; T3 bütün modeli GPU'da llama.cpp'ye bağlar. CPU'da tam büyük model yalnız
  bir kez, elle, "Paris" gibi bir duman testi olarak koşulur.
- Oracle bağımsızdır: C++ koduyla ortak kod paylaşmaz; formüller bölüm 2'deki matematikten (llama.cpp ve HF kaynaklı)
  yazılır. İki uygulama aynı hatayı ancak belge yanlışsa yapar; onu da T3 yakalar.
- T2 ve T3 için gereken araçlar: `block_count` geçersiz kılma (bölüm 4.1 `override-kv`'nin ilk kullanımı) ve
  altın dosyası üreten betik (`scratch/` altında, llama.cpp `llama-cli`/`llama-eval-callback` ile). İlk sürümde T1 ve
  CPU duman testi var; T2 ve T3 sıradaki adım.

**Qwen3.5 için T2 ve T3 (2026-12-06).**

```mermaid
flowchart LR
    G["Qwen3.5-4B-Q4_K_M.gguf<br/>(~/models, kopyalanmaz)"] -->|"block_count=int:4"| ENG["odana CPU motoru<br/>(ilk 4 katman)"]
    G -->|"layers=4"| ORC["numpy oracle, float64"]
    ENG & ORC --> T2{{"T2: test_qwen35_slice.py<br/>logit göreli hata"}}
    G --> LS["llama-server b12628<br/>/completion, temperature 0, n_probs 20"]
    LS -->|"scratch/qwen35_golden.py"| GJ["tests/golden/qwen35-4b-q4km.json<br/>(token kimlikleri + ilk 20 olasılık)"]
    G --> VK["odana Vulkan exact"]
    GJ & VK --> T3{{"T3: test_qwen35_golden.py"}}
```

- **T2** (`tests/test_qwen35_slice.py`, `real_models`): ~8 tokenlik prompt + birkaç açgözlü decode adımı; motor ve
  oracle aynı ilk 4 katmanı koşar, her adımın logitleri `max|motor − oracle| / max|oracle|` ile karşılaştırılır. Tolerans
  ölçülen hatadan türetilir (değeri ve ölçümü test dosyasında); minik modelin 1e-5'inden gevşek olabilir çünkü gerçek
  aktivasyonlar ve 2560 boyutlu toplamlar float32 yuvarlamasını büyütür, ama ölçülenin ~10 katından gevşek olmaz.
  Ölçülen (2026-12-06, 10 tokenlik prompt + 3 adım): 2,3e-6 … 3,4e-6 → tolerans 3e-5. Test ~32 s sürer, en çok
  ~12 GB RAM ister (neredeyse hepsi oracle'ın float64 gömme matrisi).
- **T3** altın dosyası llama.cpp'den bir kez alınır: sabit promptlar (İngilizce + Türkçe), ham token kimlikleriyle
  (iki motorun tokenleştirici farkı karşılaştırmaya girmesin), açgözlü, konum başına üretilen token + ilk 20 aday ve
  olasılıkları. Dosyada llama.cpp sürümü, model dosyasının adı ve SHA-256 öneki yazılır; farklı dosyayla test atlanır.
  Karşılaştırma: llama.cpp'nin aktivasyonları `Q8_K`'ya nicemlemesi yüzünden logitler birebir tutmaz. Motor, promptun
  ardından llama.cpp'nin açgözlü tokenleriyle **öğretmen zorlamalı** (teacher forcing) ilerler; böylece yakın bir
  beraberlikte sıra değişse de bütün konumlar karşılaştırılır. Her konumda: (a) llama.cpp'nin ilk 20 adayı üzerinde
  (iki taraf da bu 20'ye yeniden normalize) `KL(llama.cpp ‖ biz)` sınırın altında: ana ölçüt, farkı tokenin
  olasılığıyla tartar; (b) bu 20 adayın her birinde mutlak olasılık farkı sınırlı; (c) açgözlü token aynı, değilse
  llama.cpp'nin ilk iki adayı arasındaki fark `2 × (b)` sınırından küçük (yakın beraberlik). Sınırlar CPU motorunun bu
  altın dosyasına karşı ölçülen değerlerinden türetilir; değerleri ve ölçüm test dosyasında.
- İlk ölçüm (2026-12-06, CPU motoru, `en_capital` 14 konum): konum başına KL20 en çok 0,0076, büyüklüğü konumla
  artmıyor; büyük olasılık farkları (en çok 0,05) yalnız llama.cpp'nin de kararsız olduğu konumlarda (ilk aday
  0,2-0,3). Bu, nicemleme gürültüsüne uyar; kayan bir hataya (ör. bölüm 2.1'deki doğrulanmamış IMROPE eşdeğerliği)
  değil. Ayrıntı: `scratch/qwen35_golden_stats.py`.
- T3 Vulkan'ı hedefler; `odana_model_load_override(path, "", 1)` `qwen35`'i kabul edene kadar test yükleme hatasıyla
  atlanır (yalnız "desteklenmiyor" hatasında; başka hata testi düşürür). Düzen CPU motorunda sınanabilir
  (`ODANA_GOLDEN_BACKEND=cpu`, `ODANA_GOLDEN_PROMPTS`, `ODANA_GOLDEN_TOKENS`; tam 4B CPU'da token başına ~3,5 s).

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

### 10.1 Sayfanın yapısı

Kaynak `probe/` altında ayrı dosyalardır; `tools/build.py probe` bunları tek bir `dist/probe.html`'e gömer (CSS, JS ve
iki WASM base64 olarak). `file://`'da `fetch` ve ES modülleri çalışmadığı için hepsi klasik betik. Çalışanlar Blob
URL'sinden açılır (`file://`'da çalışır, 2026-12-04'te denendi); kaynakları sayfadaki `text/plain` betik etiketlerinden
okunur, WASM baytları ilk mesajla gönderilir.

| Dosya | Görevi |
|---|---|
| `index.html` | İskelet: durum listesi, özet tablo, "JSON kopyala" düğmesi, `<pre id="result-json">` |
| `style.css` | Görünüm (açık/koyu tema) |
| `q4_reference.js` | Skaler JS referansı (`quantizeQ8` float32 adımlarıyla birebir, `matvecQ4`, `matmulQ4`), sabit tohumlu xorshift |
| `wasm_kernel.js` | `Q4Kernel`: bir WASM örneğini sarar (alloc, put, quantize, matvec, matmul). Ana iş parçacığı ve çalışanlar ortak kullanır |
| `worker.js` | Çalışanın mesaj işleyicisi (`init`, `bench_matvec`, `bench_matmul`, `matvec`, `sync_setup`, `sync_phase`, `sync_local`, `echo`) |
| `env.js` | Ortam bölümü |
| `cpu.js` | Çalışan havuzu, CPU öz testi, CPU ölçümleri, bölme denetimi, senkron benzetimi |
| `webgl2.js` | WebGL2 Q4 gölgelendiricileri (matvec ve 4 tokenli matmul), öz test, ölçümler |
| `webgpu.js` | WGSL Q4 matvec (f32), öz test, ölçüm |
| `main.js` | Bölümleri sırayla koşar (biri çökerse diğerleri sürer), tahminleri hesaplar, sonucu gösterir |
| `result.schema.json` | Sonuç JSON'unun şeması (JSON Schema 2020-12); testler sonucu buna göre doğrular |

Mod adres çubuğundaki `#` ile seçilir: boş = tam ölçüm (gerçek Qwen3.5-4B boyutları), `#quick` = testler için küçük
boyutlar. `sections=webgl2,webgpu` yalnız o bölümleri koşar (ortam her zaman koşar). Bitince `document.body.dataset.state`
`done` olur ve sonuç `window.OdanaProbe.result`'ta durur.

### 10.2 Ölçümler

| Bölüm | Nasıl |
|---|---|
| CPU öz testi | Her derleme (simd, relaxed) ana iş parçacığında küçük tek sayılı boyutlarda (37 satır, 5 blok) JS referansıyla: `quantize_q8` birebir, matvec/matmul `hata ≤ 1e-5 · Σ\|terim\|`. Öz testi geçmeyen derleme ölçülmez |
| CPU matvec / matmul | Her çalışan kendi WASM belleğinde kendi matris dilimini tutar ve en az `seconds` süre çalışır. GB/s = Σ (çalışan başına okunan ağırlık + ölçek baytı / süre). matmul 64 tokenle, GFLOP/s = 2 · satır · sütun · token / süre. Koşular: her geçerli derleme için 1 çalışan, ardından en iyi derlemeyle çekirdek sayısının yarısı ve tamamı. Tam modda toplam matris ≈ 168 MB (L3'ten büyük) |
| Bölme denetimi | Aynı matris N çalışana (a) çıktı satırlarına göre bölünür: birleştirilen sonuç tek çalışanınkiyle **birebir** aynı; (b) bloklara göre (indirgeme) bölünür: kısmi toplamların toplamı `≤ 1e-5 · Σ\|terim\|` |
| Senkron benzetimi | Qwen3.5-4B katman boyutları (bölüm 2.1) çalışanlara bölünür (bölüm 5.1). Bir token = 32 katman × 2 senkron; her senkronda ana iş parçacığı x'i (2560 float) gönderir, kısmi toplamları toplar. Bellekte 4 farklı katman tutulur ve sırayla kullanılır (önbellekten okuma iyimserliğini azaltmak için). DeltaNet/dikkat hesabı yok (matvec'lere göre küçük). Raporlanan: `token_ms` (senkronlu), `compute_ms` (aynı iş, mesajsız), `sync_roundtrip_us` (boş 10 KB gidiş-dönüş) |
| WebGL2 | Bölüm 5.2'deki düzen: `RGBA32UI` ağırlık (texel = blok), `R32F` ölçek, `RGBA32F` x (satır = token), `RGBA32F` çıktı. x, CPU'nun Q8 değerlerinden açılmış float olarak verilir; öz test CPU çekirdeğiyle `≤ 1e-4 · Σ\|terim\|`. Süre: K çizim + 1 piksel `readPixels` (bekletir) / K. `draw_us`: 1×1 boş çizimin maliyeti |
| WebGPU | Aynı blok düzeni depolama tamponlarında, satır başına bir iş parçacığı (64'lük gruplar), f32 hesap. Öz test `≤ 1e-4`. Süre: K dispatch + `onSubmittedWorkDone` |
| Tahminler | `decode_tok_s_cpu = 1000 / token_ms` (çıkış katmanı hariç); `prompt_6k_s_* = 6000 · 8 GFLOP / matmul hızı`; `decode_tok_s_webgl2 = matvec GB/s / 2,7 GB` (bölüm 3) |

GPU çekirdekleri ilk sürümdür (satır başına bir parça/iş parçacığı, döşeme yok); sayılar bir **alt sınırdır**.

**Sahibi ölçmeden önce düzeltilecekler (P0, 2026-12-05 incelemesi) — dördü de yapıldı (2026-12-05):** mevcut testler
(çekirdek 34, ölçüm sayfası 18) yeşil kaldı; senkron benzetimi ayrıca `reduce_ms` (ana iş parçacığında toplama süresi)
raporlar. Yeni hız sayıları sahibinin ölçümüyle gelir.
1. `webgpu.js`: bir iş grubu bir satırın bloklarını paylaşır ve paylaşılan bellekte indirger (bitişik iş parçacıkları
   bitişik bloklar okur); satır başına tek iş parçacığı birleşmemiş okuma yapıyor ve GB/s'yi birkaç kat düşük
   gösterebilir.
2. `cpu.js` senkron benzetimi: `addPartials` düz `for` döngüsü ve önceden ayrılmış tek tamponla; JS toplama maliyeti
   `postMessage` maliyetinden ayrı raporlanır.
3. `kernels/q4.cpp`: relaxed yolda `xsum` etkinleştirme bloğu başına bir kez (nicemlemede) hesaplanır; `MatmulQ4` her
   ağırlık bloğunu bir kez açıp 4 tokende kullanır; `Dot16` akümülatörü zincirler.
4. `webgl2.js`: sıcak döngüde bölme/mod yerine kaydırma ve maske (bölüm 5.2).

`file://` sayfası yalıtımlı olmadığı için `performance.now()` kaba çözünürlüklü (gözlenen 0,1 ms adımlar). Bu yüzden tam
modda her ölçüm en az 0,5 s süren gruplar halinde yapılır; hızlı moddaki sayılar yalnız sayfanın çalıştığını gösterir.

### 10.3 Sonuç JSON'u (`schema_version` 1)

Tam tanım `probe/result.schema.json`'da. Üst düzey alanlar:

| Alan | İçerik |
|---|---|
| `schema_version`, `mode` (`quick`/`full`), `started_at`, `duration_s` | Koşu bilgisi |
| `env` | `user_agent`, `platform`, `cores`, `device_memory_gb`, `cross_origin_isolated`, `shared_array_buffer`, `relaxed_simd`, `webgl2 {available, renderer, vendor, max_texture_size, color_buffer_float}`, `webgpu {available, vendor, architecture, description, is_fallback, shader_f16}` |
| `cpu` | `self_test {simd, relaxed}` (her biri `{ok, max_rel_error, error}`), `runs [{build, workers, matvec_gbps, matmul_gflops}]`, `split_check {workers, column_split_equal, row_split_max_rel_error, ok}`, `sync_sim {build, workers, shape, layers, syncs_per_token, token_ms, compute_ms, sync_roundtrip_us}`, `error` |
| `webgl2` | `available`, `self_test {ok, max_rel_error, error}`, `matvec_gbps`, `matmul4_gflops`, `draw_us`, `error` |
| `webgpu` | `available`, `self_test`, `matvec_f32_gbps`, `error` |
| `estimates` | `decode_tok_s_cpu`, `prompt_6k_s_cpu`, `decode_tok_s_webgl2`, `prompt_6k_s_webgl2` (ölçülemeyen `null`) |

### 10.4 Testler (`tests/test_probe.py`)

Sayfa `tools/build.py` ile geçici klasöre derlenir ve `file://`'dan `#quick` ile açılır. Chromium GPU'suz: WebGL2
SwiftShader'da, WebGPU `--use-webgpu-adapter=swiftshader` ile yazılım adaptöründe (testler adaptörün `swiftshader`
olduğunu doğrular; değilse başarısız olur). `shader-f16`'lı ve WebGPU'suz durumlar sahte `navigator.gpu` ile denenir.

## 11. Karar kapısı ve aşamalar

| Aşama | İçerik | Çıkış ölçütü |
|---|---|---|
| 0a. Ölçüm (tarayıcı) | `probe/` | Üç makinede sonuç: Windows + AMD (ev), Linux + NVIDIA X11 (şirket), bir dizüstü |
| 0b. Ölçüm (yerel) | llama-server bayrakları (H1, H4) ve `llama-bench` (H2, H3) | `docs/SERVER_TUNING.md`'deki tablo dolu |
| Karar | Sayılara göre: WebGL2 ve/veya CPU çalışanları; yerel motor gerekli mi (llama-server **ve** vLLM/SGLang'e karşı, bölüm 1.2) | Tahmini 6k token prompt süresi ve çözümleme hızı panel için kabul edilebilir mi; yerelde ölçülmüş bir boşluk var mı |
| 1. Çekirdek | `gguf`, `tokenizer`, `chat`, `models/qwen35`, skaler referans arka uç | llama.cpp ile ilk 64 açgözlü token aynı (Qwen3.5 2B ve 4B) |
| 2. Hızlı arka uç | Karar verilen arka uç(lar), K-quant çekirdekleri | Bölüm 8.1-8.3 |
| 3. Panel | `assistant.js`'te arka uç seçimi, önek anlık görüntüleri | Bölüm 8.4 |
| 4. Aileler | Bonsai (`Q2_0` + FWHT), sonra Gemma 4, en son Inkling | Her aile için bölüm 8.3 |

## 12. Riskler

| Risk | Etki | Önlem |
|---|---|---|
| DeltaNet prompt işleme WebGL2'de çok çizim gerektirir | Prompt süresi, TDR | Baştan parçalı delta kuralı (bölüm 5.2); ölçümde çizim maliyeti ayrıca ölçülür |
| Doğruluk referansımız (llama.cpp) yeni mimaride hatalıdır | Hatayı kopyalarız | BF16 referansı + KL ıraksaması (bölüm 8) |
| Kapsam büyüdü (tarayıcı, yerel panel, kodlama ajanı, Pi) | Hiçbiri bitmez | Öncelik yerel LLM / kodlama ajanı performansı (bölüm 1.3); diğer hedefler ölçülmüş boşlukla |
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
  CLAUDE.md            yapay zeka ajanları ve geliştiriciler için ana kurallar
  AGENTS.md            Codex/Antigravity/diğer ajanlar için kısa giriş rehberi
  README.md            ne, durum, nasıl derlenir, yeni model ekleme
  build.zig            ana derleme sistemi (comptime shader tabloları dahil)
  core/                wasm32-freestanding C++20 çekirdek (ham pointersız)
    base/              Span, LoadLe/StoreLe, BitCast, heap
    gguf/              GGUF başlık ve tensör okuyucu
    quants/            nicemleme çözücüleri
    models/
      recipe.{h,cpp}       GGUF başlığından ModelRecipe çıkarımı
      graph_model.{h,cpp}  birleşik tarif yürütücü (qwen3, qwen35, gemma4, bonsai, yeni modeller)
      blocks/              yöntem odaklı yeniden kullanılabilir bloklar
                           (deltanet.h, ple.h, loop_control.h, sparse_attn.h, rel_attn.h)
      inkling2.*, dory2.*, qwen4exp.*  yalnız özel bütün-grafik kontrol akışı olanlar
  native/              yerel motor, CLI (--recipe/--plan/--tune), sunucu
    vulkan/            Vulkan arka ucu, vk_select, vk_plan, vk_shader_jit (RAM JIT)
    vulkan/shaders/    GLSL compute gölgelendiricileri ve fused_pointwise.comp şablonu
  web/, probe/         tarayıcı motoru ve donanım ölçüm sayfası
  kernels/             WASM SIMD ölçüm çekirdeği
  tests/               pytest takımı (GPU'suz Chromium / Lavapipe)
  tools/
    onboard.py         tek komutluk model onboarding (recipe → plan → tune → KL → bench)
    gen_shaders.py     bildirimsel shader üretici ve --check tutarlılık denetimi
    build.py           zig build sarmalayıcısı ve tek dosyalık HTML gömme
    make_release.py    yerel sürüm paketi
    run_tests.sh       standart test koşucusu
  docs/                ARCHITECTURE.md, HANDOFF.md, DEV_WORKFLOW.md, RESEARCH.md, quality.md
```

Genişletme:
- **Yeni nicemleme türü:** `core/quants/` altına çözücü, `quant_decode.glsl`'e mikro-çekirdek, `native/vulkan/vk_select.h`
  satırı ve `build.zig` `comptime` tablosuna kayıt; ardından `python3 tools/gen_shaders.py --check`.
- **Yeni noktasal/epilogue gölgelendirici birleşimi:** elle yeni `.comp` kopyalamak yerine `ShaderJit`
  (`native/vulkan/vk_shader_jit.{h,cpp}`, `/dev/shm` RAM-tabanlı) şablonlarını kullan.
- **Yeni işlem (yöntem):** `backend` arayüzüne bir metot, her arka uçta bir uygulama, işlem testi ve gerekiyorsa
  `core/models/blocks/` altında model adı içermeyen yeniden kullanılabilir bir başlık.
- **Yeni model mimarisi (bölüm 16.8 ve 18):** önce `tools/onboard.py` / `--recipe --json` çalıştır. `GraphModel`
  kapsıyorsa **0 satır C++**. Eksik yöntem varsa (`NEEDS_NEW_OP`) `core/models/<model>.{h,cpp}` yazmak yerine yalnız
  eksik yöntemi `core/models/blocks/` altına ekleyip `recipe.{h,cpp}` ve `graph_model.{h,cpp}`'ye bağla.
- **Yeni arka uç:** `backend` arayüzünü uygulayan yeni klasör; işlem testleri olduğu gibi koşar.

## 14. Derleme

Ana derleme sistemi **Zig 0.17.1 `build.zig`**'dir (`~/.local/opt/zig-x86_64-linux-0.17.1/zig`, artımlı, önbellekli ve
paralel; Vulkan SPIR-V gölgelendiricileri için `glslangValidator --vn` 16.7.0). `ZIG` ve `GLSLANG` ortam değişkenleri
yolları geçersiz kılabilir. Son kullanıcı bilgisayarında hiçbir şey derlenmez ya da kurulmaz: WASM baytları sayfaya
gömülü gelir.

```bash
ZIG=~/.local/opt/zig-x86_64-linux-0.17.1/zig
$ZIG build --prefix dist                    # kernels + core + native + web (artımlı)
$ZIG build vulkan --prefix dist ...         # libodana_vk.so + odana_vk (Linux)
$ZIG build vulkan-win --prefix dist ...     # odana_vk.exe (Windows çapraz derleme)
```

`tools/build.py` yalnızca `zig build`'i saran ince bir arayüzdür (pytest fikstürleri + tek dosyalık `probe.html` /
`engine_demo.html` gömme):
```bash
.venv/bin/python tools/build.py {kernels,core,native,vulkan,vulkan-win,web,probe}
```

WASM bayrakları (`build.zig`): `-target wasm32-freestanding -O3 -msimd128 -fno-exceptions -fno-rtti -Wall -Wextra
-Werror`, `max_memory = 4294901760` (4 GiB'dan bir sayfa eksik: tam 4294967296 bağlayıcıda taşma verir). Yerel ve
Vulkan hedeflerinde `-std=c++20 -fno-exceptions -fno-rtti -Wall -Wextra -Werror`.

### 14.1 Yerel sürüm paketi (2026-12-10)

Amaç: sahibin evdeki Windows kurulumuna (kodlama ajanları: Cline, OpenAI uyumlu istemciler) kopyalanıp çalışan,
kurulum gerektirmeyen bir klasör. `tools/make_release.py OUT_DIR` şunları üretir:

| Dosya | İçerik |
|---|---|
| `odana_server.exe`, `odana_vk.exe`, `odana_kernel_check.exe` | `build_vulkan_win` çıktısı (tek dosya, bağımlılıksız; Vulkan sürücüsü sistemde) |
| `start_inkling.ps1` | Inkling 2 Mini sunucusu: `--vulkan --fast --kv-q8 --ctx 65536 --port 8080 --alias inkling-2-mini`; model yolu ve bağlam parametre |
| `start_server.ps1` | Herhangi bir GGUF için aynı sunucu (parametreler: `-Model`, `-Ctx`, `-Port`, `-Alias`) |
| `BENIOKU.md` | Türkçe: başlatma, Cline ayarı, bilinen sınırlar, ölçülen hızlar |
| `VERSION.txt` | commit kısa hash'i, çalışma ağacı temiz mi, UTC tarih |

Model dosyaları pakete girmez; betikler modeli parametreyle alır. Paket `dist/`'e değil, verilen klasöre
yazılır. Test: `tests/test_make_release.py` (derleme taklit edilerek dosya düzeni, betik bayrakları, sürüm bilgisi).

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

## 16. Model bağımsız optimizasyon çerçevesi (tasarım, 2026-12-19)

**Sorun (RESEARCH 36–37).** Her yeni model (Qwen4 gecesi) ayrı bir elle optimizasyon turu istiyor. İşin yaklaşık üçte
ikisi modelin kendisinden değil, motorun beş eksiğinden çıktı:

| # | Eksik | Qwen4'te görülen | Literatürdeki karşılık |
|---|---|---|---|
| E1 | **Ölçülebilir hedef yok:** tavan boyuttan bağımsız alınıyor; profil küçük çekirdekleri yanlış ölçüyor (`TOP_OF_PIPE`) | "decode tavanın %42'si" yanlış ölçütle; ablasyon gerekti | Roofline; Top-Down |
| E2 | **Seçimler görünmüyor:** desteklenmeyen şekil sessizce yavaş ya da yanlış yola düşüyor | grup 8 → seri dikkat; 256 uzman → yanlış `moe_sort`; ayrı gate/up → GEMM yok | Optimization Coaching; JIT uçurumları |
| E3 | **Ayar problem başına değil, GPU başına tek** (`Tuning`) | split-K eşiği, `matvec_rows`, karo boyları elle | ATLAS; FFTW wisdom; MIOpen PerfDb |
| E4 | **Algoritma ile düzen iç içe:** her (işlem × tip × düzen) ayrı çekirdek; sabit sınırlar (`kDecMaxGroup`, `kMoeSortMaxExperts`) | ayrı gate/up için 20 yeni SPIR-V | Halide; BLIS |
| E5 | **Modeller arası regresyon kontrolü yok;** politika model adına bağlı (`if (qwen4)`) | Q8 KV ve uzman yerleşimi yalnız Qwen4'te | MongoDB değişim noktası (ICPE 2020) |

**İlke.** Yeni bir model yalnız **gerçekten yeni işlemleri** (QSA, GDN gibi) yazdırmalı. Yeni şekil, tip, düzen ya da
cihaz için kod değil, **veri** (ayar kaydı) ve **ölçüm** gerekir. Her seçim görünür; her hedef ölçülmüş, boyuta göre
tavana göredir.

```mermaid
flowchart LR
  M["Model grafiği<br/>(arka uçtan habersiz)"] -->|işlem çağrısı| K["OpKey<br/>işlem, tip, düzen,<br/>şekil sınıfı, cihaz"]
  K --> S["Seçici Select<br/>saf fonksiyon"]
  R["Uygunluk kuralları<br/>Eligible + gerekçe"] --> S
  DB[("Perf DB<br/>sistem + kullanıcı")] --> S
  T["Tuning varsayılanları<br/>+ ODANA_VK_TUNE"] --> S
  S --> C["Choice<br/>varyant + parametreler"]
  S --> L["Karar günlüğü<br/>fallback + gerekçe"]
  C --> D["Dispatch<br/>mekanik"]
  L --> P["--plan raporu"]
  D --> PR["Profil: OpKey başına<br/>süre, bayt, boyuta göre tavan"]
  PR --> LM["Kayıp ms sıralaması"]
  LM -->|ayar araması| DB
```

### 16.1 Problem anahtarı (`OpKey`) ve şekil sınıfları

- `OpKey` = { işlem (`enum class Op`: Linear, LinearMany, MoeExperts, Attention, ...), ağırlık tipi (ggml tipi),
  düzen (`enum class Layout`: ör. birleşik / ayrı gate-up), satır sınıfı, sütun sınıfı, token sınıfı, işleme özgü
  küçük alanlar (grup, uzman sayısı, baş boyu), hassasiyet (`exact` / `fast`), cihaz kimliği }.
- **Şekil sınıfları** sonsuz şekli sonlu anahtara indirir: satır/sütun ikinin kuvveti kovaları (`ceil(log2)`); token
  sınıfı `n = 1`, `2–7`, `8–63`, `64–511`, `≥ 512`. Küçük sayılabilir alanlar (grup, baş boyu) kovalanmaz. Sınıf
  fonksiyonları `constexpr` ve `static_assert` ile sınanır.
- Anahtarı her arka uç kendisi üretir (model anahtarı bilmez); tarayıcı arka uçları aynı yapıyı kullanır.

### 16.2 Seçici: saf seçim, mekanik dispatch (E2, E4)

- Bugün seçim, dispatch kodunun içindeki `if` zincirlerinde (`UseDecodeAttention`, `MoeSoftmaxFfn` içindeki
  `n >= kMoeGemmMinTokens`, split-K eşiği ...). Bunlar **saf** bir katmana taşınır:
  `native/vulkan/vk_select.{h,cpp}`: `Choice Select(const OpKey&, const DeviceFacts&, const Tuning&, const PerfDb*)`.
  Vulkan başlığı yok, GPU yok; `static_assert` ve CPU testleriyle sınanır.
- Her varyant bir **uygunluk kuralı** bildirir: `Eligibility Eligible(Variant, const OpKey&, const DeviceFacts&)` →
  `{ok, gerekçe}` (ör. "grup 8 > kDecMaxGroup 4"). Seçim sırası: Perf DB kaydı (uygunsa) → varsayılan kural (bugünkü
  sezgi, davranış değişmez) → genel yedek.
- **Yedek (fallback) bildirilir:** varyant tablosunda her varyantın bir sınıfı var (`kFast`, `kGeneric`, `kSerial`,
  `kHost`). `kFast` dışındaki her seçim **karar günlüğüne** yazılır, her anahtar için de bir kez stderr'e:
  `perf fallback: <işlem> <anahtar>: <seçilen> (<reddedilenler ve gerekçeleri>)`.
- **Sabit sınır kuralı:** bir çekirdekteki sabit sınır (grup, uzman sayısı, baş boyu, paylaşımlı bellek) ya dilim /
  döngüyle genelleştirilir (örnek: `AttentionDecPC::kv_split`) ya da `Eligible` içinde gerekçeli bir red olur. Sınırı
  aşan girdide sessiz yanlış sonuç ya da sessiz yavaş yol yasak.
- **Çekirdek ailesi = iskelet + mikro-çekirdek (BLIS):** matvec, GEMM, uzman matvec/GEMM ve dikkat için az sayıda
  iskelet; quant çözme `quant_decode.glsl` içindeki tip başına mikro-çekirdektir. Yeni quant tipi = yeni mikro-çekirdek
  + tip tablosu satırı; iskelet değişmez. Sayılar specialization constant (5.3.11 kuralı); değerleri Perf DB verir.
- **Yüklemede tek düzen:** ağırlık düzeni farkları (birleşik / ayrı gate-up, satır sırası) yükleme anında tek bir
  kanonik düzene ya da kanonik bir görünüme (tampon + satır ofseti) çevrilir. Çekirdekler tek düzen görür. `Layout`
  yalnız anahtarda kalır; yeni bir düzen yeni çekirdek değil, yükleme kodu ister.

### 16.3 `--plan`: GPU'suz kuru çalışma (E2)

- `odana_vk MODEL --plan [--context N] [--fast]`: yalnız GGUF başlığı okunur. Model grafiği bir **kayıt arka ucu**
  ile bir kez `n = 1`, bir kez `n = 512` için yürütülür (tensörler sanal, veri yok). Her çağrının `OpKey`'i
  `Select`'e verilir (cihaz bilgisi gerçek cihazdan ya da `--device-profile <dosya>`'dan).
- Çıktı: anahtar başına token başına çağrı sayısı, seçilen varyant ve sınıfı, reddedilenlerin gerekçeleri, okunacak
  bayt / FLOP ve boyuta göre tavandan beklenen süre (16.4). Sonda: fallback sayısı, desteklenmeyen işlemler,
  beklenen tavan tok/s.
- **Kapsam testi:** desteklenen her mimarinin küçük test modeli için `--plan` sıfır fallback verir. `~/models`
  altında bulunan gerçek modeller için aynı test başlık okunarak koşar (dosya yoksa atlanır). Yeni bir model
  **ancak** `--plan` sıfır fallback verdiğinde "destekleniyor" sayılır.

### 16.4 Ölçüm: boyuta göre tavan ve kayıp ms raporu (E1)

- **Boyuta göre tavan eğrisi:** `--roofline` okuma tavanını birkaç boyutta ölçer (64 KiB … 512 MiB, ikinin kuvveti;
  RESEARCH 36: 8 MiB 178, 512 MiB 380 GB/s), ayrıca sabit dispatch maliyetini (`roof_dispatch`). Cihaz başına bir kez
  ölçülür, Perf DB'nin yanında saklanır. Bir işlemin tavan süresi = max(bayt / okuma(bayt), FLOP / hesap tepesi) +
  dispatch maliyeti.
- **Yalıtılmış profil modu:** `--profile` her damgadan önce tam bariyer koyar; böylece başlangıç damgası önceki
  çekirdeğin süresini almaz (bugünkü `TOP_OF_PIPE` hatası). Rapor bunun "yalıtılmış süre" olduğunu yazar; duvar süresi
  ayrı satırdır.
- **Rapor:** `OpKey` başına çağrı, süre, bayt, FLOP, tavan süresi, verim (= tavan / süre) ve **kayıp ms** (= süre −
  tavan); kayıp ms'ye göre sıralı. Uçtan uca tavan = Σ tavan süreleri. "Bitti" tanımı: anahtar başına verim ≥ hedef
  (sahibin hedefi: ölçülmüş tavanın %80'i) ya da RESEARCH'te gerekçeli bir istisna.
- **Elle çekirdek işi yalnız sıralamanın başındaki anahtara** yapılır. Hedefi ve sonucu RESEARCH'e, o anahtarın
  boyuta göre tavanının yüzdesi olarak yazılır.
- **Uygulandı (aşama 1, 2026-12-19):**
  - `roof_read.comp` `first4` ofseti alır. `RooflineCsv` 64 KiB'den 4'er katla, okuma tamponunun ~1/6'sına kadar
    `roof_read_size` satırları üretir; her tur daha önce okunmamış bir bölgeyi okur (önbellekten değil bellekten).
    Eğri `roof_read_curve_`'a monoton olarak yazılır. En iyi hesap tepesi `roof_peak_ops_per_us_`'tır.
  - `StampBegin` profil açıkken `EmitBarrier()` + `BOTTOM_OF_PIPE` başlangıç damgası yazar. `Flush` adım başına GPU
    süresini (`profile_wall_us_`) toplar.
  - `VkBackend::RoofTimeUs(bayt, flop)`: eğride doğrusal ara değer (en küçük boyutun altında o boyutun süresi, en
    büyüğün üstünde onun hızı) ile hesap tepesinin büyüğü.
  - `LostCsv()` / `PrintLost()`: profil anahtarı başına `roof_us`, `lost_us`, `efficiency`, kayba göre sıralı;
    tavanı gerekirse ölçer, profili korur.
  - Dışa açılanlar: C API `odana_lost_report`, `odana_profile_wall_us`; CLI `--profile` profil tablosunun ardından
    kayıp tablosunu basar.
  - Test: `test_vulkan_lost_report_ranks_kernels_against_size_aware_ceiling`, roofline testinde ≥ 3 boyut.
  - Anahtar bugün profil anahtarıdır (çekirdek, tür, satır, sütun, n); `OpKey`'e aşama 2'de geçilir.
- **Okuma sınırı (yanlış yorumlamayın):** yalıtılmış modda her çekirdekten sonra GPU boşalır. Toplamlar normal
  çalışmadan büyüktür (Qwen4 8K decode: çekirdekler 26,7 ms, normal adım ~12 ms) ve tavan da aynı yalıtılmış koşulda
  ölçülür. **Verim ve sıralama elmayla elmadır; "tavan ms" toplamı uçtan uca bir tavan değildir.** Uçtan uca hedef
  için ardışık çalışmadaki örtüşme ayrıca ölçülmelidir (açık iş).

### 16.5 Perf DB: problem başına ampirik ayar (E3)

- **Kayıt:** `OpKey` → `Choice` {varyant, specialization sabitleri}. Sürüm başlıklı metin satırları, anahtar ve değer
  `alan=değer` biçiminde. Bozuk ya da tanınmayan satır atlanır ve bir kez uyarılır.
- **İki katman (MIOpen gibi):** *sistem DB'si* repodaki `native/vulkan/perfdb/<cihaz ailesi>.txt` dosyalarından derleme
  anında `constexpr` tabloya gömülür (bilinen kartlar: RX 6700 XT). *Kullanıcı DB'si* yerel diskte durur
  (Windows `%LOCALAPPDATA%\odana\perfdb\`, Linux `~/.cache/odana/perfdb/`, tarayıcıda IndexedDB) ve önce gelir.
  Anahtara exe derleme kimliği ve sürücü sürümü eklenir; bunlar değişince kullanıcı kaydı yok sayılır.
- **Mod (`ODANA_TUNE`):**
  - `use` (varsayılan): kayıt varsa kullan, yoksa varsayılan kural.
  - `search`: kaydı olmayan her anahtarı ilk görüşte ara ve yaz.
  - `refresh`: mevcut kayıtları da yeniden ara.
  - `off`: yalnız varsayılan kural.

  `odana_vk MODEL --tune`, `--plan` listesindeki tüm anahtarları arar ve çıkar.
- **Arama:** uygun varyantlar × specialization ızgarası, anahtarın şekliyle sentetik veride; ısınma + en az 5
  tekrar, en kısası alınır. Bütçe anahtar başına ≤ 2 s; `--tune` toplamı raporlar. **Doğruluk kapısı:** aday önce aynı
  girdide **GPU'daki** `exact` yola karşı denetlenir (`odana_kernel_check` toleransları; gerçek boyutta CPU referansı
  hesaplanmaz, bkz. 16.10); geçemeyen aday hiç zamanlanmaz. Bir kez yazılan seçim sabittir; böylece `--fast` aynı GPU'da koşudan koşuya deterministik kalır.
- `ODANA_VK_TUNE` (5.3.11) cihaz geneli varsayılanları ezmeye devam eder; anahtar düzeyinde Perf DB onun üstündedir.

### 16.6 Politikalar model özelliklerinden (E5)

- Motor (`native/engine`) ve arka uçlarda **performans politikası** model adına bağlanmaz. `ModelProperties`
  (GGUF başlığından: MoE mi, uzman baytları, katman başına KV baytı, bağlam, ağırlık toplamı) → `Policy` (uzman
  yerleşimi, KV biçimi, bağlam varsayılanı, toplu iş boyu).
- **Kalite kapılı varsayılanlar:** daha ucuz bir biçim (ör. Q8 KV) bir model için varsayılan olur, ancak o modelde
  KL(exact‖fast) < 0,01 ölçülüp RESEARCH'e yazıldıysa. Kayıt `docs/quality.md` tablosundadır (model dosyası, biçim, KL,
  tarih). Politika tablosu bu kaydı okur; `if (arch == ...)` yazılmaz.
- Bugünkü ihlaller (geçiş listesi): `engine.cpp`'deki `qwen4` dalları (`AutoMoeGpuLayers`, `SetKvQ8Default(qwen4)`,
  `Qwen4ContextBytes`).

### 16.7 Modeller arası performans matrisi (E5)

- `tools/perf_matrix.py`: desteklenen her model × {pp512, tg128} × {d0, d4096} × {varsayılan bağlam}. Sonuçlar
  `reports/perf/history.jsonl`'e (repo dışı) cihaz, commit ve sürücüyle eklenir.
- **Kabul kuralı:** seçici, Perf DB, çekirdek ya da politika değişikliği bir modeli gürültü bandının ötesinde
  (dönüşümlü ölçüm, RESEARCH'teki ±%1) yavaşlatıyorsa birleşmez ya da gerekçesi RESEARCH'e yazılır. Geçmiş birikince
  değişim noktası tespiti (E-Divisive) eklenir.

### 16.8 Yeni model iş akışı

Yeni model eklemenin tek standart yolu **yöntem odaklı**dır; ayrıntılı tasarım bölüm 18'dedir.

```mermaid
flowchart TD
  A["Yeni model GGUF"] --> R["tools/onboard.py / --recipe --json<br/>(başlıktan ModelRecipe)"]
  R -->|NEEDS_NEW_OP| C["Yalnız eksik yöntemi<br/>core/models/blocks/ altına ekle<br/>+ recipe/graph_model bağlantısı"]
  C --> R
  R -->|GraphModel READY /<br/>özel kontrol akışı| B["--plan<br/>(0 satır C++ ile başla)"]
  B -->|fallback| D["Sınırı genelleştir veya<br/>build.zig comptime / ShaderJit<br/>ile varyant ekle"]
  D --> B
  B -->|sıfır fallback| E["--tune: yeni anahtarlar<br/>Perf DB'ye"]
  E --> F["Kalite: süreç-içi KL exact vs fast<br/>(< 0,01, docs/quality.md)"]
  F --> G[Kayıp ms raporu]
  G -->|ilk anahtar hedefin altında| H["Elle çekirdek işi<br/>yalnız o anahtar"]
  H --> G
  G -->|hepsi hedefte ya da gerekçeli| I["Perf matrisi:<br/>regresyon yok"]
  I --> J[Destekleniyor]
```

1. **Tarif ve keşif:** `.venv/bin/python -m tools.onboard MODEL.gguf --exe ./zig-out/odana_vk --device-profile rdna2 --ctx 4096 [--verify]` (isteğe bağlı `--llama-probe` / `--llama-trace` ipucu verir; `llama.cpp` zorunlu bağımlılık değildir).
2. **`GraphModel` varsa 0 satır C++:** bilinen bloklardan oluşan modeller doğrudan `core/models/graph_model.{h,cpp}` üzerinde çalışır.
3. **Eksik yöntem (`NEEDS_NEW_OP`):** yeni bir `core/models/<model>.{h,cpp}` sınıfı açmak yerine yalnız eksik yöntemi model adı içermeyen bir başlık olarak `core/models/blocks/` altına ekle ve `recipe.{h,cpp}` + `graph_model.{h,cpp}`'ye bağla. Özel sınıf yalnız benzersiz bütün-grafik kontrol akışı (elastik döngü, hiper-bağlantı vb.) varsa açılır.
4. **Gölgelendirici ve nicemleme:** yeni quant türü/varyant için `build.zig` `comptime` tablolarını güncelle (`python3 tools/gen_shaders.py --check`) ya da noktasal/epilogue birleşimlerinde `ShaderJit` (`/dev/shm`) kullan.
5. **Doğrulama ve hız:** `--plan` sıfır fallback → `--tune` → süreç-içi KL `< 0,01` (`docs/quality.md`) → kayıp ms raporu → `perf_matrix`.

### 16.9 Aşamalar (TDD sırası)

1. **Ölçüm (E1):** yalıtılmış profil modu + boyuta göre tavan eğrisi + kayıp ms raporu. Test: Lavapipe'ta rapor
   satırları `OpKey` başına, `kayıp = süre − tavan`; tavan eğrisi boyut arttıkça azalmıyor.
2. **Seçici + karar günlüğü (E2):** mevcut seçim kuralları, davranış değişmeden `vk_select`'e taşınır. Bugünkü
   seçimler `static_assert` ile sabitlenir; kasıtlı uygun olmayan bir anahtarla fallback günlüğü testi.
3. **`--plan` + kapsam testi (E2):** kayıt arka ucu; küçük modellerde sıfır fallback; gerçek model başlıkları.
4. **Perf DB `use` (E3):** sistem DB'si (bugünkü RX 6700 XT değerleri, davranış aynı) + kullanıcı DB'sini okuma.
5. **Perf DB `search` / `--tune` (E3):** doğruluk kapılı arama.
6. **Politikalar (E5):** `ModelProperties → Policy`, `docs/quality.md`; `engine.cpp`'deki `qwen4` dalları kaldırılır.
7. **Perf matrisi (E5).**
8. **Düzen kanonikleştirme ve sabit sınırların genelleştirilmesi (E4):** `--plan`'ın gösterdiği sırayla.

Her aşama ayrı commit'tir ve RX 6700 XT'de hız değişmemelidir: aşama 1–4 davranışı değiştirmez, perf matrisiyle
doğrulanır.

### 16.10 CPU bütçesi: gerçek boyutta iş CPU'da yapılmaz

Modeller büyüdükçe (Qwen4 35B, 1M bağlam) CPU'da tam boyutlu her iş dakikalar, saatler sürer (8.0.1'deki karar).
Bu çerçevenin hiçbir parçası CPU'da gerçek boyutta hesap yapmaz:
- **`--plan`:** yalnız GGUF başlığı; kayıt arka ucu veri taşımaz, hesap yapmaz. Hedef: büyük modelde bile < 1 s.
- **Perf DB araması / doğruluk kapısı:** aday da referans da GPU'da (`exact` FP32 yol). CPU yalnız iki çıktıyı
  karşılaştırır (bir kez okuma, doğrusal). Anahtar başına süre bütçesi ≤ 2 s.
- **Tavan ölçümü ve kayıp raporu:** ölçüm GPU'da; CPU tarafı anahtar sayısı kadar satırlık aritmetik.
- **Testler:** CPU ve Lavapipe yolları yalnız küçük test modelleri ve küçük şekillerle (en küçük kanıtlayıcı küme).
  Gerçek boyut doğrulaması GPU'da `exact`'e karşı ya da KL ile yapılır.
- **Host tarafı model işi** (Qwen4 PLE tablosu gibi) token başına sınırlı ve profillenir. Token başına CPU süresi
  büyürse kayıp raporunda ayrı satır olarak görünmelidir (açık iş: host zamanlaması `ODANA_VK_HOST_TIMING` rapora
  bağlanacak).
- **Kural:** CPU'da çalışan yeni bir adım, en büyük desteklenen modelde süresi ölçülmeden (ya da sınırı kanıtlanmadan)
  eklenmez.

### 16.11 Biçimden bağımsız yükleme: GGUF dışındaki kaplar (tasarım, 2026-12-19; uygulanmadı)

Bugün yalnız GGUF okunur: okuyucu ve quant tanımları llama.cpp ile birebir kıyaslanabiliyor (4.2) ve tek dosyada meta
veri, tokenizer ve şablon var. Bu bir ilke değil; bölüm 7 başka kapların yeni okuyucu + tür ile geleceğini söylüyor.
Eksik olan: GGUF'u çıkmamış ya da GGUF'ta karşılığı olmayan paketlemeler (RESEARCH 38) çalışmıyor.

```mermaid
flowchart LR
  G[GGUF] --> TS["TensorSource<br/>ad, şekil, depolama tipi,<br/>bayt aralığı, meta veri"]
  S["safetensors<br/>+ config.json / pack.json"] --> TS
  TS --> MAP["Mimari eşleme tablosu<br/>HF adı → GGUF adı"]
  TS --> COD["Codec kaydı<br/>tip → mikro-çekirdek<br/>+ girdi dönüşümü"]
  MAP --> MC[ModelConfig + tensör tablosu]
  COD --> BE[Arka uç çekirdekleri]
```

- **`TensorSource`:** GGUF okuyucusu bir uygulaması olur. safetensors: 8 bayt başlık uzunluğu + JSON başlık + ham veri.
- **Eşleme tablosu:** HF anahtar ve tensör adları llama.cpp adlarına tabloyla çevrilir (4.1 kuralı); grafik değişmez.
- **Codec kaydı:** depolama tipi → CPU referansı + arka uç mikro-çekirdeği (16.2) + isteğe bağlı **girdi dönüşümü** (ör.
  Hadamard-512, sonra işaret). Codec `OpKey`'in tip alanına girer.
- **Tokenizer:** HF `tokenizer.json` okuyucusu, GGUF tokenizer'ıyla aynı testlerden geçer.
- **Dönüştürme adımı yok:** dosya olduğu gibi okunur; 16.10 CPU bütçesi geçerlidir.
- **Test:** her codec için Python'da üretilen küçük sentetik paket; gerçek dosyada birkaç satır yayıncının koduyla
  karşılaştırılır (tam açma yok).
- **Sıra:** safetensors kaynağı → eşleme tablosu → codec'ler (CPU, sonra Vulkan) → tokenizer → `--plan` sıfır fallback.

---

## 17. Birleştirilmiş Kod Sağlamlaştırma ve Modüler Sınırlar (2026-12-26)

Bu bölüm, `docs/research/codebase_audit_refactor_20261226.md` raporundaki bulguların mimari karşılıklarını, **hibrit ağ cluster computing** hazırlığını ve **katı ham pointer yasağını** tanımlar.

```mermaid
flowchart LR
    CLI["odana_server / odana_eval"] --> RC["RuntimeConfig<br/>(native/engine/runtime_config.h)"]
    CLI --> ENG["Engine"]
    ENG --> BE["Backend (KvSlotSpec)"]
    CLI --> DC["DecodeController<br/>(saf C++20, GPU-bağımsız, std::span)"]
    DC --> SAMP["Sampler"]
    DC --> LOOP["DetectRepetitionLoop"]
```

### 17.1 `RuntimeConfig` (`native/engine/runtime_config.h`)
- Dağınık `std::getenv` + `std::atoi`/`std::strtod` çağrıları yerine tek, locale-bağımsız, katı ayrıştırma katmanı (`ParseDecimalC`, `ParseInt64Strict`, `EnvIntStrict`, `EnvFlag`, `ParseBlockIndex`, `TensorName`).
- `tr_TR.UTF-8` gibi virgül ondalıklı locale’lerde kalite politikasının sessizce sıfırlanmasını engeller.
- Çözümlenen yapılandırma (ör. `effective_fast = fast_math || EnvFlag("ODANA_VK_FAST")`) politika hesabından **önce** aşağıya açıkça geçirilir.

### 17.2 `DecodeController` (`native/server/decode_controller.{h,cpp}`)
- `chat_api.cpp` ve `eval_session.h` içindeki yinelenmiş decode döngülerini tek **saf C++20, GPU-bağımsız, ham pointersız** modülde birleştirir.
- Girdi yalnız `std::span<const float>` (logit satırı) ve `std::span<const int32_t>` (üretilen geçmiş); Vulkan, HTTP veya dosya I/O bağımlılığı yoktur. Bu sayede ilerideki **hibrit ağ cluster** mimarisinde koordinatör ve kenar düğümler aynı kontrolcüyü doğrudan çalıştırabilir.
- Özellikler: `SamplingParams`, opsiyonel `DRY` (n-gram tekrar sönümleme), `min_p`, stall-kapılı PID entropi termostatı (`gate_ent`, `gate_streak`, `cool_ent`, `cool_after`; telemetri: `gate_trips`, `gated_steps`, histerezisli), sıralı vektör tabanlı tekrar itmesi (`std::map` yok), 16 şeritli SIMD `EntropyOf`.
- Kapalıyken veya stall-kapısı açılmamışken **sıfır ek maliyetli ve bit-özdeş** geçiş sağlar.

### 17.3 `KvSlotSpec` (`core/backend/backend.h`)
- Kırılgan `kv_alloc_index_ / 2` sayacı yerine geriye uyumlu `AllocateKv(rows, cols, KvSlotSpec)` aşırı yüklemesi eklenir; katman türü (`full` / `sliding`), katman indeksi ve rol (`K`/`V`) arka uca açıkça bildirilir.

### 17.4 Hibrit Ağ Cluster ve Dar IPC İlkeleri
- Model durum/KV serileştirmesi daima açık Little-Endian (`StoreLe<T>` / `LoadLe<T>`, `core/base/bytes.h`) kullanır.
- `core/` ve `native/engine/` gizli process-geneli durum tutmaz (`Engine::Load` yeniden yüklemede tüm durumu sıfırlar).
- `eval_session.h` tam-vocab (~600 KB) logit satırlarını diske/ağa dökmek yerine tembel kopya, süreç-içi `topk_logits` (`ids`, `values` yanında kesin `probs`), `choice_probs` ve `score_from` destekler; böylece probe’lar diske sıfır bayt yazar.
- `http.cpp` soket timeout’ları, `O(N)` başlık tarama, ölümcül `accept` hata yönetimi ve `501 chunked` reddi ile tek asılı eş tarafından kilitlenemez.

### 17.5 Katı Ham Pointer Yasağı
- **Varsayılan:** proje genelinde ham pointer aritmetiği, ham sahip pointer (`new`/`delete`/`malloc`/`free`/`posix_memalign`), ham `(T*, size_t)` API, serileştirme/bayt görünümü için `reinterpret_cast` ve `const_cast` **yasaktır**.
- **İzinli tek iki dar istisna sınıfı:**
  1. Büyük performans farkı yaratan **izole sıcak çekirdekler**: `native/cpu/cpu_kernels_{arm64,x86}.cpp`, `native/cpu/cpu_gemm_arm64.cpp` ve `core/quants/dequant.cpp` iç blok döngüleri (`Span`/`std::span` sınırları arkasında, performans gerekçesi yorumuyla).
  2. **Kaçınılmaz C / OS / FFI / allocator dikiş noktaları**: `core/base/bytes.h`, `core/base/heap.cpp`, `extern "C"` köprüleri (`core/gguf/gguf_c_api.cpp`, `native/c_api.cpp`, `core/wasm/`), OS dosya/mmap/soket/dlopen sarmalayıcıları ve `native/vulkan/` Vulkan C API çağrıları.
- `tests/test_build_hygiene.py` bu yasağı statik olarak denetler.

### 17.6 Sıfır NVMe Aşınması ve 0 B Swap Kuralı (Yalnız VRAM + Host RAM)
- Sıcak yolda diske KV taşması, adım başına geçici logit/checkpoint dosyaları ve saatler süren kesintisiz NVMe ağırlık streaming’i **tasarlanmaz** (yoğun yazım/swap NAND TBW ömrünü yakar; sürekli okuma kontrolcüyü/NAND’ı aşırı ısıtır).
- Aktif çıkarım, KV önbellekleri (düz veya sayfalı) ve soğuk expert önbellekleri yalnızca **VRAM + Host RAM** içinde, **`0 B` OS swap** ile yaşar.
- Ölçüm ve probe iletişiminde geçici dosya yerine süreç-içi JSON IPC (`topk_logits`, `choice_probs`, `token_stats`) kullanılır; kalıcı disk önbelleği yalnızca kullanıcı açıkça istediğinde ve seyrek yazımla çalışır.

### 17.7 Çift Kabuklu $D_4$ Kafes + WHT-128 4-bit KV Önbelleği (`ODANA_KV_TURBO=d4`)
- Mevcut `Turbo4` (`68 B / 128 eleman`, rastgele işaretli `WHT-128` + 16-düzeyli Lloyd-Max LUT, `4,25 bpw`) şemasıyla **birebir aynı `68 B` blok adımını** paylaşan LUT’suz alternatiftir (`kv_turbo.glsl` içinde `#ifdef KV_TURBO_D4`).
- Blok düzeni (`17 uint`):
  - `uint[0]`: `float scale = max(|rot_x|) / 7.0`
  - `uint[1..16]`: `32 × 16-bit` çift kabuklu Conway–Sloane $D_4$ sözcüğü (`lo_half`: `0..3`, `hi_half`: `4..7`):
    - bit `[3:0]` = `u0`, `[7:4]` = `u1`, `[11:8]` = `u2` (4-bit işaretli `[-8..7]`)
    - bit `[14:12]` = `q3_hi` (3-bit işaretli `[-4..3]`, `u3 = (q3_hi << 1) | ((u0 ^ u1 ^ u2) & 1)`)
    - bit `[15]` = kabuk seçici (`0`: ince `0,5 × scale`, `1`: kaba `1,0 × scale`)
- Çift-toplam parite kısıtı (`(u0+u1+u2+u3) & 1 == 0`) 1 bit kazandırarak bit-15’i kabuk seçiciye açar; `P2-W1` çevrimdışı gerçek KV (`kv4b.bin`) testinde `Turbo4`’e karşı **`1,40–1,86×` daha düşük attention KL** vermiştir (`WHT-128` rotasyonu aykırı değerler için zorunludur).
- `ODANA_KV_TURBO`: `0`=kapalı, `1`=karma (`kTurbo4` `rows>2048`), `all`=`kTurbo4` (tümü), `d4`=`kTurboD4` (tümü). `TurboUnpackVec4` imzası değişmediği için dikkat çekirdekleri kaynak değiştirmeden derlenir; `turbo_unrotate.comp` aynen yeniden kullanılır.

### 17.8 `NVIDIA Nemotron Labs Dory 2.0` (`dory2`): Elastik Döngülü Hibrit Mimari

```mermaid
flowchart LR
    X["Token Gömme"] --> IN["Giriş Bloğu (n_input=14)"]
    IN --> S["h = state = input_h"]
    S --> L["Döngü k = 0..n_loops-1<br/>(n_recurrent=24 paylaşımlı: M / * / -)<br/>+ önceden hesaplı cond_k"]
    L --> U["Uyarlamalı Δ Güncelleme<br/>β = σ(state_update(loop_in))·softplus(α)<br/>exit_gate_k"]
    U -->|"sonraki döngü"| L
    U --> OUT["Çıkış Bloğu (n_output=14)<br/>cond_{n_loops-1}"]
    OUT --> LM["RMSNorm + lm_head"]
```

- **Mimari:** `n_input` + `n_loops × n_recurrent` (paylaşımlı fiziksel ağırlıklar) + `n_output` sanal katman (`4B`: `14 + 4×24 + 14 = 124` sanal, `52` fiziksel katman, `256K` bağlam). Katman deseni `dory2.layer_pattern` (`"M*-"`):
  - **`M` (Gated DeltaProduct, `m=3`):** `m` Householder alt adımlı Gated DeltaNet (`sk=64 != sv=32`, `hv=96, hk=8` bitişik başlık eşleme `kh = h / (hv/hk)`, bozunma yalnız alt adım `0`’da, `decay_stride=m`, grup RMSNorm `HcNorm` `vd/hk`).
  - **`*` (NoPE GQA):** Konum kodlamasız tam dikkat (`6` fiziksel katman); `recurrent_kv_cache_mode="last_loop"` iken yalnız `*` KV önbelleği döngüler arasında paylaşılır, GDP `conv_state` ve `state` daima sanal katman başına ayrıdır.
  - **`-` (ReLU² MLP):** `ffn_down(relu(ffn_up(x))²)`, kapı projeksiyonu yok.
- **Önceden hesaplı döngü koşullandırması (`Init()`):** Sinüzoidal `(progress_k, budget)` → `cond_up/silu/cond_down` ve döngüye bağlı `gamma`, `beta`, `gate`, `adapter_gate`, `entry_*`, `exit_gate` vektörleri yükleme anında tek sefer hesaplanır; `Forward`/`Step` içinde **sıfır trigonometri ve sıfır koşullandırma matvec’i** çalışır.
- **Minimal yeni backend primitifleri:** `ElemBinary` `op=5` (`Relu2`), `op=6` (`ScaleBias`), `DeltaNetShape::{contiguous_heads, decay_stride}` ve `Backend::WriteKv` (`NoPE` K/V yazımı). `core/models/dory2.{h,cpp}` %100 `wasm32-freestanding` güvenli ve ham pointersızdır.
- **Doğrulama:** Gerçek ağırlık indirmeden sentetik küçük `dory2` GGUF + NumPy oracle (`tests/test_dory2.py`, CPU/FastCPU/Vulkan `exact` & `fast`, `per_loop` ve `last_loop`).
- **Çözüldü (2026-12-27): genel grup boyutları (`group <= fa_rows` prompt, keyfi `group >= 1` decode).** `attention_fa_f16.comp` iş grubu `bq = floor(fa_rows / group)` sorgu token'ı alır; artan satırlar (`r >= bq * group`, ör. Dory 2.0 `group=3` için `32 - 30 = 2`, Bonsai 2.5 27B `group=6` için `32 - 30 = 2`) `LoadQ` ve `valid` ile geçersiz sayılır ve çıktıya yazmaz. `attention_dec_f16.comp` da `kv_split = ceil(group / kMaxGroup)` ile bölünüp son dilimde `min(kMaxGroup, pc.group - sub * kMaxGroup)` aktif baş işler; böylece `group = 3, 5, 6` gibi 4'e bölünmeyen GQA şekilleri de hızlı yola girer (`Dory 2.0` 15→0, `Bonsai 2.5 27B` 32→0 fallback). Bölünen gruplarda sonuç ve hız değişmez.

### 17.9 Nemotron-H MoE (`nemotron_h_moe`; Nemotron-Labs-Cascade-3-30B-A3B) (tasarım, 2026-12-27)

Kaynaklar ve ölçülen başlık bilgisi: `docs/research/models_nvidia_20261227.md`. Aynı grafik yoğun `nemotron_h`'yi de kapsar.

```mermaid
flowchart LR
    X["Token gömme (2688)"] --> N["RMSNorm"]
    N -->|"n_head_kv = 0, n_ff = 0"| M["M: Mamba-2 (23 katman)"]
    N -->|"n_head_kv > 0"| A["*: NoPE GQA 32/2 (6 katman)"]
    N -->|"n_ff > 0"| E["E: MoE 6/128 + ortak uzman (23 katman)"]
    M --> R["artık toplama"]
    A --> R
    E --> R
    R -->|"52 katman"| N
    R --> H["RMSNorm + lm_head"]
```

Her blokta tek ön-norm ve tek karıştırıcı vardır. Katman türü model adından değil `attention.head_count_kv` ve `feed_forward_length` **dizilerinden** okunur.

- **`M` (Mamba-2):** `ssm_in x = [z (4096) | x (4096) | B (8×128) | C (8×128) | dt (64)]`. `x|B|C` tek nedensel evrişimden geçer (`ssm_conv1d`, 4 tap, **bias var**, sonra SiLU). Baş `h` (64 baş × 64 boyut) grup `g = h / (heads / groups)` kullanır:
  - `Δ = softplus(dt_h + dt_bias_h)`, `a = exp(Δ · ssm_a_h)` (`ssm_a` dosyada negatif)
  - `S[h][j] = a · S[h][j] + Δ · x[h][j] · B_g`, `y[h][j] = S[h][j] · C_g + ssm_d_h · x[h][j]`
  - Çıkış: `ssm_out(GrupRMSNorm_8(y · silu(z)))`. Sıra önemlidir: kapı normdan **önce** (Qwen3.5'in `GatedRmsNorm`'unda sonra).
- **`*`:** konum kodlamasız GQA, `head_dim 128`, grup 16; mevcut `WriteKv` + `Attention`.
- **`E`:** `p = sigmoid(router x)`, seçim `p + exp_probs_b` ile, ağırlık `p / max(Σp, 6,1e-5) · expert_weights_scale (2,5)`. Uzman **kapısızdır**: `down_e(relu(up_e x)²)`. Ortak uzman aynı girdiden `down(relu(up x)²)` olarak eklenir.

**Yeni arka uç işlemleri** (`core/backend/backend.h`; anlamı `cpu_backend` tanımlar, `Feature::kMamba2` ikisini birlikte bildirir):

| İşlem | İmza | Not |
|---|---|---|
| Bias'lı evrişim | `CausalConvSilu(x, n, kernel, state, out, bias = {})` | `bias.rows == 0`: bugünkü davranış |
| `Mamba2Scan` | `(xbc, dt, n, dt_bias, a, d, Mamba2Shape{heads, head_dim, groups, state}, state, out)` | `state`: `heads` satır, `head_dim × state` sütun |
| `MoeUngatedFfn` | `(x, n, router, probs_bias, up, down, MoeUngatedShape{experts, used, weights_scale}, mode, out)` | sigmoid yönlendirme, ReLU² |

- **`Mamba2Scan` GPU düzeni:** durumun `j` sütunları birbirinden bağımsızdır; bağımlılık yalnız token boyuncadır. İş grubu = (baş, 16 `j`): durum dilimi paylaşımlı bellekte `16 × 128` float = 8 KB (tam baş 32 KB olurdu ve RDNA2 sınırını doldururdu). Parça başında bir kez okunur, `n` token işlenir, bir kez yazılır; prompt'ta durum trafiği token sayısına değil parça sayısına bağlıdır.
- **Ağırlık türleri:** 2688 ve 1856, 256'ya bölünmez; bu yüzden yayımlanan GGUF'lar K-quant yerine 32'lik bloklar kullanır: `Q4_0, Q4_1, Q5_0, Q5_1, Q8_0` (`IQ4_NL`). `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1` CPU referansı (`core/quants/dequant.cpp`) ve Vulkan mikro-çekirdekleri (`quant_decode.glsl` + `build.zig` `comptime` tablosu + `vk_select.h`) **uygulandı (2026-12-27)**; bu aynı zamanda Gemma 4 12B (`Q4_0`) içindeki 656 `unsupported` linear çağrısını kapatır. Uzman yollarındaki `% 256` koşulları ileride "blok boyunun katı" yapılacaktır.
- **Hız yolları (sıfır yedek hedefi):** decode'da DP4A matvec ve uzman matvec'i (`moe_dec` ailesi), prompt'ta karo GEMM (`moe_mm` ailesi, `MOE_MM_PROJ` + ReLU²).
- **Yerleşim:** uzmanlar `Q4_0`'da katman başına ~0,72 GB, toplam ~16,5 GB; 12 GB VRAM'e sığmaz. Mevcut `ComputePolicy` sığan blokları VRAM'e, kalanını host belleğine koyar; model adına dal yoktur. Bağlam ve durum tahmini katman dizilerinden hesaplanır.
- **Doğrulama:** küçük sentetik GGUF + NumPy oracle (`tests/test_nemotron_h.py`), `--plan` sıfır yedek, gerçek dosyada KL(exact‖fast).

### 17.10 Halos-Safety-Reasoner (Qwen3.5-9B ince ayarı) (2026-12-27)

Mimari `qwen35` + `qwen3vl_merger` görüntü kodlayıcısıdır; yeni işlem gerekmez. Yayımlanan GGUF'ların birleşik `attn_qkv_gate` / `ssm_beta_alpha` düzeni `NormalizeQwen35Layout` ile okunur. İş: çok görüntülü istek (19 kamera + 19 kuş bakışı kare), sohbet şablonu eşitliği, `--plan` sıfır yedek ve kendi örneğiyle uçtan uca denetim. MTP başı yayımlanan GGUF'larda yoktur (blok sayısı 32).

### 17.11 Nemotron sohbet biçimi (Dory2 ve Cascade-3)

`native/server/chat_template` bir üçüncü şablon kazanır: ChatML sınırları, `<think>` ile açık (varsayılan) ya da `<think></think>` ile kapalı düşünme, `qwen3_coder` XML araç çağrıları, `truncate_history_thinking`. Seçim GGUF'taki şablon metninin özelliklerinden yapılır, model adından değil. Doğruluk ölçütü: GGUF'taki Jinja şablonunun Python'da ürettiği metinle bayt eşitliği.

---

## 18. Kendini Kurabilen Model, Shader JIT ve Onboarding Otomasyonu (2026-12-27)

Yeni bir model geldiğinde her defasında elle C++ grafiği ve yeni `.comp` varyantı yazmak yerine üç bağımsız otomasyon katmanı tek bir hatta birleştirilir:

```mermaid
flowchart LR
    G["GGUF Başlığı<br/>(sıfır ağırlık okuması)"] --> R["ModelRecipe<br/>core/models/recipe.{h,cpp}"]
    R -->|"özel kontrol akışı"| SP["Özel Sınıf<br/>(inkling2, qwen4exp, dory2)"]
    R -->|"bilinen bloklar (0 satır C++)"| GM["GraphModel<br/>(qwen3, qwen35, gemma4,<br/>bonsai, yeni modeller)"]
    R -->|"tanınmayan tensör/op"| DIAG["Açık Tanı<br/>(eksik anahtar / son ek)"]
    SP --> PL["--plan (vk_plan.cpp)"]
    GM --> PL
    PL --> JIT["ShaderJit + gen_shaders.py<br/>(/dev/shm RAM derleme)"]
    PL --> ONB["tools/onboard.py<br/>(recipe → plan → tune → KL → bench)"]
    ONB --> V["READY / NEEDS_TUNING /<br/>QUALITY_FAIL / NEEDS_NEW_OP"]
```

### 18.1 `ModelRecipe` ve `GraphModel` (`core/models/recipe.{h,cpp}`, `core/models/graph_model.{h,cpp}`)
- **Amaç:** Yeni bir Transformer/hibrit modelin ağırlıkları bilinen yapı taşlarından (`Attention`, `NoPE`, `K=V` paylaşımı, kayan pencere, `QK-Norm`, `RoPE` / kısmi `RoPE`, `Pre/Post/Sandwich RMSNorm`, `SwiGLU`, `GeGLU`, `ReLU²`, dikkat/son `softcap`) oluşuyorsa **0 satır C++** ile çalışır.
- **Başlıktan çıkarım (`DeriveRecipeFromGguf`):**
  - `general.architecture` adı üzerinden dal atılmaz; tüm kararlar metadata anahtarları ve `blk.<L>.<son_ek>` tensör tablosundan verilir.
  - Zorunlu anahtarlar: `<arch>.block_count`, `<arch>.embedding_length`, `<arch>.attention.head_count`, `<arch>.attention.layer_norm_rms_epsilon`.
  - Katman başına çıkarılan alanlar: `MixerKind` (`kNone`, `kAttention`), `FfnKind` (`kNone`, `kSwiGlu`, `kGeGlu`, `kRelu2`), norm yerleşimi (`has_attn_norm`, `has_post_attn_norm`, `has_ffn_norm`, `has_post_ffn_norm`), `has_qk_norm`, `has_v` (`false` ise `K=V` paylaşımı), `has_qkv_bias`, `use_rope` (`rope.freq_base > 0`), `sliding_window` (skaler veya katman dizisi + `sliding_window_pattern`), `attn_softcap`, `final_softcap`.
  - **Güvenlik kapısı:** Bilinmeyen herhangi bir tensör adı (ör. `blk.0.hyper_warp.weight` veya desteklenmeyen MoE tensörleri) `RecipeDiagnostic::unrecognized` listesine kaydedilir ve `InitStatus::kUnsupportedBackend` döner; sessiz yanlış çıktı üretilmez.
- **Yürütme (`GraphModel`):**
  - `wasm32-freestanding` güvenli, sıfır ham sahip pointer ve sıfır STL/libc bağımlılığı (`core/base/*`).
  - `Qwen3` ile tam uyumlu katmanlarda birleşik `QkvNormRope` hızlı yolu kullanılır (sıfır ek dispatch); diğer katmanlar genel `Linear` + `HeadNormRope`/`Rope` + `WriteKv` + `Attention` yolunu izler.
  - `WriteKv` kullanan katmanlarda `KvSlotSpec::allow_turbo = false` geçirilir; böylece yalnızca `QkvNormRope` katmanları Turbo4 tamponu alabilir.
  - RoPE tabloları `(rope_dims, rope_base)` çiftine göre tekilleştirilir (en fazla 4 ayrı tablo).
  - `KvRowBytes`, `SaveKvRows`, `SliceKvRows`, `RestoreKvRows` doğrudan `core/models/kv_rows.h` ile desteklenir.
- **Motor ve planlayıcı entegrasyonu:**
  - `Engine::Load` ve `vk_plan.cpp::RunPlan`, bilinmeyen mimarilerde otomatik olarak `GraphModel`'e düşer; `ODANA_FORCE_GRAPH_MODEL=1` bilinen mimarilerde de `GraphModel` parite testine izin verir.

### 18.2 Çalışma Zamanı Shader JIT ve Bildirimsel Üretici (`native/vulkan/vk_shader_jit.{h,cpp}`, `tools/gen_shaders.py`)
- **Sorun:** `quant × precision × epilogue` çarpımı `build.zig` ve `native/vulkan/shaders/` altında el işi `.comp` patlaması yaratıyor.
- **Çalışma zamanı JIT (`ShaderJit`):**
  - `ShaderJitKey` = `(template_name, sorted defines)`. Anahtar, kaynak metin ve sıralı `#define` çiftleri üzerinden 64-bit FNV-1a özetiyle kanonikleştirilir (sıra bağımsız, deterministik).
  - **Sıfır NVMe aşınması:** Linux'ta `glslangValidator` doğrudan `fork`/`execvp` (kabuk yok, enjeksiyon riski yok) ve stdin borusuyla çağrılır; geçici SPIR-V çıktısı RAM tabanlı `/dev/shm` altına yazılıp RAII ile anında silinir. Disk önbelleği yalnızca `ODANA_SHADER_CACHE_DIR` açıkça verilirse etkindir.
  - `VkBackend`, derlenen boru hatlarını `jit_pipelines_` haritasında saklar (`device_` alanından sonra tanımlanır, böylece önce yıkılır) ve `GetOrJitPipeline(...)` ile sunar.
  - Örnek şablon `native/vulkan/shaders/fused_pointwise.comp`: `WITH_BIAS`, `ACT_SILU`, `ACT_GELU_TANH`, `ACT_RELU2`, `WITH_SCALE`, `WITH_SOFTCAP`, `WITH_RESIDUAL_ADD` kombinasyonlarını çalışma zamanında birleştirir.
- **Bildirimsel üretici ve tutarlılık denetimi (`tools/gen_shaders.py`):**
  - `--emit-zig`: kompakt `(dosya, quant_türleri, aşamalar, hassasiyet)` matrisinden deterministik Zig `ShaderSpec` satırları üretir.
  - `--check`: `native/vulkan/shaders/quant_decode.glsl` içindeki `QTYPE_*` tanımlarının `build.zig` ve `native/vulkan/vk_select.h` ile eksiksiz eşleştiğini doğrular; eksik kalan quant türünde çıkış kodu `1` verir.

### 18.3 Tek Komutluk Model Onboarding Hattı (`tools/onboard.py`, `--recipe`)

```mermaid
flowchart TD
    A["tools/onboard.py MODEL"] --> B["1. --recipe --json<br/>(başlık çıkarımı)"]
    B -->|supported=false| N["NEEDS_NEW_OP<br/>(eksik anahtar / tensör)"]
    B -->|supported=true| C["2. --plan<br/>(--device-profile, --ctx)"]
    C --> D{"fallbacks == 0 ve<br/>unsupported == 0?"}
    D -->|hayır| T["NEEDS_TUNING<br/>(fallback nedenleri)"]
    D -->|evet| E["3. opsiyonel --tune"]
    E --> F["4. opsiyonel --verify<br/>(süreç-içi exact vs fast KL)"]
    F -->|"max KL >= 0,01"| Q["QUALITY_FAIL"]
    F -->|"max KL < 0,01"| G["5. opsiyonel --bench<br/>(ölçülen / tavan)"]
    G --> OK["READY"]
```

- `odana MODEL --recipe [--json]` ve `odana_recipe_report` C API'si başlık üzerinden mimari, dağıtım yolu (`specialized` / `graph_model` / `unsupported`), katman özeti ve tanınmayan tensörleri JSON veya metin olarak döndürür.
- `tools/onboard.py`, süreç-içi `ctypes` ile `exact` ve `fast` logitlerini bellekte karşılaştırıp `KL(P_exact ‖ P_fast) < 0,01` kapısını (`docs/quality.md`) denetler; diske geçici logit dosyası yazmaz.
- **İsteğe bağlı `--llama-probe` / `--llama-trace` kancası:** Motor `llama.cpp` kurulumuna veya güncellenmesine **hiçbir şekilde bağımlı değildir**. Elinde ilgili modeli çalıştırabilen bir `llama.cpp` ikilisi veya günlük/iz çıktısı varsa, `tools/onboard.py` başlıkta bulunmayan ipuçlarını (`rope_type = NORM` → `--override-kv <arch>.rope.normal_pairs=bool:true`, softcap, `GELU`/`RELU2`/`SSM_SCAN` gibi gözlenen `ggml_op` kümesi) çıkarıp raporlar.

### 18.4 Yöntem Odaklı Blok Kütüphanesi ve Birleşik Model Küçültme (`core/models/blocks/`)

`qwen3`, `gemma4` ve `qwen35` ayrı model sınıflarından çıkarılıp `GraphModel` + yöntem odaklı `core/models/blocks/` başlıklarına taşınır; `qwen3.{h,cpp}`, `gemma4.{h,cpp}` ve `qwen35.{h,cpp}` silinir.

```mermaid
flowchart LR
    B1["blocks/deltanet.h<br/>Gated DeltaNet / Gated Attn /<br/>M-RoPE / MTP"] --> GM["GraphModel"]
    B2["blocks/ple.h<br/>Dense PLE + N-gram Hash PLE"] --> GM
    B2 --> Q4["qwen4exp.cpp"]
    B3["blocks/loop_control.h<br/>LoopSchedule / Sinusoidal / Aitken"] --> D2["dory2.cpp"]
    B3 --> IK["inkling2.cpp"]
    B4["blocks/sparse_attn.h<br/>Sparse Context Estimator"] --> Q4
    B5["blocks/rel_attn.h<br/>RelAttn Config / Ring Rows"] --> IK
```

- **`core/models/blocks/deltanet.h`:** Gated DeltaNet / DeltaProduct kanal hesabı, `RunGatedDeltaNet`, `RunGatedAttention`, `FillInterleavedMRope`, `MtpWeights` / `MtpScratch`. Model adı içermez.
- **`core/models/blocks/ple.h`:** Yoğun projeksiyonlu PLE (`ComputeDensePle`, `ApplyDensePle`, `GraphModel` tarafından kullanılır) ve N-gram özetli PLE (`ComputeNgramPleRows`, `qwen4exp.cpp` tarafından paylaşılır).
- **`core/models/blocks/loop_control.h`:** `LoopSchedule`, `AitkenStep`, `FillSinusoidalProgressBudget` (`dory2.cpp` ve `inkling2.cpp` için ortak).
- **`core/models/blocks/sparse_attn.h`:** Blok-seyrek dikkat bağlam bayt tahmini (`EstimateSparseContextBytes`, `qwen4exp.cpp` tarafından paylaşılır).
- **`core/models/blocks/rel_attn.h`:** Göreli önyargılı dikkat yapılandırması ve kayan pencere halka satır hesabı (`SlidingRingRows`, `inkling2.cpp` tarafından paylaşılır).
- **`build.zig` `comptime` tablosu:** `linear_iq`, `moe_mm`, `moe_iq`, `moe_dec` ve KV varyantları elle yazılmış ~190 satır yerine Zig `comptime` döngüleriyle üretilir; üretilen tüm `spv_*.h` ve `kSpv*` adları birebir korunur.

### 18.5 Modelsiz Primitif Ölçümü ve Gerçek GPU Autotuner (`--bench-ops` / `--tune-ops`, 2026-12-27)

Model GGUF dosyası indirmeden ya da açmadan eldeki tüm temel işlemleri GPU donanım tavanına karşı ölçmek ve `PerfDb` ayarlarını otomatik eniyilemek için iki katman eklenir:

```mermaid
flowchart LR
    SYN["Sentetik Bellek-içi Üretici<br/>(0 GGUF, 0 B NVMe)<br/>soğuk önbellek halkası >128 MiB"] --> BENCH["odana_vk --bench-ops<br/>(vk_bench_ops.{h,cpp})"]
    ROOF["RoofTimeUs(bayt, flop)<br/>(vk_roofline.cpp)"] --> BENCH
    BENCH --> SCORE["Tavan Karnesi<br/>(best_us, roof_us, lost_us, % tavan)"]
    SYN --> TUNE["odana_vk --tune-ops /<br/>MODEL --tune --vulkan"]
    GATE["GPU Doğruluk Kapısı<br/>(aday vs GPU exact FP32)"] --> TUNE
    TUNE --> DB[("PerfDb<br/>kullanıcı DB / --emit-system-db")]
```

- **Aşama 1 (`--bench-ops`):** `Linear` (`n=1` decode & `n=512` prompt, tüm desteklenen quant türleri), `Attention` (FA prompt & split-KV decode, `(head_dim, group, kv_fmt)` ızgarası), `GatedDeltaNet` (`CausalConvSilu` + `GatedDeltaNet`), `RMSNorm` ve `ShaderJit` `fused_pointwise` işlemlerini VRAM'de üretilmiş geçerli sonlu sentetik bloklarla çalıştırır.
  - **Soğuk önbellek halkası:** Gerçek GPU'da `144 MiB` hedef çalışma kümesi (RX 6700 XT'nin `96 MB` Infinity Cache'ini aşar; `min(256 MiB, free_vram / 4)` ve `≤ 16` yuva ile sınırlı). Lavapipe veya `--quick` modunda kompakt tek yuva kullanılır.
  - **Çıktı:** `lost_us` değerine göre sıralı tablo, `--csv` ve `--json`.
- **Aşama 2 (`--tune-ops` ve `MODEL --tune --vulkan`):** `CandidatesFor` ızgarasındaki (`matvec_rows`, `mmq_threads`, `mmq_tn`, `mulmm_tile`, `fa_rows`, `dec_slice`) her adayı GPU'da önce **GPU `exact` FP32** referansına karşı doğrular (bölüm 16.10: tam boyutta CPU referansı yok), geçerse ısınma + tekrarlarla zamanlar (anahtar başına `≤ 2 s` bütçe) ve kazananları `PerfDb`'ye yazar (`--emit-system-db` ile `native/vulkan/perfdb/<family>.txt` çıktısı üretir).
- **Sıfır NVMe aşınması:** Tüm sentetik ağırlıklar ve aktivasyonlar yalnız VRAM + Host RAM'dedir; geçici dosya yazılmaz.

---

## 19. Sinir ağı hata ayıklayıcısı `odana-ndbg` ve GGUF kırpıcı (2026-12-27)

Plan ve fazlar: `docs/research/neural_debugger_plan_20261227.md`. Bu bölüm sözleşmeleri tanımlar: motor (19.2), sunucu (19.3) ve kırpıcı (19.4) birbirinden yalnız bunlarla haberdardır.

```mermaid
flowchart LR
    UI["index.html<br/>(kullanıcı)"] <-->|"HTTP + SSE"| S["server.py<br/>tek motor kilidi, devralma"]
    AG["client.py<br/>(ajan, deney betikleri)"] -->|HTTP| S
    S <-->|"satır başına JSON"| E["odana_eval --session<br/>dbg_* komutları"]
    E --> P["core/models/debug_probe.h<br/>kapalıyken tek dal"]
    S -->|"yalnız kullanıcı onayıyla"| X["tools/prune_gguf.py"]
```

### 19.1 Durum

Faz A (`core/models/debug_probe.h`, `Model::SetDebugProbe` / `DescribeTopology`, `GraphModel` / `Inkling2` / `Dory2` / `Qwen4` kancaları, `Backend::SetMoeDebugHook`, `moe_route.comp` 256-bit maskesi ve `native/eval_session.h` `dbg_*` komutları), Faz B (`tools/neural_debugger/`) ve Faz C (`tools/prune_gguf.py`) uygulanmıştır. `probe_ == nullptr` iken sıcak yolda yalnız tek bir dal (`if (probe_ != nullptr)`) çalışır, ek bellek/geri okuma yoktur; `dbg_*` çağırmayan `odana_eval --session` oturumları motora probe bağlamaz.

### 19.2 Oturum komutları (`odana_eval --session`)

`pass` ve `layer` için `-1` "hepsi" demektir. `sub`: `all`, `attn`, `ffn`, `gdp`, `adapter`, `loop_ctrl`.

| Komut | İstek | Yanıt |
|---|---|---|
| `dbg_topology` | | `arch, dim, n_loops, experts, used, layers: [{layer, region: prologue/loop/epilogue, subs, moe}]` |
| `dbg_clear` | `what: rules / watches / saliency / dumps / all` | |
| `dbg_rule` | `kind: scale` + `pass, layer, sub, alpha`; `kind: patch` + `pass, layer, sub, slot, mix`; `kind: mask_experts` + `pass, layer, off: [id]` | |
| `dbg_watch` | `pass, layer, sub, logit_lens, experts` | |
| `dbg_dump` | `pass, layer, sub, slot` (bir sonraki adımda RAM'e) | |
| `dbg_report` | | `entries: [{pass, layer, sub, norm_x, norm_dx, block_influence, cos_pass_delta, lens?: {entropy, top: [{id, prob, text}]}, experts?: {ids, weights}}], position` |
| `dbg_saliency` | | `expert_count, scores: [[uzman başına puan] ya da null]` (kırpıcının girdisi) |

### 19.3 Sunucu ve Arayüz (`tools/neural_debugger/`)

- **Tek motor kilidi:** her komut kilidi alır; bekleyen kullanıcı ajandan önce girer. **Devralma** açıkken ajanın komutları hata almaz, bırakılana kadar bekler. `run` kilidi token başına bırakır ve bağlam revizyonu (`_context_rev`) tutar; kullanıcı devralma sırasında `restart` / `rewind` / `restore` yaparsa ajanın koşusu yeni bağlamı bozmadan `finish: "interrupted"` ile kesilir.
- **Roller iş birliğine dayanır, güvenlik sınırı değildir:** istemci `X-Ndbg-Role` başlığıyla kendini bildirir. Ajanın GGUF kaydetme isteği yazmaz, arayüzde onay bekleyen bir istek açar. Aynı dosya yoluna eşzamanlı dışa aktarım engellenir; sunucu kapanırken SSE akışları hemen kapatılır.
- **Yalnız yerel:** `127.0.0.1`; başka `Host` / `Origin` ve JSON olmayan gövde reddedilir (açık bir web sayfası motoru kullanamasın diye).
- **Çapa hizalı A/B kıyası:** aynı konumdan tek bir çapa token (`anchor_id` / `anchor_text`) okunur; zamanlama kirliliğini önlemek için aktif izlemeler geçici olarak kapatılıp `finally` içinde geri yüklenir. Üç koşu yapılır: kuralsız açgözlü (A), A'nın token'ları zorlanarak kurallı (B), kurallı serbest. EOS'ta durulur; `kl[i]` doğrudan `ids_a[i]` / `ids_b[i]` ile hizalıdır (ilk token dahil). KL, A'nın ilk 256 token'ı ve "kalan" kovası üzerinden süreç içi hesaplanır; bu gerçek KL'nin **alt sınırıdır** ve öyle etiketlenir (geçici logit dosyası yok, 17.6).
- **Genişletilmiş komutlar:** çoklu izleme (`watch` ile `replace=false`), tekil katman uzman maskesi (`mask_experts`), `contrast` (LoopCD/Aitken), `token_stats`, `save` / `restore` / `forget`, `feed(..., per_token=true)` (her adım `source: prompt | generated` etiketlidir), `saliency(..., reset=true)`.
- Durum, adım geçmişi, aktivasyon yama yuvaları ve günlük sınırlı uzunlukta ve yalnız RAM'dedir.

#### 2B mühendislik hata ayıklama arayüzü

3B kule yerine 12–64+ katmanlı ve çok turlu modellere rahat ölçeklenen 2B mühendislik düzeni kullanılır (koyu tema varsayılan, açık tema düğmesi `localStorage`'da hatırlanır, sıfır dış bağımlılık):

1. **Üst çubuk ve sıra kontrolü:** mimari/boyut/döngü/uzman/backend rozetleri, konum, LoopCD (`off / hidden / logits / aitken`, `ω`, `sure`), `Baştan (Batch)` / `Token-Token (Grid)` / `Ekle`, `Adım` / `Üret` (`N`, `Temp`, `Seed`), `Mark` / `Rewind`, `Save` / `Restore`, token akışı (`prompt` vs `generated`) ve seçili adımın `Top-10` logit çubukları.
2. **2B devre matrisi (`#circuit`):** `Prologue`, yan yana `Pass 1..K` sütunlu `Loop` ve `Epilogue`. Her alt blok (`attn`, `gdp`, `ffn/moe`, `adapter`, `loop_ctrl`) `block_influence` ısı rengi, ölçek rozeti (`0×`, `0.5×`, `1.5×`, `PATCH`) ve sağda `Logit Lens` top-1 tahminiyle gösterilir; tıklama `1 → 0 → 0.5 → 1.5 → 1` döngüsündedir. Üstte toplu kural uygulama çubuğu bulunur.
3. **Katman denetçisi, aktivasyon yama (`dump`/`patch`) ve telemetri osiloskobu (`<canvas>`):** seçili `(pass, layer)` ham metrikleri (`norm_x`, `norm_dx`, `block_influence`, `cos_pass_delta`, `entropy`), `top-5` Logit Lens çubukları, RAM yuvasına kaydetme/karıştırma (`mix`) ve metrik eğrileri.
4. **Logit Lens kelime × katman ızgarası:** hücre tıklamalı ısı haritası (erken katman güvenilirlik uyarısı korunur).
5. **A/B nedensel kıyas paneli:** kural çipleri, çapa token, yan yana `A` vs `B` fark vurgusu, `KL ≥ mean / max`, `Top-1`, `tok/s` ve token başına KL çubuk grafiği.
6. **MoE uzman mantık çözümleyici ve GGUF kırpıcı:** tekil uzman tıklamayla maskeleme, aktif/maskeli vurgusu, `Saliency Ölç` / `Sıfırla`, `Keep K` kaydırıcısı + canlı boyut önizlemesi, düzenlenebilir çıktı yolu ve kullanıcı onaylı kayıt.
7. **Token stats & LoopCD yörünge paneli:** `dbg_*` olmadan da çalışan `token_stats` grafiği (entropi, margin, JSD/flip) ve canlı Co-Pilot günlüğü.

### 19.4 Kırpıcı (`tools/prune_gguf.py`)

Uzman, uzman başına tensörlerin son ggml boyutudur; bir uzman kesintisiz bir bayt aralığıdır ve olduğu gibi kopyalanır. Yönlendirici ağırlıkları yalnız **seçilen** uzmanlar üzerinden normalize ettiği için kırpılmış dosya, aynı uzmanları seçimden çıkarılmış orijinale eşittir (`tests/test_prune_gguf.py`: küçük Inkling'de logit'ler bit-özdeş). Bu, bayt kopyanın doğruluğudur; kırpılmış modelin **kalitesi** ayrıca ölçülür. Parçalı (split) GGUF reddedilir, var olan dosyanın üzerine yazılmaz.

**Katman silme yok:** plan bunu Qwen3.5 için öneriyordu, ama orada katman türü sıra numarasından çıkar (`full_attention_interval`); aradan bir katman çıkarmak sonrakilerin türünü kaydırır.
