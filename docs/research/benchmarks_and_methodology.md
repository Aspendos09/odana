# Toplu Benchmark'lar, Sunucu Darboğazları ve Optimizasyon Literatürü

> Dizin: [RESEARCH.md](../RESEARCH.md) · Bölümler: §22, §30, §33, §37

Bu dosya [RESEARCH.md](../RESEARCH.md) dizininin bir parçasıdır. **[D]** = kaynağında ya da ölçümle doğrulandı, **[U]** = yalnızca yazarın iddiası ya da doğrulanamadı.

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

