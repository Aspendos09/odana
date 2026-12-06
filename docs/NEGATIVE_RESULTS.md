# Vazgeçilen optimizasyonlar: neden olmadılar, nasıl tekrar edilir

Bu belge, Vulkan `--fast` yolunda denenip geri alınan bütün optimizasyonları tek yerde toplar. Her deneme için şunlar
var: varsayım, değişiklik, ölçülen sonuç, olmama nedeni (kanıtıyla) ve hangi koşulda işe yarayabileceği. Ayrıntılı
ölçüm geçmişi `docs/RESEARCH.md` 11.6-11.12'de, RDNA2/Vulkan mimari değerlendirmesi ve dış kaynaklar `docs/RESEARCH.md`
bölüm 14'te, tasarım notları `docs/ARCHITECTURE.md` 5.3'te.

## 1. Tekrar etmek

**Ortam** (bütün sayılar bu makinede ölçüldü) [D]:
- GPU: AMD Radeon RX 6700 XT (RDNA2, 40 CU, 12 GB, 96 MB Infinity Cache), Windows 11, AMD sürücüsü
  32.0.21045.16010 (2026-10-16), ReBAR/SAM açık.
- Model: `Qwen3.5-4B-Q4_K_M.gguf` (Unsloth, 2 740 937 888 bayt), `E:\odana_tmp\qwen35-4b.gguf`. Qwen3 dönemi
  denemeleri (bölüm 5) `Qwen3-1.7B-Q4_K_M` ile.
- Ölçüm: `odana_vk <model> x --vulkan --fast --bench` (llama-bench düzeni: `pp512`, `tg128`, ikisi de `@ d0` ve
  `@ d1024`; RESEARCH 11). Aynı exe'nin koşuları arası fark pp512'de ±%1, tg128'de ±%0,5; daha küçük farklar "fark
  yok" sayılır.

**Yamalar:** bölüm 3'teki her deneme `experiments/negative/<ad>.patch` olarak duruyor. Hepsi **`71fee10`** commit'ine
uygulanır (`git apply`). Yamaları üreten, derleyen ve ölçen üç betik:

```bash
# 1. Yamaları yeniden üretmek (scratch/*_patch.py zincirlerinden; çoğu zaman gerekmez):
python3 scratch/make_negative_patches.py
# 2. 71fee10 ve 71fee10 + her yama için ayrı Windows exe: /mnt/e/odana_tmp/neg/<ad>.exe
bash scratch/build_negative_patches.sh            # ya da: ... build_negative_patches.sh conv_epilogue
```

```powershell
# 3. Hepsini ölç (temel çizgi başta ve sonda; sürüklenmeyi gösterir):
powershell -File scratch\bench_negative_patches.ps1
```

Tek bir denemeyi elle tekrar etmek:

```bash
git worktree add --detach /tmp/deneme 71fee10 && cd /tmp/deneme
git apply ~/claude_zone/odana/experiments/negative/matvec_split_k.patch
PYTHONPATH=. ~/claude_zone/odana/.venv/bin/python -c "from pathlib import Path; from tools import build; build.build_vulkan_win(Path('/tmp/out'))"
```

`matvec_split_k` yalnız `ODANA_VK_SPLITK_ROWS=<satır sayısı>` verilince açılır (ör. 2560 ya da 1000000 = hepsi);
öbür yamalar derlenince etkindir. A/B için: `powershell -File scratch\bench_interleaved.ps1 -Names a,b -Reps 2`.

Testli yamalar (`gate_up_fused_mmq`, `delta_net_*`, `residual_rms_norm_fused`) kendi testlerini de ekler; o testler
geçer, yani denemeler doğruydu ve yalnızca hız yüzünden geri alındı.

## 2. Ortak dersler (nedenlerin özü)

1. **Decode bellek-bağlı, ama son yüzdeleri bant genişliği değil dispatch sınırlıyor.** Tek okumanın tavanı
   boyuta bağlı: 8 MiB 178, 26 MiB 303, 64 MiB 351, 512 MiB 380 GB/s (`--roofline`, `ODANA_VK_ROOF_MB`). Bizim
   matvec'ler kendi boyutlarında bu tavanın üstünde. Token başına ~300 sıralı dispatch'in her biri başlama/bitme
   kaybı öder; bariyer başına ~4,7 µs ölçüldü (24 bariyer kaldırmak 0,11 ms kazandırdı).
2. **Bellek-bağlı bir çekirdeğe iş eklemek, kaldırdığı bariyerden pahalı.** Birleştirme ("fusion") denemelerinin
   çoğu bu yüzden olmadı: conv epilogu, residual norm, DeltaNet norm. Eklenen iş ya yazmaç baskısını artırıp doluluğu
   düşürüyor ya da kritik yolun sonuna seri bir kuyruk ekliyor.
3. **"Son biten iş grubu" kalıbı yalnız kuyruk işi küçükse kârlı.** Atomik sayaç + son iş grubunun yaptığı iş bir
   iş grubunda seri çalışır. `gate_up`'ta blok başına 8 iş grubu ve 32 değerlik nicemleme var: kârlı (tutuldu).
   640 iş grubunun tek sayaca girdiği ve tek iş grubunun bütün vektörü iki geçişte okuduğu residual normda zararlı.
4. **Prompt GEMM'i (MMQ) yazmaç ve LDS beklemesiyle sınırlı, ALU ile değil.** ISA: döngüde ~1800 vektör komutunun
   1024'ü `v_dot4`, yani karonun ALU tavanı ~29 TOPS; ölçülen 11-16 TOPS. Float işlemleri kaldırmak hızlandırmadı
   (yalnız zamanlama deneyi). Doluluğu düşüren her değişiklik (daha büyük adım, ön-yükleme) yavaşlattı.
5. **AMD derleyicisi `[[dont_unroll]]`'a uymayabiliyor.** Sabit sayılı iç döngüyü açıp bütün adımların LDS
   okumalarını öne topluyor: `mul_mmq_q6k` 228 VGPR, 4×16 Q4_K karosu 235 VGPR. Döngü sınırı çalışma zamanına
   bağlanınca 151 / 128 VGPR. Eski "büyük karo taşar" sonuçlarının bir kısmı bundan; ama taşma giderildiğinde de hız
   gelmedi (3.12, 3.14).
6. **Sıralı DeltaNet zinciri kısa ve iyi.** Token başına ~1,7 µs; paralelleştirme denemeleri (parçalı, tek dalga)
   seri adımları uzatıyor.

## 3. Yaması olan denemeler (Qwen3.5-4B, `--fast`)

Özet. "Önce → sonra" o günkü ölçüm; "Yeniden" 71fee10 üzerinde bu belge için tekrar ölçüldü (bölüm 4).

| # | Yama | Alan | O günkü ölçüm | Yeniden (bölüm 4) |
|---|---|---|---|---|
| 3.1 | `conv_epilogue` | decode | tg128 103,8 → 103,0 | tg128 **−%2,4** (A/B) |
| 3.2 | `residual_rms_norm_fused` | decode | tg128 103,9 → 97,7 | tg128 **97,5** (taban 98,4-102,0) |
| 3.3 | `delta_net_norm_fused` | decode | tg128 104,18 → 104,24 (fark yok) | fark yok (A/B) |
| 3.4 | `matvec_split_k` | decode | tg128 103,7 → 100,2-103,6 | ≤2560 satır −%0,9, hepsi **−%4,2** (A/B) |
| 3.5 | `delta_net_chunked` | prompt | DeltaNet 21 ms → 73-148 ms | pp512 **−%13** (1473) |
| 3.6 | `delta_net_one_wave` | prompt | DeltaNet 21 → 74 ms, pp512 → 1478 | pp512 **−%13** (1471) |
| 3.7 | `delta_net_prefetch` | prompt | DeltaNet 21,4 → 21,3 ms | fark yok (A/B) |
| 3.8 | `gate_up_fused_mmq` | prompt | pp512 1712/1698 vs 1697/1711 (fark yok) | fark yok (A/B) |
| 3.9 | `mmq_register_prefetch` | prompt | pp512 1718 → 1643 | pp512 **−%1,6** (A/B) |
| 3.10 | `mmq_b_lds_aligned` | prompt | pp512 → 1685 / d1024 1495 (fark yok) | pp512 **−%2,2** (A/B) |
| 3.11 | `mmq_q6k_global_b` | prompt | pp512 1782 → 1668 | pp512 **−%6** (1597) |
| 3.12 | `mmq_q6k_rolled_loop` | prompt | VGPR 228 → 151, Q6_K 12,0 TOPS (fark yok) | fark yok (1697) |
| 3.13 | `mmq_q6k_rolled_global_b` | prompt | 148 VGPR, taşma yok, Q6_K 11,8 TOPS (fark yok) | fark yok (1684) |

### 3.1 conv epilogu (`conv_epilogue`)
- **Varsayım:** DeltaNet katmanında qkv projeksiyonu (Q5_K DP4A matvec) bitince ayrı `causal_conv_silu` geçişi ve
  bir bariyer var. Matvec'in her satır dalgası kendi kanalının 4 uzunluklu konvolüsyonunu ve SiLU'sunu da yaparsa
  (kanal başına tek yazıcı, yarış yok) geçiş ve bariyer kalkar: 24 bariyer × ~4,7 µs ≈ 0,11 ms/token.
- **Değişiklik:** `linear_q5k_dp4a.comp` epilog olarak conv state'i okur, kaydırır, yazar; `causal_conv_silu`
  decode'da çağrılmaz (`backend.h` yeni sanal, `qwen35.cpp`, `vk_backend`).
- **Sonuç:** tg128 103,8 → **103,0** (state/kernel yükleri indirgemeden sonra) ve → **101,7** (yükler baştayken).
- **Neden:** matvec bellek-bağlı ve kısa (~45 µs). Epilog her dalgaya iki global yük ve bir yazma ekliyor, sonra
  kalıyor; yükler başa alınınca +16 VGPR doluluğu düşürüyor. Her iki durumda eklenen süre kalkan bariyerden fazla
  (ders 2).
- **Ne zaman işe yarar:** conv'un ağırlıkları ve state'i yazmaçta tutulabilecek kadar küçükse ve matvec'in kendisi
  doluluk payı bırakıyorsa. Bu kartta değil.

### 3.2 Residual matvec'te sonraki RMSNorm (`residual_rms_norm_fused`)
- **Varsayım:** `down`, `ssm_out`, `attn_out` residual'a ekleyip bitiyor, ardından `rms_norm_q8_1` geçişi ve
  bariyeri geliyor (katman başına 2, toplam 64). Matvec'in son biten iş grubu normu ve Q8_1'i yazarsa 64 geçiş + 64
  bariyer kalkar.
- **Değişiklik:** üç matvec'e atomik sayaç + son iş grubunda `rms_norm_q8_1` ile bit-aynı norm; test, profilde
  `rms_norm_q8_1` kalmadığını ve logitlerin aynı kaldığını denetler.
- **Sonuç:** tg128 103,9 → **97,7**; çekirdek başına +7..+24 µs (Q6_K `down` 967 → 1354 µs).
- **Neden:** 640 iş grubunun hepsi aynı sayaca atomik yazıyor (seri) ve son iş grubu 2560 değeri tutarlı (coherent,
  önbelleksiz) yüklerle iki kez okuyor (kare toplamı, sonra ölçekleme). Tek iş grubunun bu kuyruğu, ayrı geçiş +
  bariyerden (~8,4 µs) uzun (ders 3).
- **Ne zaman işe yarar:** norm vektörü tek iş grubunun LDS'ine sığıp tek geçişte işlenebilirse ve sayaç hiyerarşik
  olursa; kuyruk yine ~5 µs'nin altına inmeli.

### 3.3 DeltaNet + gated RMSNorm (`delta_net_norm_fused`)
- **Varsayım:** decode'da `gated_delta_net` ile `gated_rms_norm` arasında 24 bariyer var. Head'i son bitiren iş
  grubu normu ve Q8_1'i de yazarsa bariyerler kalkar.
- **Değişiklik:** `gated_delta_net.comp` ikinci kez `-DNORM_EPILOGUE` ile derlenir (11 bağlama; yama
  `kMaxBindings`'i 8 → 12 yapar); head başına sayaç.
- **Sonuç:** tg128 104,18 → 104,24, d1024 102,11 → 102,09: **fark yok**.
- **Neden:** kalkan 24 bariyerin kazancını (≈0,11 ms) son iş grubunun seri norm kuyruğu ve sayaç atomikleri yiyor
  (ders 3). Yan bulgu tutuldu: pipeline oluşturma `kMaxBindings`'i aşan bağlama sayısını artık reddediyor (önce
  diziyi taşırıp çöküyordu).

### 3.4 Az satırlı matvec'te split-K (`matvec_split_k`)
- **Varsayım:** 2560 satırlık Q4_K matvec'lerde satır başına bir dalga, GPU'yu doldurmaya yetmiyor; satır başına 4
  dalga (K'yı bölüp indirgemek) doluluğu artırır.
- **Sonuç:** ≤2560 satır 103,6, ≤4096 satır 101,8, hepsi 100,2 t/s (kapalıyken 103,7).
- **Neden:** dalga sayısı darboğaz değil; matvec'ler kendi boyutlarındaki okuma tavanında (ders 1). Ek indirgeme
  yalnızca iş ekliyor.

### 3.5 Parçalı (chunked) DeltaNet, prompt (`delta_net_chunked`)
- **Varsayım:** prompt'ta `gated_delta_net` token token seri (pp512'de ~21 ms, ~%7). C token'lık parçalarda WY/UT
  biçimi paralelleşir: parça başına ~5 bariyer, token başına 3 yerine.
- **Değişiklik:** `gated_delta_net_chunk.comp` (ARCHITECTURE 5.3.6'da formüller), n > 1 için; test exact kahine
  karşı 1e-4.
- **Sonuç:** doğru, ama 21 ms → **148 ms** (C = 16, LDS bank çakışması) → 128 ms (satır dolgusu) → **73 ms** (C = 8).
- **Neden:** parça içi aşamalar (L2 norm, A ve P nokta çarpımları, ileri yerine koyma) seri yazıldı: token başına
  ~6 µs, sıralı çekirdek ~1,7 µs. 37 KB LDS ile 128 iş grubu 2-3 turda çalışıyor.
- **Ne zaman işe yarar:** parça içi matris çarpımları alt grup / karo paralelliğiyle (ör. 16×16 karolar, DP4A ya da
  dot2) yazılırsa. Uzun prompt'ta (pp2048+) payı büyüdükçe değeri artar.

### 3.6 Tek dalgalı DeltaNet, prompt (`delta_net_one_wave`)
- **Varsayım:** dalga başına 128 state yazmacı tutup dilimler arası indirgemeyi ve iş grubu bariyerini kaldırmak.
- **Sonuç:** 21 → **74 ms**, pp512 → 1478.
- **Neden:** 128 adımlık seri toplama zinciri bir dalgada kalıyor ve yazmaç baskısı doluluğu düşürüyor; 4 dalgalı
  düzen zinciri 4'e bölüyor (ders 6).

### 3.7 DeltaNet'te önden yükleme (`delta_net_prefetch`)
- **Varsayım:** sonraki token'ın q/k/v/α/β'sını hesap sırasında yüklemek gecikmeyi gizler.
- **Sonuç:** 21,4 → 21,3 ms (gürültü).
- **Neden:** yük gecikmesi kritik yolda değil; kritik yol token başına indirgeme + bariyer zinciri.

### 3.8 Birleşik gate+up MMQ (`gate_up_fused_mmq`)
- **Varsayım:** A karosunun ilk 64 satırı gate, son 64 satırı aynı çıktıların up satırları olursa B karosu bir kez
  okunur, ara tampon ve `silu_mul` geçişi kalkar.
- **Sonuç:** iki A/B turunda pp512 1712 / 1698 (eski) vs 1697 / 1711 (birleşik), d1024 1520 / 1518 vs 1508 / 1503:
  **fark yok**.
- **Neden:** MMQ B'yi zaten yayınla okuyor; `silu_mul` geçişi pp512'nin <%1'i. Kazanılan iş, ölçülebilir değil.

### 3.9 MMQ'da yazmaç ön-yüklemesi (`mmq_register_prefetch`)
- **Varsayım:** sonraki adımın global yüklerini hesap sırasında yazmaçlara almak (çift tampon) gecikmeyi gizler.
- **Sonuç:** pp512 1718 → **1643**.
- **Neden:** ~+30 VGPR doluluğu düşürüyor; doluluk yükleri zaten örtüyordu (ders 4). FP32 `mul_mm`'de aynı deneme
  2046 → 1539 vermişti (bölüm 5).

### 3.10 B bloklarını LDS'te 16 bayt hizalı tutmak (`mmq_b_lds_aligned`)
- **Varsayım:** Q8_1 bloğu 9 kelime; nicem kelimeleri 16 bayt hizalı tutulursa blok başına 8 × `ds_read_b32` yerine
  2 × `ds_read_b128`.
- **Sonuç:** 1685 / 1495 (taban ~1700 / 1520): fark yok.
- **Neden:** bir dalganın bütün şeritleri aynı token'ı okuyor, B okumaları zaten yayın; okuma sayısı darboğaz değil.
  (Sonradan B'yi LDS'ten tamamen çıkarmak Q4_K/Q5_K'da kazandırdı: pp512 1695 → 1782, RESEARCH 11.12.)

### 3.11-3.13 Q6_K MMQ: global B, döngüyü açılmaz yapmak
- **Varsayım:** Q4_K/Q5_K'da kazandıran "B'yi LDS'e kopyalamadan global'den yayınla oku" Q6_K'ya da uyar.
- **Sonuç (3.11):** pp512 1782 → **1668**; Q6_K `down` GEMM 12,3 → 7,8 TOPS.
- **Neden:** `mul_mmq_q6k` zaten 228 VGPR'da; B yükleri eklenince derleyici 194 VGPR + **672 B scratch**'e taşıyor
  (`ODANA_VK_PIPELINE_STATS=1`). 228'in kaynağı: `[[dont_unroll]]`'a rağmen 4 adımlık iç döngü açılıyor (ISA'da
  1024 dot4) ve dört adımın açılmış A okumaları öne çekiliyor (ders 5).
- **3.12:** döngü sınırını `min(kBkStep, nb - kb0)` yapmak 228 → **151 VGPR**, ama Q6_K 12,0 TOPS: değişmedi.
- **3.13:** ikisi birden 148 VGPR, taşma yok, Q6_K 11,8 TOPS: **nötr**. Q6_K'yı yazmaç/doluluk sınırlamıyor; büyük
  ihtimalle A'nın 6 bitlik açılması (iki kaynaktan yük + `MinusThirtyTwo`) ve 210 baytlık hizasız süper bloklar.

## 4. Yeniden ölçüm (71fee10 üzerinde)

2026-12-06, RX 6700 XT, `71fee10` ve `71fee10` + her yama (bölüm 1'deki betikler). Ham çıktılar:
`experiments/negative/results_single_2026-12-06.txt` ve `results_interleaved_2026-12-06.txt`. [D]

**Gürültü bulgusu (ölçüm yönteminin dersi):** yamasız temel çizgi tek turluk taramanın başında pp512 1695 / tg128
102,0, sonunda 1648 / 98,4 verdi: uzun bir ölçüm dizisinde GPU ısındıkça sonuçlar %3'e kadar kayıyor. Bu yüzden
%3'ten küçük farklar yalnız **sıralı A/B** ile (`bench_interleaved.ps1`: taban, deneme, taban, deneme, …; her
deneme komşu tabanlarıyla kıyaslanır) değerlendirildi. A/B'de aynı exe'nin komşu koşuları arasında fark pp512'de
±%1, tg128'de ±%1.

**Tek tur** (tüm yamalar; açık farklar için yeterli):

| Yama | pp512 | tg128 | pp512@d1024 | tg128@d1024 |
|---|---:|---:|---:|---:|
| taban (başta / sonda) | 1696 / 1648 | 102,0 / 98,4 | 1507 / 1495 | 100,8 / 99,4 |
| `delta_net_chunked` | **1473** | 103,5 | **1336** | 101,4 |
| `delta_net_one_wave` | **1471** | 103,0 | **1329** | 101,6 |
| `residual_rms_norm_fused` | 1715 | **97,5** | 1521 | **95,4** |
| `mmq_q6k_global_b` | **1597** | 101,1 | **1427** | 100,1 |
| `mmq_q6k_rolled_loop` | 1697 | 101,8 | 1500 | 100,1 |
| `mmq_q6k_rolled_global_b` | 1684 | 100,6 | 1499 | 99,7 |

**Sıralı A/B** (2 tur; "taban" = denemenin iki yanındaki taban koşularının ortalaması):

| Yama | Ölçülen alan | Deneme | Taban | Fark | Sonuç |
|---|---|---:|---:|---:|---|
| `conv_epilogue` | tg128 / tg128@d1024 | 98,96 / 97,33 | 101,4 / 99,4 | **−%2,4 / −%2,1** | olumsuz, iki turda da |
| `delta_net_norm_fused` | tg128 | 101,49 | 101,1 | +%0,4 | fark yok |
| `matvec_split_k`, `ODANA_VK_SPLITK_ROWS=2560` | tg128 | 100,52 | 101,4 | −%0,9 | fark yok / hafif olumsuz |
| `matvec_split_k`, `ODANA_VK_SPLITK_ROWS=1000000` (hepsi) | tg128 / tg128@d1024 | 94,36 / 92,39 | 98,5 / 97,0 | **−%4,2 / −%4,8** | olumsuz |
| `delta_net_prefetch` | pp512 / tg128 | 1688 / 100,7 | 1688 / 101,5 | 0 / −%0,8 | fark yok |
| `gate_up_fused_mmq` | pp512 / d1024 | 1682 / 1498 | 1684 / 1498 | 0 | fark yok |
| `mmq_register_prefetch` | pp512 / d1024 | 1674 / 1483 | 1701 / 1490 | **−%1,6** / −%0,5 | olumsuz |
| `mmq_b_lds_aligned` | pp512 / d1024 | 1655 / 1469 | 1692 / 1493 | **−%2,2 / −%1,6** | olumsuz |

**O günkü ölçümlerle karşılaştırma:** bütün yönler tekrarlandı (hiçbir deneme kazandırmadı). Büyüklükler bazılarında
küçüldü: `mmq_register_prefetch` o gün −%4,4, bugün −%1,6. `mmq_b_lds_aligned` o gün "fark yok" ölçülmüştü, A/B'de
−%2.
**Ölçüm tuzağı:** `matvec_split_k` yaması split-K'yı yalnız `ODANA_VK_SPLITK_ROWS` ortam değişkeniyle açıyor
(varsayılan 0 = kapalı). İlk A/B turu değişkensiz koştu, yani yalnız kapalı kodu ölçtü; geçersiz sayılıp değişkenle
yeniden ölçüldü (tablodaki iki satır; ham çıktı `results_splitk_2026-12-06.txt`). Bunu yakalamak için yamalarda
`getenv` arandı; başka ortam anahtarı yok.
Açıklanmamış küçük gözlem: `mmq_register_prefetch` decode'a dokunmadığı hâlde iki turda tg128 +%1,2 verdi; MMQ decode'da
çalışmaz (n ≥ 4), fark gürültü sınırında.
Not: `gate_up_fused_mmq`'nun ilk A/B turu sırasında aynı makinede bir CPU işi çalışıyordu (9B CPU denemesi, sonra
durduruldu); o turun iki tarafı da etkilendiği için kıyas geçerli sayıldı.

## 5. Yaması olmayan denemeler (tarif)

Bunlar betik yerine elle düzenlemeyle yapıldı; kodları ya değişti ya da artık kullanılmıyor. Her biri, tarif
edilen değişiklikle tekrar edilebilir.

| Deneme | Nerede | Değişiklik | Sonuç | Neden |
|---|---|---|---|---|
| MMQ adım başına 8 blok | `mul_mmq_q4k.comp` | `kBkStep` 4 → 8 (bir süper blok; LDS 17 → 33 KB) | pp512 1718 → **967** | LDS iki katı: CU başına iş grubu yarıya; iç döngü açılınca VGPR de artıyor (ders 4-5) |
| MMQ iş parçacığı karosu 4×16, 4×32, 8×4 | `mul_mmq_q4k.comp` `kTM`/`kTN` (+ host `kMmqTokenTile`) | 128×64 4×16: 230 VGPR; 128×128 4×32: 233 VGPR + 704 B scratch; 8×4: 172 VGPR + 480 B | Qwen3-1.7B pp512: 2445 / 1492 / 2685 (4×8: 3752) | yazmaç taşması / doluluk (RESEARCH 11.8) |
| 4×16, döngü açılmaz (2026-12-06) | `mul_mmq_q4k.comp` `kTN` 16, `steps = min(...)`, host Q4_K token karosu 64 (`scratch/exp_tn.py`) | 128 VGPR (açık döngüyle 235) | pp512 1756 / d1024 1535 (4×8: 1762 / 1551) | taşma kalktı ama hız gelmedi: A yükü başına iş zaten yeterli, sınır LDS/bekleme |
| MMQ 128×16, 4×4 | aynı | `kTN` 4 | 3608 (4×8: 3752) | iş parçacığı başına daha az yeniden kullanım |
| Float işlemleri kaldırmak (yalnız zamanlama, sonuç yanlış) | `mul_mmq_q4k.comp` iç döngü | blok başına dönüşüm/FMA kaldırılıp yalnız int toplama | pp512 1642 / d1024 1500 (taban 1715 / 1521) | float işlemler darboğaz değil; Q8_K (256'lık blok) gibi şemalar kazandırmaz |
| gate_up döngüsünü 2'li açmak | `gate_up_q4k_dp4a.comp` | ana döngüde `[[unroll]]` 2 | fark yok | bellek-bağlı |
| `row`'u skaler yapmak | aynı | `subgroupBroadcastFirst(row)` | fark yok | derleyici zaten skaler tutuyordu |
| gate_up 32 satır / iş grubu (1024 iş parçacığı) + Q8_1 yazmak | aynı + host | iş grubu 128 → 1024 | tg128 102,3 → 99,4 | büyük iş grubu az sayıda: kuyruk ve doluluk kaybı |
| Kalıcı ızgara | `gate_up_q4k_dp4a.comp` + host | iş grupları satır grupları üzerinde döner; ızgara 160-1280 | 82 / 96 / 100,4 / 102,2 (taban 103,8); sınırsız döngülü 102,4 | dispatch başlatma maliyeti değil, döngü yükü ve kuyruk dengesizliği |
| Ağırlıkları önbelleğe önyükleme | düşünce deneyi + ölçüm | 64 MiB okuma (Infinity Cache'e sığar) vs 512 MiB | 351 vs 380 GB/s | küçük dispatch'i önbellek değil başlama/bitme sınırlıyor; uygulanmadı |
| `attention_reduce` iki geçiş | `attention_reduce.comp` | bağımsız yüklemeli iki geçiş | 390 µs/adım, değişmedi | küçük çekirdek; profil süresi önceki çekirdeğin kuyruğunu içeriyor olabilir |
| FlashAttention 64 / 16 satır | `attention_fa_f16.comp` | iş grubu başına sorgu satırı | 64: 218 VGPR, 3,09 TFLOPS; 16: 4,35; 32: **7,02** (tutuldu) | 64'te doluluk (CU başına 1 iş grubu), 16'da K/V yeniden kullanımı az |
| FP32 `mul_mm`: LDS `vec4` okuma, satır dolgusu, yazmaç ön-yükleme | `mul_mm_q4k.comp` (`exact`) | üç ayrı deneme | 2046 → 1886 / 1798 / 1539 | LDS okuma darboğaz değildi; ön-yükleme doluluğu düşürdü (RESEARCH 11.6) |
| İlk decode dikkati (şerit başına 4 bayt, önden yüklemesiz) | `attention_dec_f16.comp` | - | 192 GB/s (eski 205) | gecikme örtülmüyor; iki tur önden yüklemeyle 347 GB/s (tutuldu) |

## 6. Bu belgeyi güncel tutmak

Yeni bir deneme geri alınırken: (1) değişikliği `scratch/<ad>_patch.py` olarak yaz ya da `git diff`'i doğrudan
`experiments/negative/<ad>.patch` olarak sakla, (2) `scratch/make_negative_patches.py`'daki `EXPERIMENTS`'e ekle,
(3) bölüm 3'e varsayım / değişiklik / sonuç / neden / ne zaman işe yarar ile yaz. Taban commit değişirse `BASE`
(üç betikte) güncellenir ve yamalar yeniden üretilir; uygulanamayan yama betikte `FAIL` olarak görünür.
