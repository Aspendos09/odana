# llama-server ölçüm planı (H1, H4)

Amaç: yerel motor yazmadan önce, bugünkü llama-server'ın panel iş yükünde ne kadar zaman kaybettiğini ve bunun yalnız
bayraklarla ne kadar kapandığını ölçmek (`ARCHITECTURE.md` bölüm 1.2). Sonuç, yerel motora yatırım kararının girdisidir.
Kaynaklar `RESEARCH.md` bölüm 4'te.

## 1. Bugünkü durum

- Bench profilinin llama-server argümanları: `-c 16384 -np 1 -b 2048 -ub 512
  -fa on -ctk f16 -ctv f16`. **`--ctx-checkpoints`, `-cms`, `--cache-ram` verilmiyor**, yani varsayılanlar geçerli:
  32 denetim noktası, **en az 8192 token arayla**, 8192 MiB RAM önbelleği.
- Ev kurulumundaki llama.cpp sürümü `b12628` (Windows Vulkan). DeltaNet işleminin
  başlangıç durumu ve anlık görüntü desteği (#24086) **`b12676`** ile geldi, yani bu kurulumda yok.
- Spekülatif çözümleme yasak (T2: metni değiştirdi). Buradaki ölçümler onu kullanmaz.

## 2. Hipotezler

| # | Hipotez | Beklenen |
|---|---|---|
| H1 | Hibrit modelde (Qwen3.5) 2. ve sonraki turlarda prompt baştan işleniyor, çünkü 16k bağlamda 8192 token arayla denetim noktası neredeyse hiç oluşmuyor | `-cms` küçültülünce N. tur prompt süresi yeni token sayısıyla orantılı olur |
| H1b | Panel geçmişi kırptığında (`MAX_HISTORY_TURNS = 4`, `assistant.js`) önek değişiyor, denetim noktası işe yaramıyor | Kırpma olan turlarda kazanç kaybolur |
| H4 | Sabit sistem metni + araç tanımları her sohbetin ilk turunda yeniden işleniyor | `--slot-save-path` ile önceden kaydedilmiş slot ilk turu kısaltır |

## 3. Deney

Her deney aynı GGUF ile (ör. `Qwen3.5-4B-FT-v3.Q5_K_M`), ısınmış sunucuda, sıcaklık 0'da yapılır. Her tur için
llama-server cevabındaki `timings.prompt_n`, `timings.prompt_ms`, `timings.predicted_ms` kaydedilir.

| Kol | Sunucu | Ek bayraklar |
|---|---|---|
| A (bugün) | b12628 | yok |
| B | b12628 | `--ctx-checkpoints 32 -cms 256` |
| C | ≥ b12676 | yok |
| D | ≥ b12676 | `--ctx-checkpoints 32 -cms 256` |

İş yükü: panel bench'inin kısa seti (`N1,N3,N8,N11`) ile çok turlu bir oturum (her soruda 3-6 araç turu).
`scratch/panel_bench.py`'nin köprüsü istekleri zaten kaydediyor; `timings` alanı
kayda eklenmeli.

Ölçülecekler:
1. Tur başına `prompt_n` (gerçekten işlenen token) ve `prompt_ms`; A'ya göre oran.
2. Metin aynı mı? Sıcaklık 0'da A ile B/C/D'nin cevapları karşılaştırılır. Denetim noktasından devam etmek sayıları
   değiştirebilir. Değiştiriyorsa T2 gibi raporlanır ve panel puanıyla (kısa set) ayrıca ölçülür.
3. H1b: kırpma olan turlar ayrı işaretlenir.

Not: GPU'yu kullanan bu ölçümleri sahibi başlatır (oyun oynarken VRAM'i doldurmamak için).

## 4. Sonuç tablosu (doldurulacak)

| Kol | 1. tur prompt_n / ms | 2. tur prompt_n / ms | N. tur ort. prompt_n / ms | Metin A ile aynı mı | Panel puanı |
|---|---|---|---|---|---|
| A | | | | - | |
| B | | | | | |
| C | | | | | |
| D | | | | | |

## 5. Karar

- B ya da D, N. turu yeni token düzeyine indiriyorsa ve metin aynıysa: önce bench profiline bu bayraklar
  eklenir. Motordaki önek anlık görüntüsü (bölüm 6) yalnız tarayıcı için kalır.
- İnmiyorsa (ör. H1b): sorun panel tarafında (önek kararlılığı) çözülür, sonra yeniden ölçülür.
- Yerel motorun Vulkan arka ucu (H2, H3) ancak bu boşluklar kapandıktan sonra ve `llama-bench` profilinde
  DeltaNet'in prompt süresinin büyük pay aldığı görülürse ele alınır.
