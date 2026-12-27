# Uzun Düşünme ve Bağlam Yönetimi: Ayrıntılı Deney Planı (E1–E6)

> İlgili belgeler: [reasoning_context.md](reasoning_context.md) · [reasoning_context_ideas.md](reasoning_context_ideas.md) · [literature_gap_analysis.md](literature_gap_analysis.md)
> Tarih: 2026-12-22
>
> **Amaç:** 575 arXiv makalesinin sınıflandırmasından çıkan **6 doğrulanmış literatür boşluğunu** ve `odana` üzerinde yerel küçük modeller için aynı donanım/token bütçesinde en yüksek doğruluk ve bellek kazancı potansiyeline sahip 6 deney paketini (E1–E6), tekrarlanabilir protokol, kontrol kolları, metrikler ve kesin geçiş/eleme (*Go/No-Go*) koşullarıyla tanımlamak.

---

## 0. Ortak Deney Protokolü ve Geçerlilik Kuralları

Her deney paketi aşağıdaki 6 kurala uymadan geçerli sayılmaz:

1. **İki Görev Sınıfı Ayrımı (zorunlu):**
   - **Sınıf 1 — Kayıpsız Çok-Durumlu Görevler** (`registers` 40 zincir, çok dosyalı tarama): Her ara sonuç cevap için zorunludur; bilgi kaybı doğrudan yakalanır.
   - **Sınıf 2 — Tek-Hedefli / Çıkmaz-Sokaklı Görevler** (ekili hata avı, `audit`, `chain`, HumanEval+ 6144'te kesilen 27 soru, çok dosyalı debugging): Düşünmenin çoğu sapma/elemedir; yalnız anomaliler ve elenen yollar değerlidir.
   - *Kural:* Her görevde `none` (0 düşünme) kolu önce ölçülür ve sıfıra yakın olmalıdır.
2. **İki Aşamalı Sınav:**
   - **Aşama I (Hızlı Eleme — `replay.py`):** Katlamadan hemen sonra cevap istenir (salt geri çağırma / *recall*). Zayıf fikirler ucuza elenir.
   - **Aşama II (Nihai Karar — `experiment.py`):** Katlamadan sonra **düşünmeye devam** ettirilir. Hiçbir yöntem Aşama II'yi geçmeden başarılı sayılmaz.
3. **Kayan Pencere Ayrımı:** Inkling 2 Mini'nin 48 yuvasının 40'ı 1024-token kayan pencereli olduğundan, `keep-kv` tek başına yorumlanmaz; her zaman **`windows`** (notsuz kayan pencere), **`splice`** (kayan pencere temiz) ve **`recompute`** (baştan işlenmiş) kollarıyla yan yana raporlanır.
4. **Sıcaklık Eşitliği:** `sleep` (`temp=0`) ile diğer not stilleri kıyaslanırken mutlaka `temp=0` eşdeğeri (`scaffold-cold`) koşulur.
5. **Adil Bütçe (Iso-Token / Iso-WallClock):** Not üretimi, uyku-fazı prefill'i, hakem çağrısı ve KV kopyalama süreleri toplam token ve duvar saati hesabına dâhil edilir. Tepe bağlam `max(katlama_öncesi, katlama_sonrası)` olarak dürüstçe hesaplanır.
6. **Çekirdek / Tensör Biçim Denetimi:** KV baytlarını doğrudan işleyen her deney (E5) için `HEAD_DIM = 128`, `CACHES = 16` ve FP16/Q8 biçim varsayımı çalıştırmadan önce birim testiyle doğrulanır.

### Ortak Metrik Şeması
Her koşu satırında kaydedilecek alanlar:
- `accuracy` (Sınıf 1: korunan / toplam; Sınıf 2: bulunan hata / geçen test)
- `peak_ctx` (istem dışı tepe KV satırı)
- `total_tokens` (ham düşünme + not/uyku + devam + cevap)
- `wall_s` (toplam duvar saati, sn)
- `unfinished_rate` (`max` / `context` / `loop` ile biten oranı)
- `rederive_rate` (katlama sonrası zaten çözülmüş adımı yeniden hesaplama oranı)
- `effective_multiplier` (aynı doğruluk için temel çizgiye göre bellek/süre oranı veya aynı bütçede doğruluk farkı)

---

## E1 — Dışsal / Çift-Model Özet + Canlı KV Emilimi *(Boşluk 1)*

- **Araştırma sorusu:** Ayrı bir `effort=none, temp=0` uyku çağrısının — ya da tamamen farklı küçük bir modelin (Qwen3.5-4B / 2B) — yazdığı *dışsal* özet, hedef düşünme modelinin (Inkling 2 Mini) ham düşünmesi **hâlâ KV'deyken** prefill edildiğinde, hedef modelin gizli KV kanalını (*dual information stream*) emiyor mu?
- **Önceki sinyal:** `3.2 Uyku fazı` (97/97 `keep-kv`, 91/97 `recompute`, 248 token).

### Deney Kolları (aynı `raw`, aynı tohumlar)
| Kol | Özeti kim yazar? | Sıcaklık | Katlama modu | Neyi ölçer? |
|---|---|---:|---|---|
| `full` | — | — | yok | Üst sınır |
| `windows` | — | — | yalnız global düşür | Kayan pencere tabanı |
| `scaffold-cold:keep-kv` | Inkling (düşünme içi) | 0 | `keep-kv` | Sıcaklık eşitliği kontrolü |
| `sleep:keep-kv` | Inkling (`effort=none`) | 0 | `keep-kv` | Uyku + kayan kuyruk + özgün KV |
| `sleep:splice` | Inkling (`effort=none`) | 0 | `splice` | **Saf** uyku + özgün KV (kuyruksuz) |
| `sleep:recompute` | Inkling (`effort=none`) | 0 | `recompute` | Yalnız uyku metni (özgün KV yok) |
| `second-4B:keep-kv` | Qwen3.5-4B | 0 | `keep-kv` | Yabancı özet + kayan kuyruk + özgün KV |
| `second-4B:splice` | Qwen3.5-4B | 0 | `splice` | **Saf** yabancı özet + özgün KV |
| `second-4B:recompute` | Qwen3.5-4B | 0 | `recompute` | Yalnız yabancı özet metni |

### Görevler ve Ölçüm
- **Aşama I:** `registers` (40 zincir, 1500 ve 3500 kesimleri, ≥ 4 tohum) + `audit`.
- **Kritik ayrım:** `second-4B:splice > second-4B:recompute` çıkarsa, **başka bir modelin yazdığı metnin bile hedef modelin gizli KV kanalını emdiği** kanıtlanır.

### Geçiş / Eleme Koşulu
- `sleep:splice` veya `second-4B:splice` ≥ **%95** koruma ve `recompute`'tan belirgin üstünse → **E2 (Tam Devam)** aşamasına geçer.
- `second-4B` (CPU/paralel) ≥ **%93** koruma verirse → sunucuda **0 ms arka plan özetleyici** mimarisine aday olur.

---

## E2 — Sıfır-Atış Katlama-Sonrası Tam Devam & Çoklu Katlama *(Boşluk 6 + Hat A)*

- **Araştırma sorusu:** E1'i geçen uyku / çift-model katlaması, katlamadan hemen sonra cevabı kapatmak yerine **düşünmeye devam edildiğinde** ve **4+ kez üst üste katlandığında** doğruluğu koruyor mu?

### Protokol
1. **Tek katlama tam devam (Sınıf 1 & Sınıf 2):**
   - Sınıf 1 (`registers`): 1500 ve 3500 token'da katla, `ASK_NOW` yapma; model R40'a kadar kendisi bitirsin.
   - Sınıf 2 (8 ekili hatalı dosya + HumanEval+ 6144'te kesilen 27 soru): 4K ve 8K'da katla, model kendisi bitirsin.
   - Sınıf 2 uyku şablonu (4.2 Tahmin Hatası + NoGo):
     ```text
     1. Scanned (range only): ...
     2. Anomalies (EXPECTED X -> SAW Y, exact file:line): ...
     3. Rejected hypotheses (hypothesis | reason): ...
     4. Exact next step (1 sentence): ...
     ```
2. **4× üst üste çoklu katlama (16K–32K toplam düşünme):**
   - `append`: Her uyku notu bir öncekinin altına eklenir.
   - `overwrite`: Uyku çağrısı eski notları + yeni ham bloğu okuyup tek güncel not yazar.
   - `sleep+state-diff`: Uyku çağrısı yalnız 2–5 satırlık patch (`+name = val`, `-name`, `+rejected ...`, `=next: ...`) üretir; runtime deterministik tabloyu günceller ve `raw` hâlâ KV'deyken besler.
   - `4-slot PBWM` (yalnız Sınıf 2'de): Sabit 4 yuva (`SLOT_1..4`, max 35 token) + `KEEP / MERGE / OVERWRITE`.
3. **Döngü sonrası kurtarma (Aşama 3):**
   - `DetectRepetitionLoop` tetiklendiğinde cevabı kesmek yerine döngü başına dön, uyku fazıyla `"X yolu döngüye girdi, elendi"` notu düş, **`splice`** uygula ve 128 token boyunca `temp=1.05` (LC-NE tonik sıfırlama) ile devam ettir.

### Geçiş / Eleme Koşulu
- Tam devam doğruluğu `full` ile gürültü içinde (≤ **−2 puan**), tepe bağlam ≥ **2,5×** düşük, `rederive_rate` < **%15**, duvar saati `full`'dan kötü değilse → `native/server/chat_api.cpp` entegrasyonuna geçer.
- Başarısız olursa patolojiler sınıflandırılır (`NEGATIVE_RESULTS.md`) ve **Aşama 5 (ince ayar)** değerlendirilir.

---

## E3 — Ağırlık-Nicemlenmiş (IQ2 / Q3) Uzun Düşünmeyi Katlamayla Kurtarma *(Boşluk 2)*

- **Araştırma sorusu:** `arXiv:2612.11997` 3-bit nicemlemenin uzun CoT'ta genişleme (*dilation*) ve sonlanmama yarattığını, zorla cevap aldırmanın kaybın yalnız %20'sini kurtardığını gösterdi. **Periyodik uyku katlaması + `splice`** bu aşırı nicemlenmiş küçük modelleri Q6/Q8 doğruluğuna yaklaştırabilir mi?

### Deney Kolları (aynı görev seti, aynı tohumlar)
| Kol | Model nicemlemesi | Müdahale | Rolü |
|---|---|---|---|
| `q8-full` | Q8_0 / Q6_K | Yok | Yüksek-bit üst sınır |
| `q3-full` | Q3_K / IQ3_XS (veya IQ2) | Yok | Nicemleme çöküşü temel çizgisi |
| `q3-force-close` | Q3_K / IQ3_XS | Bütçede zorla kapatma (`2612.11997` kontrolü) | Literatür temel çizgisi |
| `q3-sleep-keepkv` | Q3_K / IQ3_XS | Her 4K'da uyku katlaması (`keep-kv`) | Katlama kurtarması |
| `q3-sleep-splice` | Q3_K / IQ3_XS | Her 4K'da uyku katlaması (`splice`) | Kuyruk temizlemeli kurtarma |
| `q3-sleep-tonic` | Q3_K / IQ3_XS | `splice` + döngüde 128 token `temp=1.05` | Tonik sıfırlama katkısı |

### Görevler ve Ölçüm
- `registers` (40 zincir), 8 ekili hatalı dosya, HumanEval+ 27 kesilen soru.
- Özellikle **sonlanmama oranı (`unfinished_rate`)**, **ortalama toplam token**, **doğruluk** ve **VRAM (GB)** birlikte raporlanır.

### Geçiş / Eleme Koşulu
- `q3-sleep-*`, `q3-full` ve `q3-force-close` kaybının ≥ **%50'sini** geri kazanıyor ve `unfinished_rate`'i yarıdan fazla düşürüyorsa → **doğrudan VRAM kazancı** kanıtlanmış olur (aynı bellekte 2× büyük model).

---

## E4 — Uçuş-Ortası Eğitimsiz Çapraz Tozlaşma *(Boşluk 3 + Hat B)*

- **Araştırma sorusu:** Eşit toplam token bütçesinde (`12K`), tek uzun zincir (`1 × 12K`) veya klasik sonda oylamalı paralel arama (`3 × 4K`) yerine, **uçuş ortasında** 3 kısa dalın bulgularını uyku-fazıyla tek beyinde birleştirip tek daldan bitirmek daha yüksek doğruluk verir mi?

### Deney Kolları (Eşit Toplam Bütçe = 12K token)
1. **`serial-12k`:** Tek dal, 12K bütçe (E2'deki kazanan uyku katlamasıyla).
2. **`parallel-vote`:** `3 × 4K` bağımsız dal → sonda çoğunluk oylaması (*Self-Consistency*).
3. **`parallel-judge`:** `3 × 4K` bağımsız dal → sonda `effort=none, temp=0` uyku-hakemi ile birleştirme ve kaynak koddan doğrulama.
4. **`midflight-xpoll` (özgün kol):**
   - `SaveState("prompt")` + `SaveKvRows` ile prompt 1 kez işlenir.
   - `3 × 2K` kısa paralel dal koşulur (farklı tohumlar + Sınıf 2'de farklı başlangıç açısı ipuçları: *sınır koşulları / işaret-birim / kontrol akışı*).
   - **Uçuş ortası birleştirme:** Tek bir `effort=none, temp=0` uyku çağrısı 3 dalın ham kayıtlarını okuyup **örtüşmeyen bulguları + elenen çıkmazları** tek 250–300 token'lık ortak duruma yazar.
   - **Tek dal devam (`1 × 4K–5K`):** Birleşik durum prompt'un arkasına verilir ve tek dal çözümü tamamlar.

### Görevler
- Tek dalın tek başına kaçırdığı çok-ipuçlu görevler: çok dosyalı hata avı (2–3 farklı dosyada ipucu), HumanEval+ 27 zor soru, `audit` (90 satırda 9 hata).

### Geçiş / Eleme Koşulu
- `midflight-xpoll`, eşit duvar saati ve eşit toplam token'da hem `serial-12k`'yı hem `parallel-vote`'u ≥ **+5 puan** geçerse (veya çok-ipuçlu görevlerde `parallel-vote = 0/3` iken çözebilirse) → çıkarım-zamanı paralel birleştirmenin tek uzun zincire üstünlüğü doğrulanır.

---

## E5 — NoPE KV Kümeleme, 8-Yuva Ablasyonu ve Metin + Gölge KV Hibriti *(Boşluk 4 & 5)*

- **Araştırma sorusu:**
  1. Düzeltilmiş `HEAD_DIM = 128` ile Inkling'in RoPE-suz global KV satırları metin notu olmadan doğrudan kümelenebilir mi?
  2. Inkling'in 8 global yuvasının (`5`, `11×3`, `17×3`, `23`) hangileri *dual information stream*'i taşıyor?
  3. Tam hassasiyetli (FP16/Q8) uyku notunun arkasına **64–128 satırlık kümelenmiş / 2-bit "gölge KV"** bırakmak, tek başına nottan daha iyi mi?

### Deney Kolları
1. **Düzeltilmiş `2.1` (FP16 KV zorunlu, `HEAD_DIM = 128`):**
   - `pool-256` (düz k-means merkezleri)
   - `weighted-256` (küme büyüklüğü ağırlıklı — CentroidKV $\ln n$ üst sınırı)
   - `stride-256` (her $k$. satır kontrolü)
   - `anchors-150` / `anchors-540` vs `random-540` (sismograf cümle seçimi kontrolü)
2. **8-Yuva Ablasyonu (`run_slots`):**
   - `recompute + {0}`, `recompute + {1-3}`, `recompute + {4-6}`, `recompute + {7}`, `recompute + {0-3}`, `recompute + {4-7}`, `recompute + all`, `keep-kv + all(recompute)`.
   - Amaç: *Dual information stream*'in hangi döngü geçişinde yoğunlaştığını haritalamak.
3. **Metin + Gölge KV Hibriti (`sleep + shadow-kv`):**
   - Yalnız `weighted-256` veya `sleep:recompute` eksik kaldığında (ör. 91/97'den 97/97'ye çıkmak için veya çoklu katlamada):
     `[prompt] + [64–128 satır ağırlıklı gölge KV] + [250 token FP16 uyku notu]`.

### Geçiş / Eleme Koşulu
- `weighted-256` ≥ **%85** koruma verirse → özel $\ln n$ bias'lı gerçek sıkıştırma çekirdeği yazmaya değer.
- `run_slots` bilginin ≤ 3 yuvada toplandığını gösterirse → katman-asimetrik KV bütçesi (diğer 5 yuvada agresif silme) açılır.
- `sleep + shadow-kv`, `sleep:splice`'ı çoklu katlamada veya zor görevlerde belirgin geçerse → hibrit mimariye geçilir.

---

## E6 — Aktif Oturum İçi Arşiv Geri Çağırma & Otomatik `[REF]` Enjeksiyonu *(Hat C)*

- **Kapsam sınırı (`GitOfThoughts`, `2606.14470` bulgusu):** Geçmiş farklı problemlerden epizodik hafıza tutmak yeni problemlerde işe yaramıyor; bu yüzden E6 **yalnız aktif oturum ve aktif proje dosyaları** ile sınırlıdır.
- **Ne zaman koşulur?** E2 (çoklu katlama) ve E4 tamamlandıktan sonra, çok dosyalı görevlerde aktif notlar şişmeye başladığında.

### İki Deney Kolu
1. **E6a — Uyku-Notu Arşivi (`4.6` geri çağırmalı):** Aktif bağlamda yalnız son $K$ uyku notu (veya güncel `State-Diff`) kalır; eski uyku notları ve ham bloklar RAM/BM25 indeksine iner. Düşünme sırasında arşivdeki bir sembol/satıra atıf geçince ilgili eski not otomatik geri çağrılır.
2. **E6b — Düşünme-İçi `[REF]` Enjeksiyonu:** Çok dosyalı kod incelemesinde, düşünmede adı geçen ama prompt'ta olmayan fonksiyon/sınıf tanımı yerel indeksten (<10 ms, CPU) çekilip `[REF path:L40-L55] ... [/REF]` bloğuyla enjekte edilir; katlama anında ham blokla birlikte KV'den düşürülür.

### Geçiş / Eleme Koşulu
- Çok dosyalı görevlerde ek aktif bağlam < **1K token** iken doğrulukta ≥ **+10 puan** artış.

---

## Uygulama Sırası ve Bağımlılık Haritası

```text
E1 (Uyku / 2. Model + splice/windows + scaffold-cold)
 ├──► E2 (Tam Devam + 4× Çoklu Katlama + Sınıf 2 Hata Avı & HumanEval+)
 │     ├──► Sunucu Entegrasyonu (native/server/chat_api.cpp)
 │     └──► E6 (Çok Dosyalı Arşiv Geri Çağırma & [REF])
 ├──► E3 (Q3/IQ3 Nicemleme Kurtarma — E1'deki kazanan uyku şablonuyla)
 └──► E4 (Uçuş-Ortası Çapraz Tozlaşma — 1×12K vs 3×2K→uyku→1×4K)

E5 (Düzeltilmiş HEAD_DIM=128 KV Kümeleme + 8-Yuva Ablasyonu + Gölge KV)
 └──► Paralel koşulur; tutarsa E2'ye hibrit kol olarak eklenir
```

| Paket | Tahmini süre | Önkoşul | Ana karar |
|---|---|---|---|
| **E1** | Koşuyor / 0,5 gün | Yok | Uyku / 2. model + `splice` gerçekten saf kazanç mı? |
| **E5** | Koşuyor / 0,5 gün | `HEAD_DIM=128` düzeltmesi | Metinsiz KV kümeleme veya yuva asimetrisi çalışıyor mu? |
| **E2** | 1–2 gün | E1 | Katlama sonrası **düşünmeye devam** ve 4× katlama geçiyor mu? |
| **E3** | 1 gün | E1 | Q3/IQ3 nicemleme genişlemesi katlamayla kurtarılıyor mu? |
| **E4** | 1–2 gün | E1 | Uçuş-ortası çapraz tozlaşma tek uzun zinciri geçiyor mu? |
| **E6** | 2–3 gün | E2 | Çok dosyalı projede aktif arşiv + `[REF]` +10 puan getiriyor mu? |
