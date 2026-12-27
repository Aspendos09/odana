# Literatür Boşluk Analizi: 575 arXiv Makalesinin Toplu Sınıflandırması (2025–2026)

> Tarih: 2026-12-22 · Veri kaynağı: arXiv API (`cs.CL`, `cs.LG`, `cs.AI`, 8 ortogonal sorgu, en yeni tarih sırasıyla 21 Aralık 2026'ya kadar)
>
> **Kapsam:** Toplam **575 tekil makale** çekildi → LLM / akıl yürütme ilgililik süzgecinden **511 makale** geçti (**466'sı 2026**, 38'i 2025, 7'si 2022–2024).

---

## 1. Sayısal Yoğunluk Matrisleri (511 İlgili Makale)

### Matris A — Mekanizma × Eğitim Rejimi
*(Bir makale birden fazla mekanizma etiketi alabilir.)*

| Mekanizma | `training_free` | `trained` | `hybrid_both` | `unspecified` | **Toplam** |
|---|---:|---:|---:|---:|---:|
| Döngü / fazla düşünme / geri izleme (`loop_overthink`) | 21 | 26 | 1 | 37 | **85** |
| Dışsal / çift-model / uyku-zamanı (`external_dual`) | 8 | 9 | 3 | 48 | **68** |
| Geri çağırma / veri yeniden kullanımı (`retrieval_reuse`) | 5 | 19 | 0 | 42 | **66** |
| Paralel dal / arama / birleştirme (`parallel_branch`) | 5 | 19 | 1 | 33 | **58** |
| KV token/cümle budama (`kv_eviction`) | 12 | 5 | 2 | 30 | **49** |
| KV nicemleme (`kv_quant`) | 2 | 2 | 0 | 6 | **10** |
| Metin katlama / özetleme (`text_folding`) | **2** | 1 | 1 | 3 | **7** |
| KV kümeleme / birleştirme (`kv_merge_pool`) | **2** | 0 | 0 | 0 | **2** |

### Matris B — Mekanizma × Model Sınıfı

| Mekanizma | `general_dense` | `looped` | `quantized_weights` | `moe` | `nope_relbias` |
|---|---:|---:|---:|---:|---:|
| `loop_overthink` | 74 | 4 | 5 | 3 | **0** |
| `external_dual` | 65 | 2 | **0** | 1 | **0** |
| `retrieval_reuse` | 58 | 5 | 3 | 0 | **0** |
| `parallel_branch` | 50 | 3 | 2 | 4 | **0** |
| `kv_eviction` | 40 | 4 | 3 | 2 | **0** |
| `kv_quant` | 4 | 3 | 3 | 0 | **0** |
| `text_folding` | 6 | 1 | **0** | **0** | **0** |
| `kv_merge_pool` | 2 | **0** | **0** | **0** | **0** |

### Boşluk Sondaları (511 Makalede Birebir Kesişim Sayısı)

| Sonda | Kesişim sayısı | En yakın komşular (ve neden boşluğu kapatmıyorlar) |
|---|---:|---|
| **P1:** Dışsal/uyku özeti + hedef modelin canlı KV'sine besleme (*External-Summary Dual-Stream*) | **0** *(geniş taramada 2 yakın komşu)* | `FaithKV` (`2612.28330`, uç-kenar KV aktarımı), `MentorPulse` (`2608.20927`, çapraz-dikkatli gizli rehberlik — eğitimli) |
| **P2:** Metin katlama + düşük-bit/kümeli gölge KV hibriti | **0** | `FaithKV` (`2612.28330`), `LLA` (`2607.15456`, eğitimli SVD codec) — hiçbiri metin notu + gölge KV birleştirmiyor |
| **P3:** Eğitimsiz uçuş-ortası paralel dal çapraz tozlaşması + tek daldan devam | **0** | `GitOfThoughts` (`2606.14470`, git hafıza birleştirme — yeni sorularda doğruluk artırmıyor); eğitimsiz uçuş-ortası tek-dal devam yok |
| **P4:** Ağırlık-nicemlenmiş (2–3 bit) fazla düşünmeyi katlamayla kurtarma | **0** | `2612.11997`, `2612.12635`, `2612.12491`, `2612.24291` — hepsi kısaltma/bütçe/kalibrasyon kullanıyor, **hiçbiri katlama denemiyor** |
| **P5:** Eğitimsiz sıfır-atış katlama sonrası **devam** dinamikleri | **0** | `ReFold` (`2610.07863`, turlar-arası *inter-turn* katlama, tek düşünme *intra-thought* değil) |
| **P6:** Döngülü (looped) modelde eğitimsiz katman/geçiş-asimetrik katlama | **0** | `SinkLoop` (`2612.26528`), `LoopExit` (`2612.17080`), `LoopDelta` (`2612.21564`) — hepsi prefill paylaşımı veya nicemleme, anlamsal katlama yok |
| **P7:** NoPE / göreli-bias global KV'de doğrudan kümeleme/birleştirme | **0** | 511 makalede `nope_relbias` sütunu **tamamen 0** |
| **P8:** Çıkmaz dal çatallanma noktasında negatif logit bağışıklığı / itici KV | **0** | `ConciseQuant` (`2612.24291`) ve `2611.33133` ağırlık/kalibrasyon düzenliyor; dinamik çatallanma logit baskısı yok |

---

## 2. Taramadan Çıkan 4 Kritik Komşu Makale (Aralık 2026)

Bu dört çalışma, boşlukları daraltmadan önce **doğrudan bilmemiz gereken** en yakın öncüllerdir:

1. **`ReFold` (`arXiv:2610.07863`, 2026-10-06):** Eğitimsiz, geri alınabilir (*reversible*) bağlam katlama. Ancak yalnız **turlar arası (*inter-turn*)** ajan geçmişinde çalışıyor; tek bir uzun `<|content_thinking|>` izinin *içinde* katlama ve özgün KV koruma yapmıyor.
2. **`MEMENTO` (Multi-Turn KV, `arXiv:2612.10360`, 2026-12-07):** *2604.09852'den farklı bir makale.* Decode bellek-bant-genişliğine takıldığı için modeli kendi bağlamını $1+\varepsilon$ maliyetle yeniden okutup gelecekteki sorgulara erişilebilir KV'leri tutuyor.
3. **`Reasoning under a cover text` (`arXiv:2612.32448`, 2026-12-19):** Döngülü transformer'ların *last-loop* KV belleğinin, yüzeydeki metinde hiç yazmayan ara hesapları gizlice taşıyabildiğini kanıtlıyor. Bizim Inkling 2 Mini'deki `4.1 Dört yuva` (**18/18 özgün KV vs. 1/18 baştan işlenmiş**) gözlemimizin kuramsal ikizi.
4. **`How Compression Breaks Long CoT` (`arXiv:2612.11997`, 2026-12-07):** 3-bit GPTQ modellerinin döngüye girmeden de **uzun genişlemiş (*dilated*) izler** ürettiğini ve zorla cevap aldırmanın kaybın yalnız %20'sini kurtardığını gösteriyor.
5. **`GitOfThoughts` (`arXiv:2606.14470`, 2026-06-12) — Önemli Negatif Sonuç:** Geçmiş problemlerden epizodik hafıza tutmak yeni problemlerde (kosinüs benzerliği < 0,8) **doğruluğu artırmıyor**. Bu bulgu, Hat C'de "geçmiş problem kartları" yerine **yalnız aktif proje / oturum içi geri çağırmaya** odaklanmamız gerektiğini doğruluyor.

---

## 3. Gerçekten Boş Olan ve En Yüksek Performans Potansiyelli 6 Araştırma Alanı

### Boşluk 1 — Dışsal / Çift-Model Özet + Canlı KV Emilimi (*Cross-Model Dual-Stream Injection*)
- **Durum:** 511 makalede **0 yayın**.
- **Fikir:** Özetleme işini hedef düşünme modelinin yüksek-düşünme modundan tamamen ayır (`effort=none, temp=0` uyku çağrısı veya CPU'da paralel çalışan 2B–4B ikinci model) → üretilen tertemiz özeti hedef modelin ham düşünmesi **hâlâ KV'deyken** tek bir prefill ile içeri besle → ham bloğu sil.
- **Neden yüksek performans?** Hem not şişmesi ve araç halüsinasyonu sıfırlanır, hem de hedef modelin kendi *dual information stream* KV kanalı korunur (`3.2 Uyku fazı`: 97/97 `keep-kv` vs 91/97 `recompute`).

### Boşluk 2 — Ağırlık-Nicemlenmiş (2–3 Bit) Uzun Düşünmeyi Katlamayla Kurtarma (*Quantization-Dilation Rescue*)
- **Durum:** 511 makalede **0 yayın** (mevcut 63 nicemleme+CoT makalesi hep kısaltma, bütçe kesme veya kalibrasyon kullanıyor).
- **Fikir:** `2612.11997`'nin gösterdiği 3-bit genişleme (*dilation*) ve sonlanmama sorununu, **periyodik uyku katlaması + `splice`** ile tedavi edip Q3/IQ3 modelin Q6/Q8 doğruluğuna yaklaşıp yaklaşmadığını ölçmek.
- **Etkin bellek/hız kazancı:** Tutarsa aynı VRAM'de 2× daha büyük bir model çalıştırma imkânı.

### Boşluk 3 — Uçuş-Ortası Eğitimsiz Çapraz Tozlaşma (*Mid-Flight Horizontal Folding*)
- **Durum:** 511 makalede **0 yayın** (paralel dallar hep sonda oylanıyor veya eğitimle birleştiriliyor).
- **Fikir:** `3 × 2K` kısa paralel dal → uçuş ortasında `effort=none, temp=0` uyku-birleştirici ile 3 dalın *örtüşmeyen* bulgularını + elenen çıkmazlarını tek 250 token'lık duruma birleştir → tek dal (`1 × 4K`) oradan bitirsin.
- **Aynı bütçede doğruluk kazancı:** Her bir dalın tek başına 0/3 alacağı çok-ipuçlu görevlerde aynı toplam token bütçesiyle 1/1 çözme potansiyeli.

### Boşluk 4 — Metin Katlama + Aşırı Düşük Bitli / Kümelenmiş "Gölge KV" Hibriti
- **Durum:** 511 makalede **0 yayın** (`text_folding ∩ (kv_quant ∪ kv_merge_pool) = 0`).
- **Fikir:** 250 token'lık uyku notu FP16/Q8 tam hassasiyette kalırken, atılan 4K ham blok tamamen silinmez — 2-bit nicemlenmiş veya 64–128 satırlık ağırlıklı küme merkezine (`HEAD_DIM=128`, $\ln n$ ağırlıklı) indirilmiş "gölge katman" olarak arkada kalır.

### Boşluk 5 — NoPE / Göreli-Bias Global KV'de Doğrudan Kümeleme ve Döngü-Yuvası Asimetrisi
- **Durum:** 511 makalede `nope_relbias` sütunu **tamamen 0**; döngülü modellerde eğitimsiz anlamsal/yuva-asimetrik katlama **0**.
- **Fikir:** RoPE olmadığı için global KV'de doğrudan vektör kümeleme (`2.1`, düzeltilmiş `HEAD_DIM=128`) + 8 global yuvanın hangilerinin *dual stream*'i taşıdığını (`run_slots`) çıkarıp yalnız kritik yuvalara yüksek bütçe ayırmak.

### Boşluk 6 — Eğitimsiz Sıfır-Atış Katlama-Sonrası Devam Protokolü (*Intra-Thought Zero-Shot Continuation*)
- **Durum:** 511 makalede **0 yayın** (`ReFold` yalnız turlar arası çalışıyor; tek düşünme içi sıfır-atış devam analizi yok).
- **Fikir:** Hazır (eğitimsiz) bir modelin katlama sonrası **hemen cevap değil, düşünmeye devam** ederken yaşadığı çöküşleri (baştan hesaplama, erken bitirme, kayan pencere kuyruğu çekimi) sistematik olarak sınıflandırıp yalnız çıkarım-zamanı araçlarıyla (`splice`, geçiş şablonu, `State-Diff`) çözmek.

---

## 4. Hemen Denemeye Değer İlk 3 Boşluk (Kaldıraç Sırasıyla)

1. **Boşluk 1 + Boşluk 6 (Uyku/İkinci-Model Dual-Stream + Tam Devam):** Mevcut `replay.py` ve `experiment.py` altyapısıyla hemen ölçülebilir; tutarsa hem `odana`'ya doğrudan girer hem de literatürde sıfır-atış ilk örnek olur.
2. **Boşluk 3 (Uçuş-Ortası Çapraz Tozlaşma):** `1 × 12K` vs `3 × 2K → uyku birleştirme → 1 × 4K` eşit-token deneyi yarım günde kurulur.
3. **Boşluk 2 (Q3/IQ3 Nicemleme Kurtarma):** `odana`'daki mevcut IQ2/Q3/Q8 GGUF'larla doğrudan "Q3 + uyku katlaması vs. Q8 ham" testi koşulabilir.
