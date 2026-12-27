# Uzun Düşünmede Bağlam Yönetimi: Özgün, Mimari-Bağımsız ve Sinirbilim Temelli Fikirler

> İlgili belge: [reasoning_context.md](reasoning_context.md) · Tarih: 2026-12-22
>
> **Amaç:** Düşünme uzunluğunu kısaltmadan ve (ilk aşamada) ince ayar yapmadan, yüksek düşünme modundaki hazır modellerin bağlamı doldurmasını önlemek için literatürün ötesine geçen özgün yaklaşımları, `odana` ve genel LLM mimarileri için tek yerde toplamak.
>
> **Tetikleyen erken gözlemler:**
> - Eğitimsiz Inkling 2 Mini'de bile `keep-kv` (KL 0,032) < `recompute` (KL 0,045) — Memento'nun *dual information stream* etkisi sıfır-atışta da çalışıyor.
> - Serbest not üretiminde (`break_after=NOTE_MIN` ile `\n\n` bekleme) model yüksek düşünme modundan çıkamıyor: not ham düşünmenin **%19–78'ine** şişebiliyor, not içinde düşünmeye devam edip olmayan araç çağırabiliyor (`gnss.py`), ya da boş satır koyunca erken kesiliyor.

---

## 1. `odana` ve Hazır Model Darboğazına Doğrudan Çözümler

### 1.1 İskeletli, Alan-Kapılı Not (*Scaffolded Field-Gated Notes*)
- **Çözdüğü sorun:** Not şişmesi (%19–78), not içinde düşünmeye devam etme, sahte araç çağrısı, erken `\n\n` kesilmesi.
- **Mekanizma:** Notun yapısını modele bırakma; iskeleti runtime yönetsin:
  1. **İki zararlı alanı kaldır:** `Goal:` (istem zaten KV'de) ve `Open questions:` (yüksek düşünme modundaki modeli not içinde kendi sorusunu çözmeye itiyor).
  2. **Alan başlıklarını tek tek besle, her alana mikro-tavan koy:**
     - `\n[NOTE]\nFindings:` → satır sonu / max ~120 token (yalnız kesin bulgu, satır no, sembol)
     - `\nRejected:` → satır sonu / max ~80 token ("denendi, şu yüzden elendi")
     - `\nNext:` → **tek cümle**, `\n` görünce kes / max ~35 token (modelin not içinde sonraki adımı çözmesini fiziksel olarak engeller)
     - `\n[/NOTE]\n` → normal düşünmeye dönüş.
  3. **Kontrol-token maskesi:** Not fazında `<|end_message|>` ve araç çağrısı token'larının logit'i $-\infty$ yapılır.
- **Avantaj:** Her not garanti **≤ 240 token** (4K–8K parçada 15–30× sıkıştırma); ham blok görünürken üretildiği için `keep-kv`'nin *dual information stream*'i bozulmaz.
- **Kapsam:** Tüm modeller.

### 1.2 Sıfır-Etiketli KL Öz-Denetim Kapısı (*KL-Gated Self-Sufficiency Check*)
- **Çözdüğü sorun:** "Not yeterli mi?" sorusunu regex'e veya ikinci bir yargıç modele muhtaç olmadan ölçmek (Memento'daki tek seferde %28 yeterlilik riski).
- **Mekanizma:**
  1. Not bittiğinde (`noted` hâlâ KV'deyken) normal devamdan yalnız **16–32 token** üret ve logit'lerini kaydet (zaten üretmek istediğin token'lar, boşa gitmez).
  2. Ham bloğu düşür (`keep-kv`), aynı 16–32 token'ı tek bir batched prefill ile geçir (~30–50 ms) ve $\text{KL}(\text{noted} \,\|\, \text{keep-kv})$ hesapla.
  3. **Karar kuralı:** KL düşükse (ör. `< 0,08`) katlamayı onayla; KL sıçrıyorsa notta modelin hemen ihtiyaç duyduğu bir bilgi eksiktir → `raw` durumuna dön, tek satırlık ekleme yaptır veya katlamayı ertele.
- **İlk doğrulama (sıfır ek GPU maliyeti):** Mevcut `experiment.py` koşusundaki `noted` ve `keep-kv` kayıtlarında ilk 32 token KL'si ile doğru/başarısız sonuç korelasyonunu ölç.
- **Kapsam:** Tüm modeller.

### 1.3 Çapa-Destekli Hibrit Katlama (*Anchor-Pinned Hybrid Folding*)
- **Çözdüğü sorun:** Çok dosyalı / çok durumlu işlerde notun unuttuğu kilit kanıtları **dikkat ağırlığı okumadan** korumak.
- **Mekanizma:** Inkling'in 8 global KV yuvasında RoPE yok ve göreli bias 1024'ten sonra 0 (`core/backend/backend.h`). Global KV'de **bitişik olmayan** satırlar yan yana dizilebilir:
  - Host'ta zaten mevcut olan **örnekleme entropisi** + hafif metin sinyaliyle (satır no, çelişki belirteci `Wait / Actually / contradicts / wrong`) ham düşünmedeki en yüksek bilgili **3–5 cümleyi (~120–150 token)** işaretle.
  - Katlama anında global KV'de şunları bırak:
    `[prompt] + [3–5 çapa cümlenin özgün KV'si] + [~200 token iskeletli notun özgün KV'si]`
- **Avantaj:** Tek başına notun unutma riskini ve tek başına KV budamanın anlamsal parçalanma (SkipKV) riskini birlikte çözer; yeni attention çekirdeği gerekmez, mevcut `SaveKvRows`/`RestoreKvRows` yeter.
- **Kapsam:** KV düzeyinde doğrudan NoPE modellerde (Inkling); metin düzeyinde `recompute` ile tüm modellerde (bkz. 3.1).

### 1.4 İki Modlu Tetikleyici (`keep-kv` vs `splice`) + Inkling 8 Yuva Ablasyonu
- **Çözdüğü sorun:** Sabit parça boyutunun yanlış anda kesmesi; döngüden sonra kayan pencere kuyruğunun modeli eski çıkmaza geri çekmesi.
- **Mekanizma:**
  1. **Normal alt-görev bitişi** (entropinin düştüğü paragraf sonu + geçiş belirteci): **`keep-kv`** kullan (kayan pencere sürekliliği korunur).
  2. **Anlamsal tıkanma / döngü** (son 256 token'da yeni benzersiz kelime/satır oranı düştüğünde, birebir n-gram tekrarından *önce*): **`splice`** kullan (kayan penceredeki kısır kuyruk temizlenir).
  3. **Yuva-bazlı ablasyon (keşif deneyi):** Inkling'in 8 global yuvası (`5`, `11×3`, `17×3`, `23`) arasında ham bloğu yalnız erken veya yalnız geç geçişlerden silip KL'yi ölçerek *dual information stream*'in hangi yuvalarda yoğunlaştığını haritalamak.
- **Kapsam:** İki modlu tetikleyici tüm modellerde; 8 yuva ablasyonu Inkling / döngülü modellere özel.

---

## 2. Alışılmadık / "Deli Saçması" Mimari ve Donanım Fikirleri

### 2.1 "Bulanık Hafıza": Doğrudan NoPE KV Kümeleme (*Fuzzy KV Pooling*)
- **Fikir:** İnsan 10 dakika önceki düşüncesini kelime kelime değil, düşük çözünürlüklü bir özet izi olarak hatırlar. RoPE'lu modellerde `K` vektörlerini ortalama/kümeleme dönme fazlarını bozar; **ama Inkling'in 8 global katmanında RoPE yok** (`K` ve `V` saf, döndürülmemiş vektörler).
- **Mekanizma:** Not yazdırmadan ve yeni token üretmeden, 4096 token'lık ham düşünme bloğunu global KV'de **k-means / kosinüs-benzerliği ile 128–256 temsilci KV satırına** sıkıştır (16×–32× küçülme, sıfır decode maliyeti, host RAM'de birkaç ms).
- **Deney:** `experiment.py`'ye 8. kol (`pool-kv`) olarak eklenip doğrudan KL ve doğruluk ölçülebilir.
- **Kapsam:** NoPE / göreli-bias global katmanlı modeller (Inkling).

### 2.2 "Sünger Token'lar": Sıfır-Decode KV Emme (*Zero-Decode Sponge Tokens*)
- **Fikir:** Memento'da notun değerinin büyük kısmı metinden değil, ham bloğa bakarak oluşan KV satırlarından geliyor. Hiç metin *üretmeden* bilgi emilebilir mi?
- **Mekanizma:** Ham bloğun sonuna önceden yazılmış **32–64 token'lık sabit bir "sünger şablon"** besle (*"Key findings, exact line numbers, confirmed bugs, rejected hypotheses, and the exact next step are stored here."*). Tek bir prefill (~20 ms) ile sünger KV satırlarını doldur, 4096 token'lık ham bloğu silip yalnız bu 32–64 KV satırını bırak.
- **Değeri:** Sıfır decode, sıfır not şişmesi, sıfır araç halüsinasyonu; *dual information stream*'in saf sınırını ölçen temiz bilimsel deney.
- **Kapsam:** `keep-kv` destekleyen modeller.

### 2.3 "MoE Uzman Radarı" (*MoE Router "Aha!" Detector*)
- **Fikir:** Dolgu cümlelerde MoE router hep aynı sıradan "sözdizimi/dolgu" uzmanlarını seçer; model bir çelişki veya hata yakaladığında ("Aha!") router dağılımında ani sıçrama ve nadir uzman aktivasyonu oluşur.
- **Mekanizma:** Zaten her adımda hesaplanan MoE router çıkışlarını izle. Ham bloğu silerken notun yanına **yalnızca nadir uzmanların uyandığı cümlelerin KV satırlarını** sakla. Dikkat ağırlığı gerekmez.
- **Kapsam:** Yalnız MoE modeller.

### 2.4 "Çift Beyin": GPU'da Düşünür + CPU'da Paralel Hipokampüs
- **Fikir:** Yüksek düşünme modundaki modeli kendi düşüncesinin ortasında not yazmaya zorlamak dağıtıyor. `odana` zaten Vulkan GPU'da Inkling'i ve CPU'da küçük Qwen3.5-0.8B / 2B'yi çalıştırabiliyor.
- **Mekanizma:** GPU'da Inkling hiç bölünmeden düşünürken, boşta duran CPU çekirdeklerindeki küçük "Hipokampüs" modeli biten her paragrafı gerçek zamanlı okuyup yapılandırılmış defteri arka planda hazırlar. Katlama eşiğinde bekleme süresi **0 ms** olur; not şişmesi ve sahte araç çağrısı biter.
- **Kapsam:** Çift model çalıştırabilen herhangi bir yerel motor (`odana`).

### 2.5 "Negatif Logit Bağışıklık Sistemi" (*Dead-End Allergy*)
- **Fikir:** Çıkmaz sokaktan geri dönülünce yalnız `"X denendi, olmadı"` metni yetmeyebilir; modelin ağırlıkları onu refleks olarak aynı token yoluna geri çeker.
- **Mekanizma:** Çıkmaz dalın başladığı **çatallanma noktasındaki ilk 15–30 token'ı** ve dalın en sık tekrarlanan n-gram'larını kaydet. Geri sarma sonrası 128 token boyunca bu token'lara **zamanla sönen negatif logit cezası** uygula.
- **Kapsam:** Tüm modeller (sampler katmanı).

### 2.6 "Bilimsel Karatahta": Çürütme Döngüsü (*Adversarial Falsification Loop*)
- **Fikir:** Kronolojik tarihçe ("önce 10. satıra, sonra 20. satıra baktım...") yerine her 4K'da modeli **tek bir güncel şüpheliye bahis oynamaya** zorla (`H1`).
- **Mekanizma:** Ham düşünmeyi tamamen sil ve yeni 4K parçayı şu tek satırla aç: *"Mevcut en güçlü hipotezim H1. Şimdi H1'i ÇÜRÜTMEYE çalış ya da daha kesin bir hata bul."* Bağlam sonsuza kadar **O(1)** kalır, her tur hasmane doğrulamaya dönüşür.
- **Kapsam:** Tüm modeller.

---

## 3. Tamamen Mimari-Bağımsız Fikirler (Dense, MoE, RoPE, NoPE)

### 3.1 "Sürpriz Sismografı" (*Entropi + Ani Düşüşle "Aha!" Cümlesi Avı*)
- **Mekanizma:** Her token'da host'ta zaten bulunan logit dağılımından entropi ($H_t$) hesapla. Uzun düşünmenin %80–85'i düşük entropili dolgu metindir; gerçek karar çatallanmaları önce yüksek entropi, hemen ardından **keskin entropi düşüşü** (*"Aha!"*) olarak görünür.
- **Uygulama:** 4K ham bloğu atarken, sismografın en yüksek sıçrama+düşüş kaydettiği 5–6 cümleyi (~120 token) saklayıp yeni tura taşı. Dikkat ağırlığı ve MoE gerektirmez.

### 3.2 "Uyanıklık / Uyku Döngüsü" (*Aynı Modeli İki Zihin Halinde Çalıştırmak*)
- **Mekanizma:** İkinci model olmadan, aynı modeli iki ayrı modda çevir:
  - **Uyanıklık fazı** (`effort=high`, `temp=0.7–1.0`): 4K–8K token serbestçe, bölünmeden düşünür.
  - **Uyku fazı** (`effort=none/low`, `temp=0.0`, taze kullanıcı mesajı): Runtime, 4K ham düşünmeyi modelin kendisine dışarıdan bir metin gibi verip yalnız kesin bulguları ve elenen yolları 5 satırda çıkarttırır.
- **Avantaj:** Düşünme modundan çıktığı için not içinde düşünmeye devam etmez, araç halüsinasyonu görmez.

### 3.3 "3×80 Token Çoğunluk Damıtması" (*Hafıza İçin Self-Consistency*)
- **Mekanizma:** Katlama anında tek bir 400 token'lık not yerine, `temp=0.6` ile **3 bağımsız 80 token'lık mikro-not** üret (toplam 240 token).
- **Eleme:** En az 2/3 mikro-notta ortak geçen satır numaraları, semboller ve elenen hipotezler kalır; tek notta çıkan gevezelikler ve halüsinasyonlar atılır.

### 3.4 "Not Yazdırma, Çapraz Sorguya Çek" (*Micro-Interrogation*)
- **Mekanizma:** Hazır modeller açık uçlu özetlemede dağılır ama kısa doğrudan sorularda iyidir. Parça sonunda 4 adet 1 satırlık soru (her biri `\n` / max 25 token):
  1. `Confirmed facts (file:line)?`
  2. `Dead end just ruled out & why?`
  3. `Biggest contradiction left?`
  4. `Exact next thing to check?`
- **Sonuç:** Toplam ~80–100 token; şişemez ve sapamaz.

### 3.5 "Gelecekten Mektup" (*Geriye Dönük Seçici Unutma / Hindsight Compression*)
- **Mekanizma:** 4000'de kesip o an kör özet yazdırmak yerine 4600'e kadar devam et. Son 600 token'da (4000–4600) modelin **hâlâ atıf yaptığı** sembol, satır ve hipotezler canlıdır; adı geçmeyen eski dallar zaten ölmüştür. 0–4000'den yalnız bu canlı olguları koruyup `[canlı olgular] + [son 600 token]` ile devam et.

### 3.6 "Metin Değil, Patch (Diff) Üreten Durum Makinesi" (*Thought-to-State-Diff*)
- **Mekanizma:** Çalışma defterini model değil **runtime** küçük bir yapılandırılmış tablo (`checked`, `suspects`, `ruled_out`, `next`) olarak tutsun. Her 4K sonunda model tüm özeti değil, yalnız 3–4 satırlık **patch** üretsin:
  ```text
  +suspect line 42: inverted sign in yaw_rate
  +ruled_out line 18: units are rad/s as documented
  =next: check filter_init at line 110
  ```
- **Avantaj:** Çoklu katlamada (3–4+ tur) eski kesinleşmiş bulguları unutma, tekrar etme ve notların çelişmesi sorunlarını deterministik olarak çözer; küçük (2B–4B) dense modeller bile 3 satırlık diff üretebilir.

---

## 4. Hesaplamalı Sinirbilimden İlham Alan Yaklaşımlar

### 4.1 Prefrontal Korteks "4±1 Yuva" Yasası + Bazal Gangliyon Kapısı (*PBWM — O'Reilly & Frank*)
- **Biyoloji:** İnsan çalışma belleği sınırsız metin değil, **sabit 4±1 aktif yuva** (Cowan yasası) tutar. Bazal gangliyon kapıları yeni bilgi geldiğinde zorunlu seçim yaptırır: ya eski yuvanın üstüne yaz, ya iki bilgiyi tek bir üst-kavramda birleştir (*chunking*).
- **LLM'e çevirisi:** Bağlamda sabit 4 yuva (`SLOT_1`..`SLOT_4`, her biri max 35 token). Model parça sonunda yalnız `KEEP`, `MERGE(a, b)` veya `OVERWRITE(slot)` yapabilir. Kıtlık modeli zorla soyutlamaya iter; bağlam asla şişemez.

### 4.2 Öngörü Kodlaması: Yalnız "Tahmin Hatası"nı Sakla (*Predictive Coding — Rao & Ballard / Friston*)
- **Biyoloji:** Korteks ham veriyi değil, **yalnızca tahmin hatasını (*prediction error*)** yukarı taşır; beklenen normal sinyaller sessizce sönümlenir.
- **LLM'e çevirisi:** *"Beklendiği gibi çıkan hiçbir şey açıklanamaz"* (yalnız tek satır `scanned: L1-L120`). Belleğe giren her kayıt zorunlu olarak `EXPECTED X -> SAW Y` formatındadır. "Sorunsuz" satır gürültüsünü kökten yok eder.

### 4.3 Hipokampal Tersine Oynatma (*Sharp-Wave Ripples / Reverse Replay — Buzsáki*)
- **Biyoloji:** Hipokampus mola anında izlenen yolu **sondan başa doğru** hızla oynatır; sonuca ulaşan noktadan geriye gidildiğinde çıkmaz sokaklar doğal olarak dışarıda kalır.
- **LLM'e çevirisi:** Kronolojik özet yerine tersine nedensel iz sürdür: *"Şu an vardığın son noktadan GERİYE doğru git: yalnız buraya ulaşmak için gerekli olan en fazla 3 adımı yaz."*

### 4.4 Locus Coeruleus – Noradrenalin Mod Değişimi (*Tonic / Phasic Network Reset — Aston-Jones & Cohen*)
- **Biyoloji:** *Fazik mod* odaklanıp derinleşir; işler tıkandığında *tonik mod* noradrenalini yükseltip eski bağlamın ağırlığını aniden düşürür ve keşfe (*network reset*) zorlar.
- **LLM'e çevirisi:** İlerleme sürerken düşük sıcaklık (`temp=0.4–0.6`) + `keep-kv`; anlamsal tıkanma/döngü yakalandığında **`splice`** (sert temizlik) + geçici sıcaklık artışı (`temp=1.1`) + strateji değişimi sinyali.

### 4.5 Sinaptik Etiketleme ve Geriye Dönük Yakalama (*Synaptic Tagging & Capture — Frey & Morris*)
- **Biyoloji:** Her olaya geçici, ucuz bir sinaptik etiket bırakılır; sonradan güçlü bir dopamin/şaşkınlık olayı gelirse **geriye dönük** olarak yalnız o olaya bağlı etiketli sinapslar kalıcı yapılır.
- **LLM'e çevirisi:** Her paragrafa dokunduğu sembol/satırların ucuz etiketini koy. Bir "dopamin olayı" olduğunda (keskin entropi düşüşü veya araç/test doğrulaması), geriye dönük olarak yalnız o etiketi taşıyan eski paragrafları kalıcı belleğe çek, geri kalanını erit.

### 4.6 Hatırlamayla Tetiklenen Unutma & Aktivasyon Sönümü (*ACT-R / RIF — Anderson*)
- **Biyoloji:** Bir anıyı hatırlayıp kullandığında rakip/kullanılmayan anılar aktif olarak bastırılır.
- **LLM'e çevirisi:** Her nota bir aktivasyon puanı ($A_i$) ver. Sonraki turlarda modelin fiilen atıf yaptığı notlar güçlenir; 2–3 turdur kullanılmayan notlar aktif bağlamdan **RAM arşivine** düşer (gerekirse geri çağrılabilir). Bağlamda yalnız yaşayan bilgi kalır.

### 4.7 Önerilen Birleşik "Biyolojik Çalışma Belleği" Prototipi
Mimari-bağımsız olarak en güçlü 3 biyolojik mekanizmanın birleşimi:
1. **4 Yuvalı Kapılı Bellek (4.1)** → bağlamı kesin olarak sabit boyutta tutar.
2. **Yalnız Tahmin Hatası Formatı (4.2)** → "sorunsuz" gürültüyü ortadan kaldırır.
3. **Tıkanmada Tonik Sıfırlama (4.4)** → döngüye girince `splice` + geçici sıcaklık artışı ile eski çukurdan çıkarır.

---

## 5. Özet Karşılaştırma ve `odana` İçin Öncelik Tablosu

| Fikir | Model kapsamı | Çözdüğü ana sorun | `odana`'da deneme maliyeti | Öncelik |
|---|---|---|---|---|
| **1.1 İskeletli, Alan-Kapılı Not** | Tümü | Not şişmesi (%19–78), araç halüsinasyonu | Çok düşük (yalnız `cut_and_note`) | **1 (hemen)** |
| **1.2 KL Öz-Denetim Kapısı** | Tümü | Yetersiz notu erken yakalama | Çok düşük (mevcut çıktıda sıfır maliyet) | **1 (hemen)** |
| **4.2 Tahmin Hatası Formatı** | Tümü | "Sorunsuz" satır gürültüsü | Çok düşük (istem/format) | **1 (hemen)** |
| **3.2 Uyanıklık / Uyku Döngüsü** | Tümü | Düşünme modunda not yazamama | Düşük (ek session çağrısı) | **2** |
| **3.6 Thought-to-State-Diff** | Tümü | Çoklu katlamada unutma ve çelişki | Düşük (runtime tablo + diff) | **2** |
| **4.1 4±1 Yuvalı Kapılı Bellek** | Tümü | Çoklu katlamada not şişmesi | Düşük | **2** |
| **4.4 Tonik/Fazik Sıfırlama** | Tümü | Döngüden çıkamama | Düşük (`splice` + temp) | **2** |
| **2.1 NoPE Bulanık KV Kümeleme** | NoPE (Inkling) | Not yazmadan sıfır-decode sıkıştırma | Orta (host KV kümeleme) | **3 (keşif)** |
| **2.2 Sünger Token'lar** | `keep-kv` | Sıfır-decode *dual stream* sınırı | Çok düşük (tek prefill kolu) | **3 (keşif)** |
| **1.3 / 3.1 Sismograf + Çapa Hibrit** | Tümü / NoPE | Dağınık notta kilit kanıt kaybı | Orta (entropi takibi + seçici KV) | **3** |
| **3.3 3×80 Çoğunluk Damıtması** | Tümü | Tek notun %28 yeterliliği | Düşük (3× kısa üretim) | **3** |
| **2.4 Çift Beyin (GPU + CPU)** | Çift motor | 0 ms katlama gecikmesi, sıfır bölünme | Yüksek (paralel motor yönetimi) | **4 (ürün)** |
| **2.5 Negatif Logit Bağışıklığı** | Tümü | Çıkmaz dala refleks dönüş | Orta (sampler ceza penceresi) | **3** |
| **2.3 MoE Uzman Radarı** | MoE | Dikkat ağırlıksız önem seçimi | Orta (router çıkışı okuma) | **4 (keşif)** |
