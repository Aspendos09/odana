# Deney günlüğü: uzun düşünmede bağlam yönetimi

Çalışma kaydı. Her ölçümden sonra güncellenir; yeni bir teste başlamadan önce buradan okunur. Kesin değerlendirme
[reasoning_context.md](reasoning_context.md) 43.7'ye, plan [reasoning_context_experiments.md](reasoning_context_experiments.md)
ve [reasoning_context_ideas.md](reasoning_context_ideas.md) içinde. Ham satırlar: `E:\odana_tmp\think\*.jsonl`.

## 0. Çalışma kuralları (gece 2026-12-23)

- Kuyruk: `night.sh`, günlüğü `E:\odana_tmp\think\night.log`. Her adımın süre kutusu var, 06.30'dan sonra ölçüm yok.
- 07.18'e yedek kapatma kurulu (`shutdown /a` iptal eder). Rapor ve commit 07.10'a kadar biter.
- Push yok. Model indirme yok. Kullanıcının commit'lenmemiş dosyalarına ve `benchmarks/` klasörüne dokunulmaz.
- Model: Inkling 2 Mini `Q2_K_XL`, aksi yazılmadıkça. Notlar sıcaklık 0; tam koşuda düşünme sıcaklık 1, HumanEval+ 0.
- Geçiş koşulu (Hat A): doğruluk `full`'a göre en çok 2 puan düşük, tepe bağlam en az 2,5 kat küçük, süre `full`'dan kötü değil.

## 1. Biten testler

### 1.1 Hatırlama (katlamadan hemen sonra cevap)

Registers: 4 görev, 8 kesim, bilinen 97 sonuç.

| Biçim | Sıcaklık | keep-kv | splice | recompute | Not (token) |
|---|---|---:|---:|---:|---:|
| sleep | 0 | 97 | 97 | 91 | 248 |
| scaffold | 0 | 97 | 97 | 97 | 339 |
| slots | 0 | 92 | 92 | 16 | 225 |
| surprise | 0 | 88 | – | – | 1428 |
| wager | 0 | 39 | – | – | 60 |
| backward | 0 | 6 | – | – | 241 |
| questions-wide | 0 | 0 | – | – | 106 |
| scaffold | 1 | 71 | – | 65 | 552 |
| sponge | 1 | 2 | – | 0 | – |
| tail (son 1024) | – | 46 | | | |

Audit: 32 gerçek hata, keep-kv, sıcaklık 0. Yeni yanlış suçlama / not boyu: sleep-hunt 32, 1 / ~128; scaffold 32, 0 / ~837;
sleep 32, 36 / ~310; surprise 18, 12; slots 14, 16; backward 9, 24; wager 1, 53; questions-wide 0, 23; notsuz 0, 43.

**Okuma (5.3'te düzeltildi):** slots'ta 92'ye karşı 16'lık fark, metinde eksik bilgi demek değil. Değerlerin tamamını
içeren çıplak bir liste de `recompute` altında okunmuyor. `splice` = `keep-kv` olduğu için kayan pencerenin ham kuyruğu da
değil. Metni açıklamalı olan notta fark yok.

### 1.2 Tam devam, `registers-41` (40 sonuç, sınır 12.000 token, n = 1)

| Yöntem | Doğru | Bitti | Token | Süre (s) | Tepe |
|---|---:|---|---:|---:|---:|
| full | 40 | evet | 7172 | 126 | 10.170 |
| **scaffold-method append keep-kv** | **40** | evet | 4585 | 114 | 5670 |
| sleep append keep-kv | 35 | evet | 5653 | 129 | 5248 |
| sleep append splice | 21 | evet | 4555 | 111 | 5267 |
| sleep overwrite | 0 | hayır | 12.000 | 289 | 5541 |
| sleep table (yalnız değişiklik) | 0 | hayır | 12.000 | 277 | 5318 |
| scaffold | 0 | hayır | 12.000 | 245 | 6762 |
| sleep-status / scaffold-status | 0 / 0 | hayır | 12.000 | 304 / 244 | ~6860 |
| scaffold-final 2000 / 4000 | 0 / 0 | hayır | 12.000 | 245 / 221 | 7408 / 7653 |

`registers-42`: full 0/40 ve scaffold-method 0/40, ikisi de 12.000'de bitmedi. Bu görev yöntemleri ayırmaz.

**Okuma:** ilk katlamadan önceki sonuçların hepsi doğru, sonrakilerin üçte birine kadarı yanlış ve yöntemler arasında
aynı yanlış değerler görülüyor. Sonuçları tutan not, kuralın nasıl okunduğunu tutmuyordu; model de her şeyi baştan
kontrol ediyordu.

## 2. Elenen ya da güvenilmez bulunan yollar

- **Durum işareti (once/checked) ve "sonuçlar kesin" kapanışı:** tam devamda bitirmedi (1.2).
- **3.4 dört soru, 4.3 geriye oynatma, 2.6 tek hipotez, 2.2 sünger:** hatırlamada kaldı (1.1).
- **1.2 KL kapısı:** ayırt etmiyor; kusursuz uyku notu 0,57'ye çıkıyor, kötü iskelet 0,08–0,24.
- **1.4 yeni kelime oranı:** takılmış koşuyu bitmişten ayırmıyor.
- **3.5, 4.5, 4.6 (geri çağırmasız):** 67 sonuçtan yalnız 5'i sonradan anılıyor; gereken bilgiyi atarlardı.
- **3.3 oylama:** kayıplar atlama türünde, oy çoğunluğu daha fazlasını siler.

## 3. Geçersiz sayılan ölçümler (kullanılmaz)

- `HEAD_DIM = 64` ile yapılan kv koşusu.
- Metin alanları boş kalan ilk `scaffold-method` koşusu (27/40); `a1_kinds_empty_method.jsonl`'de ayrı duruyor.
- `long-71` `scaffold-method` ilk koşusu (`e2_long.jsonl`, 0/100): araç notu 64 satırda kesiyordu (5.11).
- Sıcaklık 1 notlarıyla sıcaklık 0 uyku notunun doğrudan kıyası.

## 4. Kuyruk ve durum

| Adım | Plan | Durum |
|---|---|---|
| registers, audit | A1, E2 | bitti (5.1) |
| hunt | A1, E2 | süre kutusu: 4 dosyanın 3'ü tam, `flight.py` 2 kol (5.2) |
| slots, kv, shadow | A0, E5 | bitti; kv'de registers-14, shadow'da son kol eksik (5.3) |
| second, e1-replay | A0, E1 | bitti (5.3) |
| chain | A0, E2 (4 katlama) | süre kutusu: 21 tam, 22 yalnız append (5.4) |
| humaneval-full / fold | A1, E2, tonic | 164 sorudan ilk 76'sı; 5 değil 2 uzun soru bulundu (5.5) |
| label | 5.3'ün hipotezi: çıplak liste neden okunmuyor | bitti (5.6) |
| b1, b1-humaneval | B1 | bitti (5.5, 5.7) |
| e4, e4-humaneval | E4 | bitti (5.5, 5.7) |
| c2, c2-bare, c1 | C1, C2, E6 | C2 bitti; c1 süre kutusu: linked-52'nin arşiv kolu eksik (5.8) |
| e3-IQ2, IQ3 hız kapısı | E3 | süre kutusu: IQ2'de 5 görev tam, `flight.py` yok; IQ3'te yalnız `full`, 3 görev (5.9) |
| e2-long, pbwm | A2, E2 | long: `full` ve bir kol, sınır düzeltilip tekrarlandı (5.11); pbwm: 4 dosyadan 2'si (5.12) |
| chooser | otomatik seçim | süre kutusu: 5 görevden 4'ü (5.10) |
| aime | Kapı 1, vakit kalırsa | 15 sorudan 5'i iki kolla, 6. yalnız `full` (5.14) |
| b2-low | B2 | bitti, 40 soru (5.13) |

Süre yüzünden kısalanlar: görev sayıları (çoğu 1–4), tohum sayısı 1. HumanEval+ 27 soru yerine ilk 5 uzun soru.
E3'te Q8/Q6 yok; üst sınır `Q2_K_XL`, `IQ3_XXS` yalnız 40 token/s'yi geçerse.

Saat 03.27'de sıra yeniden düzenlendi (`night2.sh`, `night2.log`): b1, label, e4, c2, c1, E3, seçici, e2-long, pbwm,
b2-low; AIME yalnız vakit kalırsa.

## 5. Gece sonuçları

(adımlar bittikçe eklenir)

### 5.1 Tam devam: registers ve audit (00.22–00.50)

"Toplam token" düşünme + notlar + uykudur. 1.2'deki tablo notun içinde yazılan token'ları saymıyordu; bu tablo geçerlidir.

| Görev | Yöntem | Doğru | Yanlış alarm | Bitiş | Toplam token | Süre (s) | Tepe | Katlama/döngü | Yeniden hesap |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| registers-41 | full | 40/40 | 0 | stop | 7172 | 126 | 10170 | 0/0 | 0 |
| registers-41 | scaffold keep-kv 2000 | 0/40 | 0 | max | 14045 | 245 | 6762 | 5/0 | 39 |
| registers-41 | sleep keep-kv 2000 | 35/40 | 0 | stop | 6147 | 129 | 5248 | 2/0 | 0 |
| registers-41 | sleep splice 2000 | 21/40 | 0 | stop | 5113 | 111 | 5267 | 2/0 | 0 |
| registers-41 | sleep overwrite keep-kv 2000 | 0/40 | 0 | max | 13745 | 289 | 5541 | 5/0 | 40 |
| registers-41 | sleep-status keep-kv 2000 | 0/40 | 0 | max | 14141 | 304 | 6858 | 5/0 | 35 |
| registers-41 | scaffold-status keep-kv 2000 | 0/40 | 0 | max | 14195 | 244 | 6856 | 5/0 | 29 |
| registers-41 | scaffold-final keep-kv 2000 | 0/40 | 0 | max | 14235 | 245 | 7408 | 5/0 | 24 |
| registers-41 | scaffold-final keep-kv 4000 | 0/40 | 0 | max | 12841 | 221 | 7653 | 2/0 | 40 |
| registers-41 | scaffold-method keep-kv 2000 | 40/40 | 0 | stop | 5908 | 114 | 5670 | 2/0 | 0 |
| registers-41 | sleep table keep-kv 2000 | 0/40 | 0 | max | 12563 | 277 | 5318 | 5/0 | 34 |
| registers-42 | full | 0/40 | 0 | max | 12000 | 217 | 14999 | 0/0 | 0 |
| registers-42 | scaffold-method keep-kv 2000 | 0/40 | 0 | max | 15268 | 275 | 8092 | 5/0 | 40 |
| registers-41 | sleep-method keep-kv 2000 | 39/40 | 0 | stop | 7852 | 176 | 5872 | 3/0 | 0 |
| registers-42 | sleep-method keep-kv 2000 | 22/40 | 0 | stop | 5700 | 120 | 5327 | 2/0 | 0 |
| registers-43 | full | 40/40 | 0 | stop | 8624 | 147 | 11622 | 0/0 | 0 |
| registers-43 | scaffold-method keep-kv 2000 | 40/40 | 0 | stop | 5813 | 101 | 5836 | 2/0 | 0 |
| registers-43 | sleep-method keep-kv 2000 | 0/40 | 0 | max | 14818 | 311 | 7875 | 5/0 | 30 |
| audit-41 | full | 18/18 | 0 | stop | 4408 | 75 | 6164 | 0/0 | 0 |
| audit-41 | scaffold-method keep-kv 2000 | 18/18 | 0 | stop | 7398 | 130 | 6279 | 2/0 | 18 |
| audit-41 | sleep-hunt keep-kv 2000 | 0/18 | 0 | max | 12455 | 248 | 4853 | 5/0 | 9 |
| audit-41 | sleep-method keep-kv 2000 | 18/18 | 0 | stop | 10771 | 217 | 5417 | 4/0 | 25 |
| audit-42 | full | 18/18 | 0 | stop | 5566 | 94 | 7316 | 0/0 | 0 |
| audit-42 | scaffold-method keep-kv 2000 | 18/18 | 0 | stop | 9075 | 152 | 4881 | 3/0 | 10 |
| audit-42 | sleep-hunt keep-kv 2000 | 18/18 | 0 | stop | 7842 | 155 | 4447 | 3/0 | 9 |
| audit-42 | sleep-method keep-kv 2000 | 17/18 | 0 | stop | 7051 | 135 | 4483 | 2/0 | 9 |

İstem dışı tepe (planın ölçüsü; istem registers'ta ~3000, audit'te ~1756 token), `full` → `scaffold-method`:
registers-41 7172 → 2672 (2,7 kat), registers-43 8624 → 2838 (3,0 kat), audit-41 4408 → 4523 (kazanç yok, bir not 2248
token), audit-42 5566 → 3125 (1,8 kat).

**Okuma:** `scaffold-method`, `full`'un bitirdiği 4 görevin 4'ünde tam puan aldı. Registers'ta tepe koşulu (2,5 kat) ve
süre koşulu sağlandı (126→114 s, 147→101 s). Audit'te sağlanmadı: süre uzadı (75→130, 94→152 s), notu temiz kayıtları da
listeleyip şişti. `sleep-hunt` audit'te taramanın nerede kaldığını tutmadığı için bir görevde bitiremedi. `sleep-method`
dengesiz (39, 22, 0 / 40; 18, 17 / 18).

### 5.2 Hata avı: gerçek dosyada tek hata (00.50–01.32)

| Görev | Yöntem | Doğru | Yanlış alarm | Bitiş | Toplam token | Süre (s) | Tepe | Katlama/döngü | Yeniden hesap |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| analysis/gnss.py | full | 0/1 | 0 | max | 12000 | 218 | 20121 | 0/0 | 0 |
| analysis/gnss.py | sleep-hunt keep-kv 3000 | 0/1 | 0 | max | 13517 | 313 | 12515 | 3/0 | 0 |
| analysis/gnss.py | sleep-hunt splice 3000 | 0/1 | 0 | max | 13737 | 316 | 12903 | 3/0 | 0 |
| analysis/gnss.py | scaffold-method keep-kv 3000 | 0/1 | 0 | max | 13284 | 240 | 12226 | 3/0 | 0 |
| analysis/gnss.py | close 3000 | 0/1 | 0 | max | 12000 | 218 | 20125 | 0/0 | 0 |
| detectors/sensor_health.py | full | 0/1 | 0 | max | 12000 | 213 | 17927 | 0/0 | 0 |
| detectors/sensor_health.py | sleep-hunt keep-kv 3000 | 1/1 | 0 | stop | 7014 | 164 | 9434 | 2/0 | 0 |
| detectors/sensor_health.py | sleep-hunt splice 3000 | 1/1 | 0 | stop | 8005 | 182 | 9434 | 2/0 | 0 |
| detectors/sensor_health.py | scaffold-method keep-kv 3000 | 1/1 | 0 | stop | 7263 | 132 | 9309 | 2/0 | 0 |
| detectors/sensor_health.py | close 3000 | 1/1 | 0 | stop | 3077 | 62 | 9007 | 0/0 | 0 |
| detectors/rtl_margin.py | full | 0/1 | 0 | max | 12000 | 209 | 16415 | 0/0 | 0 |
| detectors/rtl_margin.py | sleep-hunt keep-kv 3000 | 1/1 | 0 | stop | 5037 | 106 | 7424 | 1/0 | 0 |
| detectors/rtl_margin.py | sleep-hunt splice 3000 | 1/1 | 0 | stop | 4993 | 106 | 7424 | 1/0 | 0 |
| detectors/rtl_margin.py | scaffold-method keep-kv 3000 | 1/1 | 0 | stop | 12965 | 224 | 8299 | 3/0 | 0 |
| detectors/rtl_margin.py | close 3000 | 1/1 | 0 | stop | 3070 | 59 | 7488 | 0/0 | 0 |
| flight.py | full | 0/1 | 0 | max | 12000 | 219 | 20607 | 0/0 | 0 |
| flight.py | sleep-hunt keep-kv 3000 | 0/1 | 0 | max | 14019 | 326 | 13617 | 3/0 | 0 |

**Okuma:** en zor sınıfta tablo tersine döndü. `full` 4 dosyanın hiçbirini 12.000 token'da bitiremedi. Katlayan üç kol
ikisini (`sensor_health`, `rtl_margin`) buldu; `flight.py`'de yalnız `sleep-hunt` denendi, o da bulamadı.
**`close:3000` de aynı ikisini buldu, üstelik çok daha kısa sürede** (62 ve 59 s; katlayanlar 106–224 s). `gnss.py`'de ise kapatmadan sonra görünür
cevapta düşünmeye devam etti. Yani zorla kapatma, doğru cevap zaten 3000 token'da biliniyorsa işe yarıyor: model bulduğunu
söylemek yerine yeniden kontrol ediyor. Bu, katlamanın kazancının ne kadarının not, ne kadarının "dur ve toparla" olduğu
sorusunu açık bırakıyor. Dosya başına tek koşu.

### 5.3 A0/E1/E5: KV bilgisi nerede (01.32–02.13)

Bilinen sonuçlardan tutulan, registers, kesim ~3500 (66 sonuç):

| Kol | Tutulan |
|---|---:|
| slots keep-kv / splice / recompute | 61 / 61 / 16 |
| recompute + tek yuva grubu (katman 5, 11, 17, 23; 5+11; 17+23; geçiş 1, 2, 3) | 0–18, görevden göreve tutarsız |
| recompute + 8 yuvanın hepsi | 0 |
| keep-kv + 8 yuva recompute'tan | 61 |
| notsuz: pencere, anchors 150/540, pool-256, weighted-256, stride-256 (3 görev, 47 sonuç) | en çok 5 |
| recompute + 128 kümelenmiş satır / 128 aralıklı satır | 44 / 61 |

- **E5 geçmedi:** ağırlıklı 256 küme 47 sonuçtan 5'ini tutuyor (hedef %85); bilgi belirli tam dikkat yuvalarında değil.
  Sekiz yuvayı takas etmek ne geri getiriyor ne bozuyor; fark kalan (kayan pencereli) katmanların not satırlarında.
- **E1 replay geçti:** `scaffold-method` 97/97, `keep-kv` = `splice` = `recompute`. `sleep-method` 85–87/97, kayıp tek görevde.
- **E1 ikinci model (Qwen3.5-4B yazıyor), 102 sonuç:** keep-kv 97 (%95, hedef %93: geçti), splice 90 (%88), recompute 19.
- **Beklenmeyen:** ikinci modelin not metni 101 sonucun hepsini içerdiği hâlde `recompute` 19'unu kullandı, gerisini
  uydurdu. Metin çoğunlukla çıplak `R1=52, R2=58, …`. Tek okunan (19/19) not, "The log successfully computed R1 through
  R30" diye devam eden. **Hipotez:** eksik olan değer değil, "bunlar bulunmuş sonuçtur" bilgisi. `label` deneyi sınayacak.

### 5.4 Dört katlama, 8000 token (02.13–02.24)

| Görev | full | append | overwrite | table |
|---|---:|---:|---:|---:|
| registers-21 | 40 | 40 (not başına 322–353) | 0 (1979–2644) | 40 (261) |
| registers-22 | 40 | 13 | – | – |

Tek örnek; `table` umut verici ama tam devamda bitirememişti (1.2). `overwrite` ikinci kez kaldı.

### 5.5 HumanEval+ (02.24–03.26), sıcaklık 0

`full`: 76 sorunun 72'si doğru. Yalnız iki soru 6144 token'ı geçti (32 ve 46); bu model kod sorularında bağlamı nadiren
dolduruyor. Dört yanlışın ikisi (31 ve 40) kısa düşünmede gerçek tekrar döngüsü ("19*? 19*? …"), biri (32) sınıra çarptı,
biri (11) yanlış cevap.

| Görev | Yöntem | Doğru | Bitiş | Toplam token | Süre (s) | Tepe |
|---|---|---:|---|---:|---:|---:|
| 32 | full | 0/2 | max | 12000 | 195 | 12336 |
| 32 | sleep-hunt splice 3000 | 0/2 | max | 13428 | 242 | 4513 |
| 32 | sleep-hunt tonic 3000 (döngü çıkmadı, splice ile aynı) | 0/2 | max | 13428 | 242 | 4513 |
| 32 | scaffold-method keep-kv 3000 | 0/2 | döngü | 13518 | 218 | 4108 |
| 32 | close 6144 | 0/2 | stop | 7037 | 114 | 7376 |
| 32 | midflight 3x2000+5500 | 0/2 | max | 11500 | 207 | 6927 |
| 32 | 3x4000 + birleştirici | 0/2 | stop | 12000 | 285 | 13369 |
| 46 | full | 2/2 | stop | 8816 | 142 | 9042 |
| 46 | sleep-hunt splice 3000 (tonic aynı) | 2/2 | stop | 5075 | 90 | 3669 |
| 46 | scaffold-method keep-kv 3000 | 2/2 | stop | 5380 | 86 | 3669 |
| 46 | close 6144 | 2/2 | stop | 6917 | 112 | 7147 |
| 46 | midflight 3x2000+5500 | 2/2 | stop | 6357 | 117 | 4601 |
| 46 | 3x4000 + birleştirici | 0/2 (dalların üçü de 2/2) | max | 5901 | 150 | 7783 |

**Okuma:** 46'da katlama doğruluğu korudu, tepeyi 2,5 kat, süreyi %37–39 düşürdü; ama üç dalın ikisi yalnız 872 ve 1029 token'da doğru
cevabı buldu, yani uzunluk zorluktan değil gereksiz yeniden kontrolden geliyor. 32'yi hiçbir yöntem çözmedi. Birleştirici
(B1) üç doğru cevabı cevap yazmak yerine günlükleri kopyalayarak kaybetti. Tonik kol sınanamadı: ayrılan iki soruda
`full` döngüye girmedi. İki soruyla doğruluk kıyası yapılamaz.

### 5.6 Etiket: çıplak liste neden okunmuyor (03.47–03.50)

İkinci modelin aynı not metni, düşünme silinmiş olarak (`recompute`), 8 kesim, metinde bulunan 97 doğru sonuç:

| Metnin çevresi | Doğru |
|---|---:|
| çıplak | 23 |
| önünde ilgisiz bir cümle (denetim) | 8 |
| **önünde "Results so far, each worked out … and final. I copy these values as they are:"** | **64** |
| ardında aynı anlamda bir cümle | 22 |

**Okuma:** hipotez kısmen doğrulandı. Aynı değerler, önlerinde ne olduklarını söyleyen bir satır varsa 23 yerine 64 kez
kullanılıyor; ilgisiz cümle bunu yapmıyor, sonradan söylemek de yetmiyor. Ama 8 kesimin 3'ünde (registers-12'nin iki kesimi,
registers-13'ün 3555'i) etiket de yetmedi. `scaffold`'un başlıklı, satır satır listesi aynı koşulda 97/97: **not biçimi, içeriği kadar
önemli.** `keep-kv`'nin üstünlüğü bu bağın KV'de kalmasıyla uyumlu.

### 5.7 B1 ve E4 (03.27–04.08), sıcaklık 1, görev başına tek koşu

| Görev | full 12K | B1: 3×4K + birleştirici (dallar) | E4: 3×2K, birleştir, +5,5K | en iyi tek düşünme |
|---|---|---|---|---|
| audit-41 | 18/18, 75 s | 18/18, 224 s (18, 18, 18) | 18/18, 214 s | full |
| gnss.py | 0/1, 218 s | 0/1, 280 s (0, 0, 0) | 0/1, 257 s | – |
| sensor_health.py | 0/1, 213 s | 1/1, 253 s (1, 1, 1) | 1/1, 211 s | close:3000, 62 s |
| rtl_margin.py | 0/1, 209 s | 1/1, 243 s (1, 1, 0) | 1/1, 193 s | close:3000, 59 s |
| flight.py | 0/1, 219 s | 0/1, 280 s (0, 0, 0) | 0/1, 266 s | – |

**Okuma:** B1 ve E4 aynı üç görevi çözdü. `full`'u iki hatayla geçiyorlar, ama katlayan kolları ve `close:3000`'i geçmiyorlar;
E4'ün "+5 puan" koşulu sağlanmadı. Birleştirici hiçbir dalın bulmadığını bulmadı; HumanEval/46'da var olan doğruyu da
kaybetti. Dallar sırayla koştuğu için süre kazancı yok; paralel koşu ölçülmedi. `gnss.py` ve `flight.py`'deki hataları bu
gece denenen hiçbir kol bulamadı.

### 5.8 Geri çağırma: C2 / E6b ve C1 / E6a (04.08–04.27), sıcaklık 1, tek koşu

C2: yapay paket; `main.py` prompt'ta, 16 işlev tanımı başka dosyalarda. Düşünmede adı geçen tanım `[REF]` ile veriliyor.

| Görev | `[REF]` açık | kapalı |
|---|---|---|
| modules-51 | 5/5, 1869 token, 37 s | 0/5 |
| modules-52 | 5/5, 1718 token, 34 s | 0/5 |
| modules-53 | 0/5, sınıra çarptı (12000 token, 205 s) | 0/5 |

**Okuma:** düzenek çalışıyor: 15 yanlış yorumun 10'u, geri çağırmasız 0. Ama kıyas kolay: tanımlar olmadan görev zaten
çözülemez. Her koşuda 16 tanımın hepsi geldi (1280 token), yani seçicilik görülmedi ve E6'nın "1K'dan az ek bağlam" şartı
aşıldı. Tüm tanımları baştan prompt'a koymakla kıyas ve gerçek proje **ölçülmedi**.

C1: `linked` (son 12 sonuç öncekilere bağlı), 2000 token'da bir katlama. `archive1`: bağlamda yalnız son not, eskiler geri çağrılır.

| Görev | full | sleep, bütün notlar kalır | sleep + arşiv |
|---|---|---|---|
| linked-51 | 9/12, 89 s, tepe 8212 | 11/12, 215 s, tepe 6334 | 2/12, 213 s, tepe 5918 (33 geri çağırma, 477 token) |
| linked-52 | 4/12, 96 s, tepe 8627 | 0/12, bitmedi, 274 s | süre bitti |

**Okuma:** arşiv tepeyi yalnız 416 satır azalttı ve doğruluğu 11'den 2'ye düşürdü; bu biçimiyle elendi (tek görev).
Notların hepsi kalsa da katlama burada `full`'dan 2,4–2,9 kat yavaş ve 13–15 sonucu yeniden hesaplıyor.

### 5.9 E3: düşük bitli model (04.27–05.24), sıcaklık 1, tek koşu, sınır 12000

| Görev | `Q2_K_XL` full (5.1, 5.2) | IQ3 full | IQ2 full | IQ2 close:6000 | IQ2 uyku keep-kv | IQ2 uyku splice |
|---|---|---|---|---|---|---|
| registers-41 | 40/40 | 39/40, 162 s | 40/40, 121 s | 40/40, 97 s | 0/40, bitmedi | 22/40, 206 s |
| audit-41 | 18/18 | 18/18, 126 s | 18/18, 61 s | 18/18, 61 s (kapatma gerekmedi) | 18/18, 106 s | 18/18, 106 s |
| gnss.py | bitmedi | bitmedi | bitmedi | bitmedi | yanlış cevap, 160 s | bitmedi |
| sensor_health.py | bitmedi | – | bitmedi | **1/1, 99 s** | 1/1, 214 s | bitmedi |
| rtl_margin.py | bitmedi | – | bitmedi | **1/1, 95 s** | 1/1, 158 s | bitmedi |
| tam çözülen / bitmeyen | 2 / 3 | – | 2 / 3 | **4 / 1** | 3 / 1 | 1 / 3 |

IQ3 hız kapısı: 53,5 token/s, geçti (bir katmanın uzmanları ana bellekte).

**Okuma:** E3'ün varsaydığı nicemleme kaybı bu beş görevde görünmedi: IQ2, `Q2_K_XL` ile aynı görevleri çözüyor ve aynılarında
bitmiyor. Yani "kaybın yarısını geri kazanma" koşulu hesaplanamaz. Q8/Q6 üst sınırı da yok. Bitmeyen düşünme için en iyi
çare katlama değil **zorla kapatma**: iki hatayı kurtardı, hiçbir şeyi bozmadı, uykudan 1,7–2,2 kat hızlı. Uyku
(keep-kv) aynı iki hatayı buldu ama registers'ı kaybetti; splice zararlı çıktı. Literatürdeki "kapatma kaybın yalnız
%20'sini kurtarır" sonucu burada tekrarlanmadı (görev sayısı çok az).

### 5.10 Otomatik yöntem seçimi (05.24–05.34), not sıcaklığı 0

| Görev | Seçilen tür (olasılık) | Doğru tür mü |
|---|---|---|
| registers-61 | registers (0,87; 0,88) | evet |
| registers-62 | registers (0,89; 0,87) | evet |
| chain-61 | chain (0,87) | evet |
| audit-61 | registers (0,77) | **hayır** |

Görülmemiş tohumlarda 4 görevin 3'ü. audit-61'deki yanlış seçim zarar vermedi: `scaffold` 5/5, `sleep-hunt` 4/5 ve en az 2 yanlış alarm.
chain-61'de `full` doğru, not alan kolların hepsi yanlış (0/1). Ölçümde `registers` için yazılı biçim `scaffold` idi;
tablo sonra `scaffold-method` yapıldı.

### 5.11 100 sonuçlu uzun görev: `long-71` (05.34–05.56 ve tekrar), sınır 32000 token

İlk koşuda `scaffold-method` 0/100 aldı. **Sebep araç:** not en çok 64 sonuç satırı yazabiliyordu; 2.–7. notların hepsi
tam 64 satır. R65'ten sonrası hiçbir nota girmedi, model her katlamadan sonra oradan yeniden başladı. Emniyet sınırı 256
yapıldı (önce kalan test) ve koşu tekrarlandı. Bu gecenin diğer `scaffold-method` koşularında en uzun liste 48 satır,
onlar etkilenmedi. Düz `scaffold` ve `scaffold-final 2000`'in registers-41'deki yalnız ilk notu 64'e dayanmıştı.

| Yöntem | Doğru | Bitiş | Toplam token | Süre (s) | Tepe |
|---|---:|---|---:|---:|---:|
| full | 99/100 | stop | 29615 | 488 | 36993 |
| scaffold-method 4000, 64 satır sınırıyla (geçersiz) | 0/100 | max | 37621 | 603 | 16700 |
| **scaffold-method 4000, 256 satır** | **13/100** | stop (eksik cevap) | 15863 | 261 | 13077 |
| sleep-method table 4000 | 0/100 | max | 33989 | 684 | 12283 |

**Okuma:** sınır düzelince de yöntem kaldı. Not kopyalaması kusursuz (düşünmedeki değerden sapan satır yok). Bozulan,
**katlamadan sonraki yeni hesap**: ilk katlamadan önce 45 sonucun 41'i doğru, sonraki 44'ün yalnız 16'sı. Yanlışlar elle
değil programla sınandı: `scaffold-method`'un üç parçasındaki 35 yanlışın **35'i de aynı tek hata**, "çiftse yarıla, tekse K ekle"
adımında K'yi çift sayıya da eklemek. Kural notta doğru yazıyor; notun tek örneği olan R1'de iki kalan da tek, yani çift
dalı hiç gösterilmiyor. Model sonra bir tutarsızlık görünce kesinleşmiş sonuçları baştan denetlemeye başladı, üçüncü notu
bitirince de listeyi cevap sanıp eksik cevapla durdu.

**Hipotez (sonradan sınandı, ilk yarısı çürüdü: 9.1):** örnek her dalı göstermeli ya da notla birlikte son çözülmüş birkaç parça ham olarak kalmalı.

### 5.12 4 yuvalı kapılı not, hata avında (05.56–06.06)

`sleep-hunt` + `pbwm` (en çok 4 yuva), 3000 token'da bir: `gnss.py` 0/1 (262 s), `sensor_health.py` 0/1 (245 s); ikisi de sınırda
kaldı. Yuva kapısı olmayan `sleep-hunt` `sensor_health.py`'yi 164 s'de bulmuştu. Öteki iki dosya ölçülmedi. **Elendi.**

### 5.13 B2: önce kısa, bitmezse uzun (06.07–06.13); AIME

HumanEval+ ilk 40 soru, sıcaklık 0. Önce `effort low`, 2000 token; bitmezse `high`, 12000. Birleşim iki ölçümden hesaplandı,
ayrıca koşulmadı.

| Yol | Doğru | Toplam token | Süre (s) |
|---|---:|---:|---:|
| hep yüksek | 37/40 | 66618 | 1082 |
| hep düşük, 2000 | 37/40 | 22146 | 345 |
| **önce düşük, bitmezse yüksek** (2 soru yükseldi: 10, 32) | **38/40** | 35964 | 569 |

**Okuma:** doğruluk kaybı görünmüyor, token %46, süre %47 az. Düşük çaba 11 ve 31'i kazandı, 39'u kaybetti; bu fark
gürültü sayılır. Sorular kolay, zor görevde ölçülmedi.

AIME: 5.14.

### 5.14 Tonik (gerçek döngülerde) ve AIME (06.31–07.02)

HumanEval+ 31 ve 40, sıcaklık 0: `full`'un döngüye girdiği iki soru. Katlayan kollarda döngü yerinde uyku notu alınıyor.

| Soru | full | sleep-hunt splice | sleep-hunt tonic |
|---|---|---|---|
| 31 | 0/2, döngü | 2/2, 41 s | 2/2, 28 s |
| 40 | 0/2, döngü | 2/2, 63 s | 2/2, 65 s |

**Okuma:** kurtaran, döngüyü silip not alarak sürmek; tonik (128 token yüksek sıcaklık) doğrulukta bir şey eklemedi.

AIME 2024, sıcaklık 1, sınır 16000, 4000'de bir katlama (süre bitince 6. sorunun ikinci kolu eksik kaldı):

| Soru | full | scaffold-method |
|---|---|---|
| 60 | doğru, 23 s | doğru, 23 s (katlama yok) |
| 61 | doğru, 110 s, tepe 7447 | doğru, 118 s, tepe 4213 |
| 62 | bitmedi, 246 s, tepe 16129 | bitmedi, 256 s, tepe 5405 |
| 63 | bitmedi, 246 s, tepe 16151 | bitmedi, 264 s, tepe 5720 |
| 64 | doğru, 116 s, tepe 7750 | doğru, 276 s, tepe 7002 |
| 65 | doğru, 153 s | – |

**Okuma:** doğruluk eşit (3/5), tepe 1,1–3,0 kat küçük, toplam süre %26 uzun. Bitmeyeni bitirmedi.

## 6. İkinci gece: plan (hazırlandı 2026-12-23, henüz koşmadı)

Kuyruk `night3.sh` (scratchpad), exe `odana_eval3.exe`. Sıra, belirleyiciliğe göre:

| Adım | Soru | Kollar | Geçme koşulu |
|---|---|---|---|
| event-humaneval | yalnız döngüde ya da 8000 token'da katlamak yetiyor mu | `sleep-hunt` `splice` 8000, `full`; HumanEval+ 76–163 | döngülerin en az yarısı kurtulur, `full`'un çözdüğü hiçbir soru kaybolmaz |
| allergy | döngüde logit cezası `splice`'tan iyi mi (2.5) | 31, 40 | 2/2 ve daha kısa |
| long | kural kayması örnekten mi | `scaffold-method`, `scaffold-cases`, `tail700`, `full`; `long-72`–`76` | `full`'un −2 puanı |
| audit | nerede kaldığını tutan not | `sleep-cursor` 2000 | 18/18, süre `full`'dan kötü değil |
| bugs | durmak mı, not mu | `check`, `pause`, `close`, `sleep-cursor`, `scaffold-method` | `pause` = not alan ise kazanç durmaktan |
| aime, aime-low | olay güdümlü katlama ve B2, zor soruda | `full`, `splice` 8000, `check:4000`; düşük çaba | doğruluk eşit, süre en çok %5 uzun |
| refs, package | gerçek projede `[REF]`; tanımlar baştan verilse | `--refs`; `package` | `[REF]`'siz aynı kola göre artış |
| oracle | cümle seçerek KV saklamanın tavanı (1.3, 2.3, 3.1) | `oracle-540`, `oracle-1500` | tavan da düşükse 2.3 yapılmadan kapanır |

Sahibin getirdiği dört öneri (dal kapsayan örnek, imleç, olay güdümlü katlama, güven eşikli çıkış) bu kollarla sınanıyor. Baştan
yazılan çekinceler: (1) "13/100'ün sebebi tek örnek" hipotezdir; ham düşünme görünürken de aynı hata üç kez yapıldı. (2) İmleç
simülasyonundaki sıfır kayıp kurgu gereğidir. (3) Olay güdümlü simülasyon doğruluğu ölçmez; uzun işte bozulmayı erteleyebilir.
(4) 419 s tahmini, güvenin `gnss.py`'yi ayıracağını varsayar; `check` güveni kaydeder, eşik sonra bu kayıtla sınanır.
ReFold (2610.07863) doğrulanmadı.

## 7. Topluluk taraması (2026-12-23, 21.20)

Reddit ve Hacker News okunamadı (erişim kapalı). Okunanlar GitHub, Hugging Face ve Google forumu; sayılar sahiplerinindir [U].

| Kaynak | Ne yapmış | Sonuç | Bize etkisi |
|---|---|---|---|
| [AntiLoop LoRA](https://huggingface.co/Chris0105/Inkling-2-Mini-AntiLoop-LoRA) | Inkling 2 Mini'nin yalnız 120 dikkat matrisine 35 MB'lık LoRA; uzman ağırlıkları aynı | HumanEval'de döngü %18,3 → 0; AIME'de sınıra çarpma %10 → %4,6; AIME doğruluğu 87,9 → 94,2 | Döngünün ağırlıkta çözümü. Uzun ama döngüsüz düşünmeyi kısalttığı yazmıyor. Ortalama değişim %0,17; Q2 sıkıştırmasında etkisi kalır mı bilinmiyor |
| [llama.cpp 25961](https://github.com/ggml-org/llama.cpp/pull/25961) | Baştan bütçe duyurusu, bütçenin bir oranında yumuşak uyarı, sonda kesme | Bir kullanıcının ölçümü, Gemma4-26B, 20 soru: yalnız bütçe 4 doğru, duyuru ile 2, duyuru + uyarı ile 0. Model uyarıyı geçip sürdürüyor | "Bütçen şu kadar" demek hazır modelde işe yaramıyor. `pause:N` buna yakın; aynı sonuç beklenir |
| Aynı sayfada bir yorum | Bağlam dolmadan "durumumu kaydediyorum" deyip yeni oturumdan sürmek | yalnız öneri, ölçüm yok | Bizim katlamamızın aynısı |
| [Gemma 4 forumu](https://discuss.ai.google.dev/t/gemma4-how-to-prevent-looping-output-in-thinking/173205) | `--repeat-penalty 1.08 --repeat-last-n 4096` | üç kişide döngü bitmiş, bir kişide yetmemiş; ölçüm yok | `allergy` için ucuz karşılaştırma kolu. Bizde yok; kod yazarken doğruluğa zararı ölçülmeli |
| [HybridThinker](https://arxiv.org/abs/2606.03768) (yalnız özet okundu) | Sıkıştırılmış belleğin yanında bazı ham adımları geçici tutmak; eğitim gerekir | sıkıştırılmamışla eşit, önceki sıkıştırmalardan +5,8 puan | `tail700` ile aynı fikir; bizimki eğitimsiz |

**Okuma:** bu taramada hazır modelde, eğitimsiz, not alıp kaldığı yerden süren ve ölçülmüş bir çalışma çıkmadı. Topluluk
ya kesiyor ya döngüyü cezalandırıyor ya da ağırlığı eğitiyor. Tarama dar: birkaç arama ve beş sayfa.

## 8. Aileler: yöntem modelden bağımsız mı (plan, 2026-12-23)

**Hedef (sahibi):** tek modele değil her modele, olmazsa bir aileye uyan yöntem. Bugüne kadarki tam koşuların hepsi Inkling 2 Mini
ile yapıldı; aşağıdaki "her model" satırları bu yüzden yalnız **çalıştırılabilirlik** söyler, işe yaradığını değil.

| Yöntem | Neye dayanıyor | Kimde çalıştırılabilir |
|---|---|---|
| uyku notu, `close`, `pause`, `check`, döngüde not | yalnız metin | her model |
| `refeed` (başa dön, notu yeniden okut) | durum yedeği | her model |
| `keep-kv`, `splice`, `tailN`, `tonic`, `allergy` | konum kaydırma (`ShiftState`) | bugün yalnız Inkling; RoPE'de anahtarları döndürmek gerekir, özyinelemeli durumdan (Qwen3.5, Bonsai, Qwen4) aralık silinemez |
| AntiLoop LoRA | o modelin ağırlıkları | yalnız Inkling 2 Mini (indirildi, SHA-256 doğru; uygulayacak araç yok) |

| Aile | Eldeki model | Bu gece |
|---|---|---|
| yoğun, RoPE, kayan pencere | Gemma 4 12B | evet |
| yoğun, 4 katmanın 3'ü özyinelemeli | Qwen3.5-9B, Bonsai 2.5 27B (üçlü ağırlık) | evet |
| döngülü MoE, RoPE'siz | Inkling 2 Mini | evet |
| MoE, 4 katmanın 3'ü özyinelemeli | Qwen4-35B-A3B | hayır: 23 GB, karta sığmıyor |
| döngülü yoğun | yok | hayır: model indirmek gerekir |

**Sorular ve koşullar.** (1) Inkling'de `refeed`, `keep-kv`'nin 2000'lik sonuçlarına (registers-41/43 40/40, audit-41 18/18) eşitse KV
hilesine gerek yok, yöntem taşınabilir. (2) Her ailede `refeed`, `full`'dan en çok 2 puan geride ve istem hariç tepe en az 2,5 kat küçük mü.
(3) `close` aynı işi görüyorsa kazanç nottan değil durmaktandır. Model başına 3 üretilmiş görev ve 4 hatalı dosya, tek tohum:
yön gösterir, ispat değildir. Ailelerin birden çok özelliği aynı anda değişiyor (konum, uzmanlar, sıkıştırma), fark tek nedene bağlanamaz.

**Araç denemesi (gerçek model, Qwen3.5-4B, registers-41, 1600 token sınırı):** `refeed` ve `close` uçtan uca çalıştı. Bilerek çok
erken (500 token) istenen not, daha hiçbir sonuç hesaplanmamışken `R1 = 10, R2 = 12, …` diye 40 değer uydurdu, sonraki parça da
benzer uydurma bir dizi yazdı. Not yazan model, bulunmamış sonucu bulunmuş gibi yazabiliyor; ailelerde ayrıca bakılacak.

## 9. Sahibin dört deneyi (2026-12-23 gecesi)

Kaynak: `deep_forensic_and_mechanistic_study.md`, `field_and_interdisciplinary_findings.md`, `loopcd_inkling_design.md`. Koşullar sonuçlardan
**önce** yazıldı. Model Inkling 2 Mini `Q2_K_XL`, exe `odana_eval4.exe`, kuyruk `four.sh`, günlük `four.log`.

| Deney | Kollar ve veri | Geçme koşulu | Baştan bilinen sınır |
|---|---|---|---|
| 1. dal kapsayan örnek | `scaffold-cases` (en çok 2 örnek), `scaffold-method`, `full`; `long-71`, tohum 0–4 | ortalama ≥95/100; ayrıca örnekler gerçekten iki dalı da göstermiş mi | tek görev; örneği model seçiyor, kapsama garanti değil |
| 2. imleç ve güven yoklaması | `sleep-cursor` (`Cursor: checked_up_to = X, next = Y`), `check:3000`; audit-41/42/43, 4 hatalı dosya | audit 18/18 ve süre `full`'dan kötü değil; `sensor_health` ve `rtl_margin` bulunur, `gnss`/`flight`'ta yanlış cevapla erken çıkılmaz | dosya başına tek koşu |
| 3. olay güdümlü katlama | `scaffold-cases:append:splice:8000` (döngüde ya da 8000'de), `full`, `check:3000`; AIME 2024, 30 soru | doğruluk −2 puan içinde, süre en çok %5 uzun, istem dışı tepe ≤ ~8800 | 30 soruda 1 soru 3,3 puan: −2 puan ancak "hiç soru kaybı yok" demek |
| 4. LoopCD | `hidden:0.25`, `logits:0.5`; HumanEval+ 31, 40 (4 tohum), 4 hatalı dosya, AIME, HumanEval+ 0–75 | döngü azalır, kolay sorularda kayıp yok, uçtan uca süre bozulmaz | yalnız döngülü modellere uyar; makalede Inkling yok, ω ≈ 0,6 üstünde çöküş bildirilmiş [U] |

**Belgelerdeki iddiaların denetimi:** `sensor_health`'te hatanın düşünmenin ilk cümlesinde bulunduğu ham kayıtta doğru. AIME 64'te 110 sayısı
gerçekten erken geçiyor (karakter 2980).

**4. deneyin ilk denemesi (sıcaklık 0, tohum 0):** iki kip de küçük modelde float64 referansla eşit (28 test).

| HumanEval+ | full | `logits:0.5` | `hidden:0.25` |
|---|---|---|---|
| 31 | 0/2, döngü | 2/2, 45 s | 2/2, 34 s |
| 40 | 0/2, döngü, 40 s | 2/2, 54 s | 2/2, 18 s |
| token/s | 64 | 44 | 64 |

`logits` hızının %31 düşmesi, tasarım notundaki %3–4 tahmininden çok uzak: notun kapısı `p₁ − p₂` bilinmeden 1. geçişin çıkışını atlamayı
varsayıyor; prototip bunu her token'da koşuyor. Sıcaklık 0'da herhangi bir küçük değişiklik de döngüyü bozabilir; dört tohumlu denetim bunun için.

### 9.1 `long-71`, 5 tohum (23.32–01.22): dal kapsayan örnek yetmiyor

| Yöntem | Tohum 0 / 1 / 2 / 3 / 4 | Ortalama | Cevapla biten | Ortalama süre (s) | Ortalama tepe |
|---|---|---:|---:|---:|---:|
| full | 99 / 0 / 99 / 99 / 46 | 68,6 | 4/5 | 423 | 32384 |
| **scaffold-cases 4000** | 0 / 51 / 0 / 84 / 0 | **27,0** | 2/5 | 567 | 16435 |
| scaffold-method 4000 | 13 / 0 / 0 / 0 / 55 | 13,6 | 2/5 | 493 | 15630 |

**Kaldı:** koşul ortalama ≥ 95'ti. İki not kolu arasındaki 27'ye 14 farkı beş tohumla ayırt edilemez; tepe `full`'un yarısı, süre daha uzun.

**Neden (her sonuç, kuralın yanlış okunmuş biçimiyle yeniden hesaplanarak sınandı).** Yanlışların çoğu tek hata: çift kalanı yarıya bölüp
**üstüne** tek dalının sayısını da eklemek (`16 → 8; +43 → 51; +31 → 82`, doğrusu 39). Parçalarda işlenen sonuçlar:

| Yöntem | Doğru | İki dalı birden uygulayan | Başka yanlış |
|---|---:|---:|---:|
| scaffold-cases | 718 | 259 (%26) | 31 |
| scaffold-method | 642 | 156 (%19) | 18 |
| full | 438 | 51 (%10) | 11 |

- **Örnek hipotezi çürüdü.** `scaffold-cases` notları beş tohumda da R1 (iki kalan da tek) ile R2'yi (ilk kalan çift, `18 → 9; +76 = 85`)
  gösteriyor, yani çift dalı doğru yazılmış; hata yine sürüyor. Tohum 1'de ve tohum 3'ün 1. notundan sonra iki örnek de baştan sona doğru,
  sonraki parçalarda yine topluca yanlış var.
- **Yan bulgu:** tohum 0, 2, 4'te ve tohum 3'ün ilk notunda R2 örneği başka bir hata taşıyor (ikinci adımda `+34` yerine `+23`: 134, doğrusu
  145). Modelin seçtiği örnek denetlenmeden nota girince yanlışı da taşıyor.
- **Hata yalnız katlamadan doğmuyor.** Tohum 1 ve 4'te daha ilk katlamadan önce var; `full` tohum 4'teki 54 yanlışın 53'ü de bu.
- **Hata öbek öbek geliyor:** kimi parça baştan sona doğru, kimi parça yarısı yanlış. Olası açıklama (sınanmadı): model okuma biçimini parçanın
  başında seçip sürdürüyor, her katlama da yeni bir seçim. 70 yazmaçta bu okuma sonucu değiştiriyor.
- **İkinci sorun bitirememek:** sonuçlara güvenmeyip baştan hesaplıyor (`scaffold-cases` 318, `scaffold-method` 225 sonuç yeniden). `full`
  tohum 1'de 100 değerin 100'ü doğruydu, ama denetlemeyi bırakıp cevabı yazmadı.

**Düzeltme:** gece 00.02'deki ara okumada "bu hata neredeyse kayboldu (≈5/95)" denmişti. Yanlıştı: betik yalnız "bölmeden ekleme"yi arıyordu.

### 9.2 İmleç ve güven yoklaması (01.22–02.02), dosya başına tek koşu, sınır 12000 token

| Görev | full | sleep-cursor (hata avı 3000, audit 2000) | check:3000 (eşik 0,95) |
|---|---|---|---|
| gnss.py | 0/1, 218 s | 0/1, 305 s | 0/1, 217 s |
| sensor_health.py | 0/1, 213 s | **1/1, 99 s** | 0/1, 209 s |
| rtl_margin.py | 0/1, 209 s | **1/1, 257 s** | 0/1, 207 s |
| flight.py | 0/1, 219 s | 0/1, 317 s | 0/1, 218 s |
| audit-41 | 18/18, 75 s | 0/18, 240 s (sınır) | 16/18, 53 s |
| audit-42 | 18/18, 94 s | 18/18, 95 s | 18/18, 54 s |
| audit-43 | 18/18, 62 s | 0/18, 232 s (sınır) | 16/18, 52 s |

**İki kol da kaldı.** `sleep-cursor` iki hatayı buldu, erken yanlış cevap vermedi, ama audit'in ikisini bitiremedi. `check` hata avında hiç
durmadı, audit'te ise ikişer yanlış satırı bulmadan durdu.

**Ham kayıttan:**
- **İmleç yerini tutuyor, bitişi tetiklemiyor.** audit-41'in 2. notunda dokuz yanlışın dokuzu ve `CHECKED E90, next none (all entries checked)` var;
  model yine baştan başlıyor, sonraki üç not bunun aynısı. audit-43'te de dokuz yanlış 2. notta tamam. Hata avında imleç satırı hiç
  yazılmadı; notlar "fine" satırlarıyla ya da aynı satırın tekrarıyla doldu.
- **Güven, "bitti mi"yi ölçmüyor.** audit'te eksik cevabın güveni 0,9995 ve 0,999. Hata avında doğru deneme cevapları 0,82–0,87, yanlışlar
  0,73–0,76: 0,95 eşiği hiçbirini geçirmiyor.
- **Cevap var, yazılmıyor.** 9000 token'daki deneme cevabı dört dosyanın **dördünde de** doğru (puanlayıcıyla), `full` ise 12000'de cevapsız
  kalıp 0/4 alıyor. `sensor_health` ve `rtl_margin` daha 3000'de doğru.

**Sonradan bulunan, sınanmamış iki kural** (aynı veriden çıktılar, bu veriyle doğrulanmış sayılmazlar):
1. Not "kalan iş yok" diyorsa düşünmeyi kapat, cevabı iste. audit-41 ve 43'ü 2. nottan sonra bitirirdi.
2. Art arda iki deneme cevabı aynı bulguyu veriyorsa kapat. `sensor_health` ve `rtl_margin` 6000'de biterdi; `gnss` (128 → 109 → 108) ve
   `flight` (517 → 518 → 480) sürerdi. `flight`'taki 517/518 farkı kıl payı: satır toleransı olsaydı yanlış cevapla dururdu.

### 9.3 Olay güdümlü katlama, AIME 2024'ün 60–74 numaralı 15 sorusu (02.02–03.08), sınır 16000 token, tek tohum

| Kol | Doğru | Sınıra takılan / döngü | Toplam süre (s) | Toplam token | En büyük tepe |
|---|---:|---|---:|---:|---:|
| full | 11/15 | 3 / 1 | 1682 | 107857 | 16151 |
| `scaffold-cases:append:splice:8000` | 11/15 | 4 / 0 | 1973 (+%17) | 121463 | 9431 |
| **check:3000** (eşik 0,95) | **14/15** | 1 / 0 | **1473 (−%12)** | 91450 | 16151 |

**Olay güdümlü katlama kaldı.** Hiç soru kaybettirmedi ama kazandırmadı da: `full`'un çözemediği 62, 63, 66, 73'ü o da çözemedi. Süre koşulu
(en çok %5) tutmadı, tepe 1,7 kat düştü (koşul en az 2,5). Katlama 15 sorunun 6'sında gerçekleşti, ikisi doğru bitti (65, 70). Soru 62'deki
döngüyü kesti, model yine sonuca varamadı.

**Güven yoklaması burada iyi, ama 14'e 11 farkının tamamı ona yazılamaz.** Eşik dört soruda düşünmeyi kapattı (61, 62, 65, 70), dördü de doğru;
65 ve 70 böylece 158 → 102 s ve 211 → 52 s sürdü. Kazanılan üç sorudan yalnız 62 (`full`'da döngü) erken kapanmayla geldi. 66 ve 73 kendiliğinden
bitti: yoklamadan sonra örnekleme `full`'dan ayrılıyor, yani bunlar başka bir rastgele yol. Tek tohumla bu ikisi şans olabilir.
Güven burada bitişi ayırdı, audit'te ayırmadı (9.2): tek sayılık cevapta "emin" olmak "bitti" demek, liste cevabında değil.

### 9.4 LoopCD

**a) Döngüye giren iki soru, sıcaklık 1, 4 tohum (03.08–03.21).** HumanEval+ 31 ve 40:

| Kol | Doğru | Döngü | Toplam token | Toplam süre (s) | token/s |
|---|---:|---:|---:|---:|---:|
| full | 8/8 | 0 | 17894 | 278 | 64 |
| `hidden:0.25` | 8/8 | 0 | 15389 | 239 | 64 |
| `logits:0.5` | 8/8 | 0 | 12214 | 279 | 44 |

**LoopCD'nin döngüyü çözdüğü gösterilemedi.** `full` da sıcaklık 1'de hiç döngüye girmiyor; 9'un başındaki 0/2 → 2/2 sonucu sıcaklık 0'a özgüydü ve
herhangi bir küçük değişiklik de aynı işi görebilir. Token toplamı düşüyor (%14 ve %32), ama aynı koldaki tohumlar arasında 7 kata varan
fark var (`full`, 744–5426): sekizer koşuyla bu azalma şanstan ayrılamaz. `logits`'te kazanç zaten yavaşlığa gidiyor, süre aynı.

**b) Hatalı dört dosya (sınır 12000) ve AIME 60–74 (sınır 16000), tohum 0 (03.21–05.03).**

| Kol | gnss | sensor_health | rtl_margin | flight | AIME | AIME süresi (s) |
|---|---|---|---|---|---:|---:|
| full | 0 | 0 | 0 | 0 | 11/15 | 1682 |
| `hidden:0.25` | 0 | 1 (107 s) | 0 | 0 | 10/15 | 1858 |
| `logits:0.5` | 1 (198 s) | 1 (218 s) | 1 (148 s) | 1 (261 s) | 12/15 | 2735 (+%63) |

`logits` hata avında 4/4: cevaplar okundu, dördü de yerleştirilen hatayı doğru nedeniyle söylüyor. AIME'de fark yok sayılır (66 ve 73'ü kazandı,
61'i kaybetti). `hidden` bir dosya kazandı, AIME'de 62'yi kazanıp 61 ve 70'i kaybetti; geçme koşulunu tutturmadı.

**Plandan sapma (05.0x):** kuyruğun sonundaki `hidden` kolay soru denetimi ve AIME 75–89 durduruldu; yerine 4/4'ün şans olup olmadığı yeni
tohumlarla (1, 2; iki kol da), sonra audit ve `logits` ile kolay sorular konuldu (`four2.sh`).

**c) Tekrar: aynı dört dosya, tohum 0–2 (04.04–06.01).**

| Kol | gnss | sensor_health | rtl_margin | flight | Toplam | Süre, 12 koşu (s) |
|---|---:|---:|---:|---:|---:|---:|
| full | 0/3 | 0/3 | 1/3 | 0/3 | **1/12** | 2407 |
| `logits:0.5` | 1/3 | 3/3 | 3/3 | 1/3 | **8/12** | 2652 (+%10) |

Aynı dosya ve tohumda karşılaştırınca 7 kazanç, 0 kayıp. İlk 4/4 kısmen şanslıydı (yeni tohumlarda 4/8'e karşı 1/8), ama etki kaybolmadı;
`sensor_health` ve `rtl_margin`'de her tohumda buldu. Kalan dört koşu sınırda cevapsız bitti, yanlış cevap yok. Hepsi tek model ve dört dosya.

**d) Denetim: yalnız sıcaklığı düşürmek yetiyor mu? (06.07–06.45)** `logits` karşıtlığı dağılımı keskinleştirdiği için aynı dört dosya, tohum 0–2,
LoopCD olmadan sıcaklık 0,6 ile koşuldu: **0/12** (11'i sınırda, biri döngüde). Kazanç düşük sıcaklıkla açıklanmıyor. (Yalnız 0,6 denendi.)

**e) Zarar denetimi.** audit-41/42/43: `logits` 18/18, 18/18, 18/18 (süre 231 → 332 s). Kolay HumanEval+ (sıcaklık 0), 76 sorunun 32'si koştu:
`full` 30/32, `logits` 32/32 (fark 11 ve döngüye giren 31), token 43638 → 34246, süre 709 → 761 s (+%7). Kayıp görülmedi; kalan 44 soru koşmadı.

### 9.5 Gecenin kararı (07.00)

| Deney | Karar | Dayanak |
|---|---|---|
| 1. dal kapsayan örnek | **kaldı** | 27/100, hedef 95; hata örnek varken de sürüyor |
| 2a. imleç | **kaldı** | 2/4 hata, ama audit'in ikisi bitmedi; "iş kalmadı" yazıp baştan başlıyor |
| 2b. güven yoklaması | hata avı ve audit'te **kaldı**, tek cevaplı soruda **aday** | 0/4 ve 16/18; AIME 14/15'e karşı 11, tek tohum |
| 3. olay güdümlü katlama | **kaldı** | doğruluk eşit (11/15), süre +%17, tepe 1,7 kat |
| 4a. LoopCD `hidden:0.25` | **kaldı** | AIME 10/15'e karşı 11; hata avında 1/4 |
| 4b. LoopCD `logits:0.5` | **aday** | hata avında 8/12'ye karşı 1/12; sıcaklık 0,6 0/12; AIME 12'ye karşı 11 ama süre +%63 |

Hiçbiri sunucuya alınmıyor. `logits` tepeyi not gibi küçültmüyor; düşünmenin sonuca varmasını sağlıyor ve **yalnız döngülü modellerde** var. Asıl hedef
(modelden bağımsız yol) için en iyi ipucu 9.2'deki iki durma kuralı: cevap çoğu kez düşünmenin içinde hazır, model onu yazmıyor.

**Sıradaki:** (1) durma kuralları, görülmemiş görevlerde; (2) `check` ile AIME, en az 3 tohum; (3) `logits` kullanılmamış dört hatalı dosyada (battery,
timebase, bench, gate) ve prototip hızının iyileştirilmesi (64 → 44 token/s); (4) AIME 75–89 ve kolay soruların kalanı.

## 10. Eleştiri turu (2026-12-24 akşamı)

Sahibin 9. bölüme eleştirisi madde madde ham kayıtta ve kodda sınandı, tutanlar düzeltilip yeniden ölçülüyor. Koşullar sonuçlardan **önce** yazıldı
(22.05).

| İddia | Bulgu |
|---|---|
| Yavaşlığın sebebi atlanan marj kapısı | **Yarısı.** Kapı eksikti, ama asıl kayıp 1. geçişin çıkışı değil, ana bellekte 200 bin logit üstünde seri `double Exp` döngüsüydü (10.1) |
| Kararlı token payı %80–85 | **Hayır.** Bir AIME düşünmesinin 300 token'ında `p₁ − p₂ ≤ 0,90` payı %42 |
| Süre cezası kalkar | **AIME'de hayır:** `logits` 120306 token üretti, `full` 107857. 60 token/s'de bile 2005 s, `full` 1682 s (+%19). Hata avında evet: 109499'a karşı 140953 token |
| Zincirli adımın kapanması yavaşlattı | **Hayır:** zincir yalnız sıcaklık 0'da var, bu koşular sıcaklık 1'de; `full` de zincirsizdi |
| Güven 80 token'lık düz metinden ölçüldü | **Doğru, etkisi sanılandan büyük.** AIME'deki 23 denemenin 10'u 80 token'da hiç sonuç yazmamış; düşünmeyi kapatan 4 denemenin ikisi (61, 65) bunlardan. 14/15 bu hâliyle DEER'in kanıtı değil |
| Doğru ve yanlış denemeler çakışmıyor | **Puanlayıcıya göre doğru** (9 doğru ≥ 0,820, 3 yanlış ≤ 0,762; dört dosya). Biri yalnız satır toleransıyla doğru: `gnss` 6153'te 109. satırdaki **başka** bir sorunu söylüyor |
| Not "bitti" derken "devam ediyorum" beslendi | **Doğru** (`SCAFFOLD_CLOSE`) |
| Hata avında imleç satırı hiç zorlanmadı | **Doğru** |
| `splice` döngü dışında kullanıldı | **Doğru**, sahibin önerisinden sapmaydı (öneri: yalnız döngüde `splice`) |
| `scaffold-cases` matematiğe uymaz | Makul; ama 8K katlamada dal kapsayan örnek `deep_forensic...` 4'teki öneriydi |
| +%1,3 süre kazancı ölçülmüştü | **Hayır:** Monte-Carlo benzetimi, ve +%1,3 kazanç değil **yavaşlama** |
| 2,5 kat koşulu bu düzende imkânsız | **Doğru:** 8000'lik parça + sınır 16000 ile en çok ~2 kat. Kararı değiştirmiyor, süre koşulu da kalmıştı |

**Yeni deneyler ve geçme koşulları**

| Deney | Veri | Geçme koşulu |
|---|---|---|
| A. kapılı LoopCD `logits:0.5:0.9` | hatalı 8 dosya (dördü **hiç kullanılmamış**: battery, timebase, bench, gate) × tohum 0–2; AIME 60–89 | görülmemiş dosyalarda `full`'a karşı net ≥ +4/12; toplam süre `full`'dan uzun değil; AIME'de kayıp yok |
| B. kısa yoklama | kural **görülmüş** kayıtlarda seçilir (`full`, 12 hata avı + AIME 60–74), görülmemişlerde sınanır (4 yeni dosya × 3 tohum, AIME 75–89) | kaybettiğinden çok kazandırır, token azalır |
| C. `sleep-done` | audit-41…46, 4 hatalı dosya | audit 18/18, süre `full`'dan uzun değil |
| D. birleşik kol: `sleep:append:keep-kv:8000` (yalnız döngüde `splice`) + B'nin kuralı | AIME 2024, 30 soru | doğruluk ≥ `full`, süre en çok +%5, ortalama tepe daha düşük |

### 10.1 LoopCD'nin hızı

Inkling `Q2_K_XL`, Q8 KV, 6000 token bağlam, sıcaklık 1, dönüşümlü turlar, `odana_eval5.exe`. Karşılaştırma kapalıyken 64,8 token/s.

| | Her token | Kapı 0,95 | Kapı 0,90 | Kapı 0,80 | Hiç karşılaştırma yok (kapı 0) |
|---|---:|---:|---:|---:|---:|
| yalnız kapı | 44,7 | 48,1 | 48,5 | 49,1 | 52,0 |
| + hızlı üstel (`ExpNonPositive`) | 53,4 | 58,0 | **58,4** | 59,4 | 63,7 |

Token başına ek süre 6,9 ms'den 1,7 ms'ye indi. Döngü ~3,6 ms, kapı ~1,6 ms kazandırdı; kalan defter tutma ~0,3 ms. `ω = 0` ile her token'da ikinci koşu
yapıldığında metin (128 token, sıcaklık 0) karşılaştırmasızla aynı: KV satırı ve durumlar iz bırakmadan geri geliyor.

### 10.2 Kısa yoklama, görülmüş kayıtlar: kural seçimi (22.02–22.15)

Kayıtlı `full` düşünmeleri yeniden oynatıldı, her 500 token'da yalnız `LINE ` ya da `\boxed{` ardından gelen sonuç soruldu (`p_seen_bugs.jsonl`,
`p_seen_aime.jsonl`). "Kuralla": düşünme orada kapatılsaydı verilecek cevap.

| Kural (güven, art arda aynı) | Hata avı, 12 koşu | Düşünülen token | AIME 60–74 | Düşünülen token |
|---|---:|---:|---:|---:|
| kuralsız (`full`) | 1/12 | %100 | 11/15 | %100 |
| yalnız art arda 2 aynı | 7/12 (1 kayıp) | %12 | 10/15 (2 kayıp) | %30 |
| 0,95, tek cevap | 10/12 | %30 | 12/15 | %59 |
| **0,90, art arda 2** | **10/12, kayıp 0** | **%34** | **12/15, kayıp 0** | **%66** |

- **Sinyal ayırıyor:** yanlış cevapların güveni en çok 0,79 (hata avı) ve 0,87 (AIME), yerleşmiş doğru cevaplarınki 0,96–1,00.
- **`gnss` ve `flight` kabiliyet körlüğü değil:** `gnss` üç tohumda da doğru satıra varıyor (563, 5829 ve 6535. token), `flight` birinde (1129. token). `full` hiçbirinde
  cevabı yazmadı. 2. sınıf arıza sanılan şey burada da "cevap var, yazılmıyor".
- Kalan iki `flight` koşusunda güven hiç 0,73'ü geçmedi; kural orada susuyor.

**Seçilen kural: `probe:500:0.9:2`.** Bu veriden seçildiği için bu tablo kanıt sayılmaz; kanıt görülmemiş veridedir. Sonuçlar görülmeden eklenen iki denetim:
1. *Düşünmeden* aynı soru (0. token). Emin ve doğruysa düşünmenin payı yoktur.
2. *Hatasız* dosya: aynı sekiz dosyanın özgün hâli (ekili satır dışında aynı). `LINE ` girişi modele "hata yok" deme yolu bırakmıyor; kural burada
   kapatırsa uydurma bulgu üretir. Koşul: en çok 1/8 dosyada kapatma.

### 10.3 Literatür: aynı kuralı başkaları nasıl buldu (gece, 23.40)

Tam metinleri okundu (bir kısmı özet düzeyinde; [Ö] = yalnız özetlenmiş bölümden).

| Çalışma | Kural | Bizim için anlamı |
|---|---|---|
| [2609.09989](https://arxiv.org/html/2609.09989) *Stable Answers, Unfinished Reasoning* | yalnız "art arda aynı cevap", 64 token'da bir | **Tehlikeli:** MATH500'de %90,7 → %50,5; güven eşiği (DEER) aynı deneyde 0,33 puan kayıpla %28 token kazandırıyor [Ö]. Bizde de kayıp veren kurallar yalnız eşiksiz olanlar |
| [2605.17672](https://arxiv.org/html/2605.17672) *PUMA* | tekrar algılayıcı + 2 aynı cevap + güven > 0,98 | en yakın kural; güven kapısı çıkarılınca 6,5 puan kayıp [Ö]. Bizde 0,90 ile 0,99 aynı sonucu veriyor |
| [2604.04930](https://arxiv.org/html/2604.04930) *CoDE-Stop* | güven ≥ 0,90–0,95 ya da güven gidişatının bozulması | kararsız kalan koşular (bizde `flight`, AIME 63, 73) için ikinci bir çıkış yolu |
| [2509.26522](https://arxiv.org/html/2509.26522v1) *EAT* | `</think>` sonrası entropinin oynaklığı | cevabın biçimini gerektirmiyor; çözülemeyen sorular bütçeyi bitiriyor [Ö] |
| [2611.00166](https://arxiv.org/html/2611.00166) derleme ve denetim | 10 yöntem | zorla kapatılan model cevapta düşünmeyi sürdürebiliyor; kapatınca görünen cevapta "Wait" aranmalı |
| [2603.05488](https://arxiv.org/html/2603.05488) *Reasoning Theater* | iç durumdan okunan cevap | kolay soruda düşünmenin çoğu "gösteri", zor soruda gerçek |

**Boşluk:** okunanların hiçbiri (a) cevabı liste olan görevi, (b) "bulunacak bir şey yok" durumunu, (c) düşünmesini hiç bitirmeyen modeli ölçmüyor. Üçü de bizim
asıl sorunumuz.

### 10.4 Kendi fikirlerimiz: beklentiler (sonuçlar görülmeden, 23.45)

Hepsi 10.2'deki gibi kayıtlı düşünme üstünde, aynı yerlerde sorulur (`probes.py --more`), yani yeniden düşünme gerektirmez.

1. **"Bitirdim mi?" sorusu (`done`).** Cevap biçimi gerektirmez, listeye de uyar: düşünmenin içine tek evet/hayır sorusu, yalnız P(evet) okunur.
   *Geçer:* audit'te tarama bitmeden düşük, bittikten sonra yüksek; hata avında doğru cevap yerleşince yükselir.
2. **İtiraz sınaması (`doubt`).** "X yanlış olabilir, en güçlü itirazı ciddiye alayım" cümlesinden sonra aynı kısa soru. *Geçer:* emin ama yanlış cevapları
   düşürür, doğruları düşürmez. Eldeki veride emin ve yanlış hiç yok; asıl sınavı hatasız dosyalar.
3. **"Yok" payı (`none`).** Cevabın ilk token'ında `NONE`'a karşı `LINE`. *Geçer:* hatasız dosyada yüksek, hatalıda düşük; kısa yoklamanın kör noktasını kapatır.
4. **Söyle, kapatma (`tell`).** Kural tutunca düşünmeyi kesmek yerine modele kendi cevabını söylemek ("artık eminim: ...; cevabı yazıyorum") ve kendisinin
   bitirmesini beklemek. Yanlışsa itiraz edebilir, birden çok bulgu varsa hepsini yazabilir. Ancak canlı koşuyla ölçülür.

**10.3'e ek (00.00).** [2609.03633](https://arxiv.org/html/2609.03633): düşünme zorla kapatılınca model cevabın içinde düşünmeye devam ediyor (yeniden kapatma işareti
%16–34; kendi kapattığında %0). Cevabın başını beslemek bunu %0,1'e indiriyor [Ö]: kısa yoklamanın girişi (`LINE `, `\boxed{`) kapatırken de beslendiği için bu
yoldayız. [2510.00546](https://arxiv.org/html/2510.00546) *ThinkBrake*: cümle sonlarında düşünme bitirme işaretinin payına bakıyor; `--more` artık bunu da (`end`)
yazıyor. İkisi de "kesmek yerine söylemek" (fikir 4) seçeneğini ölçmemiş.

**Yoklamanın bedeli (ölçüldü, `odana_eval7.exe`, ~6K bağlam).** Yer imi: `save` + `restore` 113 ms → `mark` + `rewind` 0,7 ms. 8 token'lık giriş 129 ms, sonuç
token'ı başına 15 ms; bir kısa yoklama ~0,2 s, yani 500 token'da bir sorulunca ~%2,5. Kayıtlı düşünmeyi yeniden oynatmanın süresi ise önişlemede (~620 token/s).

5. **Araç çağrısı kısa cevaptır (henüz ölçülmedi).** Kodlama ajanında bir turun "cevabı" çoğu kez araç çağrısıdır: adı ve hedefi 5–20 token, biçimi sunucuca
   bilinir. Yani `Task.probe` gerektirmeden, her ajan isteğinde sorulabilir: düşünmeyi kapat, araç çağrısı girişini besle, ad + ilk değişkeni oku. İki yoklama
   aynıysa düşünmeyi bitir ya da aracı **önden çalıştır** (yalnız okuyan araçlar). [2607.03333](https://www.alphaxiv.org/abs/2607.03333) *SPORK* ikinci yolu
   ölçmüş (araç adı tahmini %75–100, Qwen3-32B) [arama özeti]; düşünmeyi bununla bitirmeyi ölçen bulamadım.
   **Ölçümden önce okunan:** SPORK düşünmeyi hiç bitirmiyor, yalnız okuyan araçları önden çalıştırıyor. Değişkenler dahil tam aynı çağrı oranı (GAIA) başta %8,
   düşünmenin %80'inde %61, sonunda %97 [Ö]. Yani arama metni gibi serbest değişkenler geç oturuyor. *Beklenti (25 Aralık 00.05, ölçümden önce):* erken yoklama
   son çağrıyla çoğu adımda **aynı olmaz**; kural (iki aynı, ortalama ≥ 0,9) adımların en çok üçte birinde kapatır. Geçme koşulu: kapattığı adımların ≥ %90'ında
   çağrı, düşünme bitince yapılacak olanla aynı olmalı. Kayıtlı ajan koşularının adımları üzerinde ölçülecek (`tool_probe.jsonl`).
   [2412.20993](https://arxiv.org/html/2412.20993) *Certaindex/DynaSoR* yalnız cevapların aynılığına bakıyor, token olasılığına bakmıyor; kısa cevabı olmayan
   işleri ele almıyor. Bizim verimizde yalnız aynılık doğru cevap kaybettirdi (10.2).

6. **Oturmayan düşünmeyi uzatma, baştan başlat.** Kural (iki aynı, emin kısa cevap) N token içinde kapatmadıysa düşünme atılır, istem yeni tohumla baştan düşünülür.
   Dayanak: `flight.py` yalnız 3. tohumda, ama orada 1129 token'da oturdu; bitmeyen koşular uzadıkça düzelmiyor. Okunanlar: R1-Distill-7B'de AIME koşularının
   %43,5'i 10 bin token'da bitmiyor, bitenlerin %96,5'i, bitmeyenlerin %11,5'i doğru ([2607.21433](https://arxiv.org/html/2607.21433)); başka tohumla
   bitip bitmediğini ölçmemişler. *Thinking Traps / TAAR* (ACL 2026 Findings) yeniden başlatmayı öneriyor [arama özeti; PDF okunamadı].
   *Çevrimdışı hesap (`restart.py`, görülen 4 dosya × 3 tohum, bütün tohum sıraları; N aynı veride seçildi, kanıt sayılmaz):* N = 2000: 4,00/4 dosya, 2454
   token; N = 3000: 4,00/4, 2880; başlatmasız: 3,33/4, 4017. N = 1000 erken: 6017 token.
   *Beklenti (25 Aralık 00.10, görülmeyen dosyaların yoklamaları daha yokken):* N = 3000 görülmeyen 4 dosyada başlatmasız kuraldan az olmayan doğru ve daha az token.
   Yanılma yolu: her tohum aynı yanlışta emin olursa başlatma işe yaramaz.
   *Kuram:* bu, süresi rastgele olan bir algoritmayı yeniden başlatma sorunudur (Las Vegas). Süre dağılımı biliniyorsa sabit kesim en iyidir; bilinmiyorsa
   Luby dizisi (1, 1, 2, 1, 1, 2, 4 … × birim) en iyiye logaritmik çarpan kadar yakındır (Luby, Sinclair, Zuckerman 1993
   [[Ö]](https://cs.utexas.edu/~diz/Sub%20Websites/Research/optimal_speedup_of_las_vegas_algorithms.pdf)); kazanç ağır kuyruktan gelir. Kısa yoklama burada
   "bitti mi" sınamasının yerini tutar. Dil modelinin düşünmesine uygulayanı bir aramada bulamadım. Farkı: Las Vegas'ta biten cevap doğrudur, bizde emin
   cevap yanlış olabilir; bu yüzden yanlış kapatma ayrıca sayılmalı. TAAR ([2601.11940](https://arxiv.org/abs/2601.11940)) baştan değil, tuzağın başladığı
   yerden yeniden başlatıyor ve bunun için eğitilmiş bir tanı modeli kullanıyor; başarısızlıkların %89'unda sonraki düşünme kök hatayı düzeltmiyor [Ö].

7. **Nöbetleşe düşünme (`turns`).** Oturmayan düşünme atılmaz: KV'si ana belleğe alınır (~0,1 s), sıra başka tohuma geçer, hepsi birer tur dönünce ilki
   kaldığı yerden sürer; ilk oturan cevap verir. Atıp başlatmanın zayıf yeri, kesimin kısa seçilmesidir; burada hiçbir düşünme boşa gitmez.
   *Çevrimdışı hesap (görülen 4 dosya × 3 tohum):* 1000 / 1500 / 2000 / 3000 token'lık turlarda hep 4,00/4 dosya (3871 / 2913 / 2454 / 2880 token); atıp
   başlatma 1000 ve 1500'de 3,33/4'e düşüyor, Luby dizisi de öyle. İki tohumun aynı cevapta oturmasını beklemek ("bağımsız teyit"): 3,00/4 ve 10174 token,
   yanlış kapatma olmadığı sürece gereksiz. *Beklenti (00.20, ölçümden önce):* canlı koşuda görülmeyen dosyalarda `probe:500:0.9:2`den az olmayan doğru,
   daha az token. Bir dil modelinin düşünmesinde bunu yapanı görmedim (arama dar: iki sorgu).

### 10.5 Ek soruların sonucu: görülen veri (25 Aralık 00.10)

12 hata avı ve 15 AIME (60–74) kaydı, her 500 token'da bir yoklama; satırlar `m_seen_bugs.jsonl`, `m_seen_aime.jsonl`, `m_audit.jsonl`. AUC: rastgele bir doğru
yoklamanın puanının rastgele bir yanlışınkinden yüksek olma payı (0,5 = bilgi yok).

| soru | hata avı (180 doğru / 59 yanlış) | AIME (65 / 80) | karar |
|---|---|---|---|
| kısa cevabın ortalama güveni (kuralın kullandığı) | **1,000** (0,997 / 0,619) | **1,000** (0,999 / 0,661) | kalır |
| 1. "Bitirdim mi?" P(evet) | 0,513 | 0,167 (ters yönde) | **ret**: "evet" en çok düşünmenin **başında** çıkıyor |
| 2. itiraz ettirip yeniden sorma | 180 doğrudan 0'ı değişti | 65 doğrudan 0'ı, emin 10 yanlıştan 0'ı değişti | **ret**: hiçbir şeyi ayırmıyor |
| ThinkBrake: P(düşünmeyi bitir) paragraf sonunda | 0,494 | 0,523 | **ret**: her yerde ~0 |

- Güven kademeli artmıyor, **sıçrıyor**: son yanlış yoklama 0,5–0,87, ilk doğru yoklama 0,97–1,00. Yoklama, modelin sonucu düşünmesine yazıp yazmadığını
  okuyor gibi; bu yüzden aynı koşunun yoklamaları bağımsız kanıt değildir (180 yoklama = 10 koşu).
- Liste cevapları (audit 41–43): o an verilen tam cevaptaki doğru madde sayısı 10 → 18 düzenli büyüyor, "bitirdim mi" bunu izlemiyor. Listeler için durma
  kuralı hâlâ yok. "İki tam cevap aynı uzunlukta" kuralı 41 ve 42'de birer madde kaybettirirdi (17, 17 → 18).
- 3. soru (P(NONE)) ancak temiz dosyalarla değerlendirilebilir; hatalı dosyalarda ≤ 0,01.

**Bilgi mi, yazı mı? (deney, sonuçtan önce yazıldı, 00.25.)** Güven sıçradığına göre yoklama belki modelin bildiğini değil, düşünmesine yazdığı sayıyı okuyor.
Nedensel sınama: kuralın kapattığı yere kadarki kayıtlı düşünmede (a) cevabın her geçişi 7 fazlasıyla değiştirilir, (b) cevabı anan paragraflar çıkarılır,
(c) yalnız son 300 token bırakılır; kısa cevap yeniden sorulur. Ayrıca düşünmesiz "şu cevap doğru mu?" sorusu gerçek ve değiştirilmiş cevapla sorulur.
*Beklenti:* (a) çoğunlukla değiştirilmiş sayıyı ≥ 0,9 güvenle söyler; yani güven "karar verdi" demektir, "doğru" demek değildir. Bu çıkarsa, kuralın yanlış kapatmaya
karşı kendi koruması yoktur ve temiz dosyalarda / zor sorularda ayrı bir denetim gerekir.

### 10.6 Kural görülmeyen hata avında (25 Aralık 00.45; `m_unseen_bugs.jsonl`)

4 dosya × 3 tohum, her biri 12 bin token'a kadar düşünüldü; kural kayıtlar üzerinde.

| | doğru | yanlış | cevapsız | dosya başına token |
|---|---|---|---|---|
| düşünmeyi kendisi bitirsin | 3/12 | 0 | 9 | ~11 200 |
| `probe:500:0.9:2` | **11/12** | **1** | 0 | 1386 |
| nöbetleşe / baştan başlat, 1500–3000 token (hesap, tohum sıralarının ortalaması) | 4,00/4 dosya | 0 | 0 | 1359–1449 |
| **hiç düşünmeden** kısa cevap (denetim) | **12/12** | 0 | 0 | 0 |

- Beklenti (B) tuttu: kural görülmeyen dosyalarda da kazandırıyor ve kaybettirmiyor. Baştan başlatma (fikir 6) ve nöbet (7) beklentileri de hesapta tuttu.
- **Ama bu küme kolaymış:** son satır, dördünün de düşünmeden bilindiğini gösteriyor (güven 0,80–0,92). Yani burada ölçülen, kuralın düşünmenin zararını
  önlemesidir; "düşünme gerektiğinde de çalışıyor" iddiası 10.2'deki görülen dosyalara (düşünmeden 3/12) dayanıyor. Bu yüzden on yeni, daha ince hatalı
  dosya hazırlandı (`hard_key.json`, sonuçlar görülmeden; satırlar temiz dosyalara tek tek yerleştirildi).
- **İlk emin yanlış:** `timebase.py` tohum 1/3: düşünmeden 121 (doğru, 0,80) diyen model 2–3 bin token sonra 148'e geçti ve 1,00 güvenle orada kaldı. Güven
  yanlışı ayırmadı (AUC 0,42), itiraz ettirme de (17'de 0 değişti). İki tohumun aynı cevapta oturması ayırırdı (4,00/4 dosya, 2948 token).

8. **Taze göz (`fresh_look.py`, sonuçtan önce yazıldı, 00.55).** Uzun düşünmenin içinden sorulan her şey (güven, itiraz) o düşünmenin yazdığını tekrarlıyor.
   Bu yüzden denetim dışarıdan yapılmalı: oturan aday satır, düşünme olmadan, yeni bir istemle sorulur; hem bütün dosyayla hem yalnız çevresindeki 60
   satırla, bir de 800 token'lık kısa düşünmeyle. Sınama çiftli: aynı satırın hatalı ve temiz hâli (18 çift). *Geçer:* bir yolun AUC'si ≥ 0,85.
   *Beklenti:* yalnız çevre + kısa düşünme en iyi, düşünmesiz bütün dosya en kötü.

### 10.7 Hatasız dosyalar: kural 0,9 geçmedi, 0,99 aday (25 Aralık 01.20; `m_clean.jsonl`)

Hata avı dosyalarının temiz hâlleri, 8 dosya × 1 tohum. Doğru cevap `NONE`.

- **Kendisi bitirsin: 8'in 8'i 12 bin token'da kesildi, hiçbiri cevap vermedi.** Model "hata yok" sonucuna varıp bitiremiyor.
- **`probe:500:0.9:2`: 8'in 3'ünde yanlış satırla kapanıyor** (`sensor_health` 288, `battery` 104, `bench` 130). Koşul ≤ 1/8 idi: **geçmedi.** Üç satırı
  gözle okudum, gösterdikleri yerde açık bir hata görmedim (tam denetim değil).
- 3. fikir (P(NONE)): hatasız dosyada da ≤ 0,03. **Ret.** `LINE ` diye başlayan yoklama "yok" diyemez, model de "yok"a yönelmiyor.
- Ayrım yine güvende, ama uçta: gerçek hatalarda 1,00'de duruyor, bu üç uydurmada 0,91–0,99 arasında geziyor.

| kural | hata avı, görülen 12 | hata avı, görülmeyen 12 | hatasız 8 (yanlış kapanan) | AIME 60–74 |
|---|---|---|---|---|
| ortalama ≥ 0,90, iki kez | 10 doğru, 0 yanlış, %34 token | 11, 1, %12 | **3** | 10 kapanış, 0 yanlış, %66 |
| ortalama ≥ 0,98, iki kez | 10, 0, %36 | 11, 1, %16 | 2 | aynı |
| **ortalama ≥ 0,99, iki kez** | 10, 0, %39 | 11, 1, %19 | **0** | aynı |
| ortalama ≥ 0,995, iki kez | 10, 0, %41 | 10, 1, %23 | 0 | aynı |

**Uyarı:** 0,99 bu tabloya bakılarak seçildi ve pay dar (0,98'de 2 yanlış, 0,995'te bir doğru eksik). Sınavı, seçimden sonra koşulacak on yeni dosyanın
(`hard_key.json`) hatalı ve temiz hâlleri. *Geçer:* temizlerde en çok 1/10 yanlış kapanış. Canlı koşuların hepsi bundan sonra 0,99 ile.
Oturmayan koşu için doğal cevap "emin olduğum bir hata yok" demektir; bu, `NONE`'u sormadan söylemenin yolu olabilir (otur ya da çekil).

### 10.8 Uyku baskısı (`pressure`, sonuçtan önce yazıldı, 01.25)

9. **Bitirme işaretine zamanla artan ek puan.** Paragraf başlarında düşünmeyi bitirme olasılığı 857 yoklamanın 833'ünde 5·10⁻⁷'den küçük, en çok 3·10⁻⁵: model hemen
   hiç kendiliğinden bitirmiyor. Uykuda adenozin nasıl uyanık geçen süreyle birikirse, burada N token'dan sonra işaretin logitine 1000 token başına S
   eklenir. Kapatmaktan farkı: durulacak yeri ve cevabı model seçer, `NONE` da diyebilir. Yakın iş: bütçe yönlendirme
   ([2506.13752](https://arxiv.org/html/2506.13752v1), öğrenilen bir kestirici ile) [arama özeti]; işarete artan sabit ek puanı ölçen bulamadım (tek sorgu).
   *Sınav:* `pressure:1500:4`, 8 temiz dosya ve görülen 4 hatalı dosya, 1 tohum, 8000 token. *Geçer:* temizlerin en az 6'sı `NONE` ile biter **ve** hatalıların
   en az 3'ünde doğru satır. *Beklenti:* bitirme sorunu çözülür, ama temiz dosyalarda model yine bir satır uydurur (10.7'de "yok"a hiç yönelmiyordu).

### 10.9 AIME 75–89, hiç görülmemiş (25 Aralık 01.55; `m_unseen_aime.jsonl`)

15 soru, 1 tohum, 16 bin token'a kadar; kural kayıtlar üzerinde.

| | doğru | yanlış kapanış | token |
|---|---|---|---|
| kendisi bitirsin | 10/15 | – | %100 |
| ortalama ≥ 0,99 (0,9 ile aynı), iki kez | **11/15** | 0 (biçim düzeltmesinden önce 1) | %85 (önce %80) |

- Kazanılan: 85 (80, 6–7 bin token'da oturdu; model 16 binde hâlâ bitirmemişti). Kaybedilen yok. Düşünmeden doğru: 0/15, yani düşünme burada gerekli.
- **Emin yanlış:** 89. soruda iki kez 1,00 güvenle 1023. AIME cevabı 0–999 arasıdır; yoklamanın biçim kalıbı (`\d+`) bunu elemiyordu, `\d{1,3}` yapıldı.
  Bu düzeltme **sonuç görüldükten sonra** yapıldı; kural yarışmanın tanımından geliyor ama kazancı ayrıca sınanmadı. 89 düzeltmeyle açık kalıyor, doğruya dönmüyor.
- 80 / 81 / 88 / 89 hiç oturmadı (güven 0,5–0,87): baştan başlatmanın / nöbetin asıl sınavı bunlar.
- Tekrar ret: "bitirdim mi" (AUC 0,20) ve itiraz ettirme (14 emin yanlıştan 0'ı değişti).

### 10.10 Bilgi mi, yazı mı; ve taze göz (25 Aralık 02.35; `swap.jsonl`, `fresh.jsonl`)

**Cevabı değiştirme deneyi (10.8'den önceki plan).** Kuralın kapattığı yere kadarki düşünmede cevabın her geçişi 7 kaydırıldı, kısa cevap yeniden soruldu:

| | koşu | değiştirilmiş sayıyı söyledi | bunların ≥ 0,99 güvenli olanı | eskisinde kaldı |
|---|---|---|---|---|
| AIME | 10 | **10** | **10** | 0 |
| hata avı, satır düşünmede yazılı | 16 | 7 | 2 | 9 |
| hata avı, satır hiç yazılmamış | 6 | 0 | 0 | 6 |

- Matematikte güven "yazdım" demek, "doğru" demek değil: beklenti tuttu. Hata avında beklenti **yanlış çıktı**: kod istemde durduğu için model çelişkiyi görüyor;
  cevap ya eskisinde kalıyor ya da güveni 0,99'un altına iniyor (iki istisna: `flight`, `timebase`).
- Cevabı anan paragraflar çıkarılınca: hata avında yazılı 16'nın 12'si aynı cevabı veriyor, AIME'de 10'un 3'ü. Emin yanlışta (`timebase` 148) ise doğru satıra
  (121, 0,88) dönüyor; tek örnek.
- Düşünmesiz "şu cevap doğru mu?": hata avında 8 dosyanın 8'inde doğruya daha çok "evet", AIME'de 10'da 5 (yazı tura).

**Taze göz.** Aynı satırın hatalı ve temiz hâli, 18 çift (10'u bu gece yerleştirilen ince hatalar):

| sorulan | AUC | hatalıya ortalama P(evet) | temize |
|---|---|---|---|
| bütün dosya, düşünmesiz | 0,269 | 0,37 | 0,54 |
| çevredeki 60 satır, düşünmesiz | 0,610 | 0,19 | 0,12 |
| **çevredeki 60 satır + en çok 800 token düşünme** | **1,000** (18/18 çift) | **0,995** (en az 0,92) | **0,05** (hiçbiri ≥ 0,5 değil) |

Koşul (≥ 0,85) geçildi, beklenen sıra çıktı. İlk 16 bakışın 11'i 800 token'da daha düşünüyordu, cevapları yine doğruydu: kısa ve dar soru, uzun düşünmenin
veremediği hükmü veriyor. `look:N:P:K:R` bunu kurala bağlıyor: oturan cevap taze gözden geçmezse elenir, düşünme "şunu eledim" cümlesiyle baştan başlar.
*Beklenti (koşulardan önce):* 8 + 10 temiz dosyada en çok 2 yanlış satır (0,9 eşiğinde 3/8 idi), ince hatalı 10 dosyada `probe:500:0.99:2`den az olmayan doğru.
Risk: çift sınavında sorulan satır hep gerçek hata satırıydı; modelin kendi uydurduğu adaylar daha inandırıcı olabilir.

10. **Pencereyle okuma (`scan.py`, sonuçtan önce yazıldı, 02.50).** Dar ve kısa soru bu kadar isabetliyse dosya uzun uzun düşünülmeden okunabilir: 60 satırlık
    pencereler (10 satır örtüşme), her biri kendi bağlamında en çok 800 token düşünme, bulunan satıra taze göz. Bağlam dosya boyundan bağımsız ~2K token kalır,
    birden çok hata bulunabilir ve "yok" doğal bir cevaptır. *Sınav:* 18 hatalı dosyanın bütün pencereleri, temiz hâllerinden yalnız hatanın olduğu
    pencereler. *Geçer:* hataların ≥ %80'i bulunur ve taze gözden geçen yanlış satır pencere başına ≤ %5. *Beklenti:* bulma payı taze gözden düşük olur (soru
    "bu satır mı" değil "hangi satır"), dosya başına token `look`tan fazla. Dosyalar arası bağ isteyen hataları kaçırır.

### 10.11 Taze gözlü kural canlıda: 8 temiz dosya (25 Aralık 02.55; `y_look_clean.jsonl`)

`look:500:0.9:2:3000`, 8000 token, 1 tohum: 5 dosya `NONE` (doğru), 3 dosya satır bildirdi; `battery` 104'ü taze göz eledi (0,00). Koşul (18 temiz dosyada ≤ 2)
daha 8 dosyada aşıldı: **geçmedi.** Bildirilen üç satırı koddan okudum (benim yargım, ikinci göz yok):

| satır | P(evet) | yargı |
|---|---|---|
| `recover/timebase.py:83` | 1,00 | haklı, küçük: `not all(s[3] ...)` açıkça verilen 0 saniyelik kaydırmayı verilmemiş sayıp reddediyor |
| `compare/gate.py:132` | 1,00 | tartışmalı: metin "1.10 or later" diyor, komşu metinler "1.9+" |
| `flight.py:517` | 1,00 | **yanlış**: kod doğru; model cevabında bunu kendisi de yazıyor, sonra başka satırlara geçiyor |

"Temiz" dosyalar hatasız olduğu kanıtlanmış dosyalar değil, yalnız ekilen hatayı taşımayanlar; koşulu yine de değiştirmiyorum. Üç bakış da 800 token'da bitmeden
kesilmişti; bakış uzayınca kararın dönüp dönmediği `look_more.py` ile ölçülüyor.

### 10.12 On ince hatalı dosya ve temiz hâlleri (25 Aralık 04.05; `y_hard.jsonl`, `y_hard_clean.jsonl`, `y_look_clean.jsonl`)

Canlı koşu, 1 tohum; hatalı dosyalar 12 bin, temizler 8 bin token sınırıyla. Doğru = ekilen satır (±1).

| 10 ince hatalı dosya | doğru | başka satır | cevapsız / `NONE` |
|---|---|---|---|
| `probe:500:0.99:2` | 4 | 1 | 5 |
| `look:500:0.9:2:3000` | **7** | 1 | 2 |

- Beklenti (look, probe 0,99'dan az doğru bulmaz) tuttu. Kazanç eşikten ve baştan başlatmadan: 0,99'a hiç çıkmayan ama 0,9'da oturan üç doğru
  (`airdata`, `hover_thrust`, `power`) taze gözle kabul edildi. Taze göz bu on dosyada hiçbir adayı elemedi.
- Tek "başka satır" (`estimator` 38) iki kuralda da aynı, temiz dosyada da çıkıyor (aşağıda).

**Temiz dosyalar, `look`: 18'in 12'si `NONE`, 6'sı satır bildirdi. Koşul ≤ 2 idi: açık ara geçmedi.** Altısını da koddan okudum (benim yargım):

| satır | yargı |
|---|---|
| `recover/timebase.py:83` | haklı, küçük: açıkça verilen 0 saniyelik kaydırma "verilmemiş" sayılıyor |
| `detectors/estimator.py:38` | haklı görünüyor: yorum "heading ... bilgilendirme düzeyinde kalır" diyor, tablo `hdg_test_ratio`yu kritik olabilir yapıyor |
| `compare/gate.py:132` | tartışmalı: "1.10 or later" / "1.9+" metin tutarsızlığı |
| `detectors/actuators.py:281` | yanlış: gaz için de aynı en az süre isteniyor, bu bir tasarım seçimi |
| `detectors/motors.py:131` | yanlış: yalnız son kanalın varlığına bakılması pratikte hata değil |
| `flight.py:517` | yanlış: kod doğru, model cevabında kendisi de söylüyor |

- **Çift sınavındaki 18/18 canlıya taşınmadı.** Yazdığım risk gerçekleşti: modelin kendi bulduğu aday, rastgele temiz satırdan çok daha inandırıcı. Elenen
  yalnız `battery` 104. Taze göz "bu satır rastgele mi" sorusunu çözüyor, "bu itiraz önemli mi" sorusunu çözmüyor.
- `NONE` ilk kez güvenilir biçimde çıkıyor (12/18; modelin kendisi 8'de 0). Bu, taze gözden çok "oturmayan = emin olduğum bir şey yok" kuralının işi.

### 10.13 Bakış uzayınca: "bitirebildi mi" (25 Aralık 04.20; `look_more.jsonl`)

Görülen 4 dosyada `look` canlıda 2/4 (0,9'luk yoklama kayıtlarda 10/12 idi): `rtl_margin` 167 gerçek hata olduğu hâlde **elendi** (0,00). Çift sınavında aynı
satır 1,00 almıştı; tek fark istemdeki bir satır fazla koddu. 800 token'da kesilen hüküm kırılgan. 19 satırda bakış uzatıldı, P(evet):

| | 800 token | 1600 | 3000 | 3000 içinde kendisi bitirdi |
|---|---|---|---|---|
| ekilen hata (8), "evet" | 7 | 7 | 7 | **7** |
| yanlış aday (9), "evet" | 2 | 1 | 1 | **1** |
| tartışmalı / haklı aday (2), "evet" | 2 | 2 | 2 | 1 (`timebase` 83, haklı olan) |

- **Hata varsa bakış kendiliğinden bitiyor (170–2807 token), yoksa 3000 token'da bile bitmiyor.** 10.7'deki desenin aynısı: model "buldum" ile durabiliyor,
  "yok" ile duramıyor. Demek ki bitirememek bir cevaptır. Yanlış bitirenin tek örneği `timebase` 148 (58 token, P = 0,88).
- *Yeni kural (veriye bakılarak bulundu, kanıt değil):* bakış 3000 token içinde kendisi biter **ve** "evet" der.
- *Sınav (sonuçtan önce yazıldı):* bu tabloda olmayan 10 ekilen hata ve modelin temiz dosyalarda söylediği 8 başka satır (`look_held.py`).
  *Geçer:* hataların en az 8/10'u kabul, yanlış adayların en çok 1/8'i kabul.

**Denetim: ince hatalı on dosya düşünmeden (`zero_hard.jsonl`).** İlk kısa cevap, tek token düşünmeden, 10'da **7** doğru (±1 satır), güven 0,56–0,91.
`look` da 7/10 bulmuştu. Yani bu kümede de düşünme çoğunlukla cevabı **bulmuyor**, güveni 0,7'den 1,0'a çıkarıyor; "zor küme" adı abartılıydı. 18 hatalı
dosyanın tamamında düşünmeden doğru: görülen 1/4, görülmeyen 4/4, ince 7/10.

**Taze göz ikinci ailede çalışmadı (Qwen3.5-4B, `fresh_qwen4b.jsonl`).** Aynı 18 çift, 800 token: hiçbir bakış bitmedi, P(evet) hatalıda da temizde de
0,01–0,39; ayrım yok. Yöntem şimdilik Inkling'e özgü sayılmalı; Qwen'in kendi bitiş uzunluğuyla (binlerce token) sınanmadı.

11. **Önce tahmin, sonra bakış (`guess.py`, sonuçtan önce yazıldı, 04.30).** Düşünmeden en olası üç satır alınır; her birine taze gözle, 3000 token'a kadar
    bakılır; kendisi biten ilk "evet" cevaptır, yoksa `NONE`. Uzun düşünme hiç yok, bağlam istem + 3K'yı geçmez. *Geçer:* 18 hatalı dosyada ≥ 14 doğru ve
    18 temizde ≤ 3 bildirim. *Beklenti:* ilk üçte bulunma ~15/18, bakış bunların birkaçını kaçırır; token `look`tan az.

### 10.14 Gerçek `unified` kol: AIME 2024, 30 soru (25 Aralık 05.10; `y_aime.jsonl`, `x3_aime.jsonl`)

Eleştirinin 3. isteği. Kol: `sleep:append:keep-kv:8000+probe:500:0.99:2`: genel kısa not, 8000 token'da bir katlama, KV yerinde kalır (yalnız döngüde kesip
ekleme), 500 token'da bir kısa yoklama. 16 bin token sınırı, 1 tohum, Inkling. Eski "birleşik" satırı ayrı deneylerin toplamıydı; bu tek koşudur.

| | düz düşünme (`full`) | birleşik |
|---|---|---|
| doğru | 21/30 | **25/30** |
| üretilen token (uyku ve yoklama dahil) | 237 063 | **157 454** (−%34) |
| süre | 3691 s | **2507 s** (−%32) |
| bağlamın tepesi, ortalama / en çok | 8065 / 16 504 | **4274 / 9104** |
| bitmeyen (sınır ya da döngü) | 9 | 4 |

- Kazanılan 62, 66, 73, 80; kaybedilen yok. İşaret sınaması 4–0: p = 0,125, **tek tohumla kanıt değil**. Dört kazançtan üçü (62, 66, 80) hiç katlanmadan
  bitti, yani yoklamadan ya da örneklemenin farklı gitmesinden (aynı tohum, ama üretim başka yerlerde bölünüyor). Kural `full` kayıtları üstünde 23/30
  veriyordu; 25'in ikisi bu yüzden örnekleme farkı sayılmalı.
- Notun payı küçük: 6 soruda birer katlama oldu, ikisi (65, 73) doğru bitti. Hiç döngü olmadı, döngüde kesme sınanmadı.
- Bağlam yarıya indi: çoğu soruda not almaktan değil, zamanında durmaktan.
- Kalan: 63, 81, 85, 88 oturmadı; 89 yanlış.

### 10.15 "Kendisi biten evet" ayrı satırlarda: geçti (25 Aralık 05.16; `look_held.jsonl`)

10.13'te bulunan kural, orada kullanılmayan 18 satırda:

| | gerçek hata (10) kabul | yanlış aday (8) kabul |
|---|---|---|
| yalnız "evet", 800 token | 10 | 2 |
| yalnız "evet", 3000 token | 10 | **4** |
| **"evet" ve bakış kendisi bitti (≤ 3000 token)** | **9** | **0** |

Koşul (≥ 8/10 ve ≤ 1/8) geçti. Kaçırılan: `hover_thrust` 320 (3000'de bitmedi). Doğru bakışlar kısa (160–1532 token), yanlış adaylar ise çoğunlukla bütçenin
tamamını yiyor: "hayır" pahalı (~50 s). `look` politikası artık bu kuralla çalışıyor. Sınır: "yanlış aday" etiketleri benim kod okumam, tek model, tek
çekirdek (sıcaklık 0).

### 10.16 Önce tahmin, sonra bakış (fikir 11; 25 Aralık 05.55; `guess.jsonl`)

Uzun düşünme yok: düşünmeden en olası üç satır, her birine taze göz (kendisi biten "evet"), 3000 token'a kadar.

| | doğru | başka satır | "yok" |
|---|---|---|---|
| 18 ekili hata (10 ince + 8 eski) | **12** | **0** | 6 |
| 8 temiz dosya | **8** | **0** | – |

- Koşul: hatalıda ≥ 14 (**geçmedi**, 12), temizde ≤ 3/18 (8/8 temiz, kalan 10 temiz dosya sıraya sığmadı). Yani **isabet çok iyi, bulma eksik**.
- Uzun düşünmenin bulamadığı iki hatayı buldu (`stats` 86, `estimator` 286); onun bulduğu `gnss` 108, `hover_thrust` 320, `motors` 145'i kaçırdı. Hata ilk
  üç tahminde 18'in 15'inde vardı (`gnss`, `flight`, `actuators` yok); üçü bakışta elendi ya da bitmedi (320, 145, `rtl_margin` 168 tahmini).
- Bağlam hiçbir an istem + 3K token'ı geçmiyor; not almaya, katlamaya gerek kalmıyor. "Yok" demek pahalı: üç bakış × 3000 token, ~2 dk.
- Boşa giden: komşu tahminler (144 / 145, 128 / 129) aynı pencereye iki kez bakıyor. Aralarında en az ~5 satır istemek daha çok yer gezdirir (denenmedi).
- **Sıradaki doğal birleşim (denenmedi):** önce bu; "yok" çıkarsa elenen satırları söyleyip `look` ile düşünmek. İki yöntemin kaçırdıkları ayrı: ince on
  dosyada birleşimleri 9/10 (kaçan yalnız `actuators`).
- Sınır: yalnız Inkling, 1 deneme, tek satırlık yerel hatalar; hata türlerini istemde sayıyoruz ("operatör, birim, dizin, işaret, koşul").

---

## 11. Gece Boyu Beyaz-Kutu / İleri-Uç Araştırma Maratonu (2026-12-26)

Önceki gecenin tam test takımı denetlendi (`949 passed, 1 failed, 19 errors`), kök nedenler düzeltildi (`tools/prune_zig_cache.py`, `native/engine/policy.cpp`, `native/engine/engine.cpp`, `native/eval_session.h`, `tools/thinking_notes/{probes.py,benchmarks/judges.py,benchmarks/metrics.py}`) ve yeni C++ kancaları (`early_logits`, `mid_logits`, süreç-içi `token_stats`, `LoopContrast::kAitken`, kapalı-çevrim PID `thermostat`) ile `Exp 1–10` koşuldu.

- **Öne çıkan kanıtlar:**
  - `lcd-0.5-0.9` (`Exp 10` güvenlik kapısı): görülmemiş hatalarda **`4/4` (`−%34,3` token)** vs `full 2/4`; HumanEval+’da **`11/12 base, 10/12 plus` (`−%9,9` token, 0 regresyon)**; “temiz” `ulogdoctor` dosyalarında **4 gerçek gizli hata / uyuşmazlık** yakaladı (`recover/timebase.py:83`, `detectors/battery.py:104/316`, `detectors/rtl_margin.py:96`, `analysis/bench.py:130`).
  - `pass1-jsd+loop` (görülmemiş `aime25-0..14`): **`12/15 (%80,0)`** vs `full 9/15 (%60,0)`, **0 regresyon**, **`−%16,1` token** (`p=0,2475`, `n=15`).
  - Qwen3.5-4B çapraz-aile (`Exp 9A`): `probe-p3` **`4/10 (%40,0)`** vs `full 0/10` (`−%20,1` token, `−%18,6` süre).
  - Kör Maskeli Doğrulama (`Exp 7/7B`): `swap_probe` Inkling `0,53 → 0,96/0,97`, Qwen3.5-4B `0,50 → 0,96/0,89`; doğal `aime24-89` **1 350×** düşüş.
  - Elenen negatifler: `hdamp-2.0` (`0/9`), `soft KV` (`0/100`), `aitken` (`0/9`, +%18 yavaş), `fork-tournament` (`5/15`), sürekli açık `thermostat` (AIME 2025 `17/30`).
- **Final test doğrulaması:** Hedefli paket **`150 passed in 310.50s`**, `ruff check` **`All checks passed!`**.
- **Tam rapor ve devam belgeleri:**
  - Deney günlüğü & *prior-art* denetimi: [overnight_bleeding_edge_20261226.md](file:///home/aspendos/claude_zone/odana/docs/research/overnight_bleeding_edge_20261226.md)
  - Faz-2 evrensel V&V + dense-looping spike planı: [phase2_vv_frontier_plan_20261226.md](file:///home/aspendos/claude_zone/odana/docs/research/phase2_vv_frontier_plan_20261226.md)
  - Yan kazanım (*spin-off*) mühendislik raporu: [spinoff_engineering_report_20261226.md](file:///home/aspendos/claude_zone/odana/docs/research/spinoff_engineering_report_20261226.md)

### 10.17 `look` yeni bakış kuralıyla canlıda (25 Aralık 06.35; `y_look2_clean.jsonl`, `y_look2.jsonl`)

Yalnız kararı değişebilecek koşular yinelendi (10.12'de bakış yapılan ya da satır bildiren temiz dosyalar; bakışı 800 token'da kesilen ya da yanlış elenen
hatalı dosyalar). Ötekiler aynı tohumla aynı yoldan gider, 10.12'deki sonuçlarıyla sayıldı.

| `look:500:0.9:2:3000` | bakış 800 token, bitmesi şart değil | bakış ≤ 3000 token, **kendisi bitmeli** |
|---|---|---|
| 18 temiz dosyada bildirim | 6 | **2** (`timebase` 83, `estimator` 38: ikisi de kodda gerçek tutarsızlık görünüyor) |
| ince hatalı 10 dosyada doğru | 7 | 5 (`hover_thrust`, `motors` kaybedildi) |
| görülen 4 dosyada doğru | 2 | 3 (`rtl_margin` geri geldi) |

Temiz dosya koşulu (≤ 2) şimdi tutuyor, bedeli iki hata. Bu dosyaların bir kısmı kuralın bulunduğu veri olduğundan bağımsız kanıt 10.15'teki 18 satırdır.
"Önce tahmin, sonra bakış" (10.16) aynı on ince dosyada 7 doğru, 0 yanlış; dosya başına düşünme de az: ikisi yarışırsa o önde.

### 10.18 Eşikli LoopCD ve "bitti" diyen not (25 Aralık 07.12; `y_seen_bugs.jsonl`, `y_audit.jsonl`)

**Eşikli LoopCD (eleştirinin 1. isteği), `logits:0.5:0.9`,** görülen 4 hatalı dosya × 3 tohum, 12 bin token:

| | doğru | kendisi bitirdi | token | koşulardaki hız |
|---|---|---|---|---|
| düz | 1/12 | 1 | 140 953 | 58,6 token/s |
| LoopCD, eşiksiz (log 9) | 8/12 | – | 109 499 | 44,7 (10.1'deki ölçüm) |
| **LoopCD, eşik 0,9** | **8/12** | 8 | 112 830 | 54,3 |

- Eşik kazancı koruyor: ikinci geçiş yalnız emin olunmayan token'larda yapılıyor. Durma kuralından farkı: model düşünmeyi **kendisi** bitiriyor. Bitirdiği 8
  koşunun 8'i doğru; bitiremediği 4 koşu `gnss` ve `flight`in 1. ve 2. tohumları. `flight` 1. tohumu (0) buldu, orada yoklama hiç oturmamıştı.
- Ölçülmedi: temiz dosyalar, görülmeyen dosyalar, AIME, `probe` ile birlikte. Yalnız döngülü modellerde var.

**`sleep-done` (2. isteğin ikinci yarısı):** not "yapılacak kalmadı" deyince çalıştırıcı düşünmeyi kapatır, devam kalıbı eklenmez.

| audit | 41 | 42 | 43 | 44 | 45 | 46 |
|---|---|---|---|---|---|---|
| `sleep-done:append:keep-kv:2000` | 18/18 | 18/18 | 18/18 | 18/18 | 18/18 | **13/18** |
| düz düşünme | 18/18 | 18/18 | 18/18 | 18/18 | 18/18 | 18/18 |

- İmleçli eski not (log 9) 41–43'te 1/3 kalmıştı; şimdi 3/3. Bağlamın tepesi 4,0–4,6 bin (düz 5,6–7,3 bin), token yakın.
- 46'nın kaybı durma kuralından değil: not dokuz yanlış maddeyi de bulmuş, ama `EXPECTED x -> SAW y` satırlarından cevaba beşinde `x`, dördünde `y`
  yazılmış. Not biçimi "cevaba hangisi yazılacak"ı söylemiyor; düzeltmesi tek satır, denenmedi.

