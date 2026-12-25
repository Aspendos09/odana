# Düşünürken Bağlamı Yönetmek: Not Alma ve Sapmaları Eleme

> Dizin: [RESEARCH.md](../RESEARCH.md) · Bölümler: §43

Bu dosya [RESEARCH.md](../RESEARCH.md) dizininin bir parçasıdır. **[D]** = kaynağın kendi metninde okundu ya da bizim
kodumuzda doğrulandı, **[U]** = makale sayfasının otomatik özetinden alındı (tablo elle kontrol edilmedi), yalnızca
yazarın iddiası ya da bizim çıkarımımız.

## 43. Yüksek düşünme bağlamı doldurmasın: literatür ve odana planı (2026-12-22)

**Hedef (sahibin tanımı).** Düşünmeyi kısaltmak ya da token sınırı koymak değil. İnsan gibi: düşünürken not al,
sapılan yerleri ele, notların üzerinden devam et. Model toplamda istediği kadar düşünür; bağlamda yalnız notlar ve
üzerinde çalışılan parça durur.

**Sonuç.**
1. Fikir literatürde var ve çalışıyor, ama en iyi sonuçlar bunun için **eğitilmiş** modellerden. Hazır modelle
   yapılabildiğine dair kanıt var (Delethink), ancak o not yazmıyor, son token'ları taşıyor. "Hazır model kendi notunu
   yazar, ham düşünme silinir" kurulumunun ölçümünü bulamadık: bunu biz ölçmeliyiz.
2. Asıl risk notun kalitesi. Memento'nun veri hattında tek seferde yazılan özetlerin yalnız **%28'i** yeterli bulundu;
   geri bildirimle düzeltilince **%92** [D].
3. Notun KV'sinin nasıl tutulduğu önemli. Memento'da not, ham blok görülmeden yeniden hesaplanınca AIME'24
   **%66,1 → %50,8** düştü [D]. "Başa dön, notu yeniden işle" en kolay yol, ama en iyisi olmayabilir.
4. Inkling'de ham bloğu KV'den çıkarıp notun özgün KV'sini tutmak mimari olarak uygun (43.3).

### 43.1 Not alan ve ham düşünmeyi silen yöntemler

| Yöntem | Ne yapar | Eğitim | Sonuç |
|---|---|---|---|
| **Memento** (2604.09852) | Düşünme bloklara ayrılır; her bloktan sonra not yazılır, ham blok KV'den silinir, notun KV'si kalır | SFT (+ RL) | Tepe KV ~2,5× az [D]. Blok ~1150, not ~194 token [D]. Fark: 8B'de −6,3, 32B'de −3,5 puan [D]; RL ile 8B büyük ölçüde toparlıyor (AIME'26 66,8 / 57,3 / 64,9: temel / Memento / +RL) [U] |
| **Accordion-Thinking** (2602.03249) | Adım, özet, adımın katlanması | SFT + RL | Katlanmış ve tam görünüm eşit: 52,7 / 52,2 (7B), 52,1 / 52,0 (4B) [D]. AIME24 tepe token 10,3K → 4,4K [U] |
| **InftyThink+** (2602.06960) | Tur tur düşünme; her turun sonunda özet, sonraki tur soru + özetle başlar. Sınırı model seçer | SFT + RL | AIME24 +21 puan [D]; yalnız SFT 29,5, RL ile 50,9 [U]. AIME25'te gecikme −%32,8 [D] |
| **Delethink** (2510.06557) | Sabit parça; parça bitince bağlam sıfırlanır, soru + **son m token** taşınır (özet yok) | Eğitimsiz de denendi | Hazır modeller (1,5B–120B) bunu "sık sık" eğitimsiz yapabiliyor [D]. 16K parça başarımın çoğunu koruyor, 8K geride; GPQA'da GPT-OSS 161 / 159, Qwen3-30B 138 / 138 (Delethink / tam) [U] |
| **TIM / TIMRUN** (2507.16784) | Düşünme bir alt görev ağacı; biten alt görevin ayrıntısı KV'den atılır, sonraki token'lar yeniden kodlanır | SFT + RL | KV'nin %52–64'ü budandı; altı testte doğruluk −0,8 … +6,7 puan [D] |
| **LightThinker++** (2604.03679) | `commit` / `fold` / `expand`: not al, katla, gerekirse geri aç | SFT | Tepe token −%45, doğruluk +%2,42 (bütçe ayarı) [D] |

**Aynı fikrin ajan ve uzun belge kolu** (hepsi eğitimli; hazır modele kanıt değil, tasarım fikri):
- **Context-Folding** (2510.11967): model alt göreve dallanır, bitince dalı özetle katlar; etkin bağlam 10× küçük, RL ile
  (FoldGRPO) öğretilmiş [D].
- **ReSum** (2509.13313): dönem dönem özetleyip özetten sürer. Eğitimsiz çalıştığını, ama hazır ajanların sıkıştırılmış
  bağlam üzerinden akıl yürütmeye doğal olarak yatkın olmadığını söylüyor [D]. Not şablonu ve nottan sonraki geçiş
  cümlesi bu yüzden ölçülecek değişkenlerdir.
- **MemAgent** (2507.02259): notları biriktirmez, sabit boyutlu tek notun **üzerine yazar**; 8K pencere, 32K ile eğitilip
  3,5M token'lık soruda kayıp < %5, RL ile [D].

**Nerede bozuluyor.** Delethink, çok durum taşıyan işte geriliyor: 7×7 bulmaca tam düşünmeyle benzer, 14×14 kötü [U].
Çok dosyalı kod incelemesi buna benzer, yani bizim için zor sınıf bu. Olmo-3'te kayan pencereli katmanlar Memento'nun
KV kazancını azaltmış (temelin 0,69–0,93 katı) [U]; Inkling'de de katmanların çoğu kayan pencereli.

### 43.2 Sapmaları elemek ve eskiyi geri açabilmek

- **NoGo** (2612.10089, eğitimsiz): başarısız dal silinmez, "şu varsayımlar birlikte tutmaz" kısıtına çevrilir; aynı
  çelişkiye giden dallar budanır, arama hatalı karara döner. Dört testin ortalaması 76,7; kısıtlar dallar arasında
  paylaşılmayınca 75,6 [D]. Kazanç küçük ve bir doğrulayıcı (kod çalıştırma, kural, ikinci model) gerekiyor. Alınacak
  ders: notta "denendi, **şu yüzden** olmadı" satırı kalmalı, yoksa model aynı yola yeniden girer.
- **Döngü** (2601.05693): anlamca dönüp durma, metnin birebir tekrarından önce başlıyor [D]. Yani birebir tekrar arayan
  `DetectRepetitionLoop` geç kalır. Gizli durumdan erken uyarı ortalama 40 cümleden önce geliyor [U], ama yanlış alarm
  oranı 0,24–0,34 [U]: uyarı düşünmeyi **kesmemeli**, not almayı tetiklemeli.
- **VISTA** (2606.30005, eğitimsiz): modele bağlamındaki bloklar ve boyutları gösterilir, model bloğu kısa özetle
  arşivler; aslı geri açılabilir. LOCA-Bench'te Gemini-3-Flash %22,7 → %50,7 [D]. Gösterge olmadan 28/75, varken 38/75
  [U]: model, bağlamının dolduğunu kendisi bilmiyor, söylemek gerekiyor.
- **CTXAgent** (2610.34425, yalnız istem ve iki araç): büyük modellerde tepe bağlam 244K → 77K, başarı aynı kalıyor;
  küçük modeller (Haiku 5.5, Sonnet 5.5) bunu iyi yönetemiyor [U]. Bizim modelimiz de küçük: ne zaman not alınacağını
  yalnız modele bırakmak riskli.
- **Önceki turların düşünmesi:** kanıt karışık. Tutmak BFCL çok turda Qwen3-4B/8B'yi ~%3–5 artırmış (2606.00135) [U];
  düşük entropili %80'i silmek ise 260 görevde ödülü 0,699 → 0,718 yapmış, girdi −%25,5 (2609.29875) [D], ama kod
  görevleri 77,0 → 70,6 düşmüş [U]. Kod için tümden silmek yerine not bırakmak daha güvenli görünüyor.

**Eğitimsiz KV budama (R-KV, 2505.24133).** Not yazmadan, tekrarlı token'ları KV'den atar; KV'nin %10'uyla tam
başarıma yakın (AIME24, Llama-8B) [D]. Ancak yalnız matematikte ölçülmüş ve son sorguların dikkat ağırlıklarını istiyor;
birleşik dikkat çekirdeklerimiz bunları dışarı vermiyor. Not yolunun yedeği, ilk seçenek değil.

Bu hattaki diğer işler:
- **SkipKV** (2512.07993, eğitimsiz): token düzeyinde budama anlamı parçalıyor, model aynı yeri yeniden doğruluyor ve
  çıktı **budamasız hâlden uzun** oluyor; R-KV'de bütün bütçelerde görülmüş [D]. SkipKV bunun yerine benzer cümleleri
  bütün olarak atıyor ve modeli bir yönlendirme vektörüyle kısaltıyor [D]. Bizim için ders: tepe bağlam tek başına başarı
  ölçüsü değildir, toplam token ve yeniden türetme de ölçülmeli.
- **ThinKV** (2510.01290): düşünce türüne göre quantize etme + atma. Uzamayı yalnız quantize etmeye bağlıyor, atmanın
  uzatmadığını söylüyor [D]: SkipKV ile çelişiyor, kendi modelimizde ölçmeden genelleme yok.
- **TAM** (2608.12331): çıkmaz dallar düşünme ilerledikçe önemsizleşiyor [D]; ama önemsiz sayılıp atılan bir bölümün geri
  dönüşte yeniden gerekebildiği de yazıyor [U]. Ham bloğu ana bellekte tutma kararını (Aşama 2) destekliyor.
- **RoCoKV** (2611.25433): sıkıştırma gücünü modelin kendine güvenine göre ayarlıyor [D]. **KVzip** (2505.23416):
  sorudan bağımsız atma, KV 3–4× küçük [D].
- *Geri dönüş ve durma:* geri dönerek arama her işte yararlı değil (2504.07052) [D]. **OS-Pruner** (2607.11089) düşünmeyi
  %20–60 kısaltıyor [D]; hedefimiz kısaltmak olmadığı için kullanılmayacak.

### 43.3 Inkling ve odana'da ne mümkün

Kodumuzdan (`core/models/inkling2.*`, §13) [D]:
- **RoPE yok.** Konum, uzaklığa bağlı göreli biasla giriyor ve bias 1024 token'dan uzakta 0
  (`relative_extent 1024`). KV satırını kaydırmak için yeniden döndürme gerekmez.
- Kayan katmanlar zaten yalnız son 1024 token'ı görüyor. Uzun bağlamı 4 global katman taşıyor; döngüyle **48
  uygulamanın 8'i** (5, 11 × 3, 17 × 3, 23). Silinecek satırlar yalnız bu 8 yuvada.
- Konvolüsyon durumları geri sarılamaz, ama `SaveState` / `RestoreState` ve `SaveKvRows` / `RestoreKvRows` var.

| Yol | Nasıl | Artısı | Eksisi |
|---|---|---|---|
| **A. Geri dön, notu yeniden işle** | Düşünme başındaki duruma dön, notu yeniden ver | Bugünkü işlevlerle kurulur; durum tamamen tutarlı; Qwen3.5'te de çalışır | Not ham bloğu "görmeden" hesaplanır (Memento'da −15,3 puan) |
| **B. Notun KV'si kalsın, ham blok çıksın** | Global KV'de not satırları ham bloğun yerine kaydırılır, konvolüsyon durumu notun sonundaki gibi kalır | Memento'nun iyi çıkan yolu; yeniden işleme yok | Yeni KV işlemi. Kayan halkalar `satır = konum % halka` kullandığı için yeniden eşlenmeli; global `τ` konuma bağlı. Qwen3.5'te RoPE ve DeltaNet durumu ayrıca çözülmeli |

Memento'daki −15,3 puan, notun KV'si kalacak biçimde **eğitilmiş** bir modelde ölçüldü; hazır modelde farkın aynı
olacağı belli değil. Bu yüzden iki yol da ölçülecek.

A'nın süresi küçük: 500 token'lık not ~600–770 t/s ile ~0,7–0,8 s, 4000 token'lık ham blok ~65 t/s ile ~60 s
(§32 hızlarından hesap, ölçüm değil).

### 43.4 Plan

**Aşama 0: Ölçüm düzeneği (önce bu).** Gerçek Inkling düşünme izleri kaydedilir, aynı yerden beş kolla sürdürülür:
(1) tam düşünme, (2) A, (3) B, (4) son m token (Delethink), (5) not olmadan silme. Görevler: HumanEval+'ta 6144'te kesilen
27 örnek (§31), 8 ekili hatalı dosya (medium ve high), birkaç dosyayı akılda tutmayı isteyen bir görev. Toplam düşünmeye
sınır konmaz. Ölçülen: doğruluk, tepe bağlam, toplam token, süre, silinen bir şeyi yeniden türetme oranı, katlamadan
sonra **erken bitirme** ve **döngüye girme** oranı. Örnekleme rastgele olduğu için her görev birden çok tohumla koşulur.
B gerçek KV kaydırmasıyla ölçülür (ARCHITECTURE 4.12) ve iki kola ayrılır:
- `keep-kv`: kayan pencereler olduğu gibi kalır, ham bloğun son token'ları bir süre daha görünür (not + kısa kuyruk);
- `splice`: kayan pencereler düşünme başındaki yedekle birleştirilir, ham bloktan geriye yalnız not kalır.

İki ayrı durumda ölçülür: (a) normal akışın ortasında, (b) **döngüden ya da çıkmazdan sonra**. Beklenti (ölçülmedi):
pencerede kalan kuyruk (a)'da sürekliliğe yarar, (b)'de modeli aynı çıkmaza geri çekebilir. Bugünkü `experiment.py` yalnız
(a)'yı yapıyor, döngüye giren düşünmeyi atlıyor.

**Aşama 0, ilk ölçüm (2026-12-22) [D].** Inkling 2 Mini UD-Q2_K_XL, RX 6700 XT, `--fast`, KV Q8, effort high, 8 ekili
hatalı dosya, dosya başına tek tohum. Düşünme ~2048 token'da kesildi, not yazdırıldı, sonra ham düşünme + notla üretilen
128 token bütün kollara zorla verildi. KL, bu referansa göre (nat, 8 dosyanın ortalaması):

| Kol | KL ort. (en az … en çok) | top-1 uyumu | bağlam | geçiş süresi |
|---|---|---|---|---|
| `noted` (referans) | 0 | 1,00 | 8698 | |
| `keep-kv` | 0,032 (0,002 … 0,080) | 0,93 | 6587 | 0,42 s |
| `splice` | 0,034 (0,002 … 0,086) | 0,93 | 6587 | 0,46 s |
| `recompute` | 0,045 (0,006 … 0,112) | 0,92 | 6587 | 2,23 s |
| `tail` (son 1024) | 0,457 (0,158 … 0,885) | 0,83 | 6566 | 2,01 s |
| `none` | 0,676 (0,315 … 1,063) | 0,81 | 5542 | 0,07 s |

- Notun KV'sini tutmak, notu yeniden işlemekten 8 dosyanın 8'inde daha yakın ve geçişi ~5× hızlı. Fark küçük;
  Memento'daki büyük kayıp burada görünmüyor. Doğruluğa etkisi bilinmiyor.
- `keep-kv` ile `splice` 4 dosyada aynı: not 1024 token'ı geçince kayan pencerede ham blok zaten kalmıyor. Farklı olan 4
  dosyanın 3'ünde `keep-kv` daha yakın; bu kadar az örnekle ayrım yapılamaz.
- **Bu ölçüm neyi göstermez:** KL benzerliktir, doğruluk değil. Referans metin notu görerek üretildi, `tail` ve `none` notu
  hiç görmedi; onların yüksek KL'si kısmen bundandır, "Delethink kötü" demek değildir. Kesme noktası tek ve kısa.
- **Not fazla uzun:** 406–1602 token (cümleler dahil), ham bloğun %19–78'i. İki dosyada 1500 sınırında yarım kaldı ve
  model ardından notu baştan yazmaya başladı. Model, "sorunsuz" satırları da tek tek döküyor. Kazanç için not kısalmalı
  ya da parça büyümeli.

**Aşama 0, hızlı ölçüm (2026-12-22) [D].** Aynı model ve ayarlar. Uzun cevap ölçümü 3 dosyada durduruldu (dosya başına
8–18 dakika) ve şunları gösterdi:
- *Not kusurluydu:* ilk istemle yazılan 8 notun 4'ü iki alandan sonra ilk boş satırda bitti, 2'si 1500 token sınırına
  takıldı, yalnız 2'si son alana ulaştı. Yukarıdaki KL tablosu bu yarım notlarla ölçüldü.
- *Ekili hatalar notu ölçemez:* Inkling hiç düşünmeden, 4 cevabın 4'ünde 8 hatanın 5'ini buluyor (birinde 2/4, ikisinde
  0/4).
- *Satır numarası puan için güvenilmez:* model doğru hatayı yanlış satırla yazabiliyor (121 yerine 148).

Bunun yerine: 40 bağımsız hesap zinciri (`tasks.registers`), düşünme ~1500 ve ~3500 token'da kesilip cevap hemen
istendi (`replay.py`). 4 görev × 2 kesim, bağlam başına tek cevap. *Korunan* = `full`'ün o anda doğru bildiği sonuçlardan
kalan; *tam* = hiçbirini kaybetmeyen kesim sayısı.

| Bağlam | korunan | tam | not (token, ort.) |
|---|---|---|---|
| `none` | 2/97 | | |
| `tail` (1024) | 46/97 | 0/8 | |
| serbest not, `keep-kv` | 78/97 | 6/8 | 838 |
| serbest not, `recompute` | 77/97 | 6/8 | 838 |
| iskeletli not, `keep-kv` | 80/97 | 6/8 | 538 |
| iskeletli not, `recompute` | 49/97 | 4/8 | 538 |

- Sonuçlar tek tek bağımsız değil: model bir cevapta ya notu kullanıyor ya hepsini tahmin ediyor. Gerçek örnek sayısı 97
  değil **8 kesim**; %80 ile %82 arasında fark yok demektir.
- **Son token'ları tutmak yetmiyor**: `tail` hiçbir kesimde her şeyi koruyamadı. Çok durum taşıyan işte not gerekli.
- **Düzeltme (43.7):** bu tablodaki 80/97 ve 49/97, sıcaklık 1 notlarının sonucudur; aynı iskelet sıcaklık 0'da üç kolda da
  97/97. Aşağıdaki maddenin "özgün KV önemli" yorumu geri alındı: eksik kalan, değerlerin bulunmuş sonuç olduğu bilgisi.
- *(geri alındı)* Notun özgün KV'si önemli görünüyor: iskeletli notta metin birebir aynıyken `recompute` 2 kesimde listedeki değerleri
  kullanmayıp 40 cevabı da uydurdu, `keep-kv` o kesimlerde hepsini korudu. Serbest notta bu fark yok.
- **Kalan kayıp notun kendisinden**: `keep-kv`'nin başarısız olduğu 4 durumun 4'ünde model sonuçları nota yazmamış
  ("R2–R12 düşünmede yazılı" deyip geçmek, yalnız birkaçını yazmak, notta her şeyi baştan hesaplayıp sınıra takılmak).
  Sıradaki iş bu: notu denetleyip yeniden yazdırmak.
- *KL kapısı:* iskeletli notta başarısız iki kesimin KL'si en yüksek ikisi (0,346 ve 0,152; başarılılar 0,028–0,130).
  Serbest notta ilişki ters (başarısızlar 0,059 ve 0,033; başarılılar 0,047–0,578). Tek başına karar verici değil; sonraki ölçümde de ayırt etmedi, elendi (43.7).
- *Satır sınırı zararlı:* iskelet önce en çok 8 satırdı; 15 sonuçtan tam 8'i kaldı. Sınır artık yalnız emniyet (önce 64; 100 sonuçlu görevde o da kesti, şimdi 256; 43.7).

**Aşama 1: Not alma.**
- *Ne zaman:* yalnız modele bırakılmaz. Çalışılan parça belli bir boyutu geçince ilk paragraf sonunda, ya da döngü
  uyarısında. Boyut `Tuning` verisidir; ilk denemeler 4K, 8K, 16K (Delethink 16K'yı güvenli, 8K'yı zayıf buldu).
- *Nasıl:* düşünmenin içine birinci ağızdan bir geçiş cümlesi eklenir, model notu ham blok hâlâ görünürken yazar.
- *Biriken not mu, tek not mu:* ikinci deney. 3–4 katlamadan sonra eski notlar birbiriyle çelişebilir; notları
  biriktirmek (Memento) ile tek notu yeniden yazmak (MemAgent) karşılaştırılır.
- *Notun alanları:* hedef; kesinleşenler (dosya:satır, sayı, isim aynen); **denendi ve neden olmadı**; açık sorular;
  sıradaki adım.

**Aşama 2: Notu denetlemek ve geri açabilmek.**
- Ham blok atılmaz, metni ve KV satırları ana bellekte durur.
- Denetim: alanlar dolu mu; nottaki isim ve sayılar ham blokta geçiyor mu. Geçmezse model notu bir kez, eksiği
  söylenerek düzeltir (%28 → %92 bulgusunun nedeni bu geri bildirim).
- Hâlâ kötüyse ham blok tutulur, daha büyük bir parçadan sonra yeniden denenir.
- Katlamadan sonra model arşivdeki metni yeniden üretmeye başlarsa not eksiktir: blok geri açılır ve olay sayılır.

**Aşama 3: Döngüyü nota çevirmek.** Bugün `DetectRepetitionLoop` cevabı `finish = "length"` ile bitiriyor
(`native/server/chat_api.cpp`). Bunun yerine döngüden önceki yere dönülür, "bu yol denendi, sonuç vermedi" notu düşülür
ve düşünme sürer. Aynı yerde ikinci kez olursa bugünkü davranış son çaredir.

**Aşama 4: Sonraki turlar.** Inkling şablonu geçmişteki `reasoning_content`'i aynen geri yazıyor. İstemci ham düşünmeyi
geri yollarsa bağlam yeniden dolar ve önek önbelleği kaçar. Sunucu, yolladığı ham düşünmeyi notlarına eşleyip geçmişi
notlarla yazmalı. Ayrıca bugün bağlam sınırı üretilen toplam token'dan hesaplanıyor; KV'deki satır sayısına bağlanmalı.

**Aşama 5: İnce ayar (hazır model yetmezse).** Memento'nun verisi (228 557 iz; matematik, bilim, 43 739 kod) ve kodu
MIT [D]; hazır ağırlık bulamadık. Inkling 2 Mini'nin üçüncü tarafça eğitilebildiğini Swift-Inkling-2-Mini gösteriyor
(Apache 2.0) [U]. Memento 32 B200 kullanmış [U]; bizim için gereken donanım ve maliyet hesaplanmadı.

**Geçiş koşulu.** Bir yol, tam düşünmeyle yan yana doğruluğu ölçüm gürültüsü içinde kalıyor ve tepe bağlamı düşürüyorsa
varsayılan olur. Geçemezse sonuç `NEGATIVE_RESULTS.md`'ye yazılır.

### 43.5 Elenenler

Bunlar düşünmeyi kısaltır; hedef bu değil. Yalnız son çare olarak not edildi.
- **Sert bütçe** (s1, 2501.19393; `--reasoning-budget`): s1'de zorla kapatma, modelin sonsuz döngüdeyken eldeki en iyi
  tahminle bitirmesini sağlıyor [D].
- **Erken çıkış** (DEER, 2504.15895): ara cevaba güven 0,95'i geçince düşünme biter; uzunluk −%19,1 … −%80,1 [D].
- **Tereddüt kelimelerine ceza** (2606.00206): quantize modellerde uzunluk −%12 … −%23 [D]. Yan bilgi olarak önemli:
  düşük bit düşünmeyi uzatıp bozuyor (AWQ 3-bit, 1,5B: 5,2K → 23,4K token, MATH-500 %85,6 → %47,0) [D]. Bizim
  IQ2/Q2 dosyalarımızda aynı etki olabilir, ölçülmedi.
- **"Fazla düşünme" istemi:** TACT'ta (2605.05980) hatırlatma istemi fayda vermedi [U].

**Yan bulgu [U].** `--reasoning-budget` Inkling'de yalnız `<|end_message|>` ekliyor. Model bundan sonra yeni bir
`<|content_thinking|>` açabilir ve bayrak bir kez kullanıldığı için sayım durur. Koddan okundu, denenmedi.

### 43.6 Kaynaklar

- Memento: https://arxiv.org/abs/2604.09852 , https://github.com/microsoft/memento ,
  https://huggingface.co/datasets/microsoft/OpenMementos
- Accordion-Thinking: https://arxiv.org/abs/2602.03249 · InftyThink+: https://arxiv.org/abs/2602.06960
- Delethink (The Markovian Thinker): https://arxiv.org/abs/2510.06557 · TIM: https://arxiv.org/abs/2507.16784
- LightThinker++: https://arxiv.org/abs/2604.03679 · R-KV: https://arxiv.org/abs/2505.24133
- NoGo: https://arxiv.org/abs/2612.10089 · Circular Reasoning: https://arxiv.org/abs/2601.05693
- VISTA: https://arxiv.org/abs/2606.30005 · CTXAgent: https://arxiv.org/abs/2610.34425
- Context-Folding: https://arxiv.org/abs/2510.11967 · ReSum: https://arxiv.org/abs/2509.13313 ·
  MemAgent: https://arxiv.org/abs/2507.02259
- SkipKV: https://arxiv.org/abs/2512.07993 · ThinKV: https://arxiv.org/abs/2510.01290 ·
  TAM: https://arxiv.org/abs/2608.12331 · RoCoKV: https://arxiv.org/abs/2611.25433 ·
  KVzip: https://arxiv.org/abs/2505.23416
- To Backtrack or Not to Backtrack: https://arxiv.org/abs/2504.07052 · OS-Pruner: https://arxiv.org/abs/2607.11089
- Eski düşünmeyi unutmak: https://arxiv.org/abs/2609.29875 · Araç çağrısı ve düşünme geçmişi:
  https://arxiv.org/abs/2606.00135 (yalnız arama özetinden)
- s1: https://arxiv.org/abs/2501.19393 · DEER: https://arxiv.org/abs/2504.15895 · Quantize modellerde uzun düşünme:
  https://arxiv.org/abs/2606.00206 · TACT: https://arxiv.org/abs/2605.05980
- Inkling 2 Mini kartı (uzun düşünme döngüsü uyarısı): https://huggingface.co/thinkingmachines/Inkling-2-Mini ·
  Swift: https://huggingface.co/ukisai/Swift-Inkling-2-Mini

### 43.7 Ölçüm sonuçları (2026-12-22/23)

Ham tablolar ve koşu koşulları: [reasoning_context_log.md](reasoning_context_log.md). Model Inkling 2 Mini `Q2_K_XL`,
RX 6700 XT, aksi yazılmadıkça sıcaklık 1. **Görev başına çoğunlukla tek koşu var**: tek görevlik farklar kanıt değil,
sonraki ölçümün nereye bakacağını gösterir [D].

**Karar.** Henüz çözülmedi, **sunucuya eklenmedi.** Not alıp hamı silmek 40 sonuçluk iki görevde Hat A koşulunu geçti,
ama bağlamı gerçekten dolduran 100 sonuçluk görevde doğruluğu çökertti: `full` 99/100, not alan 13/100. Sebep bulundu: not
değerleri kusursuz taşıyor, model katlamadan sonra **kuralı yanlış uyguluyor** (aşağıda).

| Görev türü | En iyi yol | `full`'a göre |
|---|---|---|
| Çok sonuç biriktiren iş (registers-41, 43) | `scaffold-method`, `keep-kv` | 40/40 ikisinde; istem dışı tepe 2,7–3,0 kat küçük, süre %10–31 kısa: **geçti** |
| Bağlamı dolduran iş (`long-71`, 100 sonuç) | `full` | not alan 13/100, `full` 99/100; tepe 2,8 kat küçük: **kaldı** |
| Uzun listede istisna arama (audit-41, 42) | `full` | not alan 18/18 ama 1,6–1,7 kat yavaş, tepe 0–1,8 kat küçük: **kaldı** |
| Gerçek dosyada tek hata (4 dosya) | `close:3000` | `full` 0/4 ve hepsi sınırda; not alan ve zorla kapatan aynı 2 hatayı buldu, kapatan ~60 s, not alan 106–224 s |
| Kod yazma, HumanEval+ (76 soru) | `full` | 72/76 doğru; yalnız 2 soru 6144 token'ı geçiyor, not almaya nadiren gerek var |

**Bulgular.**
- *Not biçimi içeriği kadar önemli.* Aynı 97 değer çıplak listeyle 23, önünde "bunlar bulunmuş sonuçlar" satırı varken 64
  kez kullanıldı; ilgisiz satırla 8. `scaffold`'un satır satır listesi 97/97.
- *Not yalnız sonucu değil kuralı da taşımalı.* Kuralı ve çözülmüş bir örneği olmayan `scaffold` hatırlamada 97/97, tam
  koşuda 0/40: model her şeyi baştan kontrol edip sınırda kaldı.
- *Asıl engel: katlamadan sonraki yeni iş bozuluyor.* `long-71`'de ilk katlamadan önceki 45 sonucun 41'i, sonraki 44'ün 16'sı
  doğru. 35 yanlışın 35'i de tek bir yanlış okumayla açıklanıyor: "çiftse yarıla, tekse K ekle"de K'yi çiftte de eklemek.
  Kural notta doğru yazıyor, ama örnek yalnız tek dalı gösteriyor. Ham düşünme, sonuçlardan başka **nasıl yapıldığının
  örneklerini** de taşıyor; not bunu yeterince taşımıyor.
- *Uzunluk çoğu zaman zorluktan değil.* `close:3000` sonucu ve HumanEval/46 (dalların ikisi ~1000 token'da doğru, `full`
  8816) modelin cevabı bildiği hâlde yeniden kontrol ettiğini gösteriyor. `gnss.py`'de kapatma işe yaramadı: model
  düşünmeye cevapta devam etti. Zorla kapatma kullanıcının istediği yol değil; burada denetim koludur ve not almanın
  hata avındaki kazancının ne kadarının "dur ve toparla"dan geldiği ayrılmadı.
- *Döngüyü nota çevirmek işe yaradı.* `full`'un tekrar döngüsüne girdiği iki soruda, döngü yerinde not alıp ham kısmı
  silen iki kol da ikisini doğru çözdü (28–65 s). Bu, Aşama 3'ün ilk kanıtı; iki soru, tek koşu.
- *Kayan pencereyi temizlemek* (`splice`) hatırlamada zararsız, tam koşuda birkaç kez daha kötü (registers-41: 35'e karşı 21).

**A / B / C hatları ve E1–E6.**

| Deney | Sonuç | Karar |
|---|---|---|
| A0, E5: bilgi KV'nin neresinde | hiçbir tam dikkat yuvası tek başına taşımıyor; ağırlıklı 256 küme 5/47 (hedef %85) | **kaldı** |
| E1: uyku notu, ikinci model | `scaffold-method` 97/97; Qwen3.5-4B yazınca `keep-kv` %95 (hedef 93), `splice` %88 | `keep-kv` geçti, ikinci modelde `splice` kaldı |
| A1, E2: tam koşu | üstteki tablo | registers geçti, audit kaldı |
| A2: durum farkı, çok katlama | 4 katlamada `table` 40/40, not 261 token'da sabit; tam koşuda registers-41 bitmedi. **7 katlamalı `long-71`'de 0/100**, `full` 99/100 | **kaldı** |
| B1: 3×4K + birleştirici | beş görevin üçü, `full` birini çözdü; hiçbir dalın bulmadığını bulmadı, HumanEval/46'da üç doğruyu kaybetti | elendi |
| B2: önce kısa, gerekirse uzun | HumanEval+ ilk 40 soru: 38/40, hep yüksek 37/40; token %46, süre %47 az (iki ölçümden hesaplandı) | umut verici; yalnız kolay sorularda görüldü |
| E4: ortada birleştirme | B1 ile aynı üç görev, 193–266 s | **kaldı** (+5 puan yok) |
| C1, E6a: arşivden geri çağırma | tek görevde 11/12 yerine 2/12, tepe yalnız 416 satır az | elendi |
| C2, E6b: `[REF]` ile tanım getirme | 15 yanlışın 10'u, tanımsız 0; 1280 ek token, 16 tanımın hepsi geldi | düzenek çalışıyor; <1K şartı aşıldı, tanımları baştan vermekle kıyas yok |
| E3: düşük bitli model | IQ2, `Q2_K_XL` ile aynı 2 görevi çözüyor, aynı 3'ünde bitmiyor; `close:6000` 4/5, uyku `keep-kv` 3/5, `splice` 1/5 (+ bir yarım: 22/40) | kayıp görünmediği için koşul hesaplanamaz; Q8/Q6 üst sınırı yok |
| Otomatik yöntem seçimi | görülmemiş 4 görevin 3'ünde doğru tür (audit-61'i registers sandı) | çalışıyor, audit ile registers karışabiliyor |
| AIME 2024, ilk 5 soru | `full` 3/5, `scaffold-method` 3/5 (aynı sorular); tepe 16151'e karşı 7002, süre 740'a karşı 936 s | doğruluk eşit, bağlam küçük, %26 yavaş; 5 soru az |

**22 fikrin sonucu.** Inkling 2 Mini `Q2_K_XL`, tek GPU. "Hatırlama": katlamadan hemen sonra 97 registers sonucundan
tutulan (`keep-kv`, sıcaklık 0) ya da 32 audit bulgusundan tutulan. "Tam koşu": model kendisi bitirene kadar.

| Fikir | Ölçülen | Karar |
|---|---|---|
| 1.1 iskeletli not | hatırlama 97/97, audit 32/32; düz hâliyle tam koşuda bitmiyor (0/40), **kural ve çözülmüş örnek alanlarıyla** (`scaffold-method`) 40 sonuçta 40/40, 100 sonuçta 13/100 | **en iyi not biçimi, ama yetmiyor** |
| 1.2 KL kapısı | kusursuz uyku notu 0,57'ye çıkıyor, kötü not 0,08–0,24 | elendi: ayırt etmiyor |
| 1.3 çapa cümleleri | notsuz, kendi KV'siyle 47 sonuçtan 0 (150 token) ve 2 (540 token); rastgele cümle 6 | elendi |
| 1.4 yeni kelime tetikleyicisi, 8 yuva ablasyonu | tetikleyici takılanı bitenden ayırmıyor; hiçbir yuva grubu bilgiyi tek başına taşımıyor | elendi / cevaplandı |
| 2.1 KV kümeleme | ağırlıklı 256 küme 47 sonuçtan 5 (hedef %85) | elendi |
| 2.2 sünger token | 2/97 (sıcaklık 1) | elendi |
| 2.3 MoE uzman radarı | yönlendirici okuması araçta yok | **ölçülmedi** |
| 2.4 ikinci model yazsın | 102 sonuçtan keep-kv 97, splice 90, recompute 19 | umut verici; CPU'da paralel hızı ölçülmedi |
| 2.5 çıkmaza negatif logit | denenecek kadar doğal döngü çıkmadı | **ölçülmedi** |
| 2.6 tek hipotezi çürüt | hatırlama 39/97, audit 1/32 | elendi |
| 3.1 sürpriz sismografı | 1.3 ile aynı seçici | elendi |
| 3.2 uyku notu | hatırlama 97/97 (248 token); tam koşuda dengesiz: 35/40, `splice` ile 21/40 | hata avında tutuldu (`sleep-hunt`) |
| 3.3 3×80 oylama | kayıplar atlama türünde, oylama daha çok siler | elendi (akıl yürütmeyle, koşulmadı) |
| 3.4 sorguya çek | 0/97, audit 0/32 | elendi |
| 3.5 gelecekten mektup, 4.5 etiketleme, 4.6 sönüm | 67 sonuçtan yalnız 5'i sonradan anılıyor; anılmayanı atmak gerekeni atar | geri çağırmasız elendi |
| 3.6 durum farkı (`table`) | dört katlamada 40/40, not 261 token'da sabit; tam koşuda registers-41 0/40, `long-71` 0/100 | tam koşuda kaldı |
| 4.1 4 yuva | hatırlama 92/97, audit 14/32 | hata avında kapılı hâli (`pbwm`) 2 dosyada 0/2, ikisi de sınırda; elendi |
| 4.2 yalnız sürpriz | hatırlama 88/97, audit 18/32 ve 12 yanlış alarm | elendi; `sleep-hunt` aynı fikri daha iyi yapıyor |
| 4.3 geriye oynatma | hatırlama 6/97, audit 9/32 | elendi |
| 4.4 tonik sıfırlama | `full`'un döngüye girdiği iki soruda (HumanEval/31, 40) `full` 0/2, döngüde not alıp temizleme (`splice`) 2/2, tonik 2/2 | **döngüde not almak işe yaradı**; sıcaklık artışı doğrulukta ek kazanç vermedi |

**Ölçülmeyenler:** 2.3 (uzman radarı), 2.5 (negatif logit), dalların paralel koşma süresi, ikinci
modelin CPU'da hızı, Q8/Q6 üst sınırı, gerçek projede `[REF]`, AIME'nin 10 sorusu, HumanEval+'ın 88 sorusu, `flight.py`'nin çoğu kolu, `package` görevi.

**Güncelleme, 2026-12-24 gecesi (log 9.1–9.5): dört deneyin hiçbiri sunucu koşulunu geçmedi, iki aday çıktı** [D].
- Dal kapsayan örnek **kaldı**: `long-71`, 5 tohum ortalaması 27/100 (tek örnekli not 13,6; `full` 68,6). "Sebep eksik örnek" hipotezi çürüdü:
  çift dalı notta doğru gösterilirken de model yarıya bölüp ayrıca K ekliyor; `full` da bir tohumda aynı hatayı yapıyor.
- İmleçli not (hatalı dosya 2/4, audit 1/3) ve AIME'de olay güdümlü katlama (11/15, `full` 11/15, süre +%17) **kaldı**.
- **Aday, modelden bağımsız:** güven eşiğiyle kapatma, yalnız tek cevaplı soruda (AIME 14/15'e karşı 11/15, tek tohum). Liste cevabında güven yanıltıyor.
- **Aday, yalnız döngülü model:** LoopCD `logits:0.5`, hatalı dosyalarda 8/12'ye karşı 1/12; sıcaklığı 0,6'ya düşürmek 0/12. Token/s %31 düşük.
- Hata avında doğru cevap çoğu kez 3000–9000 token'da hazır, model yazmıyor: sıradaki iş, uzunluğa değil işin bitmesine bakan durma kuralları.

**Güncelleme, 2026-12-25 gecesi (log 10): durma kuralları ölçüldü, sunucuya hâlâ bir şey girmedi** [D; hepsi Inkling 2 Mini].
- **Birleşik kol** (kısa not + KV yerinde + kısa cevap yoklaması): AIME 2024'ün 30 sorusunda 25'e karşı 21, token −%34, bağlamın tepesi yarı; tek tohum, p = 0,125.
- **Kısa cevap yoklaması** (`probe`): modelden yalnız sonuç istenir, iki kez aynı ve emin ise düşünme kapanır. Hata avında görülen 12 koşuda 1 → 10, görülmeyen
  12 koşuda 3 → 11 doğru. Ama temiz dosyada satır uyduruyor (0,9 eşiğinde 3/8) ve matematikte güven "yazdım" demek: düşünmedeki cevap gizlice
  değiştirilince 10'da 10'unda yeni sayıyı 1,00 güvenle söyledi.
- **Taze göz:** oturan satır ayrı, küçük bir bağlamda yeniden sorulur; bakış kendiliğinden biter ve "evet" derse kabul. Ayrılmış 18 satırda 10 hatanın 9'u kabul,
  8 yanlış adayın 0'ı. Qwen3.5-4B'de (800 token) ayırmadı.
- **Önce tahmin, sonra bakış:** uzun düşünme yok, düşünmeden en olası üç satıra taze göz. 18 hatada 12 doğru, 0 yanlış; 8 temiz dosyada 8 "yok". Bağlam hiç dolmuyor.
- **Eşikli LoopCD** (yalnız döngülü model; emin token'da ikinci geçiş yok): görülen hata avında 8/12'ye karşı 1/12, eşiksizle aynı; model düşünmeyi kendisi bitiriyor. 54 token/s (eşiksiz ~45, kapalı ~59–65).
- **"Bitti" diyen not** (`sleep-done`): altı audit'in beşi 18/18, biri 13/18; bağlamın tepesi 4,0–4,8 bin.
- **Desen:** bu model "buldum" deyince durabiliyor, "yok" deyince duramıyor. Bitirememek bir cevap olarak okunabilir.
- Elenenler: "bitirdim mi?" sorusu, itiraz ettirme, bitirme olasılığını izleme, P(NONE).

**Sıradaki iş (12-23'teki liste; güncel sıra log 9.5).** (1) Katlamadan sonraki yeni işi korumak: notun örneği her dalı göstersin; olmazsa son birkaç çözülmüş parça
ham kalsın. `long` görevinde, en az 5 tohum; tek tohumla karar verilmez. (2) Audit ve hata avı için temiz kayıtları
listelemeyen ama nerede kaldığını tutan not. (3) Not almanın kazancını "dur ve toparla"dan ayıran kol. (4) B2'yi zor
sorularda ölçmek. (5) Döngüde not almayı daha çok döngülü soruda ölçmek: uzun görevden bağımsız, sunucuya en yakın aday. (1) geçmeden `native/server/chat_api.cpp`'ye dokunulmaz.
