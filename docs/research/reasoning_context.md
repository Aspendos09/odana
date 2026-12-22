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
sınır konmaz. Ölçülen: doğruluk, tepe bağlam, toplam token, süre, silinen bir şeyi yeniden türetme oranı. Örnekleme
rastgele olduğu için her görev birden çok tohumla koşulur. B, sunucuya girmeden önce burada dikkat maskesiyle sınanabilir.

**Aşama 1: Not alma.**
- *Ne zaman:* yalnız modele bırakılmaz. Çalışılan parça belli bir boyutu geçince ilk paragraf sonunda, ya da döngü
  uyarısında. Boyut `Tuning` verisidir; ilk denemeler 4K, 8K, 16K (Delethink 16K'yı güvenli, 8K'yı zayıf buldu).
- *Nasıl:* düşünmenin içine birinci ağızdan bir geçiş cümlesi eklenir, model notu ham blok hâlâ görünürken yazar.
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
- Eski düşünmeyi unutmak: https://arxiv.org/abs/2609.29875 · Araç çağrısı ve düşünme geçmişi:
  https://arxiv.org/abs/2606.00135 (yalnız arama özetinden)
- s1: https://arxiv.org/abs/2501.19393 · DEER: https://arxiv.org/abs/2504.15895 · Quantize modellerde uzun düşünme:
  https://arxiv.org/abs/2606.00206 · TACT: https://arxiv.org/abs/2605.05980
- Inkling 2 Mini kartı (uzun düşünme döngüsü uyarısı): https://huggingface.co/thinkingmachines/Inkling-2-Mini ·
  Swift: https://huggingface.co/ukisai/Swift-Inkling-2-Mini
