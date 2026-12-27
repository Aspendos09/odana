# `LoopCD` (`arXiv:2610.02185`): Inkling 2 Mini ve `odana` Tasarım Notu

> Kaynak: *Decoding Looped Transformers Better for (Almost) Free* (`arXiv:2610.02185`, Apple, tam metin incelendi) · Saha doğrulaması: `r/LocalLLaMA` (`1y8afab`, `1y593ze`)
> Tarih: 2026-12-23 · Hedef dosya (ileride): `core/models/inkling2.cpp`, `native/server/main.cpp`

---

## 1. Neden `odana` İçin Yüksek Öncelikli?

- **Sıfır eğitim, sıfır ek ağırlık:** Yalnızca Inkling 2 Mini'nin zaten her token'da çalıştırdığı 3 döngü geçişinin (`pass 0`, `pass 1`, `pass 2`) ara ve son durumlarını karşılaştırır.
- **Yayımlanmış ve sahada doğrulanmış sayısal deliller:**
  - Makale (`arXiv:2610.02185`, Tablo 1): **AIME 2025 `pass@1` %49,58 → %56,88 (+7,30 puan)**, **OlympiadBench %64,05 → %67,29**, **HumanEval (Huginn) %23,17 → %28,66** (`LoopCD-Hidden` ile **%31,71**).
  - Saha testi (Inkling 2 Mini, 9 gerçek C++/CUDA hatası × 3 koşu = 27 koşu, `r/LocalLLaMA`): `LoopCD` olmadan **8/27** koşu 32K döngüde öldü, **12/27** yama yazmadı; `LoopCD` ile döngüler **sıfırlandı**, **24/27** yama üretti, ajan skoru **0,22 → 0,38 (+0,16)** oldu.

---

## 2. Makalenin Kesin Denklemleri (Bölüm 3.1 & 3.2)

Döngülü çekirdeğin 1. geçiş çıktısı $h_1$, son ($R$. geçiş, Inkling'de $R=3$) çıktısı $h_R$ olsun:

### Seçenek A — `LoopCD-Hidden` (Sabit $\omega$, 0 ek epilogue geçişi)
$$h' = h_R + \omega \,(h_R - h_1), \qquad \omega \ge 0$$
$$z' = \text{lm\_head}\bigl(\text{coda}(h')\bigr)$$
- Epilogue katmanları (Inkling'de 18–23) ve `lm_head` **yalnız 1 kez** çalışır → **%0 ek decode maliyeti**.
- *Inkling'e özel dikkat:* Epilogue katmanları (18–23) kendi KV önbelleklerine (5 kayan + 1 global katman 23) ve kısa konvolüsyon durumlarına sahip. $h'$ üzerinden epilogue koşmak, katman 18–23'ün KV ve conv durumlarını hafifçe değiştirir — etkisinin `full` ve `LoopCD-Logits` ile kıyaslanması şart.

### Seçenek B — `LoopCD-Logits` (Uyarlanabilir $\omega$, KV'ye sıfır dokunuş)
$$z_1 = \text{lm\_head}\bigl(\text{coda}(h_1)\bigr), \qquad z_R = \text{lm\_head}\bigl(\text{coda}(h_R)\bigr)$$
$$\omega = \omega_{\max}\,\bigl[1 - (p_{R,(1)} - p_{R,(2)})\bigr], \qquad p_R = \operatorname{softmax}(z_R)$$
$$z' = z_R + \omega\,(z_R - z_1)$$
- $p_{R,(1)}$ ve $p_{R,(2)}$, temel dağılımdaki en büyük iki olasılıktır. Model eminken ($p_{R,(1)} - p_{R,(2)} \to 1$) $\omega \to 0$ olur ve temel tahmine dokunulmaz; yalnız ilk 2 aday birbirine yakınken ($\omega \to \omega_{\max}$, sahada varsayılan **`0,5`**) son geçişin yönü güçlendirilir.

---

## 3. `odana` (`core/models/inkling2.cpp`) İçin Hızlı Uygulama Optimizasyonu

`capy-flash` ve `oMLX` her token'da $z_1$'i hesapladığı için decode hızında %16–30 kayıp yaşıyor. `odana`'da bunu **~%3–4 maliyete** indirebiliriz:

1. **`Layers()` içinde (`core/models/inkling2.cpp:532-553`):**
   - `pass == 0` bitiminde (yalnız decode adımında, `n == 1`) `x_` tensörünün 1 satırını (`dim` float, ~10 KB) `h1_` tamponuna kopyala (ve `stack_`'ın `pass == 0` sonu bloklarını koru).
2. **`Head()` sonrasında (`z_R` hazır):**
   - Host'ta zaten okunan `logits_host_` üzerinden $m = p_{R,(1)} - p_{R,(2)}$ marjını hesapla.
   - **Seyrek tetikleme kapısı:** Eğer $m > 0,90$ ise (decode token'larının ~%80–85'i) $\omega < 0,05$ olacağından **`h1_` epilogue geçişini hiç çalıştırma** (0 ek maliyet).
   - Yalnız kararsız token'larda ($m \le 0,90$): katman 18–23'ü **salt-okunur** (KV/conv durumlarını güncellemeden, ya da `SaveState` + `RestoreState` ile epilogue'u geri sararak) `h1_` üzerinde koşturup $z_1$ üret ve $z' = z_R + \omega(z_R - z_1)$ uygula.
   - **Prefill (`n > 1`) sırasında tamamen kapalı** → prefill hız kaybı **%0**.

---

## 4. Test Planı (Sunucuya Almadan Önce)

- **Kollar:** `baseline` (`omega = 0`) · `loopcd-hidden` (`omega = 0.25, 0.5`) · `loopcd-logits-adaptive` (`omega_max = 0.5`, marj kapısı `m <= 0.90`).
- **Görevler (tüm veri setleri yerel olarak hazır):**
  1. **Döngü testi:** HumanEval+ 31 & 40 + `sensor_health.py`, `rtl_margin.py`, `gnss.py`, `flight.py`.
  2. **Evrensel doğruluk testi:** AIME 2024 (`aime24.jsonl`, 30 soru, `avg@4`) + MATH-500 Level 5 (ilk 50 soru).
  3. **Yan etki denetimi:** Normal sohbet / düz metin perplexity'sinde bozulma (makale ve saha testi normal sohbette kapalı tutulmasını öneriyor → yalnız `reasoning_effort > none` veya `--loopcd` bayrağıyla açık).
- **Geçiş koşulu:** AIME 2024 veya hata avında doğruluğu artırıyor, döngü oranını düşürüyor ve uçtan uca duvar saatini bozmuyorsa `odana` sunucusuna `--loopcd adaptive` bayrağı olarak eklenir.
