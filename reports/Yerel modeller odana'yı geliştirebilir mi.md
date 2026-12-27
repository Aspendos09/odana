# Yerel modeller odana'yı geliştirebilir mi?

Tarih: 2026-12-20. Beş ucuz ajan (Haiku) araştırdı; ana oturum önemli iddiaları kodda ve kaynakta kontrol etti.
İşaretler: **[K]** kodda / depoda doğrulandı, **[Ö]** bizim eski ölçümümüz, **[S]** dış kaynak (arama özetinden, makalenin
tamamı okunmadı), **[A]** yalnız ajan raporu, ayrıca kontrol edilmedi, **[T]** tahmin. Bu çalışmada model çalıştırılmadı.

## Sonuç

En büyük eksik model değil: yerel modelin odana'da **kod yazıp testten geçirdiğini ölçen bir düzenek ve onu buna zorlayan
bir döngü yok**. Önce bunlar kurulmalı; model, örnekleme ve KV kararları sonra aynı görevlerde ölçülerek verilmeli.
Kodlamaya özel modele geçiş ve ince ayar bugün için kanıtlı bir kazanç değil.

## Yeterli olduklarımız

| Konu | Dayanak |
|---|---|
| Hız | Inkling 73,5K derinlikte 50,7 t/s; Qwen4-35B-A3B 64K bağlamda 73–79 t/s [Ö] |
| Sohbet önbelleği | RAM + disk; ev senaryosu 72,0 → 27,8 s [Ö] |
| Temel kod yazma | Inkling UD-IQ2_XXS HumanEval+ 82,3 (kısa Python görevleri; ajan işi değil) [Ö] |
| Test kültürü | Küçük modelli CPU / Lavapipe testleri var; gerçek model ve GPU gerekmeden doğrulama yapılabiliyor [K] |
| Koruma | Tekrar döngüsü algılama, düşünme bütçesi, araç çıktısı maskeleme var [K] |

## Eksiklerimiz (öncelik sırasıyla)

1. **Uygulama ölçümü yok.** Kayıtlı ajan koşuları hata bulma üzerine ve çoğu tek kez yapılmış [Ö].
2. **Uygulama döngüsü yok.** `ocak/agent_review.sh` yalnız inceleme yapıyor. Kurallar `opencode_AGENTS.md` içinde metin;
   57 dosyalık koşuda sıralı çalışma ve not tutma kurallarına uyulmadı (`docs/PENDING_CHECKS.md`) [Ö]. Sınır ve test
   kapısını istem değil betik uygulamalı.
3. **Repo küçük bağlama göre değil.** "Start here" listesi yaklaşık 95K token; yalnız `ARCHITECTURE.md` 277 KB, ~79K
   token (karakter / 3,5 ile kaba hesap) [K]. `AGENTS.md`, `compile_commands.json` ve tek komutluk kontrol yok [K].
   `CreatePipelines` ~534, `ChatApi::Generate` ~335 satır [A].
4. **Sunucu ve profil riskleri.**
   - Bozuk araç çağrısı hata dönmeden düz metne çevriliyor (`native/server/tool_parser.h`) [K].
   - `tool_choice` sunucu kodunda hiç okunmuyor [K].
   - Inkling profili `--repeat-penalty 1.05` kullanıyor; ceza ayraçlar dahil son 256 token'a uygulanıyor [K]. Kod
     üretimine zararlı olabileceğini söyleyen çalışmalar var [A]; bizde ölçülmedi.
   - Inkling Q8 KV kendi kapımızı geçmedi (en çok KL 0,0244, sınır 0,01). Üretimdeki `--kv-turbo` `quality.md`'de
     yok; kaydı needle testi ve hız [K]. 50K'lık gerçek ajan geçmişiyle KL ölçümü hâlâ açık.
   - Maskeleme, bağlam %70'i geçince son 4 dışındaki uzun araç çıktılarını siliyor [K]. Ajan düzenleyeceği dosyanın
     metnini kaybedebilir [T].
5. **Model seçimi ölçülmemiş.** Ajanın varsayılanı `inkling-2-mini-unbound` (üçüncü taraf, sansürsüz, IQ2_M) [K];
   HumanEval+ sonuçlarımız normal Inkling'e ait. Qwen4-35B-A3B llama-swap profillerinde yok [K].

## Model değiştirmek

- Adayların SWE-bench puanları üretici beyanı. C++, sistem ya da GPU kodu için bağımsız ajan sonucu bulunamadı [A].
- İlk denenecekler taşıma istemeyenler: normal Inkling, unbound Inkling, Qwen4-35B-A3B. Sonra Qwen3.6-35B-A3B.
- 2 bit için doğrudan kanıt yok. 4 bitte kodlama ajanlarında anlamlı doğruluk kaybı görülmemiş, ama davranış değişmiş
  (https://arxiv.org/pdf/2611.02368) [S].

## Harness değiştirmek

İki açık model, üç harness, 50 görev: çözülen görev başına token 40 kata kadar, başarı oranı yalnız 0–8 puan değişmiş
(https://arxiv.org/pdf/2607.22585) [S]. Yani OpenCode'dan başka hazır ajana geçmek öncelik değil; eksik olan döngü.

## İnce ayar

- Repoya özel eğitimin kanıtı var: SERA (32B) Django'da ~8 bin örnekle öğretmen modele yetişmiş, ~1.300 dolar
  (https://arxiv.org/abs/2601.20789) [S]. Büyük bir Python reposu; küçük C++ / GLSL reposuna taşınacağı bilinmiyor [T].
- Claude veya GPT oturum kayıtlarıyla eğitim lisans açısından temiz sayılmamalı; önce şartlar okunmalı [A].
- Karar: sonra, yalnız ölçüm harness ve profil düzeltmelerinin kapatamadığı bir açık gösterirse.

## Önerilen sıra

1. **Görev seti.** Commit öncesi hâl + commit'in testi: önce kırmızı, sonra yeşil olmalı. Aday commit'ler: `65172b1`,
   `5ecfaf6`, `8c7e30a` (sunucu, örnekleyici); `8f866af` (model); `669b232`, `31185f9`, `0850f54` (shader). Pilot 10–12
   görev, her biri 3 tekrar. `1654c06` uygun değil: yalnız test dosyası değişiyor [K].
2. **`implement_task.sh`.** Temiz worktree, görev başına taze oturum, izinli dosya listesi, kilitli test dosyaları, en
   çok 3 deneme, başarısızlıkta kısa hata çıktısı, sonda yalnız diff'i gören inceleme. Başlangıç sınırı 3 dosya /
   150 satır [T].
3. **Repo hazırlığı.** Kısa `AGENTS.md` (WSL komutları + dosya haritası), `tools/check.sh`, `ARCHITECTURE.md` için
   bölüm bölüm okunabilen dizin.
4. **Tek değişkenli karşılaştırmalar.** Üç model; ceza 1,05 / 1,0; `--kv-turbo` / `--kv-q8`; maskeleme açık / kapalı.
5. **Sunucu düzeltmeleri.** Bozuk çağrıda onarım ya da açık hata; `tool_choice`; gerekirse araç çağrısına gramer.

Pilot yalnız büyük farkları gösterir: 10 görevde 5 başarı için %95 aralık yaklaşık %24–76 (Wilson).

## İş bölümü

Yakın hedef: güçlü model planı ve testi yazar, yerel model küçük ve testle sınırlı değişikliği uygular, güçlü model diff'i
inceler. Mimari kararlar ve shader hız işi yerel modele ancak ölçüm bunu gösterirse verilir [T].
