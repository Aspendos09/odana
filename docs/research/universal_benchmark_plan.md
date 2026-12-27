# Evrensel Kıyaslama Planı (\$0 / %100 Yerel)

> İlgili belgeler: [reasoning_context_experiments.md](reasoning_context_experiments.md) · [literature_gap_analysis.md](literature_gap_analysis.md)
> Tarih: 2026-12-23
>
> **Amaç:** Ev yapımı sentetik testleri (`registers`, `audit`, `chain`) 0. Katman (hızlı birim/teşhis testi) konumuna çekip, tüm gerçek performans iddialarını ve kararları **\$0 maliyetli, %100 yerel, deterministik doğrulayıcılı evrensel kıyaslamalara** taşımak.

---

## 1. Üç Katmanlı Evrensel Kıyaslama Mimarisi

| Katman | Kıyaslama | Boyut | Veri kaynağı (\$0) | Yerel doğrulayıcı (\$0) | Tek GPU süresi (tahmini) |
|---|---|---:|---|---|---|
| **Katman 0** *(Teşhis)* | `registers`, `audit`, `chain` | Küçük | Yerel üretim (`tasks.py`) | Regex | ~2–5 dk (eleme filtresi) |
| **Katman 1A** *(Matematik)* | **AIME 2024 + AIME 2025** | 60 soru | `HuggingFaceH4/aime_2024`, `math-ai/aime25` | Kesin tam sayı (`000–999`) | `avg@4`: 1 gece (~2–4 saat) |
| **Katman 1B** *(Matematik)* | **MATH-500 (Level 5)** | ~134 soru | `HuggingFaceH4/MATH-500` | `\boxed{...}` + `sympy` / normalize eşleme | 50 soruluk dilim: ~1 saat |
| **Katman 1C** *(Kod)* | **HumanEval+ (`evalplus`)** + **LiveCodeBench Hard** | 164 + ~50 soru | `evalplus` / `livecodebench/code_generation_lite` | İzole Python alt-süreç test (`pass@1`) | ~1–2 saat |
| **Katman 1D** *(Bilim)* | **GPQA-Diamond** *(veya onaysız: **MMLU-Pro STEM**)* | 198 soru | `Idavidrein/gpqa` / `TIGER-Lab/MMLU-Pro` | Kesin seçenek harfi (`A/B/C/D/...`) | 50 soruluk dilim: ~1 saat, tam: ~3–4 saat |
| **Katman 2** *(Çok Dosyalı Ajan)* | **SWE-bench Verified (mini dilim)** | 10–20 soru | `princeton-nlp/SWE-bench_Verified` | Yerel Docker + `pytest` (2–3 hafif Python reposu) | 1 gece |

---

## 2. Tek Yerel GPU İçin 3 Kapılı Huni

1. **Kapı 1 — Hızlı Eleme (~15–30 dk):**
   - `registers` + **AIME 2024 ilk 15 soru** + **HumanEval+ 27 kesilen soru**.
   - Bu kapıyı geçemeyen yöntem gece koşusuna girmez.
2. **Kapı 2 — Evrensel Doğrulama (1 gece, ~3–4 saat):**
   - **AIME 2024 + 2025 (60 soru, `avg@4`)** + **LiveCodeBench Hard (40 soru)** + **GPQA-Diamond / MMLU-Pro STEM (50+ soru)**.
   - **Çoklu model şartı:** Her kazanan yöntem en az **2 farklı model ailesinde** (Inkling 2 Mini + Qwen3.5) doğrulanır.
3. **Kapı 3 — Değiştirilmemiş Dış Harness Mührü (~2–3 saat):**
   - Yöntem `odana` sunucusuna bayrakla (`--thinking-fold=...`) eklendikten sonra, dışarıdan açık kaynak araçlar doğrudan yerel `http://localhost:PORT/v1` ucuna bağlanır:
     - `evalplus.evaluate --dataset humaneval --base-url http://localhost:PORT/v1`
     - `lm_eval --model local-chat-completions --model_args base_url=http://localhost:PORT/v1/chat/completions ...`

---

## 3. Zorunlu Raporlama Metrikleri

Her evrensel deney tablosu şu 6 sütunu birlikte raporlar (`tools/thinking_notes/benchmarks/metrics.py`):

1. **`avg@k` / `pass@1`** (en az `k=4` tohum; AIME için eşleştirilmiş permütasyon `p`-değeri ve %95 bootstrap güven aralığı)
2. **`Peak KV` (token & MiB)** — `max(katlama_öncesi, katlama_sonrası)`
3. **`Total Tokens`** — ham düşünme + uyku/not + devam + cevap (hiçbir maliyet gizlenmez)
4. **`Wall-Clock` (sn)** — prefill + uyku + KV kopyalama dâhil
5. **`Non-Termination Rate (%)`** — `max` / `context` / `loop` ile biten oranı
6. **Pareto Karşılaştırması** — Doğruluk × Tepe KV ve Doğruluk × Duvar Saati

---

## 4. Kod Yerleşimi (Mevcut Dosyalara Dokunmadan)

- `tools/thinking_notes/benchmarks/judges.py`: AIME, MATH (`\boxed{...}` + opsiyonel `sympy`), MCQ (GPQA / MMLU-Pro) ve izole alt-süreç Python kod doğrulayıcıları.
- `tools/thinking_notes/benchmarks/loader.py`: Yerel JSONL yükleyici + ücretsiz Hugging Face Datasets Server indiricisi (`--fetch`); doğrudan `tools.thinking_notes.tasks.Task` nesneleri döndürür.
- `tools/thinking_notes/benchmarks/metrics.py`: `avg@k`, `Peak KV`, `Non-Termination Rate` ve eşleştirilmiş bootstrap/permütasyon istatistikleri.
- `tests/test_universal_benchmarks.py`: Tüm doğrulayıcı, yükleyici ve istatistik fonksiyonlarının birim testleri.
