# Kalite kaydı: ucuz biçimlerin varsayılan olma kapısı

Bir model için daha ucuz bir biçim (FP16 KV, Q8 KV, `--fast` matematik) ancak burada KL(exact‖ucuz) < 0,01 ölçüldüyse
varsayılan olur (`docs/ARCHITECTURE.md` 16.6, CLAUDE.md "Model-independent optimization"). Politika kodu bu tabloyu
okur; model adına dal yazmaz. Ölçüm aracı ve yöntemi: `scratch/qwen4_kl.py` (cevap boyunca satırlar; EOS sonrası
satırlar sayılmaz), ayrıntı RESEARCH'te.

| Model dosyası | Biçim (exact'e karşı) | Prompt | KL cevap boyunca en çok | Greedy eşleşme | Tarih | Kaynak |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B UD-IQ2_XXS | `--fast`, FP16 KV | ~2,2K token | 0,008 | 12/12 cevap satırı | 2026-12-17 | RESEARCH 36 |
| Qwen4-35B-A3B UD-IQ2_XXS | `--fast`, Q8 KV | ~2,2K token | 0,0033 | 15/17 (EOS sonrası ayrışma) | 2026-12-17 | RESEARCH 36 |
| Qwen4-35B-A3B UD-IQ2_XXS | `--fast`, Q8 KV | ~4,5K token (QSA seçimi) | 0,0035 | 17/17 | 2026-12-17 | RESEARCH 36 |
| Qwen3-1.7B-Q4_K_M | `cpu-fast` (Pi 5), FP16 KV | 21 token | 0,003377 *(max diff 0,9239)* | top-1 OK; 16/16 greedy | 2026-12-19 | RESEARCH 42 |
| Qwen3-1.7B-Q4_K_M | `cpu-fast` (Pi 5), Q8_0 KV | 21 token | 0,001963 *(max diff 1,2970)* | top-1 OK; 2/16 greedy *(nokta sonrası ayrılma)* | 2026-12-19 | RESEARCH 42 |
| Qwen3.5-4B-Q4_K_M | `cpu-fast` (Pi 5), FP16 KV | 20 token | 0,000261 *(max diff 0,4559)* | top-1 OK; 16/16 greedy | 2026-12-19 | RESEARCH 42 |
| Qwen3.5-4B-Q4_K_M | `cpu-fast` (Pi 5), Q8_0 KV | 20 token | 0,000214 *(max diff 0,3552)* | top-1 OK; 16/16 greedy | 2026-12-19 | RESEARCH 42 |
| Qwen3.5-2B-Q4_K_M | `cpu-fast` (Pi 5), FP16 KV | 20 token | 0,000523 *(max diff 0,5258)* | top-1 OK; 16/16 greedy | 2026-12-19 | RESEARCH 42 |
| Qwen3.5-2B-Q4_K_M | `cpu-fast` (Pi 5), Q8_0 KV | 20 token | 0,001911 *(max diff 0,5834)* | top-1 OK; 16/16 greedy | 2026-12-19 | RESEARCH 42 |
| Qwen3.5-0.8B-Q4_K_M | `cpu-fast` (Pi 5), FP16 KV | 20 token | 0,000352 *(max diff 0,5870)* | top-1 OK; 10/16 greedy | 2026-12-19 | RESEARCH 42 |
| Qwen3.5-0.8B-Q4_K_M | `cpu-fast` (Pi 5), Q8_0 KV | 20 token | 0,000283 *(max diff 0,5804)* | top-1 OK; 16/16 greedy | 2026-12-19 | RESEARCH 42 |
| Qwen3-1.7B-Q4_K_M | `cpu-fast` (Pi 5), Q8_0 KV, karo GEMM | 21 token | 0,002011 *(en yüksek 0,0041)* | 5/5 top-1 | 2026-12-24 | RESEARCH 44 |
| Qwen3.5-0.8B-Q4_K_M | `cpu-fast` (Pi 5), Q8_0 KV, karo GEMM | 21 token | 0,001954 *(en yüksek 0,0033)* | 5/5 top-1 | 2026-12-24 | RESEARCH 44 |
| Qwen3.5-2B-Q4_K_M | `cpu-fast` (Pi 5), FP16 DeltaNet durumu *(FP32 duruma karşı)* | 1400 + 60 token | 0,000416 *(en yüksek 0,015924 — kapı dışı)* | 61/61 top-1 | 2026-12-24 | RESEARCH 44 |
| Qwen3.5-4B-Q4_K_M | `--fast`, FP16 KV | ~1,1K token | 0,00081 *(ort 0,00010)* | 16/16 top-1 | 2026-12-26 | phase2_results_20261226 |
| Qwen3.5-4B-Q4_K_M | `--fast`, Q8 KV | ~1,1K token | 0,00210 *(ort 0,00029)* | 16/16 top-1 | 2026-12-26 | phase2_results_20261226 |
| Qwen3.5-9B-Q4_K_M | `--fast`, Q8 KV *(FP16 KV'ye karşı)* | 1914 token | 0,001497 *(ort 0,000209)* | 17/17 greedy | 2026-12-06 | RESEARCH 18 |
| Inkling-2-Mini-UD-IQ2_XXS | `--fast`, Q8 KV *(FP16 KV'ye karşı)* | 2235 token | 0,024442 *(ort 0,002537 — kapı dışı)* | 16/17 greedy | 2026-12-06 | RESEARCH 18 |

Politika (`native/engine/policy.cpp`) çalışma anında `docs/quality.md` dosyasını (yoksa gömülü aynasını) okur; yalnız aynı arka uçta KL < 0,01 satırı olan biçimler varsayılan olur.
