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
| Qwen3-1.7B-Q4_K_M | `cpu-fast` (Pi 5), FP16 KV | 21 token | 0,000091 *(max diff 0,8425)* | 220/220 (top-1) | 2026-12-19 | RESEARCH 39 |
| Qwen3-1.7B-Q4_K_M | `cpu-fast` (Pi 5), Q8_0 KV | 21 token | 0,000572 *(max diff 0,9843)* | 220/220 (top-1) | 2026-12-19 | RESEARCH 39 |
| Qwen3.5-4B-Q4_K_M | `cpu-fast` (Pi 5), FP16 KV | 21 token | 0,000034 *(max diff 0,3144)* | 220/220 (top-1) | 2026-12-19 | RESEARCH 39 |
| Qwen3.5-4B-Q4_K_M | `cpu-fast` (Pi 5), Q8_0 KV | 21 token | 0,000294 *(max diff 0,3210)* | 220/220 (top-1) | 2026-12-19 | RESEARCH 39 |

Diğer modellerin (Qwen3.5, Inkling 2 Mini) mevcut KL ölçümleri RESEARCH'te; bu tabloya taşınması politika aşamasının
(ARCHITECTURE 16.9 adım 6) parçası.
