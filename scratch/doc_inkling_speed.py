"""One-off doc edit: Inkling decode attention and MoE prompt path
(ARCHITECTURE 5.3.8) and measurements (RESEARCH 13.2)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def edit(rel: str, pairs: list[tuple[str, str]]) -> None:
    path = ROOT / rel
    text = path.read_text()
    for old, new in pairs:
        assert text.count(old) == 1, (rel, old)
        text = text.replace(old, new)
    path.write_text(text)


edit(
    "docs/ARCHITECTURE.md",
    [
        (
            """Bu decode biçimi (token başına uzman satırlarını yeniden okur). Prompt'ta uzman başına tokenleri gruplayan GEMM
sonra, ölçülerek.
""",
            """Bu decode biçimi (token başına uzman satırlarını yeniden okur). **Prompt yolu** (`n ≥ kMoeGemmMinTokens` = 8):
5. `moe_sort.comp` (tek iş grubu): `(token, yuva)` girdilerini uzmana göre gruplar; uzman ve 64'lük karo
   ofsetleri + sıralı girdi listesi.
6. `moe_mm_<tür>` (`moe_mm.comp`, `MOE_MM_GATE_UP` / `MOE_MM_DOWN`): iş grubu (satır karosu, genel karo); genel karo
   ikili aramayla uzmana eşlenir. 64 satır × 64 girdi × 32 sütun FP32 karo; ağırlıklar `Decode8` ile paylaşılan
   belleğe bir kez çözülür, yani uzmanın ağırlığı 64 girdide bir okunur (decode biçiminde her tokende). gate_up
   evresi 32 gate + 32 up satırını aynı karoda tutup situ'yu uygular; down evresi girdi başına ham satır yazar.
7. `moe_combine.comp`: token başına yuvaları 0..7 sırasıyla `w·scale·D` toplar (deterministik; atomik sıra sonucu
   etkilemez).

```mermaid
flowchart LR
    R["moe_route<br/>ids, weights"] --> S["moe_sort<br/>uzmana göre girdiler"]
    S --> G["moe_mm gate_up<br/>H = situ(g, u)"]
    G --> D["moe_mm down<br/>D[girdi]"]
    D --> C["moe_combine<br/>Σ yuva w·scale·D"]
```
""",
        ),
        (
            """- **Çıkış:** `output` yalnız son tokenin satırı için koşar;""",
            """- **Decode dikkati (`--fast`, n = 1):** `rel_attention_dec.comp` + `attention_reduce` (`-DWITH_SINK`). Qwen'in
  `attention_dec_f16`'sının türevi: iş grubu = KV başı × anahtar dilimi (`DecodeSplits`), grubun 3 sorgu başı her
  K/V okumasını paylaşır; anahtar başına 4 şerit, her biri 16 bias teriminin 4'ünü toplar; halka adresleme; sink
  logiti puandan bir kez çıkarılır, sıfır logitli sink anahtarı birleştirmede (m = 0, l = 1 başlangıcı) eklenir.
  Eski çekirdek (baş başına tek iş grubu, anahtarlar seri) exact yolda ve `ODANA_VK_ATTN=serial` ile kalır.
  Test: `tests/test_vk_rel_attention.py` (`odana_kernel_check --rel-attention`: konum başına ClipQKV + RelAttention,
  halka sarılması, extent dışı mesafeler, τ > 1, çok dilim).
- **Çıkış:** `output` yalnız son tokenin satırı için koşar;""",
        ),
    ],
)

edit(
    "docs/RESEARCH.md",
    [
        (
            """## 14. RDNA2 (GFX10.3) Vulkan donanım optimizasyonu""",
            """### 13.2 Gerçek dosyada ilk sonuçlar ve hız (RX 6700 XT, 2026-12-06) [D]

- **Doğruluk (exact):** "The capital of France is Paris. The capital of Germany is" promptunda 25 açgözlü token
  llama.cpp b12628 (llama-server, `temperature 0`) ile birebir aynı ("Berlin. ... Italy is Rome. ... Spain is
  Madrid. ... the UK is London."); seçilen tokenlerin logprob farkı en çok 0,025 (llama.cpp Q8_1 aktivasyonla
  hesaplıyor). Uzman başına `.scale`'in çıkışı çarptığı ([U] idi) böylece uçtan uca doğrulandı.
- **`--fast` (FP16 KV, DP4A/Q8_1):** kısa promptta KL(exact‖fast) ortalama 5e-4, en çok 6,3e-3; 3 527 tokenlik
  promptta (sonraki 17 adım) ortalama 0,004, en çok 0,019; açgözlü tokenler her iki promptta exact ile aynı. Yeni
  decode dikkatinin payı küçük: eski çekirdekle fast arasında KL ortalama 3,4e-4 (fast'ın exact'tan uzaklığı FP16 KV
  ve Q8_1 aktivasyonlardan). Ortalama 0,01 eşiğinin altında; tek adımda 0,019 var, izlenecek.
- **Minik model fast yolu ölçemez:** rastgele 16 uygulamalı model 1e-3 göreli ağırlık gürültüsünü logitlerde ~%50'ye
  büyütüyor (top-k seçim değişimi + uygulama başına > 1 kazanç; `scratch/tiny_inkling_sensitivity.py`); seçim sabit
  tutulsa bile 1e-4 → %3. Fast çekirdekler bu yüzden tek tek test ediliyor.

| Inkling IQ2_XXS, `--fast` | odana | llama.cpp b12628 (fa1) |
|---|---:|---:|
| pp512 | 107 → **278** (MoE GEMM) | 418 |
| tg128 | 42,7 → **46,1** (decode dikkati) | 42,2 |
| pp512 @ d1024 | 104 → **265** | 209 |
| tg128 @ d1024 | 18,0 → **44,4** | 40,3 |
| pp512 @ d8192 | 98,6 (MoE GEMM öncesi) | 69,7 |
| tg128 @ d8192 | **43,0** | 23,7 |

- **Profil (MoE GEMM öncesi, pp512):** `moe_gate_up` %48 + `moe_down` %24 (token başına matvec, 0,9 TFLOPS),
  `linear_q8_0` %20 (Q8_0'ın GEMM yolu yok; 1 TFLOPS), gerisi küçük. tg128 @ d1024: eski `rel_attention_kv16` %54
  (decode'da yalnız 24 iş grubu, anahtar başına seri `subgroupAdd`).
- **Kalan (sırayla):** Q8_0 MMQ (prompt'un ~%20'si), MoE GEMM'in DP4A/FP16 iç döngüsü, decode MoE matvec'i (bant
  genişliğinin ~%25'i: 8 uzmanın satırları 90-130 GB/s), 48 uygulama × ~40 küçük dağıtımın gecikmesi.

## 14. RDNA2 (GFX10.3) Vulkan donanım optimizasyonu""",
        )
    ],
)
print("ok")
