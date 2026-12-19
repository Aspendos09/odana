"""One-off edit: ODANA_VK_SUBMIT_FIRST defaults to 64; ARCHITECTURE 5.3.7."""


def rep(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


h = "native/vulkan/vk_backend.h"
s = open(h).read()
s = rep(
    s,
    """  uint32_t submit_first_ = 0;""",
    """  // Default 64 (measured, RESEARCH 21): Inkling decode +2.8%, Qwen3.5-9B
  // +0.3%; 16 / 32 / 160 / 400 were slower. 0 turns it off.
  static constexpr uint32_t kDefaultSubmitFirst = 64;
  uint32_t submit_first_ = kDefaultSubmitFirst;""",
)
open(h, "w").write(s)

a = "docs/ARCHITECTURE.md"
s = open(a).read()
s = rep(
    s,
    """- Profil (`--profile`) açıkken zaman damgası sorguları tek tampona bağlı olduğundan erken gönderim kapalı.""",
    """- **Adım başına tek erken gönderim (`ODANA_VK_SUBMIT_FIRST=k`, varsayılan 64, 2026-12-06):** adımın ilk `k`
  bariyerinden sonra bir kez gönderilir, kalanı kaydedilirken GPU çalışır. Adım başına yalnız bir ek tampon sınırı
  vardır. Gerekçe (RESEARCH 21):
  - Inkling decode'da CPU tokenin ~1830 dispatch'ini ~0,8 ms'de kaydediyor ve GPU bu sürede boş bekliyordu.
  - `SUBMIT_EVERY=n` (sık gönderim) boşluğu azalttı, ama tampon sınırlarının maliyeti kazancı yedi.
  - Dönüşümlü ölçüm (3 tur): Inkling 51,30 → 52,72 tok/s; Qwen3.5-9B 57,58 → 57,76 tok/s.
  - `k` = 16, 32, 160 ve 400 daha yavaştı.

  `Flush` sayacı sıfırlar.
- Profil (`--profile`) açıkken zaman damgası sorguları tek tampona bağlı olduğundan erken gönderim kapalı.""",
)
s = rep(
    s,
    """- **Test:** `ODANA_VK_SUBMIT_EVERY=1` (her bariyerde gönderim) ile `=0` (kapalı) bit düzeyinde aynı logitleri verir
  (minik Qwen3.5, exact ve `--fast`, head_dim 128 ve 256).""",
    """- **Test:** `ODANA_VK_SUBMIT_EVERY=1` (her bariyerde gönderim) ile `=0` (kapalı) bit düzeyinde aynı logitleri verir
  (minik Qwen3.5, exact ve `--fast`, head_dim 128 ve 256). `ODANA_VK_SUBMIT_FIRST=1` ve `=3` ile `=0` de bit
  düzeyinde aynıdır.
- **Host zamanlayıcıları:** `ODANA_VK_HOST_TIMING=1` kapanışta flush başına kayıt, `vkQueueSubmit` ve fence bekleme
  sürelerini basar.""",
)
open(a, "w").write(s)
print("ok")
