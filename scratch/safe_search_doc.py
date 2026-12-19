"""Documents the bypass protection in ocak's setup document."""

from pathlib import Path

path = Path("/home/aspendos/claude_zone/ocak/EV_LLM_KURULUM_DOKUMANTASYONU.md")
lines = path.read_text(encoding="utf-8").split("\n")
at = [i for i, line in enumerate(lines) if line.startswith("  - **1. Aşama (Deterministik Ön Eleme")]
assert len(at) == 1
lines.insert(
    at[0] + 1,
    "  - **Atlatma Koruması (2026-12-12):** `q` taşıyan her istek ya denetlenir ya reddedilir. `/search/`, `//search`, "
    "`/%73earch` gibi yazımlar `/search` sayılır; URL ile gövdede farklı sorgu varsa (`conflicting_queries`), gövde "
    "biçimi okunamıyorsa (`unsupported_body_type`) ya da sorgu arama dışındaki bir uca gidiyorsa (`/autocompleter`, "
    "`query_outside_search`) istek 403 alır. SearXNG'ye gelen istek değil, denetlenen sorguyla yeniden kurulan istek "
    "gider. Sırlar, sorgu hız veya uzunluk sınırından reddedilse de günlükte maskelenir. Eski sürümde bu yollar "
    "denetimi atlatıyordu; Pi'nin `--with-safe-search` ile güncellenmesi gerekir.",
)
path.write_text("\n".join(lines), encoding="utf-8")
print("ok")
