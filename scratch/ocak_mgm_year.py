"""ocak mgm_text: the year in "Şu an". usage: ... test|code"""

import sys
from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/ocak")


def edit(name, pairs):
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:80]!r}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


if sys.argv[1] == "test":
    edit("test_page_reader.py", [
        ('''        text = page_reader.mgm_text(MGM)
        self.assertIn("Ankara", text)
        self.assertIn("Şu an (12 Aralık 15.14)''', '''        text = page_reader.mgm_text(MGM, year=2026)  # yıl sayfada yok; model "2023" uydurdu
        self.assertIn("Ankara", text)
        self.assertIn("Şu an (12 Aralık 2026, 15.14)'''),
    ])
else:
    edit("page_reader.py", [
        ("def mgm_text(text: str) -> str:\n", "def mgm_text(text: str, year: int | None = None) -> str:\n"),
        ('''    küçük model kolonları karıştırıyordu. Kısa metin ayrıca cevabı hızlandırır.
''', '''    küçük model kolonları karıştırıyordu. Kısa metin ayrıca cevabı hızlandırır. year: sayfada
    yazmayan yıl (verilmezse bugünün yılı).
'''),
        ('f"Şu an ({day} {clock}):', 'f"Şu an ({day} {year or time.localtime().tm_year}, {clock}):'),
    ])
print("ok", sys.argv[1])
