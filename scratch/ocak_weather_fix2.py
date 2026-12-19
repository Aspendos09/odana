"""ocak page_reader, second step: keep the line before a menu's end, room only for
tables under the first mention, MGM alone for weather. usage: ... test|code"""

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
    edit("test_page_reader.py", [(
        "    def test_equally_good_results_keep_the_engines_order(self):\n",
        '''    def test_weather_comes_from_mgm_alone_when_it_opens(self):
        """2026-12-12: gelişigüzel bir site yarın gece için -6 dedi, MGM 4; model siteye inandı."""
        results = [
            {"url": "https://havadurumu.example/", "title": "Ankara güncel hava durumu", "content": "x"},
            {"url": "https://www.mgm.gov.tr/tahmin?il=Ankara", "title": "Ankara için anlık hava durumu", "content": "x"},
            {"url": "https://mgm.gov.tr.sahte.example/", "title": "Ankara hava durumu", "content": "x"},
        ]
        texts = {r["url"]: f"Ankara hava durumu {i}" for i, r in enumerate(results)}
        kept = [dict(r) for r in results]
        self.assertEqual(page_reader.enrich_results("Ankara güncel hava durumu", kept, lambda urls: [texts[u] for u in urls], pages=3, budget=1000), 1)
        self.assertEqual(kept[0]["url"], results[1]["url"])
        self.assertEqual({r["content"] for r in kept[1:]}, {page_reader.UNREAD_NOTE})
        # açılmazsa ötekiler kullanılır
        texts[results[1]["url"]] = ""
        self.assertEqual(page_reader.enrich_results("Ankara güncel hava durumu", [dict(r) for r in results], lambda urls: [texts[u] for u in urls], pages=3, budget=1000), 2)

    def test_equally_good_results_keep_the_engines_order(self):
''')])
else:
    edit("page_reader.py", [
        ("SPARE_PAGES = 2 ", '''TABLE_SHARE = 0.4  # kelimelerinin bu kadarı sayı olan parça tablodur
# Konusunda tek başına yeten resmî kaynaklar: okunabildiyse öteki siteler kullanılmaz.
TRUSTED_HOSTS = ("mgm.gov.tr",)
TRUSTED_WORDS = 2  # başlığı/özeti sorunun en az bu kadar kelimesini taşımalı
SPARE_PAGES = 2 '''),
        ('''    """Ardışık en az MENU_LINES kısa ve sayısız satırı atar; kısa listeler kalır."""
''', '''    """Ardışık en az MENU_LINES kısa ve sayısız satırı atar; kısa listeler kalır.

    Dizinin son satırı da kalır: çoğu zaman ardından gelen değerin başlığıdır ("ANLIK DURUM").
    """
'''),
        ('''        if sum(1 for x in run if x.strip()) < MENU_LINES:
            kept += run
''', '''        filled = [x for x in run if x.strip()]
        kept += run if len(filled) < MENU_LINES else filled[-1:]
'''),
        ('''    Önce ilgili her sayfa eşit payını doldurur: konunun ilk geçtiği parça, hemen ardından gelen
    (başlığın altındaki tablo: değerlerin yanında sorudaki kelimeler geçmeyebilir), en yüksek
    puanlılar, kalanı. Sonra artan yer bütün sayfaların en yüksek puanlılarına gider. Pay olmasa
    kelimesi bol bir sayfa, tablosu olan resmî sayfayı dışarıda bırakıyordu. Sorudan hiç iz
    taşımayan sayfa atılır.
''', '''    Sıra: her sayfada konunun ilk geçtiği parça ve hemen altındaki sayı tabloları (en çok eşit
    pay kadar; değerlerin yanında sorudaki kelimeler geçmez, kelimesi bol bir sayfa onları
    dışarıda bırakıyordu), bütün sayfalardan en yüksek puanlılar, yer kalırsa ilgili sayfaların
    kalanı. Sorudan hiç iz taşımayan sayfa atılır.
'''),
        ('''        own = [(pi, first), *([(pi, first + 1)] if first + 1 < len(split[pi]) else [])]
        own += [key for key in [*ranked, *rest] if key[0] == pi]
        used += fill(own, budget // len(first_mentions))
''', '''        last = first + 1
        while last < len(split[pi]) and _is_table(split[pi][last]):
            last += 1
        used += fill([(pi, i) for i in range(first, last)], budget // len(first_mentions))
'''),
        ('''def pick_passages(query: str,''', '''def _is_table(passage: str) -> bool:
    tokens = re.findall(r"[\\w,.:-]*\\w", passage)
    return sum(1 for t in tokens if re.fullmatch(r"[\\d,.:-]+", t)) >= TABLE_SHARE * max(1, len(tokens))


def pick_passages(query: str,'''),
        ('''    readable.sort(key=lambda r: -_coverage(query, r))  # eşitlerde motorun sırası korunur
''', '''    readable.sort(key=lambda r: (not _trusted(query, r), -_coverage(query, r)))  # eşitlerde motorun sırası korunur
'''),
        ('''    if not read:
        return 0
    for result, picked''', '''    if not read:
        return 0
    if _trusted(query, read[0]):
        read, page_texts = read[:1], page_texts[:1]
    for result, picked'''),
        ('''    Önce başlığı ve özeti sorunun en çok kelimesini taşıyan sonuçlar açılır.
''', '''    Önce başlığı ve özeti sorunun en çok kelimesini taşıyan sonuçlar açılır. TRUSTED_HOSTS'tan
    bir sayfa okunduysa yalnız o kullanılır.
'''),
        ('''def _readable(url: str) -> bool:
''', '''def _trusted(query: str, result: dict) -> bool:
    host = urlparse(result.get("url", "")).hostname or ""
    return any(host == h or host.endswith("." + h) for h in TRUSTED_HOSTS) and _coverage(query, result) >= TRUSTED_WORDS


def _readable(url: str) -> bool:
'''),
    ])
print("ok", sys.argv[1])
