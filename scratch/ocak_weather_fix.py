"""ocak page_reader: menus out, a fair share per page, words of table icons in.
usage: ocak_weather_fix.py test|code"""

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
        ('''    def test_empty_pages(self):
''', '''    def test_a_table_is_not_lost_to_a_wordy_page(self):
        """2026-12-12: model MGM'nin il listesini ve dipnotunu gördü, sıcaklık tablosunu görmedi."""
        cities = "\\n".join(f"İl{chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(110))
        table = "ANLIK DURUM (12 Aralık - 15.09)\\n4,9\\nPuslu\\nNem\\n86\\n5 GÜNLÜK TAHMİN\\n13 Aralık Pazar\\t4\\t5\\n14 Aralık Pazartesi\\t-3\\t3\\n"
        notes = "Saatlik tahminlerde verilen hava durumu, geçmiş 3 saatlik periyot içindeki hâkim hava durumunu gösterir.\\n" * 6
        official = f"Ankara İçin Detaylı Hava Durumu\\nveya\\n{cities}\\n{table}{notes}"
        wordy = "\\n".join(f"Ankara hava durumu {i}. gün: en yüksek sıcaklık {i % 9}°C, yağış ihtimali %{i}" for i in range(60))
        picked = page_reader.pick_passages("Ankara hava durumu", [official, wordy], 3000)
        self.assertIn("4,9", picked[0])
        self.assertIn("14 Aralık Pazartesi -3 3", picked[0])
        self.assertNotIn("İlaa", picked[0])
        self.assertLessEqual(sum(map(len, picked)), 3000)

    def test_a_short_list_is_content_not_a_menu(self):
        page = "EURO 2028 ev sahipleri\\nİngiltere\\nİskoçya\\nGaller\\nKuzey İrlanda\\nİrlanda\\n"
        self.assertIn("Galler", page_reader.pick_passages("2028 ev sahipleri", [page], 1000)[0])

    def test_empty_pages(self):
'''),
        ('''class TestEnrich(unittest.TestCase):
''', '''class TestPageText(unittest.TestCase):
    def test_icons_in_tables_become_words_and_menus_go(self):
        """MGM "Yağmurlu"yu yalnız resmin title'ında yazar. Gerçek Chromium, internetsiz."""
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("playwright yok")
        html = """<select><option>Adana</option></select><nav>Menü</nav><img alt="logo"><table>
          <tr><td>13 Aralık Pazar</td><td><img title="Yağmurlu"></td><td>4</td><td title="Güneyden"><img></td><td></td></tr></table>"""
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.set_content(html)
            text = page.evaluate(page_reader._TEXT_JS)
            browser.close()
        self.assertEqual(text.split(), "13 Aralık Pazar Yağmurlu 4 Güneyden".split())


class TestEnrich(unittest.TestCase):
'''),
    ])
else:
    edit("page_reader.py", [
        ('''SPARE_PAGES = 2 ''', '''MENU_LINES, MENU_WORDS = 20, 3  # bu kadar ardışık kısa, sayısız satır menüdür (ör. 81 il)
SPARE_PAGES = 2 '''),
        ('''# Menü ve altbilgi atılır; innerText yalnız görünen metni ve satır düzenini verir.
''', '''# Menü ve altbilgi atılır; innerText yalnız görünen metni ve satır düzenini verir. Tablodaki
# yazısız hücreye resminin adı konur (MGM "Yağmurlu"yu yalnız simgeyle gösterir).
'''),
        ("'nav,footer,aside,script,", "'nav,footer,aside,select,script,"),
        ('''  return document.body ? document.body.innerText''', '''  document.querySelectorAll('td').forEach(td => {
    const img = td.querySelector('img');
    if (!td.innerText.trim() && (td.title || img)) td.textContent = td.title || img.title || img.alt;
  });
  return document.body ? document.body.innerText'''),
        ('''def split_passages(text: str) -> list[str]:
''', '''def without_menus(text: str) -> str:
    """Ardışık en az MENU_LINES kısa ve sayısız satırı atar; kısa listeler kalır."""
    kept: list[str] = []
    run: list[str] = []
    for line in [*text.split("\\n"), None]:
        if line is not None and (not line.strip() or (len(line.split()) <= MENU_WORDS and not re.search(r"\\d", line))):
            run.append(line)
            continue
        if sum(1 for x in run if x.strip()) < MENU_LINES:
            kept += run
        run = []
        if line is not None:
            kept.append(line)
    return "\\n".join(kept)


def split_passages(text: str) -> list[str]:
'''),
        ('''    for raw in text[:MAX_PAGE_CHARS].split("\\n"):
''', '''    for raw in without_menus(text[:MAX_PAGE_CHARS]).split("\\n"):
'''),
        ('''    Sıra: her sayfada konunun ilk geçtiği parça, bütün sayfalardan en yüksek puanlılar,
    sonra yer kalırsa ilgili sayfaların kalanı (kısa sayfa böylece bütün girer: tablodaki
    değerin yanında sorudaki kelimeler geçmeyebilir). Sorudan hiç iz taşımayan sayfa atılır.
''', '''    Önce ilgili her sayfa eşit payını doldurur: konunun ilk geçtiği parça, hemen ardından gelen
    (başlığın altındaki tablo: değerlerin yanında sorudaki kelimeler geçmeyebilir), en yüksek
    puanlılar, kalanı. Sonra artan yer bütün sayfaların en yüksek puanlılarına gider. Pay olmasa
    kelimesi bol bir sayfa, tablosu olan resmî sayfayı dışarıda bırakıyordu. Sorudan hiç iz
    taşımayan sayfa atılır.
'''),
        ('''    chosen: set[tuple[int, int]] = set()
    used = 0
    for key in [*first_mentions, *ranked, *rest]:
        size = len(split[key[0]][key[1]]) + 1  # + satır sonu
        if key in chosen or used + size > budget:
            continue
        chosen.add(key)
        used += size
''', '''    chosen: set[tuple[int, int]] = set()

    def fill(keys: list[tuple[int, int]], room: int) -> int:
        """keys'i sırayla, room karakteri aşmadan seçer; kullanılan karakteri döndürür."""
        used = 0
        for key in keys:
            size = len(split[key[0]][key[1]]) + 1  # + satır sonu
            if key not in chosen and used + size <= room:
                chosen.add(key)
                used += size
        return used

    used = 0
    for pi, first in first_mentions:
        own = [(pi, first), *([(pi, first + 1)] if first + 1 < len(split[pi]) else [])]
        own += [key for key in [*ranked, *rest] if key[0] == pi]
        used += fill(own, budget // len(first_mentions))
    fill([*ranked, *rest], budget - used)
'''),
    ])
print("ok", sys.argv[1])
