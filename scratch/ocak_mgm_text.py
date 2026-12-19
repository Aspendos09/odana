"""ocak page_reader: MGM's forecast page as labelled lines. usage: ... test|code"""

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
        ('''class TestPageText(unittest.TestCase):
''', '''MGM = """Ankara İçin Detaylı Hava Durumu
veya
Rakım:
891
ANLIK DURUM (12 Aralık - 15.14)
4,8
Puslu
Yağış
0
H
Nem
86
Rüzgar
14
A. Basınç
908,3
SAATLİK TAHMİN
Saat\\tBeklenen Hadise\\tSıcaklık (°C)\\tHissedilen Sıcaklık (°C)\\tNem (%)\\tRüzgar Yönü\\tOrt. Rüzgar Hızı (km/sa)\\tMaks. Rüzgar Hızı (km/sa)
\\nCUMARTESİ
15.00 - 18.00\\tKarla Karışık Yağmurlu\\t8\\t7\\t84\\tGüneyden\\t13\\t33
\\nPAZAR
21.00 - 24.00\\tÇok Bulutlu\\t-1\\t-4\\t89\\tBatıdan\\t4\\t13
5 GÜNLÜK TAHMİN
TARİH\\tTAHMİN EDİLEN\\tGEÇMİŞTE GERÇEKLEŞEN (1991 - 2020)
Hadise\\tSıcaklık (°C)\\tNem (%)
13 Aralık Pazar\\tKarla Karışık Yağmurlu\\t4\\t5\\t86\\t96\\tGüneyden\\t18\\t-9,2\\t13,5\\t-1,5\\t5,5
14 Aralık Pazartesi\\tParçalı Bulutlu\\t-3\\t3\\t65\\t92\\tBatıdan\\t4\\t-9\\t14,7\\t-2,2\\t5
Güncelleme her gün saat 14.00'e kadar yapılmaktadır."""


class TestMgm(unittest.TestCase):
    def test_numbers_get_their_labels(self):
        """Pi'deki model uzun yılların uç değerini (13,5) yarının ortalaması sandı."""
        text = page_reader.mgm_text(MGM)
        self.assertIn("Ankara", text)
        self.assertIn("Şu an (12 Aralık 15.14): 4,8°C, Puslu, nem %86, rüzgâr 14 km/sa", text)
        self.assertIn("Cumartesi 15.00 - 18.00: 8°C (hissedilen 7°C), Karla Karışık Yağmurlu", text)
        self.assertIn("Pazar 21.00 - 24.00: -1°C (hissedilen -4°C), Çok Bulutlu", text)
        self.assertIn("13 Aralık Pazar: Karla Karışık Yağmurlu, en düşük 4°C, en yüksek 5°C", text)
        self.assertIn("14 Aralık Pazartesi: Parçalı Bulutlu, en düşük -3°C, en yüksek 3°C", text)
        self.assertNotIn("13,5", text)

    def test_icons_may_be_missing(self):
        text = page_reader.mgm_text(MGM.replace("\\tKarla Karışık Yağmurlu", "\\t").replace("\\tGüneyden", "\\t"))
        self.assertIn("Cumartesi 15.00 - 18.00: 8°C", text)
        self.assertIn("13 Aralık Pazar: en düşük 4°C, en yüksek 5°C", text)

    def test_a_changed_page_is_given_as_it_is(self):
        self.assertEqual(page_reader.mgm_text("Ankara hava durumu yeni tasarım"), "Ankara hava durumu yeni tasarım")

    def test_the_model_gets_the_labelled_text(self):
        results = [{"url": "https://www.mgm.gov.tr/tahmin?il=Ankara", "title": "Ankara hava durumu", "content": "x"}]
        page_reader.enrich_results("Ankara hava durumu", results, lambda urls: [MGM], pages=3, budget=3000)
        self.assertIn("en düşük 4°C", results[0]["content"])


class TestPageText(unittest.TestCase):
'''),
    ])
else:
    edit("page_reader.py", [
        ('''# Konusunda tek başına yeten resmî kaynaklar: okunabildiyse öteki siteler kullanılmaz.
TRUSTED_HOSTS = ("mgm.gov.tr",)
''', ''),
        ('''def without_menus(text: str) -> str:
''', '''_WEEKDAY = "Pazartesi|Salı|Çarşamba|Perşembe|Cumartesi|Cuma|Pazar"
_MGM_NOW = re.compile(r"ANLIK DURUM \\((.+?) - ([\\d.]+)\\) (-?[\\d,]+) (\\D*?) ?Yağış .*?Nem (\\d+) Rüzgar (\\d+)")
_MGM_HOUR = re.compile(r"(PAZARTESİ|SALI|ÇARŞAMBA|PERŞEMBE|CUMARTESİ|CUMA|PAZAR) (\\d\\d\\.\\d\\d - \\d\\d\\.\\d\\d) (\\D*?) ?(-?\\d+) (-?\\d+) (\\d+) ")
_MGM_DAY = re.compile(rf"(\\d+ \\w+ (?:{_WEEKDAY})) (\\D*?) ?(-?\\d+) (-?\\d+) \\d+ \\d+ ")


def mgm_text(text: str) -> str:
    """MGM il tahmini sayfasını etiketli satırlara çevirir; tanımadığı sayfayı olduğu gibi döndürür.

    Tabloda sayılar başlıklarından uzakta ve uzun yılların uç değerleriyle yan yanadır; Pi'deki
    küçük model kolonları karıştırıyordu. Kısa metin ayrıca cevabı hızlandırır.
    """
    flat = re.sub(r"\\s+", " ", text) + " "
    now, hours, days = _MGM_NOW.search(flat), _MGM_HOUR.findall(flat), _MGM_DAY.findall(flat)
    if not now or not days:
        return text
    place = re.search(r"(\\w[\\w ()-]{0,40}?) İçin Detaylı Hava Durumu", text)
    day, clock, degrees, sky, humidity, wind = now.groups()
    lines = [f"{place[1].strip() if place else ''} hava durumu (Meteoroloji Genel Müdürlüğü)".strip(),
             f"Şu an ({day} {clock}): {degrees}°C, {sky + ', ' if sky else ''}nem %{humidity}, rüzgâr {wind} km/sa"]
    lines += ["Saatlik tahmin:"] if hours else []
    for name, span, sky, degrees, felt, _ in hours:
        name = name[0] + name[1:].replace("İ", "i").replace("I", "ı").lower()
        lines.append(f"{name} {span}: {degrees}°C (hissedilen {felt}°C){', ' + sky if sky else ''}")
    lines.append("Günlük tahmin:")
    lines += [f"{day}: {sky + ', ' if sky else ''}en düşük {low}°C, en yüksek {high}°C" for day, sky, low, high in days]
    return "\\n".join(lines)


# Konusunda tek başına yeten resmî kaynaklar ve sayfalarını sadeleştiren işlev: böyle bir sayfa
# okunabildiyse öteki siteler kullanılmaz.
TRUSTED_HOSTS: dict[str, Callable[[str], str]] = {"mgm.gov.tr": mgm_text}


def without_menus(text: str) -> str:
'''),
        ('''        read, page_texts = read[:1], page_texts[:1]
''', '''        read, page_texts = read[:1], [_trusted(query, read[0])(page_texts[0])]
'''),
        ('''def _trusted(query: str, result: dict) -> bool:
    host = urlparse(result.get("url", "")).hostname or ""
    return any(host == h or host.endswith("." + h) for h in TRUSTED_HOSTS) and _coverage(query, result) >= TRUSTED_WORDS
''', '''def _trusted(query: str, result: dict) -> Callable[[str], str] | None:
    """Sonuç, soruya uyan resmî bir kaynaksa sayfasını sadeleştiren işlev; değilse None."""
    host = urlparse(result.get("url", "")).hostname or ""
    if _coverage(query, result) < TRUSTED_WORDS:
        return None
    return next((f for h, f in TRUSTED_HOSTS.items() if host == h or host.endswith("." + h)), None)
'''),
    ])
print("ok", sys.argv[1])
