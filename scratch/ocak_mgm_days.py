"""ocak mgm_text: "Bugün" / "Yarın" on the lines. usage: ... test|code"""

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
        "    def test_icons_may_be_missing(self):\n",
        '''    def test_today_and_tomorrow_are_named(self):
        """Pi'deki model 12 Aralık'ta "yarın" için 14 Aralık'ı okudu."""
        text = page_reader.mgm_text(MGM)
        self.assertIn("Bugün Cumartesi 15.00", text)
        self.assertIn("Yarın Pazar 21.00", text)
        self.assertIn("Yarın 13 Aralık Pazar:", text)
        self.assertIn("\\n14 Aralık Pazartesi:", text)
        month_end = page_reader.mgm_text(MGM.replace("(12 Aralık", "(31 Aralık").replace("13 Aralık", "1 Ocak").replace("14 Aralık", "2 Ocak"))
        self.assertIn("Yarın 1 Ocak Pazar:", month_end)
        morning = page_reader.mgm_text(MGM.replace("(12 Aralık", "(13 Aralık"))  # liste bugünden başlıyor
        self.assertIn("Bugün 13 Aralık Pazar:", morning)
        self.assertIn("Yarın 14 Aralık Pazartesi:", morning)
        self.assertIn("Bugün Pazar 21.00", morning)

    def test_icons_may_be_missing(self):
''')])
else:
    edit("page_reader.py", [
        ('''    day, clock, degrees, sky, humidity, wind = now.groups()
''', '''    day, clock, degrees, sky, humidity, wind = now.groups()
    names = _day_names(day, [d[0] for d in days])
'''),
        ('''        lines.append(f"{name} {span}:''', '''        lines.append(f"{names.get(name, '')}{name} {span}:'''),
        ('''    lines += [f"{day}: {sky''', '''    lines += [f"{names.get(day, '')}{day}: {sky'''),
        ('''def mgm_text(text: str) -> str:
''', '''def _day_names(today: str, days: list[str]) -> dict[str, str]:
    """Günün tam adı ve haftanın günü -> "Bugün " / "Yarın ". today: "12 Aralık"; days: "13 Aralık Pazar"."""
    week = _WEEK
    number = int(today.split()[0])
    for day in days:
        first, weekday = int(day.split()[0]), day.split()[-1]
        if first == number:
            tomorrow = week[(week.index(weekday) + 1) % 7]
            names = {day: "Bugün ", weekday: "Bugün ", tomorrow: "Yarın "}
            return names | {d: "Yarın " for d in days if d.endswith(" " + tomorrow)}
        if first == number + 1 or (first == 1 and number >= 28):
            return {week[week.index(weekday) - 1]: "Bugün ", day: "Yarın ", weekday: "Yarın "}
    return {}


def mgm_text(text: str) -> str:
'''),
        ('''_WEEKDAY = "Pazartesi|Salı|Çarşamba|Perşembe|Cumartesi|Cuma|Pazar"
''', '''_WEEK = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
_WEEKDAY = "Pazartesi|Salı|Çarşamba|Perşembe|Cumartesi|Cuma|Pazar"  # uzun ad önce: "Pazar" eşleşip kalmasın
'''),
    ])
    path = ROOT / "page_reader.py"
    path.write_text(path.read_text(encoding="utf-8").replace("    week = _WEEK\n", "").replace("week[(week.index(weekday) + 1)", "_WEEK[(_WEEK.index(weekday) + 1)").replace("{week[week.index(weekday) - 1]", "{_WEEK[_WEEK.index(weekday) - 1]"), encoding="utf-8")
print("ok", sys.argv[1])
