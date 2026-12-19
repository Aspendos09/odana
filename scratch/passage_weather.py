"""What the reader gives the model for the owner's weather question, from the
saved real pages (no network): MGM next to a long page full of "hava durumu".
usage: passage_weather.py PAGES_JSON"""

import json
import sys

sys.path.insert(0, "/home/aspendos/claude_zone/ocak")
import page_reader as pr  # noqa: E402

BUDGET = 3000
data = json.load(open(sys.argv[1], encoding="utf-8"))
mgm = next(r["text"] for c in data for r in c["results"] if "mgm.gov.tr" in r["url"] and "Ankara" in r["url"])
noisy = "\n".join(f"Ankara hava durumu {i}. gün: en yüksek sıcaklık {i % 9}°C, yağış ihtimali %{i}" for i in range(60))
for query in ("Ankara hava durumu", "Ankara güncel hava durumu", "ankara hava durumu tahmini", "Ankara'da bugün hava kaç derece"):
    got = pr.pick_passages(query, [mgm, noisy], BUDGET)[0]
    print(f"{query!r}: now={'ANLIK DURUM' in got} forecast={'5 GÜNLÜK' in got} {len(got)} chars")
print(got[:1500])
