"""Offline: is the answer among the picked passages of the saved real pages?
usage: tune_passages.py PAGES_JSON [-v]"""

import json
import re
import sys

sys.path.insert(0, "/home/aspendos/claude_zone/ocak")
import page_reader as pr  # noqa: E402

WANT = {
    "Ankara'da": r"ANLIK DURUM", "İstanbul hava": r"\d+ ?°", "İzmir": r"(?i)yağ(mur|ış)", "Raspberry": r"5 ?(A\b|[Aa]mper)|5,0 ?A",
    "2028": r"Galler|İskoçya|Birleşik Krallık", "2026 asgari": r"28\.075", "Mercimek": r"\d+ ?(dakika|dk)",
}
data = json.load(open(sys.argv[1], encoding="utf-8"))
for budget in (3000, 4500):
    good = 0
    for case in data:
        if not case["results"]:
            continue
        want = next(v for k, v in WANT.items() if case["q"].startswith(k))
        texts = [r["text"] for r in case["results"]]
        got = "\n".join(pr.pick_passages(case["q"], texts, budget))
        present = bool(re.search(want, "\n".join(texts)))
        hit = bool(re.search(want, got))
        good += hit
        print(budget, f"{case['q'][:45]:46s} snippet={bool(re.search(want, ' '.join(r['content'] for r in case['results'])))} page={present} picked={hit} {len(got)} chars")
        if "-v" in sys.argv and budget == 4500:
            print(got[:900], "\n")
    print(budget, "found", good)
