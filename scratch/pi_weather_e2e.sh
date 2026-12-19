#!/bin/bash
# The owner's weather question on the Pi, end to end, without a search engine:
# a stand-in returns the links of the 2026-12-12 14:48 chat, the new reader
# opens the real pages, gemma-4-e2b answers. Temp folder only, nothing changed.
# usage: pi_weather_e2e.sh USER@HOST
set -e
O=/home/aspendos/claude_zone/ocak; S=/home/aspendos/claude_zone/odana/scratch
t=$(mktemp -d); cp $O/page_reader.py $O/safe_search_proxy.py "$t"
python3 - "$t" $S/pi_pages_e2e.py <<'PY'
import json, sys
out, script = sys.argv[1], open(sys.argv[2], encoding="utf-8").read()
asked = ["Ankara hava durumu", "Ankara'da yarın hava nasıl olacak"]
links = [("https://www.mgm.gov.tr/tahmin/il-ve-ilceler.aspx?il=Ankara", "Ankara için anlık hava durumu, saatlik ve 5 günlük hava tahmini"),
         ("https://havadurumu15gunluk.xyz/havadurumu/90/ankara-hava-durumu-15-gunluk.html", "Ankara Hava Durumu 15 Günlük")]
json.dump([{"q": q, "results": [{"url": u, "title": t, "content": ""} for u, t in links]} for q in asked], open(out + "/pages.json", "w"))
old = '["Ankara\'da bugün hava kaç derece", "2026 asgari ücret net kaç TL"]'
assert script.count(old) == 1
script = script.replace(old, "list(saved)").replace('("first", "again")', '("first",)').replace('"max_tokens": 150', '"max_tokens": 250')
script = script.replace('    context = ', '    print(results[0]["url"]); print(results[0]["content"])\n    context = ', 1)
open(out + "/e2e.py", "w", encoding="utf-8").write(script)
PY
tar -C "$t" -cf - . | ssh -o BatchMode=yes "$1" 'd=$(mktemp -d); tar -C $d -xf -; cd $d; ~/open-webui-venv/bin/python -u e2e.py $d pages.json 2>&1; cd; rm -rf $d'
rm -rf "$t"
