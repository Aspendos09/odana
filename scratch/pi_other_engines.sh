#!/bin/bash
# One query each to engines that are configured but switched off by default.
# usage: pi_other_engines.sh USER@HOST
ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" "for e in bing google; do curl -s -m 30 \"http://127.0.0.1:8888/search?q=ankara+hava+durumu&format=json&language=tr&engines=\$e\" | python3 -c '
import json, sys
d = json.load(sys.stdin)
print(sys.argv[1], \"results:\", len(d[\"results\"]), \"unresponsive:\", d[\"unresponsive_engines\"])
for r in d[\"results\"][:4]: print(\"   \", r[\"url\"][:80], \"|\", r.get(\"content\", \"\")[:90])' \$e; sleep 3; done"
