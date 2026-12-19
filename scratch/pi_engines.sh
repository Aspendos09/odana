#!/bin/bash
# One search on the Pi's SearXNG: which engines answered, which did not and why.
# usage: pi_engines.sh USER@HOST
ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" "curl -s -m 30 'http://127.0.0.1:8888/search?q=hava+durumu+ankara&format=json' | python3 -c '
import json, sys, collections
d = json.load(sys.stdin)
print(\"results:\", len(d[\"results\"]), collections.Counter(e for r in d[\"results\"] for e in r[\"engines\"]), \"unresponsive:\", d[\"unresponsive_engines\"])'
curl -s -m 5 'http://127.0.0.1:8888/config' | python3 -c '
import json, sys
print([(e[\"name\"], e[\"enabled\"], e[\"categories\"]) for e in json.load(sys.stdin)[\"engines\"]])'"
curl -s -o /dev/null -m 5 -w 'opencode without a login: %{http_code}\n' http://127.0.0.1:49374/
curl -s -m 5 -I http://127.0.0.1:49374/ | grep -iE "frame|content-security|www-auth"
