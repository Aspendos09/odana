#!/bin/bash
# Runs pi_pages_e2e.py in a temp folder on the Pi (nothing installed or changed).
# usage: pi_pages_e2e.sh USER@HOST
set -e
O=/home/aspendos/claude_zone/ocak; S=/home/aspendos/claude_zone/odana/scratch
t=$(mktemp -d); cp $O/page_reader.py $O/safe_search_proxy.py $S/pi_pages_e2e.py "$t"; cp /mnt/e/odana_tmp/pages.json "$t"
tar -C "$t" -cf - . | ssh -o BatchMode=yes "$1" 'd=$(mktemp -d); tar -C $d -xf -; cd $d; ~/open-webui-venv/bin/python -u pi_pages_e2e.py $d pages.json 2>&1; cd; rm -rf $d'
rm -rf "$t"
