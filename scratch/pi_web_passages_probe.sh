#!/bin/bash
# Copies the prototype to a temp folder on the Pi, runs it there with the
# open-webui venv and removes it. usage: pi_web_passages_probe.sh USER@HOST [MODEL]
S=/home/aspendos/claude_zone/odana/scratch/pi_web_passages_probe.py
ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" "d=\$(mktemp -d); cat > \$d/probe.py; cd \$d; ~/open-webui-venv/bin/python probe.py ${2:-gemma-4-e2b} 2>&1; cd; rm -rf \$d" < "$S"
