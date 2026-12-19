#!/bin/bash
# The generated OpenCode config parses and carries the effort for the agent
# model only.
cd /home/aspendos/claude_zone/ocak || exit 1
bash -n setup_opencode.sh || exit 1
source setup_opencode.sh
build_config | python3 -c "
import json, re, sys
text = re.sub(r'^\s*//.*$', '', sys.stdin.read(), flags=re.M)
cfg = json.loads(re.sub(r',(\s*[}\]])', r'\1', text))
for pid, p in cfg['providers'].items():
    for name, m in p['models'].items():
        print(pid, name, m['limit'], m.get('settings'))"
