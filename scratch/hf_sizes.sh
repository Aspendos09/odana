#!/bin/bash
# Lists GGUF file sizes (GiB) and LFS sha256 of an HF repo via the public tree API.
curl -s -m 30 "https://huggingface.co/api/models/$1/tree/main?recursive=true" > /tmp/hf_tree.json
python3 -I - <<'EOF'
import json
data = json.load(open("/tmp/hf_tree.json"))
if not isinstance(data, list):
    print(data)
else:
    for e in data:
        if e["path"].endswith(".gguf"):
            print(f"{e['size'] / 2**30:6.2f} {e.get('lfs', {}).get('oid', '-')} {e['path']}")
EOF
