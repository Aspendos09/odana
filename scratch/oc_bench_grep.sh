#!/bin/bash
# Show embed_failover findings and final answers per benchmark arm.
for r in perfile_server_1 perfile_tight_1 rules_server_1 rules_tight_1; do
  echo "== $r"
  for f in /tmp/oc_bench/$r/REVIEW_NOTES.md /tmp/oc_bench/$r/repo/REVIEW_NOTES.md; do
    [ -f "$f" ] && grep -n -i 'embed_failover' "$f" | cut -c1-500 | head -10
  done
  if [ -f /tmp/oc_bench/$r/main.jsonl ]; then
    echo "-- final text:"
    python3 /home/aspendos/claude_zone/odana/scratch/oc_bench_text.py /tmp/oc_bench/$r/main.jsonl | head -40
  fi
done
