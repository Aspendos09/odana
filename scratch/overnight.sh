#!/bin/bash
# Overnight driver: waits for the Q2 matrix, deploys the llama-swap yaml with
# the IQ3_XXS profile (clean HEAD build, restarts llama-swap while idle),
# checks the IQ3 download, runs the IQ3 arms. Log: /tmp/oc_bench/overnight.log
L=/tmp/oc_bench/overnight.log
log() { echo "$(date +%T) $*" >> $L; }
GGUF=/mnt/e/local-llm/models/inkling-2-mini-mainline/Inkling-2-Mini-UD-IQ3_XXS.gguf
SHA=fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657
EXPECT_BYTES_MIN=11600000000  # 10.86 GiB

log "waiting for Q2 matrix"
until grep -q '^=== done' /tmp/oc_bench/matrix.log 2>/dev/null; do sleep 60; done
log "matrix done"
until [ -f "$GGUF" ] && [ "$(stat -c %s "$GGUF")" -ge $EXPECT_BYTES_MIN ] && \
      [ -z "$(find "$GGUF" -newermt '-2 minutes')" ]; do sleep 60; done
got=$(sha256sum "$GGUF" | cut -d' ' -f1)
log "iq3 sha256 $got"
if [ "$got" != "$SHA" ]; then log "SHA MISMATCH, skipping IQ3"; echo OVERNIGHT_DONE; exit 0; fi

bash /home/aspendos/claude_zone/odana/scratch/deploy_from_head.sh >> $L 2>&1
log "deployed yaml; probing iq3 load"
curl -s -m 900 http://192.168.1.155:8088/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini-iq3","messages":[{"role":"user","content":"Say OK."}],"max_tokens":64}' \
  | head -c 400 >> $L; echo >> $L

for spec in "perfile 1 server" "rules 1 server"; do
  log "=== iq3 $spec"
  MODEL_ID=inkling-2-mini-iq3 bash /home/aspendos/claude_zone/odana/scratch/oc_bench2.sh $spec >> $L 2>&1
done
log "=== done"
echo OVERNIGHT_DONE
