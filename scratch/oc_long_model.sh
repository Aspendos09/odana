#!/bin/bash
# oc_long.sh for any llama-swap model: the same one-session task, frozen repo
# and generated config, only the model differs.
#
# Usage: oc_long_model.sh MODEL_ID RUN_ID
# MODEL_ID must be in setup_opencode.sh's MODELS and in the PC yaml.
# Results: ~/oc_bench/long_MODEL_RUN (needs ~/oc_bench/ocak_src from oc_long.sh).
set -u
MODEL_ID=$1 RUN=$2
QUESTION="Bu repoda bir hata var mı?"
OCAK=/home/aspendos/claude_zone/ocak
ROOT=/home/aspendos/oc_bench
OUT=$ROOT/long_${MODEL_ID}_$RUN
TIMEOUT_S=${TIMEOUT_S:-10800}  # 3 h safety net, as oc_long.sh
export OPENCODE_DISABLE_FREE_MODELS=1

rm -rf "$OUT"; mkdir -p "$OUT/home/.config/opencode"
cp -a "$ROOT/ocak_src" "$OUT/repo"
git -C "$OUT/repo" init -q
git -C "$OUT/repo" add -A
git -C "$OUT/repo" -c user.name=b -c user.email=b@b commit -qm base
( source $OCAK/setup_opencode.sh; AGENT_MODEL=$MODEL_ID; build_config > "$OUT/home/.config/opencode/opencode.jsonc" )
# The compaction agent must use the same model through the same provider.
sed -i "s#\"ocak/#\"pc/#g" "$OUT/home/.config/opencode/opencode.jsonc"
cp $OCAK/opencode_AGENTS.md "$OUT/home/.config/opencode/AGENTS.md"

t0=$(date +%s)
cd "$OUT/repo" || exit 1
HOME=$OUT/home timeout "$TIMEOUT_S" /home/aspendos/.opencode/bin/opencode run --standalone --auto \
  --format json -m "pc/$MODEL_ID" "$QUESTION" > "$OUT/main.jsonl" 2> "$OUT/main.err"
echo "exit=$? wall_s=$(( $(date +%s) - t0 )) model=$MODEL_ID" | tee "$OUT/summary.txt"
python3 -I /home/aspendos/claude_zone/odana/scratch/oc_bench_stats.py "$OUT"
python3 -I /home/aspendos/claude_zone/odana/scratch/oc_bench_text.py "$OUT/main.jsonl" > "$OUT/answer.md"
