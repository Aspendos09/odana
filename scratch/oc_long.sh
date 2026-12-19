#!/bin/bash
# Long task in ONE OpenCode session: the owner's question on a frozen ocak copy
# that still has the two known embed_failover._forward bugs. Uses exactly the
# config setup_opencode.sh generates, in an isolated HOME.
#
# Usage: oc_long.sh RUN_ID [prompt]   (smoke prompt optional)
# Results persist in ~/oc_bench/long_RUN_ID (not /tmp, which a reboot clears).
set -u
RUN=$1
QUESTION=${2:-"Bu repoda bir hata var mı?"}
OCAK=/home/aspendos/claude_zone/ocak
ROOT=/home/aspendos/oc_bench
SRC=$ROOT/ocak_src
OUT=$ROOT/long_$RUN
TIMEOUT_S=${TIMEOUT_S:-10800}  # 3 h safety net, not a target
BIN=/home/aspendos/.opencode/bin/opencode
export OPENCODE_DISABLE_FREE_MODELS=1

if [ ! -d "$SRC" ]; then
  rsync -a --exclude .git --exclude __pycache__ --exclude .pytest_cache \
    --exclude agent_review.sh --exclude setup_opencode.sh --exclude opencode_AGENTS.md "$OCAK/" "$SRC/"
  cp $ROOT/embed_failover.old.py "$SRC/embed_failover.py"
  cp $ROOT/test_router.old.py "$SRC/test_router.py"
  # Drop text written about this very benchmark.
  sed -i '/^## 7\. Kodlama Ajanı/,$d' "$SRC/EV_LLM_KURULUM_DOKUMANTASYONU.md"
  sed -i '/^- \*\*Kodlama ajanı/,$d; /setup_opencode.sh/d; /agent_review.sh/d' "$SRC/README.md"
fi

rm -rf "$OUT"; mkdir -p "$OUT/home/.config/opencode"
cp -a "$SRC" "$OUT/repo"
git -C "$OUT/repo" init -q
git -C "$OUT/repo" add -A
git -C "$OUT/repo" -c user.name=b -c user.email=b@b commit -qm base

( source $OCAK/setup_opencode.sh; build_config > "$OUT/home/.config/opencode/opencode.jsonc" )
cp $OCAK/opencode_AGENTS.md "$OUT/home/.config/opencode/AGENTS.md"
MODEL=pc/$(source $OCAK/ocak.env; echo "$AGENT_MODEL")  # the Pi router is not updated yet

t0=$(date +%s)
cd "$OUT/repo" || exit 1
HOME=$OUT/home timeout "$TIMEOUT_S" $BIN run --standalone --auto --format json -m "$MODEL" "$QUESTION" \
  > "$OUT/main.jsonl" 2> "$OUT/main.err"
echo "exit=$? wall_s=$(( $(date +%s) - t0 )) model=$MODEL" | tee "$OUT/summary.txt"
git status --short
python3 -I /home/aspendos/claude_zone/odana/scratch/oc_bench_text.py "$OUT/main.jsonl" | tee "$OUT/answer.md"
