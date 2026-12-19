#!/bin/bash
# OpenCode V2 + Inkling (odana via llama-swap) on the ocak "is there a bug?"
# task. Each run works on a fresh copy of the ocak repo under /tmp/oc_bench.
#
# Usage: oc_bench.sh ARM RUN_ID [SAMPLING]
#   ARM      plain   - one session, the owner's question as is
#            rules   - one session, AGENTS.md review rules + notes file
#            perfile - harness drives one fresh session per file, appends the
#                      answers to REVIEW_NOTES.md, then one merge session
#   SAMPLING server (default; model card: temp 1.0, no filters) or
#            tight (temperature 0.6, min_p 0.05 in the request body)
set -u
ARM=$1 RUN=$2 SAMPLING=${3:-server}
export PATH=$HOME/.opencode/bin:$PATH OPENCODE_DISABLE_FREE_MODELS=1
SRC=/tmp/oc_bench/ocak_src_snapshot
MODEL_ID=${MODEL_ID:-inkling-2-mini}   # llama-swap profile (e.g. inkling-2-mini-iq3)
OUT=/tmp/oc_bench/${MODEL_ID}_${ARM}_${SAMPLING}_${RUN}
WORK=$OUT/repo
RUN_TIMEOUT_S=3600   # one single-session run; a stuck model must not block the matrix
FILE_TIMEOUT_S=1200  # one per-file session
MODEL=local/$MODEL_ID
QUESTION="Bu repoda bir hata var mı?"
REVIEW_FILES="embed_failover.py egress_proxy.py safe_search_proxy.py test_router.py test_safe_search.py deploy_odana.sh setup_rpi.sh setup_pc.ps1 llama-swap-pc.yaml llama-swap-pc-odana.yaml llama-swap-rpi.yaml ocak.env home_hub.html"

rm -rf "$OUT"; mkdir -p "$OUT"
rsync -a --exclude .git "$SRC/" "$WORK/"
git -C "$WORK" init -q && git -C "$WORK" add -A && git -C "$WORK" -c user.name=b -c user.email=b@b commit -qm base
mkdir -p "$WORK/.opencode"

write_project_config() {  # $1: extra permissions JSON (may be empty)
  local body=''
  [ "$SAMPLING" = tight ] && body='"body": { "temperature": 0.6, "min_p": 0.05 },'
  cat > "$WORK/.opencode/opencode.jsonc" <<EOF
{
  "\$schema": "https://opencode.ai/config.json",
  "providers": { "local": { "models": { "$MODEL_ID": { $body "limit": { "context": 65536, "output": 8192 } } } } }
  $1
}
EOF
}

run_session() {  # $1 log name, $2 timeout s, $3 prompt
  local t0=$(date +%s)
  ( cd "$WORK" && timeout "$2" opencode run --standalone --archived --auto --format json -m "$MODEL" "$3" \
      > "$OUT/$1.jsonl" 2> "$OUT/$1.err" )
  echo "$1 exit=$? wall_s=$(( $(date +%s) - t0 ))" >> "$OUT/summary.txt"
}

case "$ARM" in
  plain)
    write_project_config ''
    run_session main $RUN_TIMEOUT_S "$QUESTION" ;;
  rules)
    cp /home/aspendos/claude_zone/odana/scratch/oc_review_AGENTS.md "$WORK/AGENTS.md"
    git -C "$WORK" add -A && git -C "$WORK" -c user.name=b -c user.email=b@b commit -qm rules
    write_project_config ',"permissions": [ { "action": "edit", "resource": "*", "effect": "deny" }, { "action": "edit", "resource": "REVIEW_NOTES.md", "effect": "allow" } ]'
    run_session main $RUN_TIMEOUT_S "$QUESTION" ;;
  perfile)
    write_project_config ',"permissions": [ { "action": "edit", "resource": "*", "effect": "deny" } ]'
    : > "$OUT/REVIEW_NOTES.md"
    for f in $REVIEW_FILES; do
      n=$(wc -l < "$WORK/$f")
      run_session "file_$f" $FILE_TIMEOUT_S "Review ONLY the file $f ($n lines) for real bugs: logic errors, wrong error handling, crashes, security problems, config mistakes. Read it in ranges of at most 200 lines. You may grep other files to check how something is used, but do not review them. Do not edit anything. Final answer format, nothing else: one line per finding as '- $f:L<line>: <bug> | evidence: <short code quote> | severity: high/med/low', or '- $f: no findings'."
      python3 -I /home/aspendos/claude_zone/odana/scratch/oc_bench_text.py "$OUT/file_$f.jsonl" | sed "1i ## $f" >> "$OUT/REVIEW_NOTES.md"
      echo >> "$OUT/REVIEW_NOTES.md"
    done
    cp "$OUT/REVIEW_NOTES.md" "$WORK/REVIEW_NOTES.md"
    run_session main $RUN_TIMEOUT_S "REVIEW_NOTES.md holds per-file bug findings for this repo, written by earlier reviewers who each saw only one file. Read REVIEW_NOTES.md. For each high or med finding, open the cited lines (ranges of at most 60 lines) and keep it only if the code really has that bug. Then answer the question '$QUESTION' in Turkish: list the confirmed bugs, most severe first, each with file:line and a one-sentence reason." ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
python3 -I /home/aspendos/claude_zone/odana/scratch/oc_bench_stats.py "$OUT" | tee -a "$OUT/summary.txt"
