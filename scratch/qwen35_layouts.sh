#!/usr/bin/env bash
# Compares the Qwen3.5 GGUF tensor layouts of the base 4B and uLog-Doctor v3
# (headers only): DeltaNet block 0, attention block 3, the MTP block 32.
M=~/claude_zone/ulog_doctor/data/models
PY=~/claude_zone/odana/.venv/bin/python
H=~/claude_zone/odana/scratch/qwen35_header.py
v3=$M/ulog-doctor-qwen3.5-4b-v3/uLog-Doctor-Qwen3.5-4B-v3.Q4_K_M.gguf
base=$(ls $M/qwen3.5-4b/*.gguf | grep -v mmproj | head -1)
echo "== v3"
$PY $H "$v3" 2>&1 | grep -E '^blk\.(0|3|32)\.|^(output|token_embd)'
echo "== base: $base"
$PY $H "$base" 2>&1 | grep -E '^blk\.(0|3)\.|block_count|nextn'
