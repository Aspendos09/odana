"""One-off edit of ocak/setup_opencode.sh + ocak.env: long-task settings.

Each replacement must match exactly once; nothing is written otherwise.
"""

from pathlib import Path

OCAK = Path("/home/aspendos/claude_zone/ocak")
EDITS = {
    "setup_opencode.sh": [
        (
            "#      Bulut sağlayıcıları politika ile kapalıdır, güncelleme/paylaşım kapalıdır.\n",
            "#      Bulut sağlayıcıları politika ile kapalıdır, güncelleme/paylaşım kapalıdır.\n"
            "#   3. Uzun görev kurallarını (opencode_AGENTS.md) ~/.config/opencode/AGENTS.md olarak koyar.\n"
            "#      Orada başka bir AGENTS.md varsa dokunmaz, uyarır.\n",
        ),
        (
            'MODELS=("${AGENT_MODEL}:${AGENT_CTX}" "qwen3.5-9b:32768" "qwen3.5-9b-128k:131072")\n'
            "OUTPUT_TOKENS=8192  # tek yanıt üst sınırı; 64K'da okumaya yer bırakır\n",
            "# Üçüncü alan tek yanıt üst sınırı (token, düşünme dahil). Inkling'de 8192 yetmedi: düşünme ya da\n"
            "# özet sınıra çarpınca OpenCode oturumu kapatıyor (2026-12-12). 16384 = sunucudaki --max-tokens.\n"
            'MODELS=("${AGENT_MODEL}:${AGENT_CTX}:16384" "inkling-2-mini:65536:16384"\n'
            '        "qwen3.5-9b:32768:8192" "qwen3.5-9b-128k:131072:16384")\n'
            "# Bağlamın boş tutulan payı; dolunca özet çıkarılır. Bir büyük araç çıktısı + cevap sığmalı.\n"
            'COMPACTION_BUFFER="25%"\n'
            "# Tek araç çıktısının sınırı: büyük bir dosya bağlamın yarısını tek seferde doldurmasın.\n"
            "TOOL_OUTPUT_LINES=400\n"
            "TOOL_OUTPUT_BYTES=24576\n",
        ),
        ('  local models="" entry name ctx\n', '  local models="" entry name ctx out\n'),
        (
            "    name=${entry%%:*}; ctx=${entry##*:}\n",
            "    IFS=: read -r name ctx out <<<\"$entry\"\n",
        ),
        ('\\"output\\": $OUTPUT_TOKENS }', '\\"output\\": $out }'),
        (
            '  "agents": { "compaction": { "model": "ocak/${AGENT_MODEL}" } },\n',
            "  // background: false -> sunucu tek istek işler; arka planda yazılan özet asıl isteği\n"
            "  // 75-190 s bekletiyordu (oturum süresinin üçte biri, 2026-12-12 ölçümü).\n"
            '  "compaction": { "auto": true, "background": false, "buffer": "${COMPACTION_BUFFER}" },\n'
            '  "tool_output": { "max_lines": ${TOOL_OUTPUT_LINES}, "max_bytes": ${TOOL_OUTPUT_BYTES} },\n',
        ),
        (
            "install_here() {  # $1: config text\n",
            "install_here() {  # $1: config text, $2: AGENTS.md text\n",
        ),
        (
            '  "$HOME/.opencode/bin/opencode" --version\n',
            '  local rules="$HOME/.config/opencode/AGENTS.md"\n'
            '  if [[ -f "$rules" && "$(head -1 "$rules")" != "$(head -1 <<<"$2")" ]]; then\n'
            '    echo "UYARI: $rules sana ait görünüyor, dokunulmadı. Uzun görev kuralları: opencode_AGENTS.md" >&2\n'
            "  else\n"
            '    printf \'%s\\n\' "$2" > "$rules"\n'
            "  fi\n"
            '  "$HOME/.opencode/bin/opencode" --version\n',
        ),
        (
            "CONFIG=$(build_config)\n",
            'CONFIG=$(build_config)\nRULES=$(<"$SCRIPT_DIR/opencode_AGENTS.md")\n',
        ),
        (
            "install_here $(printf '%q' \"$CONFIG\")\n",
            "install_here $(printf '%q' \"$CONFIG\") $(printf '%q' \"$RULES\")\n",
        ),
        ('  install_here "$CONFIG"\n', '  install_here "$CONFIG" "$RULES"\n'),
    ],
    "ocak.env": [
        ("AGENT_MODEL=inkling-2-mini\n", "AGENT_MODEL=inkling-2-mini-96k\n"),
        ("AGENT_CTX=65536\n", "AGENT_CTX=98304\n"),
    ],
}

done = {}
for name, edits in EDITS.items():
    text = (OCAK / name).read_text(encoding="utf-8")
    for old, new in edits:
        count = text.count(old)
        if count != 1:
            raise SystemExit(f"{name}: {count} matches for {old[:70]!r}")
        text = text.replace(old, new)
    done[name] = text
for name, text in done.items():
    (OCAK / name).write_text(text, encoding="utf-8")
print("patched", list(done))
