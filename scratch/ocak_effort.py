"""ocak: the coding agent thinks little (AGENT_EFFORT), small subagent tasks,
findings written down at once."""

from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/ocak")


def edit(name, pairs):
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:80]!r}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


edit("ocak.env", [("AGENT_CTX=81920", """AGENT_CTX=81920
# Ajan modelinin düşünme seviyesi (reasoning_effort: none, minimal, low, medium, high). 8 hata
# ekilmiş 8 dosyada low 15/16 (iki koşu), medium 5/8 buldu; medium üç dosyada düşünmekten
# cevaba gelemedi (2026-12-12). Boş bırakılırsa sunucunun varsayılanı (high).
AGENT_EFFORT=low""")])
edit("setup_opencode.sh", [
    ('MODELS=("${AGENT_MODEL}:${AGENT_CTX}:16384" ',
     '# Dördüncü alan (isteğe bağlı) düşünme seviyesi; alt ajanlar da aynısını kullanır.\n'
     'MODELS=("${AGENT_MODEL}:${AGENT_CTX}:16384:${AGENT_EFFORT:-}" '),
    ("  local models=\"\" entry name ctx out\n", "  local models=\"\" entry name ctx out effort settings\n"),
    ("IFS=: read -r name ctx out <<<\"$entry\"\n",
     "IFS=: read -r name ctx out effort <<<\"$entry\"\n"
     "    settings=\"\"\n"
     "    [[ -n \"$effort\" ]] && settings=\", \\\"settings\\\": { \\\"reasoningEffort\\\": \\\"$effort\\\" }\"\n"),
    ('\\"output\\": $out } },\n', '\\"output\\": $out }$settings },\n'),
    ('"ad:bağlam" ekle.', '"ad:bağlam:cevap sınırı[:düşünme]" ekle.'),
])
edit("opencode_AGENTS.md", [
    ("""7. Passing syntax checks""", """   A module that is missing from the repository is ONE finding: note it once,
   do not search for it.
7. Passing syntax checks"""),
    ("""10. Subagents: name the files to work on and a notes file of its own,
    `.opencode/notes-<topic>.md`, in the task you give. Copy what it found
    into NOTES.md yourself. If you ARE a subagent: work only on the files in
    your task, never write to `.opencode/NOTES.md`, and end with your findings
    (file:line, what, why).
""", """10. Subagents: they run one after another, so use them to keep contexts
    small, not to save time. Give each at most 6 files, by name, and a notes
    file of its own, `.opencode/notes-<topic>.md`. Copy what it found into
    NOTES.md yourself and tick its files. If you ARE a subagent: work only on
    the files in your task, append each finding to your notes file as soon as
    you have it (the session may be cut off), never write to
    `.opencode/NOTES.md`, and end with your findings (file:line, what, why).
"""),
])
print("ok")
