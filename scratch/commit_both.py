"""First commit of ocak (after its tests) and this session's leftovers in odana
(the other session's tokenizer work stays uncommitted). Never pushes."""

import subprocess
from pathlib import Path

ODANA, OCAK = Path("/home/aspendos/claude_zone/odana"), Path("/home/aspendos/claude_zone/ocak")
TRAILER = "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"


def run(cwd: Path, *args: str, stdin: str | None = None) -> str:
    r = subprocess.run(args, cwd=cwd, input=stdin, text=True, capture_output=True)
    if r.returncode:
        raise SystemExit(f"{' '.join(args[:4])}: {r.stdout[-800:]}{r.stderr[-800:]}")
    return r.stdout


def identity() -> list[str]:
    """odana's author identity, for ocak, which has none configured."""
    out = []
    for key in ("user.name", "user.email"):
        out += ["-c", f"{key}={run(ODANA, 'git', 'config', key).strip()}"]
    return out


# --- ocak
print(run(OCAK, str(ODANA / ".venv/bin/pytest"), "-q", "-p", "no:cacheprovider").splitlines()[-1])
for script in ("setup_rpi.sh", "setup_opencode.sh", "deploy_odana.sh", "agent_review.sh"):
    run(OCAK, "bash", "-n", script)
run(OCAK, "git", "add", ".gitignore", "EV_LLM_KURULUM_DOKUMANTASYONU.md", "ODANA_ENTEGRASYON.md", "RASPBERRY_PI_REHBERI.md",
    "README.md", "agent_review.sh", "deploy_odana.sh", "egress_proxy.py", "embed_failover.py", "home_hub.html",
    "llama-swap-pc-odana.yaml", "llama-swap-pc.yaml", "llama-swap-rpi.yaml", "ocak.env", "opencode-hidden.vbs",
    "opencode_AGENTS.md", "opencode_ac.ps1", "page_reader.py", "safe_search_proxy.py", "setup_opencode.sh", "setup_pc.ps1",
    "setup_rpi.sh", "test_page_reader.py", "test_router.py", "test_safe_search.py")
run(OCAK, "git", *identity(), "commit", "-F", "-", stdin="Home LLM network: PC + Raspberry Pi 5\n\n"
    "llama-swap profiles (odana on the PC, llama.cpp on the Pi), Open WebUI setup,\n"
    "router with failover and game mode, safe search that reads pages, Home Hub,\n"
    "OpenCode setup, docs and tests." + TRAILER)
print(run(OCAK, "git", "log", "--stat", "--oneline", "-1").splitlines()[0], "|", run(OCAK, "git", "status", "--short") or "clean")

# --- odana
if run(ODANA, "git", "diff", "--cached", "--name-only").strip():
    raise SystemExit("odana: something is already staged")
doc, marks = "docs/PENDING_CHECKS.md", ("Olası sebepler", "Yapılacaklar (sırayla):")


def section(text: str) -> str:
    a = text.index(marks[0])
    return text[a : text.index(marks[1], a)]


mine = (ODANA / doc).read_text(encoding="utf-8")
mine = mine.replace(section(mine), section(run(ODANA, "git", "show", f"HEAD:{doc}")))
blob = run(ODANA, "git", "hash-object", "-w", "--stdin", stdin=mine).strip()
run(ODANA, "git", "update-index", "--cacheinfo", f"100644,{blob},{doc}")
run(ODANA, "git", "add", "scratch/home_scenario.py", "scratch/disk_resume_probe.py", "scratch/disk_swap_probe.ps1")
print(run(ODANA, "git", "diff", "--cached", "--stat"))
run(ODANA, "git", "commit", "-F", "-", stdin="Pending checks: forced-compaction agent run, slow disk loads; the probes behind them" + TRAILER)
print(run(ODANA, "git", "log", "--oneline", "-5"))
print(run(ODANA, "git", "status", "--short", "--untracked-files=no"))
