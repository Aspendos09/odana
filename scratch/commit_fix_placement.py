"""Fixes lines that commit_cache_units.py put a few lines off (zero-context hunks
applied after a skipped hunk): stages the working file minus the other session's
tokenizer hunks, built by text replacement, and commits that.
"""

import subprocess
from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/odana")
BASE = "32b5c68"  # before both commits: holds the original text of the skipped hunks


def git(*args: str, stdin: str | None = None) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, input=stdin, text=True, capture_output=True)
    if r.returncode:
        raise SystemExit(f"git {' '.join(args[:3])}: {r.stderr}")
    return r.stdout


def section(text: str, start: str, end: str) -> str:
    a = text.index(start)
    return text[a : text.index(end, a)]


def stage(path: str, skipped: tuple[str, str] | None) -> None:
    """skipped = (start, end) marks around the other session's hunk."""
    text = (ROOT / path).read_text(encoding="utf-8")
    if skipped:
        old = section(git("show", f"{BASE}:{path}"), *skipped)
        text = text.replace(section(text, *skipped), old)
    blob = git("hash-object", "-w", "--stdin", stdin=text).strip()
    git("update-index", "--cacheinfo", f"100644,{blob},{path}")


if git("diff", "--cached", "--name-only").strip():
    raise SystemExit("something is already staged")
stage("build.zig", None)
stage("docs/ARCHITECTURE.md", ("- **Parçalar:** `quants` (Q4_K, Q6_K", "- **C arayüzü:** `odana_model_load`"))
stage("docs/PENDING_CHECKS.md", ("Olası sebepler", "Yapılacaklar (sırayla):"))
print(git("diff", "--cached", "--stat"))
git("commit", "-F", "-", stdin="Docs, build: put the last two commits' lines in their place\n\n"
    "Partial staging had placed some of them a few lines off. No code change.\n\n"
    "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n")
print("left in the working tree:")
print(git("diff", "-U0", "--", "build.zig", "docs/ARCHITECTURE.md", "docs/PENDING_CHECKS.md"))
print(git("diff", "-U0", BASE, "HEAD", "--stat"))
