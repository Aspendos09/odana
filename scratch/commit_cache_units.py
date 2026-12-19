"""Two commits from a shared working tree: IQ4_NL, then the server's chat cache.

Only named files are staged; of files that hold work of both units (or of another
session: the tokenizer), only the hunks that match. Refuses to run when something
is already staged. usage: commit_cache_units.py [--dry]
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/odana")
DRY = "--dry" in sys.argv
TRAILER = "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"


def git(*args: str, stdin: str | None = None) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, input=stdin, text=True, capture_output=True)
    if r.returncode:
        raise SystemExit(f"git {' '.join(args[:3])}: {r.stderr}")
    return r.stdout


def stage_hunks(path: str, wanted) -> None:
    """Stages the zero-context hunks of path whose text wanted() accepts."""
    diff = git("diff", "-U0", "--", path)
    head, *hunks = re.split(r"(?m)^(?=@@ )", diff)
    kept = [h for h in hunks if wanted(h)]
    for h in hunks:
        if h not in kept:
            print(f"  left out of {path}: {h.splitlines()[0]}  {h.splitlines()[-1][:60]}")
    git("apply", "--cached", "--unidiff-zero", "-", stdin=head + "".join(kept))


def commit(message: str) -> None:
    print(git("diff", "--cached", "--stat"))
    if DRY:
        return
    git("commit", "-F", "-", stdin=message + TRAILER)


if git("diff", "--cached", "--name-only").strip():
    raise SystemExit("something is already staged")

git("add", "native/vulkan/shaders/moe_dec.comp", "native/vulkan/shaders/quant_decode.glsl",
    "native/vulkan/vk_backend.h", "native/vulkan/vk_internal.h", "native/vulkan/vk_pipelines.cpp",
    "tests/test_vk_moe.py", "tests/test_vk_quant_types.py")
stage_hunks("build.zig", lambda h: "iq4_nl" in h)
stage_hunks("docs/ARCHITECTURE.md", lambda h: "IQ4_NL (20" in h)
commit("Vulkan: IQ4_NL tensors\n\n"
       "Used by 4 layers of Inkling 2 Mini UD-IQ3_XXS (and more in other files).\n"
       "Same kernels as MXFP4; the decode kernel looks up two int8 values per byte.")
if DRY:
    git("reset", "-q")

git("add", "core/models/inkling2.cpp", "core/models/inkling2.h", "core/models/kv_rows.h",
    "core/models/model.h", "core/models/qwen35.cpp", "core/models/qwen35.h", "native/engine/engine.h",
    "native/server/chat_api.cpp", "native/server/chat_api.h", "native/server/chat_store.cpp",
    "native/server/chat_store.h", "native/server/http.cpp", "native/server/http.h",
    "native/server/main.cpp", "native/server/metrics.cpp", "native/server/metrics.h",
    "tests/test_server_http.py", "tests/test_server_cache_disk.py")
stage_hunks("build.zig", lambda h: "chat_store.cpp" in h)
stage_hunks("docs/ARCHITECTURE.md", lambda h: "tokenizer.ggml.pre" not in h and "açgözlü seçim" not in h and "IQ4_NL (20" not in h)
stage_hunks("docs/PENDING_CHECKS.md", lambda h: "OpenCode V2" in h)
commit("Server: keep several chats, in RAM and on disk\n\n"
       "Subagents and other users no longer cost a chat its cache: up to 4 set-aside\n"
       "chats (--cache-ram MB), each with its last two resume points and its end\n"
       "state. With --cache-disk DIR, idle chats are also saved, so one goes on after\n"
       "the process was stopped. Home scenario on the RX 6700 XT, together with one\n"
       "llama-swap process per model: 72.0 s -> 27.8 s.")
if DRY:
    git("reset", "-q")
print(git("log", "--oneline", "-3"))
print(git("status", "--short", "--untracked-files=no"))
