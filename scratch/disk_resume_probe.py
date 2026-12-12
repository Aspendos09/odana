"""Does a conversation continue after its server was killed? (ARCHITECTURE 4.7.4)

Runs in Windows Python against the Windows server. A long first turn hides two
numbers in filler text; the server is killed once the chat is on disk and
started again; the second turn asks for one of the numbers. Prints cached
tokens, times and the server's disk lines, and the same second turn on a server
without the disk cache for comparison.

Usage: py disk_resume_probe.py SERVER.exe MODEL.gguf CACHE_DIR WORDS [server flags...]
WORDS: filler words of the first turn (~1.3 tokens each). CACHE_DIR must not
exist; it is deleted at the end.
"""

import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PORT = 5990
SAVE_TIMEOUT_S = 120


def start(flags: list[str]) -> subprocess.Popen:
    proc = subprocess.Popen(
        [EXE, MODEL, "--port", str(PORT), *FLAGS, *flags],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    for line in proc.stdout:
        if line.startswith(("start ", "disk cache")):
            print("  ", line.strip())
        if "listening on http://" in line:
            return proc
    raise SystemExit("server did not start")


def ask(messages: list[dict]) -> dict:
    body = {"messages": messages, "temperature": 0, "max_tokens": 400}
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(request, timeout=1200) as response:
        reply = json.loads(response.read())
    usage = reply["usage"]
    message = reply["choices"][0]["message"]
    print(
        f"   {time.monotonic() - t0:.1f} s, prompt={usage['prompt_tokens']} "
        f"cached={usage['prompt_tokens_details']['cached_tokens']} "
        f"answer={(message.get('content') or '')[-160:]!r}"
    )
    return message


def stop(proc: subprocess.Popen) -> None:
    proc.kill()
    out, _ = proc.communicate(timeout=30)
    for line in out.splitlines():
        if line.startswith(("save ", "disk ", "park ", "resume ")) or " cache=" in line:
            print("  ", line[:330])


EXE, MODEL, folder, words, *FLAGS = sys.argv[1:]
cache = Path(folder)
if cache.exists():
    raise SystemExit(f"{cache} exists already")
filler = [f"item{i} is stored on shelf {i % 97}." for i in range(int(words) // 6)]
filler.insert(len(filler) // 3, "The blue door code is 48213.")
filler.insert(2 * len(filler) // 3, "The red door code is 90577.")
first = [{"role": "user", "content": " ".join(filler) + " What is the blue door code? Only the number."}]
disk = ["--cache-disk", str(cache)]
try:
    print("turn 1, then kill")
    proc = start(disk)
    answer = ask(first)
    t0 = time.monotonic()
    while not list(cache.glob("*.meta")):
        if time.monotonic() - t0 > SAVE_TIMEOUT_S:
            stop(proc)
            raise SystemExit("not saved")
        time.sleep(0.2)
    size = sum(p.stat().st_size for p in cache.iterdir()) / 2**20
    print(f"   saved {time.monotonic() - t0:.1f} s after the reply, {size:.0f} MB")
    stop(proc)
    assistant = {k: answer[k] for k in ("role", "content", "reasoning_content") if answer.get(k)}
    second = first + [assistant, {"role": "user", "content": "And the red one? Only the number."}]
    for name, flags in (("turn 2 after restart, disk cache", disk), ("turn 2, no disk cache", [])):
        print(name)
        proc = start(flags)
        ask(second)
        if flags:
            # A later save replaces the chat's meta file: the rename-over path.
            time.sleep(5)
            print("   files:", len(list(cache.glob("*.meta"))), "meta,", len(list(cache.glob("*.rows"))), "rows")
        stop(proc)
finally:
    shutil.rmtree(cache, ignore_errors=True)
