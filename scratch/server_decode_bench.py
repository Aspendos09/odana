"""Server-path decode speed: interleaved A/B of odana_server executables.

Starts each Windows odana_server.exe in turn (Inkling 2 Mini, --vulkan --fast
--kv-q8), sends one streamed chat request (long context + coding question,
temperature 0, max_tokens TOKENS, usage included), and reports decode tok/s
= (completion_tokens - 1) / (time of last content chunk - time of first).
The prompt is fresh per server start, so prefill is not cached.

usage: .venv/bin/python scratch/server_decode_bench.py [--rounds 3]
         [--tokens 300] [--temperature 0] EXE [EXE...]
EXE paths are Linux paths (/mnt/e/...); the model path is a Windows path.
"""

import argparse
import json
import socket
import statistics
import subprocess
import time
import urllib.request

MODEL = r"E:\local-llm\models\inkling-2-mini-mainline\Inkling-2-Mini-UD-IQ2_XXS.gguf"
PORT = 18093
FILLER = "The quick brown fox jumps over the lazy dog. " * 620  # ~7.4K tokens (RESEARCH 23)
QUESTION = "Ignore the text above. Write a Python red-black tree with insert, delete and search, with comments."
READY_TIMEOUT_S = 300


def wait_ready(proc: subprocess.Popen) -> None:
    """Blocks until the server prints its listening line."""
    deadline = time.time() + READY_TIMEOUT_S
    for line in proc.stdout:
        if "listening on" in line:
            return
        if time.time() > deadline:
            break
    raise RuntimeError("server did not start")


def one_request(tokens: int, temperature: float) -> tuple[float, int]:
    """Sends the streamed request; returns (decode tok/s, completion tokens)."""
    body = {
        "messages": [{"role": "user", "content": FILLER + "\n\n" + QUESTION}],
        "temperature": temperature,
        "max_tokens": tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    first = last = None
    completion = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                completion = ev["usage"]["completion_tokens"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
    if not first or last == first or completion < 2:
        return 0.0, completion
    return (completion - 1) / (last - first), completion


def run(exe: str, tokens: int, temperature: float) -> tuple[float, int]:
    """Starts exe, measures one request, stops it."""
    proc = subprocess.Popen(
        [exe, MODEL, "--port", str(PORT), "--vulkan", "--fast", "--kv-q8", "--ctx", "16384"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        wait_ready(proc)
        return one_request(tokens, temperature)
    finally:
        proc.kill()
        rest = proc.stdout.read()
        for line in rest.splitlines():
            if "TIMING" in line:
                print("   ", line, flush=True)
        proc.wait()
        time.sleep(2)  # let the GPU and port settle


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exes", nargs="+")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.0)
    a = ap.parse_args()
    res = {e: [] for e in a.exes}
    for r in range(a.rounds):
        for e in a.exes:
            tps, n = run(e, a.tokens, a.temperature)
            res[e].append(tps)
            print(f"round {r} {e}: {tps:.2f} tok/s ({n} tokens)", flush=True)
    for e, v in res.items():
        print(f"median {e}: {statistics.median(v):.2f} tok/s  runs {[round(x, 2) for x in v]}")


if __name__ == "__main__":
    main()
