"""Writes the T3 golden file for Qwen3.5-4B from llama.cpp (ARCHITECTURE 8.0.1).

What it computes: for a few fixed prompts (English and Turkish, raw text and
chat-formatted), llama.cpp's greedy continuation (first N_PREDICT tokens) and,
at every generated position, its top-20 candidate token ids with their
probabilities (softmax of the raw logits: n_probs with temperature 0, before
any sampler touches them). Prompts are tokenized by llama.cpp itself
(/tokenize) and stored as token ids, so the test feeds both engines the same
ids and tokenizer differences stay out of the comparison.

Inputs: the model in ~/models (never copied; Windows
llama-server reads it over \\\\wsl.localhost), the Windows llama-server build.
Output: tests/golden/qwen35-4b-q4km.json with the llama.cpp version, backend,
model file name, size and SHA-256 prefix.

How it runs (from WSL; the server is a Windows .exe started through interop,
and requests go through Windows curl.exe because WSL's NAT network cannot
reach the Windows loopback):
    .venv/bin/python scratch/qwen35_golden.py
llama.cpp runs on its CPU backend (--device none): deterministic and free of
the GPU the owner may be using.

Extending: another model is another MODEL/OUT pair and the same prompts; more
prompts only grow the JSON (~4 KB per prompt at 64 tokens).
"""

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODEL = Path.home() / "models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf"
SERVER = Path("/mnt/e/local-llm/bin/llama-server.exe")
CURL = "curl.exe"  # Windows curl, reaches the Windows loopback
OUT = REPO / "tests/golden/qwen35-4b-q4km.json"
PORT = 8771  # away from llama-swap's ports
CONTEXT = 2048  # prompts + 64 tokens fit easily
N_PREDICT = 64
TOP = 20
SHA_PREFIX_CHARS = 16  # enough to tell model files apart
HEALTH_TIMEOUT_S = 300  # loading 2.7 GB over \\wsl.localhost is slow
SCHEMA_VERSION = 1

CHAT = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
PROMPTS = {
    "en_capital": "The capital of France is",
    "en_story": "Once upon a time, in a small village by the sea, there lived",
    "tr_capital": "Türkiye'nin başkenti",
    "tr_chat": CHAT.format("Kısaca açıkla: fotosentez nedir?"),
}


def windows_path(path: Path) -> str:
    return subprocess.run(
        ["wslpath", "-w", str(path)], check=True, capture_output=True, text=True
    ).stdout.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def request(path: str, body: dict | None = None) -> dict:
    """GET (body None) or POST JSON to the server through Windows curl."""
    command = [CURL, "-s", "--fail", f"http://127.0.0.1:{PORT}{path}"]
    data = None
    if body is not None:
        command += ["-H", "Content-Type: application/json", "--data-binary", "@-"]
        data = json.dumps(body).encode()
    result = subprocess.run(command, input=data, capture_output=True, check=True)
    return json.loads(result.stdout)


def wait_healthy(server: subprocess.Popen) -> None:
    deadline = time.monotonic() + HEALTH_TIMEOUT_S
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"llama-server exited with {server.returncode}")
        try:
            if request("/health").get("status") == "ok":
                return
        except (subprocess.CalledProcessError, json.JSONDecodeError):
            pass
        time.sleep(2)
    raise TimeoutError("llama-server did not become healthy")


def stop_server(server: subprocess.Popen) -> None:
    """Stops only our llama-server (found by its --port in the command line):
    other llama-server processes (llama-swap's) are left alone. Ending the
    interop proxy alone does not always end the Windows process."""
    server.terminate()
    script = (
        "Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | "
        f"Where-Object {{ $_.CommandLine -like '*--port {PORT}*' }} | "
        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
    )
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], check=False)


def golden_for(text: str) -> dict:
    tokens = request(
        "/tokenize", {"content": text, "add_special": False, "parse_special": True}
    )["tokens"]
    response = request(
        "/completion",
        {
            "prompt": tokens,
            "n_predict": N_PREDICT,
            "temperature": 0,
            "n_probs": TOP,
            "cache_prompt": False,
            "return_tokens": True,
        },
    )
    positions = []
    for entry in response["completion_probabilities"]:
        top = entry["top_logprobs"]
        positions.append(
            {
                "token": entry["id"],
                "top_ids": [t["id"] for t in top],
                "top_probs": [round(math.exp(t["logprob"]), 6) for t in top],
            }
        )
    assert [p["token"] for p in positions] == response["tokens"]
    return {"text": text, "prompt_ids": tokens, "positions": positions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--server", type=Path, default=SERVER)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    version = subprocess.run(
        [str(args.server), "--version"], capture_output=True, text=True
    )
    command = [
        str(args.server),
        "-m",
        windows_path(args.model),
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "-c",
        str(CONTEXT),
        "-np",
        "1",
        "-ngl",
        "0",
        "--device",
        "none",
    ]
    server = subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        wait_healthy(server)
        prompts = {name: golden_for(text) for name, text in PROMPTS.items()}
        props = request("/props")
    finally:
        stop_server(server)
    golden = {
        "schema_version": SCHEMA_VERSION,
        "llama_cpp": (version.stdout + version.stderr).strip().splitlines(),
        "llama_cpp_build_info": props.get("build_info", ""),
        "backend": "llama.cpp CPU (--device none -ngl 0)",
        "request": {"temperature": 0, "n_probs": TOP, "n_predict": N_PREDICT},
        "model_file": args.model.name,
        "model_size": args.model.stat().st_size,
        "model_sha256_prefix": sha256(args.model)[:SHA_PREFIX_CHARS],
        "prompts": prompts,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
