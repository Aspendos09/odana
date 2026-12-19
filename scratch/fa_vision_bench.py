"""Times FullAttention at Inkling 2 Mini's 1024x768 shape (1977 tokens, 16
heads of 64) through odana_kernel_check --full-attention --repeat --profile.

usage: .venv/bin/python scratch/fa_vision_bench.py EXE_DIR [names...]
Each name is EXE_DIR/<name>.exe; names run interleaved for ROUNDS rounds.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import gguf_builder as gb  # noqa: E402

N, HEADS, D = 1977, 16, 64
REPEATS = 50
ROUNDS = 3


def win(p: Path) -> str:
    return subprocess.check_output(["wslpath", "-w", str(p)], text=True).strip()


def main() -> None:
    exe_dir = Path(sys.argv[1])
    names = sys.argv[2:]
    work = exe_dir / "fa_bench"
    work.mkdir(exist_ok=True)
    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.kv("attn.heads", gb.U32, HEADS)
    g.kv("attn.kv_heads", gb.U32, HEADS)
    g.kv("attn.head_dim", gb.U32, D)
    (work / "w.gguf").write_bytes(g.build(data=b""))
    x = np.random.default_rng(1).standard_normal((N, 3 * HEADS * D)).astype("<f4")
    (work / "x.bin").write_bytes(x.tobytes())
    for r in range(ROUNDS):
        for name in names:
            out = subprocess.run(
                [str(exe_dir / f"{name}.exe"), win(work / "w.gguf"), win(work / "x.bin"),
                 str(N), win(work / "y.bin"), "--vulkan", "--fast", "--full-attention",
                 "--repeat", str(REPEATS), "--profile"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ).stdout
            line = next((l for l in out.splitlines() if "full_attention" in l), out[-300:])
            print(f"round {r} {name:12s} {line}")


if __name__ == "__main__":
    main()
