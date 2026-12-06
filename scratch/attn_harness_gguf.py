"""Writes an odana_kernel_check --rel-attention harness at Inkling 2 Mini's
decode shape (RESEARCH 21): 24 query heads, 8 KV heads, extent 1024, and
either a sliding window of 1024 (ring 1100) or full attention, with random
inputs for POSITIONS decode steps.

Usage: python3 scratch/attn_harness_gguf.py OUT_DIR POSITIONS [sliding|full]
Writes OUT_DIR/attn_<case>.gguf and OUT_DIR/attn_x_<POSITIONS>.bin.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import gguf_builder as gb  # noqa: E402

HEADS, KV_HEADS, HEAD_DIM, N_REL, EXTENT = 24, 8, 128, 16, 1024
F32 = 0


def main(out_dir: str, positions: int, case: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    window, ring = (1024, 1100) if case == "sliding" else (0, positions)
    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.kv("rel.kv_heads", gb.U32, KV_HEADS)
    g.kv("rel.window", gb.U32, window)
    g.kv("rel.ring", gb.U32, ring)
    data = b""
    for name, shape in [("q_clip", (HEADS, HEAD_DIM)), ("r_clip", (HEADS, N_REL)),
                        ("rel_bias", (EXTENT, N_REL))]:
        values = rng.uniform(0.5, 1.5, shape).astype("<f4")
        data += b"\0" * (gb.align(len(data), gb.DEFAULT_ALIGNMENT) - len(data))
        g.tensor(name.encode(), list(reversed(shape)), F32, len(data))
        data += values.tobytes()
    (out / f"attn_{case}.gguf").write_bytes(g.build(data=data))
    cols = HEADS * (HEAD_DIM + N_REL + 1) + 2 * KV_HEADS * HEAD_DIM
    x = (rng.standard_normal((positions, cols)) * 2.0).astype("<f4")
    (out / f"attn_x_{positions}.bin").write_bytes(x.tobytes())


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "sliding")
