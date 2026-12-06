"""Writes an Inkling 2 Mini sized MoE layer for the odana_kernel_check
--moe --decode-loop profiling harness (ARCHITECTURE 5.3.9): 128 experts,
top 8, dim 2304, ff 1152, random valid blocks of the chosen expert types,
plus X (N random input rows, so routing differs per call).

All 128 experts (~0.37 GB with IQ2_XXS + NVFP4) exceed the 96 MB Infinity
Cache, so expert reads come from VRAM as in the real model.

Usage: .venv/bin/python scratch/moe_harness_gguf.py OUT_DIR GATE DOWN [N]
  GATE, DOWN: ggml type ids (16 IQ2_XXS, 17 IQ2_XS, 19 IQ1_S, 22 IQ2_S;
  40 NVFP4, 42 Q2_0). Writes OUT_DIR/moe_GATE_DOWN.gguf and x_N.bin.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from tests import gguf_builder as gb  # noqa: E402
from tests.test_vk_moe import quantized  # noqa: E402

EXPERTS, DIM, FF = 128, 2304, 1152
F32 = 0
SEED = 5


def main(out_dir: str, gate: int, down: int, n: int) -> None:
    rng = np.random.default_rng(SEED)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    data = bytearray()

    def add(name: str, dims: list[int], qtype: int, raw: bytes) -> None:
        data.extend(b"\0" * (gb.align(len(data), gb.DEFAULT_ALIGNMENT) - len(data)))
        g.tensor(name.encode(), dims, qtype, len(data))
        data.extend(raw)

    add("router", [DIM, EXPERTS], F32, (rng.standard_normal((EXPERTS, DIM)) * 0.05).astype(np.float32).tobytes())
    add("gate_up", [DIM, 2 * FF, EXPERTS], gate, quantized(rng, gate, EXPERTS * 2 * FF * DIM))
    add("down", [FF, DIM, EXPERTS], down, quantized(rng, down, EXPERTS * DIM * FF))
    add("gate_up_s", [EXPERTS], F32, rng.uniform(0.5, 1.5, EXPERTS).astype(np.float32).tobytes())
    add("down_s", [EXPERTS], F32, rng.uniform(0.5, 1.5, EXPERTS).astype(np.float32).tobytes())
    (out / f"moe_{gate}_{down}.gguf").write_bytes(g.build(data=bytes(data)))
    (out / f"x_{n}.bin").write_bytes(rng.standard_normal((n, DIM)).astype("<f4").tobytes())
    print(f"wrote {out}/moe_{gate}_{down}.gguf, x_{n}.bin")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 64)
