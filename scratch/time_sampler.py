"""CPU time per sampled token on a 201K row, per setting (no GPU).

usage: pytest -q -s scratch/time_sampler.py   (uses the server test's library)
"""

import time

from tests.test_server_chat import lib as _chat_lib  # noqa: F401
from tests.test_server_sampler import big_logits, lib, sample  # noqa: F401

COUNT, ROUNDS = 300, 5


def test_print_times(lib):  # noqa: F811
    logits = big_logits()
    for params in ({"temperature": 1.0}, {"temperature": 0.5, "min_p": 0.05}, {"temperature": 0.6, "top_k": 20, "top_p": 0.95}):
        best = 1e9
        for seed in range(ROUNDS):
            t = time.perf_counter()
            sample(lib, logits, seed=seed, count=COUNT, **params)
            best = min(best, (time.perf_counter() - t) / COUNT)
        print(f"{params}: {best * 1e3:.3f} ms/token")
