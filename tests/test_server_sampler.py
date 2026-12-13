"""Token sampling for the local server (ARCHITECTURE 4.7).

What it checks: odana_sample_many(logits, params, seed, count) against a
NumPy reference of llama-server's default chain (top_k -> top_p -> min_p ->
temperature -> draw): temperature 0 and top_k 1 are argmax; the same seed
gives the same tokens; filtered tokens are never drawn; frequencies follow
the reference distribution (chi-square style bound over many draws).

What it leaves to others: logits themselves (model tests), the HTTP request
fields (later server tests).

Extending: repetition / presence penalties are another stage in the chain
and another reference function here.
"""

import ctypes

import numpy as np
import pytest

from tests.test_server_chat import lib as _chat_lib  # noqa: F401

# Draws per distribution test; with 8 tokens the per-token frequency error
# is below ~0.01 (3 sigma at p = 0.5 is 3 * sqrt(0.25 / 40000) = 0.0075).
DRAWS = 40000
FREQUENCY_TOLERANCE = 0.012


@pytest.fixture(scope="module")
def lib(_chat_lib):  # noqa: F811
    f = _chat_lib.odana_sample_many
    f.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_float, ctypes.c_int32,
                  ctypes.c_float, ctypes.c_float, ctypes.c_uint64, ctypes.c_int32,
                  ctypes.POINTER(ctypes.c_int32)]
    f.restype = None
    return _chat_lib


def sample(lib, logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, seed=1, count=1):
    """count tokens drawn by one sampler seeded with seed."""
    logits = np.asarray(logits, dtype=np.float32)
    out = (ctypes.c_int32 * count)()
    lib.odana_sample_many(logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(logits),
                          temperature, top_k, top_p, min_p, seed, count, out)
    return np.array(out[:])


def reference_probs(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0):
    """llama-server's default chain as probabilities over the vocabulary."""
    logits = np.asarray(logits, dtype=np.float64)
    order = np.argsort(-logits, kind="stable")
    keep = order if top_k <= 0 else order[:top_k]
    p = np.exp(logits[keep] - logits[keep].max())
    p /= p.sum()
    if top_p < 1.0:  # smallest prefix whose mass reaches top_p
        n = int(np.searchsorted(np.cumsum(p), top_p) + 1)
        keep, p = keep[:n], p[:n] / p[:n].sum()
    if min_p > 0.0:
        mask = p >= min_p * p.max()
        keep, p = keep[mask], p[mask] / p[mask].sum()
    z = logits[keep] / temperature
    q = np.exp(z - z.max())
    full = np.zeros(len(logits))
    full[keep] = q / q.sum()
    return full


LOGITS = [1.0, 3.0, 2.5, -1.0, 0.0, 2.9, 0.5, -3.0]


def test_greedy_is_argmax(lib):
    assert (sample(lib, LOGITS, temperature=0.0, count=5) == 1).all()
    assert (sample(lib, LOGITS, top_k=1, count=5) == 1).all()


def test_same_seed_same_tokens(lib):
    a = sample(lib, LOGITS, seed=7, count=50)
    assert (a == sample(lib, LOGITS, seed=7, count=50)).all()
    assert (a != sample(lib, LOGITS, seed=8, count=50)).any()


@pytest.mark.parametrize("params", [
    {},
    {"temperature": 0.6},
    {"temperature": 0.6, "top_k": 20, "top_p": 0.95},  # owner's qwen3.5-9b profile
    {"temperature": 1.3, "top_k": 3},
    {"top_p": 0.7},
    {"min_p": 0.3},
    {"temperature": 0.5, "min_p": 0.05},  # owner's inkling profile
])
def test_frequencies_follow_reference(lib, params):
    drawn = sample(lib, LOGITS, seed=3, count=DRAWS, **params)
    freq = np.bincount(drawn, minlength=len(LOGITS)) / DRAWS
    expected = reference_probs(LOGITS, **params)
    assert (freq[expected == 0] == 0).all(), "a filtered token was drawn"
    assert np.abs(freq - expected).max() < FREQUENCY_TOLERANCE, (freq, expected)


# A model-sized logit row: Inkling's vocabulary, a bulk around 0 (std 3, as in
# real LLM rows: almost all of it within 40 logits of the best) and a few
# leading tokens close together.
BIG_VOCAB = 201_088
BIG_LEADERS = [16.0, 15.2, 14.9, 14.0, 13.1]
# Per-token sampling budget: at ~64 tokens/s a token takes ~15.6 ms of GPU
# time; the host-side draw should cost well under a tenth of that.
SAMPLE_BUDGET_S = 1.0e-3


def big_logits():
    rng = np.random.default_rng(5)
    logits = rng.normal(0.0, 3.0, BIG_VOCAB).astype(np.float32)
    logits[: len(BIG_LEADERS)] = BIG_LEADERS
    return logits


@pytest.mark.parametrize("params", [
    {"temperature": 0.5, "min_p": 0.05},  # owner's inkling profile
    {"temperature": 0.6, "top_k": 20, "top_p": 0.95},  # owner's qwen3.5-9b profile
    {"temperature": 0.8, "min_p": 0.1},  # llama-server's defaults (no top_p cut)
    # Inkling publisher's setting (PC profile since 2026-12-11): no filter at
    # all, so the whole row is a candidate (was 23 ms/token in the server log).
    {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0},
])
def test_big_vocabulary_is_fast_and_follows_reference(lib, params):
    import time

    logits = big_logits()
    count = 400
    t = time.perf_counter()
    drawn = sample(lib, logits, seed=11, count=count, **params)
    per_sample = (time.perf_counter() - t) / count
    expected = reference_probs(logits, **params)
    assert (expected[drawn] > 0).all(), "a filtered token was drawn"
    freq = np.bincount(drawn, minlength=BIG_VOCAB)[: len(BIG_LEADERS)] / count
    # 400 draws: 3 sigma at p = 0.5 is 0.075.
    assert np.abs(freq - expected[: len(BIG_LEADERS)]).max() < 0.08, (freq, expected[:5])
    assert per_sample < SAMPLE_BUDGET_S, f"{per_sample * 1e3:.2f} ms per sample"


# The unfiltered draw weighs every token of the row (exp is its cost): it has
# its own, tighter budget, because agents run it on every token (it was 0.87 ms
# of a ~19 ms token in the 2026-12-12 agent runs).
UNFILTERED_BUDGET_S = 0.4e-3


def test_unfiltered_draw_is_fast(lib):
    import time

    logits = big_logits()
    count, best = 200, float("inf")
    for seed in range(5):  # best of 5: other load on the machine only adds time
        t = time.perf_counter()
        sample(lib, logits, seed=seed, count=count)
        best = min(best, (time.perf_counter() - t) / count)
    assert best < UNFILTERED_BUDGET_S, f"{best * 1e3:.2f} ms per sample"


@pytest.mark.parametrize("size", [1, 7, 513, 1031, 4096])
def test_unfiltered_draw_reaches_every_token_equally(lib, size):
    """A flat row of any length: each eighth of it gets its share, ends included."""
    drawn = sample(lib, np.full(size, 2.5), seed=9, count=DRAWS)
    assert drawn.min() == 0 and drawn.max() == size - 1
    parts = min(size, 8)
    share = np.bincount(drawn * parts // size, minlength=parts) / DRAWS
    expected = np.bincount(np.arange(size) * parts // size, minlength=parts) / size
    assert np.abs(share - expected).max() < FREQUENCY_TOLERANCE, share


@pytest.mark.parametrize("temperature", [0.3, 1.0, 2.0])
def test_unfiltered_weights_are_exact_over_the_whole_range(lib, temperature):
    """Two tokens `gap` logits apart, for gaps up to where the rarer one is still seen."""
    for gap in (0.0, 0.1, 0.5, 1.0, 1.7, 2.9):
        drawn = sample(lib, [3.0, 3.0 - gap * temperature], temperature=temperature, seed=4, count=DRAWS)
        assert abs((drawn == 1).mean() - 1 / (1 + np.exp(gap))) < FREQUENCY_TOLERANCE


def _bind_penalized(lib):
    f = lib.odana_sample_many_penalized
    f.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    f.restype = None
    return f


def _bind_loop(lib):
    f = lib.odana_detect_loop
    f.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    f.restype = ctypes.c_int32
    return f


def sample_penalized(
    lib,
    logits,
    history,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
    min_p=0.0,
    repeat_penalty=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    repeat_last_n=64,
    seed=1,
    count=1,
):
    """count tokens drawn by one penalized sampler seeded with seed."""
    f = _bind_penalized(lib)
    logits = np.asarray(logits, dtype=np.float32)
    hist = np.asarray(history, dtype=np.int32)
    hist_ptr = (
        hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        if len(hist) > 0
        else ctypes.POINTER(ctypes.c_int32)()
    )
    out = (ctypes.c_int32 * count)()
    f(
        logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(logits),
        temperature,
        top_k,
        top_p,
        min_p,
        repeat_penalty,
        frequency_penalty,
        presence_penalty,
        repeat_last_n,
        hist_ptr,
        len(hist),
        seed,
        count,
        out,
    )
    return np.array(out[:])


def reference_penalties(
    logits,
    history,
    repeat_penalty=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    repeat_last_n=64,
):
    """llama.cpp repetition / frequency / presence penalty semantics."""
    out = np.asarray(logits, dtype=np.float32).astype(np.float64)
    if repeat_last_n == 0 or len(history) == 0:
        return out
    window = history if repeat_last_n < 0 else history[-repeat_last_n:]
    counts = {}
    for tid in window:
        tid = int(tid)
        if 0 <= tid < len(out):
            counts[tid] = counts.get(tid, 0) + 1
    for tid, count in counts.items():
        if repeat_penalty != 1.0:
            if out[tid] <= 0.0:
                out[tid] *= repeat_penalty
            else:
                out[tid] /= repeat_penalty
        out[tid] -= count * frequency_penalty + presence_penalty
    return out


@pytest.mark.parametrize(
    "history,params",
    [
        # repeat_penalty on positive and negative logits
        ([1, 3, 5], {"repeat_penalty": 1.3}),
        # frequency_penalty scales with count in window
        ([1, 1, 1, 5], {"frequency_penalty": 0.6}),
        # presence_penalty applies once regardless of count
        ([1, 1, 5], {"presence_penalty": 1.2}),
        # combined penalties + temperature + min_p
        (
            [1, 1, 2, 5, 3],
            {
                "temperature": 0.8,
                "min_p": 0.05,
                "repeat_penalty": 1.15,
                "frequency_penalty": 0.2,
                "presence_penalty": 0.4,
            },
        ),
        # repeat_last_n truncates older history (token 1 outside window of 2)
        ([1, 1, 1, 5, 2], {"presence_penalty": 2.0, "repeat_last_n": 2}),
        # repeat_last_n == 0 disables penalties
        ([1, 1, 5], {"presence_penalty": 5.0, "repeat_last_n": 0}),
        # repeat_last_n == -1 uses full history
        ([1] * 80 + [5], {"presence_penalty": 1.5, "repeat_last_n": -1}),
        # negative/out-of-range pseudo-ids (e.g. cached images) are ignored
        ([-1, -42, 9999, 1], {"presence_penalty": 1.5}),
    ],
)
def test_penalties_follow_reference(lib, history, params):
    drawn = sample_penalized(lib, LOGITS, history, seed=9, count=DRAWS, **params)
    freq = np.bincount(drawn, minlength=len(LOGITS)) / DRAWS
    penalized = reference_penalties(
        LOGITS,
        history,
        repeat_penalty=params.get("repeat_penalty", 1.0),
        frequency_penalty=params.get("frequency_penalty", 0.0),
        presence_penalty=params.get("presence_penalty", 0.0),
        repeat_last_n=params.get("repeat_last_n", 64),
    )
    expected = reference_probs(
        penalized,
        temperature=params.get("temperature", 1.0),
        top_k=params.get("top_k", 0),
        top_p=params.get("top_p", 1.0),
        min_p=params.get("min_p", 0.0),
    )
    assert (freq[expected == 0] == 0).all(), "a filtered token was drawn"
    assert np.abs(freq - expected).max() < FREQUENCY_TOLERANCE, (freq, expected)


def test_greedy_with_penalties_changes_argmax(lib):
    # Token 1 has highest logit (3.0); penalizing it hands argmax to token 5 (2.9).
    drawn = sample_penalized(
        lib, LOGITS, [1], temperature=0.0, presence_penalty=1.0, seed=1, count=4
    )
    assert (drawn == 5).all()


def test_big_vocabulary_with_penalties_is_fast(lib):
    import time

    logits = big_logits()
    history = list(range(64))
    count = 400
    t = time.perf_counter()
    drawn = sample_penalized(
        lib,
        logits,
        history,
        temperature=0.8,
        min_p=0.05,
        repeat_penalty=1.1,
        frequency_penalty=0.2,
        presence_penalty=0.3,
        repeat_last_n=64,
        seed=13,
        count=count,
    )
    per_sample = (time.perf_counter() - t) / count
    penalized = reference_penalties(
        logits,
        history,
        repeat_penalty=1.1,
        frequency_penalty=0.2,
        presence_penalty=0.3,
        repeat_last_n=64,
    )
    expected = reference_probs(penalized, temperature=0.8, min_p=0.05)
    assert (expected[drawn] > 0).all(), "a filtered token was drawn"
    freq = np.bincount(drawn, minlength=BIG_VOCAB)[: len(BIG_LEADERS)] / count
    assert np.abs(freq - expected[: len(BIG_LEADERS)]).max() < 0.08, (freq, expected[:5])
    assert per_sample < SAMPLE_BUDGET_S, f"{per_sample * 1e3:.2f} ms per sample"


def test_loop_detector(lib):
    detect = _bind_loop(lib)

    def check(tokens):
        arr = np.asarray(tokens, dtype=np.int32)
        period = ctypes.c_int32(0)
        repeats = ctypes.c_int32(0)
        hit = detect(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(arr),
            ctypes.byref(period),
            ctypes.byref(repeats),
        )
        return hit, period.value, repeats.value

    assert check([7] * 128) == (1, 1, 128)
    assert check([7] * 60)[0] == 0
    assert check(list(range(16)) * 8) == (1, 16, 8)
    assert check(list(range(64)) * 4) == (1, 64, 4)
    # Mimics the Cline ~120-token range(80, 10) loop after non-repeating prefix.
    prefix = list(range(1000, 1050))
    assert check(prefix + list(range(120)) * 4) == (1, 120, 4)
    # 3 repeats of period 64 (< 4 repeats) must not trigger.
    assert check(list(range(64)) * 3)[0] == 0
    # Non-repeating sequence must not trigger.
    assert check(list(range(300)))[0] == 0


def test_loop_detector_catches_noisy_loops_without_false_positives(lib):
    detect = _bind_loop(lib)

    def hits(tokens):
        arr = np.asarray(tokens, dtype=np.int32)
        period = ctypes.c_int32(0)
        repeats = ctypes.c_int32(0)
        return detect(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(arr),
            ctypes.byref(period),
            ctypes.byref(repeats),
        )

    rng = np.random.default_rng(42)

    # 1. Noisy short-phrase loop mimicking "Let me use range(80, 10) -- no/ugh/OK".
    phrase = list(range(100, 112))  # 12 tokens
    fillers = [[200, 201], [202, 203, 204], [205, 206], [207, 208, 209, 210]]
    noisy_short = []
    while len(noisy_short) < 512:
        noisy_short.extend(phrase)
        noisy_short.extend(fillers[int(rng.integers(0, len(fillers)))])
    assert hits(noisy_short[:512]) == 1

    # 2. Noisy ~100-token cycle repeated 5+ times with 3-5 unique perturbations per cycle.
    noisy_long = []
    for i in range(6):
        cycle = list(range(300, 400))
        for pos in (15, 45, 75, 90):
            cycle[pos] = 9000 + i * 10 + pos
        noisy_long.extend(cycle)
    assert hits(noisy_long[:512]) == 1

    # 3. Structured repetitive code/JSON (12-token template + 3 unique id tokens per item)
    # must NOT trigger a false positive.
    structured = []
    for i in range(36):
        structured.extend(list(range(10, 22)))
        structured.extend([5000 + 3 * i, 5000 + 3 * i + 1, 5000 + 3 * i + 2])
    assert hits(structured[:512]) == 0


def test_loop_detector_can_disable_ngram_for_compaction(lib):
    detect_ex = lib.odana_detect_loop_ex
    detect_ex.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    detect_ex.restype = ctypes.c_int32

    def check_ex(tokens, allow_ngram):
        arr = np.asarray(tokens, dtype=np.int32)
        period = ctypes.c_int32(0)
        repeats = ctypes.c_int32(0)
        hit = detect_ex(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(arr),
            int(allow_ngram),
            ctypes.byref(period),
            ctypes.byref(repeats),
        )
        return int(hit), int(period.value), int(repeats.value)

    # Low-diversity structured list (catches noisy n-gram check, not an exact cycle).
    rng = np.random.default_rng(7)
    phrase = list(range(100, 112))
    fillers = [[200, 201], [202, 203, 204], [205, 206]]
    noisy = []
    while len(noisy) < 512:
        noisy.extend(phrase)
        noisy.extend(fillers[int(rng.integers(0, len(fillers)))])
    noisy = noisy[:512]
    assert check_ex(noisy, allow_ngram=1)[0] == 1
    assert check_ex(noisy, allow_ngram=0) == (0, 0, 0)

    # Exact cycles must still be caught even when allow_ngram=0.
    assert check_ex(list(range(64)) * 4, allow_ngram=0) == (1, 64, 4)


def test_latency_summary_matches_numpy_percentile(lib):
    """odana_latency_summary (server/metrics, ARCHITECTURE 4.7.3): p50, p90, p99,
    max and mean of per-token times, with NumPy's default (linear) percentile."""
    f = lib.odana_latency_summary
    f.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.POINTER(ctypes.c_double)]
    f.restype = None

    def summary(values):
        arr = np.asarray(values, dtype=np.float32)
        out = (ctypes.c_double * 5)()
        f(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(arr), out)
        return np.array(out[:])

    assert (summary([]) == 0).all()
    rng = np.random.default_rng(3)
    for n in (1, 2, 7, 1000):
        values = rng.gamma(2.0, 10.0, n).astype(np.float32)
        expected = np.concatenate(
            [np.percentile(values.astype(np.float64), [50, 90, 99]), [values.max(), values.mean()]]
        )
        np.testing.assert_allclose(summary(values), expected, rtol=1e-6)
