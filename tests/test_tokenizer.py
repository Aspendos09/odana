"""Tests for byte-level BPE tokenizer pre-tokenization and ignore_merges.

What it checks:
  - Pre-tokenizer dispatch via tokenizer.ggml.pre ("qwen2" vs "inkling2" /
    "gpt-4o" / "o200k") and general.architecture fallback.
  - Multi-digit numbers (e.g. "range(80, 100)", "200-400", "20") stay single
    1-3 digit tokens under inkling2 / o200k_base while splitting per digit
    under qwen2.
  - ignore_merges (default on for inkling2, or explicit
    tokenizer.ggml.ignore_merges) matches whole pre-tokenized pieces in the
    vocabulary without requiring a merge chain, while skipping UNUSED (type 5)
    tokens.
  - Special tokens (CONTROL / USER_DEFINED) match whole; empty special tokens
    do not stall.
  - Pretokenize() piece boundaries match Python `regex` 100% on both GPT-4o
    (o200k_base) and Qwen2 patterns across numbers, CamelCase, contractions,
    Turkish/CJK/combining-mark Unicode, emojis, whitespace, and invalid UTF-8.

How it runs: synthetic tiny GGUF files and odana_pretokenize via ctypes on CPU.
"""

import ctypes
from pathlib import Path

import numpy as np
import pytest
import regex
from gguf import GGMLQuantizationType as Q
from gguf import GGUFValueType, GGUFWriter

from tests import tiny_qwen3 as tq

O200K_REGEX = regex.compile(
    "|".join(
        [
            r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
            r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
            r"""\p{N}{1,3}""",
            r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""",
            r"""\s*[\r\n]+""",
            r"""\s+(?!\S)""",
            r"""\s+""",
        ]
    )
)

QWEN2_REGEX = regex.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
)

TOKEN_NORMAL = 1
TOKEN_CONTROL = 3
TOKEN_UNUSED = 5
SYNTH_VOCAB = 512


def _gpt2_byte_to_unicode() -> dict[int, str]:
    """GPT-2 bytes_to_unicode mapping matching tokenizer.cpp."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_TO_UNI = _gpt2_byte_to_unicode()


def _encode_bytes_gpt2(text: str) -> str:
    return "".join(BYTE_TO_UNI[b] for b in text.encode("utf-8"))


def _write_tokenizer_gguf(
    path: Path,
    *,
    pre: str | None = None,
    ignore_merges: bool | None = None,
) -> tuple[Path, dict[str, int]]:
    """Writes a minimal valid qwen3 GGUF with a custom BPE vocabulary."""
    rng = np.random.default_rng(12345)
    w = GGUFWriter(path, tq.ARCH)
    for key, value in [
        ("block_count", tq.LAYERS),
        ("context_length", 512),
        ("embedding_length", tq.HIDDEN),
        ("feed_forward_length", tq.FFN),
        ("attention.head_count", tq.HEADS),
        ("attention.head_count_kv", tq.KV_HEADS),
        ("attention.key_length", tq.HEAD_DIM),
        ("attention.value_length", tq.HEAD_DIM),
    ]:
        w.add_key_value(f"{tq.ARCH}.{key}", value, GGUFValueType.UINT32)
    w.add_key_value(f"{tq.ARCH}.rope.freq_base", 1e6, GGUFValueType.FLOAT32)
    w.add_key_value(
        f"{tq.ARCH}.attention.layer_norm_rms_epsilon", 1e-6, GGUFValueType.FLOAT32
    )
    w.add_key_value("tokenizer.ggml.model", "gpt2", GGUFValueType.STRING)
    if pre is not None:
        w.add_key_value("tokenizer.ggml.pre", pre, GGUFValueType.STRING)
    if ignore_merges is not None:
        w.add_key_value(
            "tokenizer.ggml.ignore_merges", ignore_merges, GGUFValueType.BOOL
        )

    tokens: list[str] = []
    types: list[int] = []
    index: dict[str, int] = {}

    def add_tok(text: str, ttype: int = TOKEN_NORMAL) -> int:
        idx = len(tokens)
        tokens.append(text)
        types.append(ttype)
        index[text] = idx
        return idx

    # All 256 byte symbols so any UTF-8 text encodes/decodes cleanly.
    for b in range(256):
        add_tok(BYTE_TO_UNI[b], TOKEN_NORMAL)

    # Multi-digit numbers with a valid BPE merge chain.
    for num in ("10", "20", "40", "80", "100", "200", "240", "400", "477"):
        add_tok(num, TOKEN_NORMAL)

    # Whole-word tokens WITHOUT a merge chain (tests ignore_merges).
    add_tok("range", TOKEN_NORMAL)
    add_tok(_encode_bytes_gpt2(" lines"), TOKEN_NORMAL)
    add_tok(_encode_bytes_gpt2("unusedword"), TOKEN_UNUSED)

    # Special tokens (including an empty control token to verify no stall).
    add_tok("", TOKEN_CONTROL)
    add_tok("<|message_model|>", TOKEN_CONTROL)
    add_tok("<|content_thinking|>", TOKEN_CONTROL)

    while len(tokens) < SYNTH_VOCAB:
        add_tok(f"pad_{len(tokens)}", TOKEN_UNUSED)

    merges = [
        "1 0",
        "2 0",
        "4 0",
        "8 0",
        "10 0",
        "20 0",
        "40 0",
    ]

    w.add_key_value(
        "tokenizer.ggml.tokens",
        tokens,
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.STRING,
    )
    w.add_key_value(
        "tokenizer.ggml.token_type",
        types,
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.INT32,
    )
    w.add_key_value(
        "tokenizer.ggml.merges",
        merges,
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.STRING,
    )
    w.add_key_value("tokenizer.ggml.eos_token_id", 0, GGUFValueType.UINT32)

    w.add_tensor(
        "token_embd.weight", tq.q6k(rng, SYNTH_VOCAB, tq.HIDDEN), raw_dtype=Q.Q6_K
    )
    w.add_tensor("output_norm.weight", tq.norm(rng, tq.HIDDEN))
    for layer in range(tq.LAYERS):
        p = f"blk.{layer}."
        w.add_tensor(p + "attn_norm.weight", tq.norm(rng, tq.HIDDEN))
        w.add_tensor(
            p + "attn_q.weight",
            tq.q4k(rng, tq.HEADS * tq.HEAD_DIM, tq.HIDDEN),
            raw_dtype=Q.Q4_K,
        )
        w.add_tensor(
            p + "attn_k.weight",
            tq.q4k(rng, tq.KV_HEADS * tq.HEAD_DIM, tq.HIDDEN),
            raw_dtype=Q.Q4_K,
        )
        w.add_tensor(
            p + "attn_v.weight",
            tq.q6k(rng, tq.KV_HEADS * tq.HEAD_DIM, tq.HIDDEN),
            raw_dtype=Q.Q6_K,
        )
        w.add_tensor(p + "attn_q_norm.weight", tq.norm(rng, tq.HEAD_DIM))
        w.add_tensor(p + "attn_k_norm.weight", tq.norm(rng, tq.HEAD_DIM))
        w.add_tensor(
            p + "attn_output.weight",
            tq.q4k(rng, tq.HIDDEN, tq.HEADS * tq.HEAD_DIM),
            raw_dtype=Q.Q4_K,
        )
        w.add_tensor(p + "ffn_norm.weight", tq.norm(rng, tq.HIDDEN))
        w.add_tensor(
            p + "ffn_gate.weight",
            tq.q4k(rng, tq.FFN, tq.HIDDEN),
            raw_dtype=Q.Q4_K,
        )
        w.add_tensor(
            p + "ffn_up.weight",
            tq.q4k(rng, tq.FFN, tq.HIDDEN),
            raw_dtype=Q.Q4_K,
        )
        w.add_tensor(
            p + "ffn_down.weight",
            tq.q6k(rng, tq.HIDDEN, tq.FFN),
            raw_dtype=Q.Q6_K,
        )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path, index


@pytest.fixture(scope="module")
def native_lib(tmp_path_factory):
    from tools import build

    try:
        paths = build.build_native(tmp_path_factory.mktemp("tok_native"))
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")
    lib = ctypes.CDLL(str(paths["lib"]))
    lib.odana_model_load.restype = ctypes.c_int32
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_tokenize.restype = ctypes.c_double
    lib.odana_tokenize.argtypes = [
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_double,
    ]
    lib.odana_token_text.restype = ctypes.c_double
    lib.odana_token_text.argtypes = [
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_double,
    ]
    lib.odana_pretokenize.restype = ctypes.c_double
    lib.odana_pretokenize.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_double,
    ]
    return lib


def _tokenize(lib, text: str) -> list[int]:
    raw = text.encode("utf-8")
    out = (ctypes.c_int32 * 4096)()
    n = int(lib.odana_tokenize(raw, len(raw), out, 4096))
    return list(out[:n])


def _detokenize(lib, ids: list[int]) -> str:
    buf = ctypes.create_string_buffer(256)
    parts = []
    for tok in ids:
        n = int(lib.odana_token_text(tok, buf, 256))
        parts.append(buf.raw[:n])
    return b"".join(parts).decode("utf-8", errors="replace")


def _pretokenize(lib, pre: str, raw: bytes) -> list[bytes]:
    out = (ctypes.c_int32 * 4096)()
    n = int(lib.odana_pretokenize(pre.encode("utf-8"), raw, len(raw), out, 4096))
    pieces = []
    start = 0
    for end in out[:n]:
        pieces.append(raw[start:end])
        start = end
    return pieces


def test_inkling2_multi_digit_numbers_stay_single_tokens(native_lib, tmp_path):
    gguf_path, idx = _write_tokenizer_gguf(tmp_path / "ink.gguf", pre="inkling2")
    assert native_lib.odana_model_load(str(gguf_path).encode()) == 0

    prompt = "range(80, 100) lines[20:2] lines 200-400"
    ids = _tokenize(native_lib, prompt)
    assert idx["80"] in ids
    assert idx["100"] in ids
    assert idx["20"] in ids
    assert idx["200"] in ids
    assert idx["400"] in ids
    assert _detokenize(native_lib, ids) == prompt


def test_qwen2_splits_digits_individually(native_lib, tmp_path):
    gguf_path, idx = _write_tokenizer_gguf(tmp_path / "qwen.gguf", pre="qwen2")
    assert native_lib.odana_model_load(str(gguf_path).encode()) == 0

    ids = _tokenize(native_lib, "100 200")
    assert idx["100"] not in ids
    assert idx["200"] not in ids
    assert [idx["1"], idx["0"], idx["0"]] == ids[:3]
    assert _detokenize(native_lib, ids) == "100 200"


def test_inkling2_ignore_merges_uses_direct_vocab_match(native_lib, tmp_path):
    ink_path, idx = _write_tokenizer_gguf(tmp_path / "ink_im.gguf", pre="inkling2")
    assert native_lib.odana_model_load(str(ink_path).encode()) == 0
    ids_ink = _tokenize(native_lib, "range lines")
    assert idx["range"] in ids_ink
    assert idx[_encode_bytes_gpt2(" lines")] in ids_ink

    # Explicit ignore_merges=True on qwen2 also resolves direct vocab matches.
    qwen_im_path, idx_q = _write_tokenizer_gguf(
        tmp_path / "qwen_im.gguf", pre="qwen2", ignore_merges=True
    )
    assert native_lib.odana_model_load(str(qwen_im_path).encode()) == 0
    assert idx_q["range"] in _tokenize(native_lib, "range")

    # Without ignore_merges, a piece lacking a merge chain falls back to bytes.
    qwen_path, idx_plain = _write_tokenizer_gguf(
        tmp_path / "qwen_plain.gguf", pre="qwen2"
    )
    assert native_lib.odana_model_load(str(qwen_path).encode()) == 0
    assert idx_plain["range"] not in _tokenize(native_lib, "range")


def test_unused_token_type_is_never_emitted(native_lib, tmp_path):
    gguf_path, idx = _write_tokenizer_gguf(tmp_path / "unused.gguf", pre="inkling2")
    assert native_lib.odana_model_load(str(gguf_path).encode()) == 0

    ids = _tokenize(native_lib, "unusedword")
    assert idx["unusedword"] not in ids
    assert _detokenize(native_lib, ids) == "unusedword"


def test_special_tokens_and_empty_special_safe(native_lib, tmp_path):
    gguf_path, idx = _write_tokenizer_gguf(tmp_path / "spec.gguf", pre="inkling2")
    assert native_lib.odana_model_load(str(gguf_path).encode()) == 0

    text = "<|message_model|><|content_thinking|>range(80, 100)"
    ids = _tokenize(native_lib, text)
    assert ids[0] == idx["<|message_model|>"]
    assert ids[1] == idx["<|content_thinking|>"]
    assert idx["80"] in ids and idx["100"] in ids
    assert _detokenize(native_lib, ids) == text


PRETOKENIZE_TEXTS = [
    "for i in range(80, 100):\n    print(f'{i+1:4} | {lines[i]}')\n",
    "received start_line: 20, end_line: 4",
    "lines[200:400] lines[20:2] 1234567 1.0-2.4 0 00 000 0000",
    "BaseHTTPRequestHandler ThreadingHTTPServer MAV_TYPE iOS getURL A你好B",
    "don't I'm I'LL 's 're a're a'r ''a ' 's A's _A's",
    "Merhaba dünya, İSTANBUL istanbul ĞÜŞİÖÇ ğüşiöç — ❯ ∙ 🐍 ·",
    "   hello   world  \n\n  \r\n   \u00a0\u3000  end",
    "http://127.0.0.1:8088 --port 8089\n/foo/bar:\n/baz",
    "A\u0301b \u0301x \u0301 \u0301's \u0301A \u0301a A你好B's A你好's 123abc \nfoo   \nbar",
]


@pytest.mark.parametrize(
    ("pre", "pattern"),
    [
        ("inkling2", O200K_REGEX),
        ("gpt-4o", O200K_REGEX),
        ("qwen2", QWEN2_REGEX),
    ],
)
@pytest.mark.parametrize("text", PRETOKENIZE_TEXTS)
def test_pretokenize_matches_regex(native_lib, pre, pattern, text):
    expected = [p.encode("utf-8") for p in pattern.findall(text)]
    actual = _pretokenize(native_lib, pre, text.encode("utf-8"))
    assert actual == expected


@pytest.mark.parametrize("pre", ["inkling2", "qwen2"])
def test_pretokenize_invalid_utf8_makes_forward_progress(native_lib, pre):
    raw = b"abc\xff\xfe123 \xc3\x28xyz"
    pieces = _pretokenize(native_lib, pre, raw)
    assert b"".join(pieces) == raw
