"""Tests for the GGUF reader (core/gguf), native and WASM builds.

What it checks (docs/ARCHITECTURE.md section 4.2):
  - Valid files written by gguf-py (the reference writer): every scalar type
    with edge values, every array type, tensors of several types and ranks,
    custom alignment. Values must match byte for byte (canonical dumps,
    tests/gguf_oracle.py).
  - Invalid files built by hand (tests/gguf_builder.py): one case per rule of
    llama.cpp's reader (gguf.cpp, commit 8b8de44), each with its status name.
  - Incremental reading: every prefix of a file asks for more bytes, and a
    reader that follows `need` finishes.
  - Real model headers (~/models, header bytes only, skipped
    when absent; marker `real_models`, slow because gguf-py is slow): all KV
    pairs and the whole tensor table equal gguf-py's reading; WASM equals native.
  - The ggml type table equals gguf-py's plus llama.cpp's newer types.

Extending: a new rule gets an INVALID_CASES entry; a new value type a SCALARS
or array entry; a new public C function a check here and a SIGNATURES entry in
tests/gguf_core.py.
"""

import struct
from pathlib import Path

import numpy as np
import pytest
from gguf import GGMLQuantizationType as Q
from gguf import GGUFEndian, GGUFValueType as V
from gguf import GGUFWriter

from tests import gguf_oracle as oracle
from tests.gguf_builder import (
    ARRAY,
    BOOL,
    STRING,
    U8,
    U32,
    U64,
    GgufBytes,
    u32,
    u64,
)
from tests.gguf_core import NativeCore, WasmCore

ARCH = "llama"  # gguf-py writes general.architecture first
MODEL_DIR = Path.home() / "models"
MODEL_FILES = sorted(MODEL_DIR.glob("*/*.gguf"))
INITIAL_READ_BYTES = 1 << 20  # first header read; grown by read_header
READ_GROWTH = 2  # each header read at least doubles (read_header says why)
F32_BYTES = 4
TINY_TENSOR_ELEMENTS = 32
TINY_TENSOR_BYTES = TINY_TENSOR_ELEMENTS * F32_BYTES  # one F32 row of 32
GGML_F32, GGML_Q4_0, GGML_F64 = 0, 2, 28
WASM_PREFIX_STEP = 13  # prefixes checked in WASM (every one natively)


# Fixtures ------------------------------------------------------------------


@pytest.fixture(scope="session")
def core_builds(tmp_path_factory) -> dict[str, Path]:
    """Native shared library and WASM of core/, built once per session."""
    from tools import build

    try:
        return build.build_core(tmp_path_factory.mktemp("core"))
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")


@pytest.fixture(scope="session")
def native_core(core_builds):
    return NativeCore(core_builds["native"])


@pytest.fixture(params=["native", "wasm"])
def core(request, core_builds, native_core, page):
    """The reader in each build."""
    if request.param == "native":
        yield native_core
        return
    wasm = WasmCore(page, core_builds["wasm"].read_bytes())
    yield wasm
    wasm.close()


def write_gguf(path: Path, add, endianess=GGUFEndian.LITTLE) -> bytes:
    """Writes a file with gguf-py; add(writer) adds KV pairs and tensors."""
    writer = GGUFWriter(path, ARCH, endianess=endianess)
    add(writer)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path.read_bytes()


def f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def f64_bits(value: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", value))[0]


# Valid files from gguf-py ----------------------------------------------------

SCALARS = [  # key, type, written value, expected dump payload
    ("t.u8.min", V.UINT8, 0, 0),
    ("t.u8.max", V.UINT8, 255, 255),
    ("t.i8.min", V.INT8, -128, -128),
    ("t.i8.max", V.INT8, 127, 127),
    ("t.u16.max", V.UINT16, 65535, 65535),
    ("t.i16.min", V.INT16, -32768, -32768),
    ("t.u32.max", V.UINT32, 2**32 - 1, 2**32 - 1),
    ("t.i32.min", V.INT32, -(2**31), -(2**31)),
    ("t.u64.max", V.UINT64, 2**64 - 1, 2**64 - 1),
    ("t.i64.min", V.INT64, -(2**63), -(2**63)),
    ("t.i64.max", V.INT64, 2**63 - 1, 2**63 - 1),
    ("t.f32.half", V.FLOAT32, 1.5, f32_bits(1.5)),
    ("t.f32.negzero", V.FLOAT32, -0.0, f32_bits(-0.0)),
    ("t.f32.inf", V.FLOAT32, float("inf"), f32_bits(float("inf"))),
    ("t.f32.nan", V.FLOAT32, float("nan"), f32_bits(float("nan"))),
    ("t.f32.denormal", V.FLOAT32, 1e-45, f32_bits(1e-45)),
    ("t.f64.pi", V.FLOAT64, np.pi, f64_bits(np.pi)),
    ("t.f64.min", V.FLOAT64, -1e308, f64_bits(-1e308)),
    ("t.bool.true", V.BOOL, True, 1),
    ("t.bool.false", V.BOOL, False, 0),
]
STRINGS = [  # key, written text
    ("t.str.empty", ""),
    ("t.str.unicode", "ğüşİöç 模型 🔥"),
    ("t.str.long", "x" * 5000),
]
ARRAYS = [  # key, values, element type
    ("t.arr.u8", [0, 1, 255], V.UINT8),
    ("t.arr.i8", [-128, 0, 127], V.INT8),
    ("t.arr.u16", [0, 65535], V.UINT16),
    ("t.arr.i16", [-32768, 32767], V.INT16),
    ("t.arr.u32", [0, 2**32 - 1, 7], V.UINT32),
    ("t.arr.i32", [-(2**31), 2**31 - 1], V.INT32),
    ("t.arr.u64", [0, 2**64 - 1], V.UINT64),
    ("t.arr.i64", [-(2**63), 2**63 - 1], V.INT64),
    ("t.arr.f32", [1.5, -0.0, float("inf")], V.FLOAT32),
    ("t.arr.f64", [np.pi, -2.5], V.FLOAT64),
    ("t.arr.bool", [True, False, True], V.BOOL),
    ("t.arr.str", ["", "a", "ğ模", "x" * 300], V.STRING),
]  # gguf-py refuses empty arrays: see test_empty_array


def add_scalars_and_strings(writer):
    for key, vtype, value, _ in SCALARS:
        writer.add_key_value(key, value, vtype)
    for key, text in STRINGS:  # add_string() silently skips ""
        writer.add_key_value(key, text, V.STRING)


def add_arrays(writer):
    for key, values, subtype in ARRAYS:
        writer.add_key_value(key, values, V.ARRAY, sub_type=subtype)


def add_tensors(writer):
    """Several ggml types and ranks (numpy shapes are reversed GGUF dims)."""
    writer.add_tensor("f32.1d", np.zeros(64, dtype=np.float32))
    writer.add_tensor("f16.2d", np.zeros((3, 32), dtype=np.float16))
    writer.add_tensor("i32.1d", np.zeros(5, dtype=np.int32))
    writer.add_tensor("f32.4d", np.zeros((2, 2, 2, 32), dtype=np.float32))
    writer.add_tensor("q8_0", np.zeros((4, 2 * 34), dtype=np.uint8), raw_dtype=Q.Q8_0)
    writer.add_tensor(
        "q4_k.3d", np.zeros((2, 3, 144), dtype=np.uint8), raw_dtype=Q.Q4_K
    )
    writer.add_tensor("q4_0", np.zeros((3, 18), dtype=np.uint8), raw_dtype=Q.Q4_0)


def test_scalars_and_strings_match_written_values(core, tmp_path):
    data = write_gguf(tmp_path / "s.gguf", add_scalars_and_strings)

    assert core.parse(data) == "kOk"

    kvs = dict(core.kvs())
    assert kvs[b"general.architecture"] == b"8:5:llama;"
    for key, vtype, _, payload in SCALARS:
        assert kvs[key.encode()] == b"%d:%d;" % (int(vtype), payload), key
    for key, text in STRINGS:
        raw = text.encode()
        assert kvs[key.encode()] == b"8:%d:" % len(raw) + raw + b";", key


def test_arrays_match_gguf_py(core, tmp_path):
    path = tmp_path / "a.gguf"
    data = write_gguf(path, add_arrays)

    assert core.parse(data) == "kOk"

    assert core.kvs() == oracle.expected(path)["kvs"]


def test_empty_array(core):
    data = GgufBytes().kv_array("a", U32, b"", 0).build()

    assert core.parse(data) == "kOk"

    assert core.kvs() == [(b"a", b"9:4,0[];")]


def test_tensor_table_matches_gguf_py(core, tmp_path):
    path = tmp_path / "t.gguf"
    data = write_gguf(path, add_tensors)

    assert core.parse(data) == "kOk"

    want = oracle.expected(path)
    header = core.header()
    assert header["alignment"] == want["alignment"] == 32
    assert header["data_offset"] == want["data_offset"]
    assert header["tensor_count"] == len(want["tensors"])
    assert core.tensors() == want["tensors"]
    assert header["data_offset"] + header["data_size"] <= len(data)


def test_custom_alignment(core, tmp_path):
    def add(writer):
        writer.add_custom_alignment(64)
        add_tensors(writer)

    path = tmp_path / "al.gguf"
    data = write_gguf(path, add)

    assert core.parse(data) == "kOk"

    header = core.header()
    assert header["alignment"] == 64
    assert header["data_offset"] % 64 == 0
    assert all(offset % 64 == 0 for _, _, _, offset, _ in core.tensors())
    assert core.tensors() == oracle.expected(path)["tensors"]


def test_big_endian_file_is_reported(core, tmp_path):
    data = write_gguf(tmp_path / "be.gguf", add_scalars_and_strings, GGUFEndian.BIG)

    assert core.parse(data) == "kWrongEndianness"


# Layout rules from llama.cpp -------------------------------------------------


def tiny_tensor_file(*extra_kvs) -> bytes:
    """One F32 tensor of 32 values with its data, after optional KV pairs."""
    builder = GgufBytes()
    for key, vtype, value in extra_kvs:
        builder.kv(key, vtype, value)
    builder.tensor(b"t", [TINY_TENSOR_ELEMENTS], GGML_F32, 0)
    return builder.build(data=b"\0" * TINY_TENSOR_BYTES)


def test_no_tensors_means_data_right_after_kvs(core):
    data = GgufBytes().kv("a.b", U32, 1).build()

    assert core.parse(data) == "kOk"

    header = core.header()
    assert header["data_offset"] == header["header_size"] == len(data)
    assert header["data_size"] == 0


def test_tensor_data_follows_padding(core):
    data = tiny_tensor_file()

    assert core.parse(data) == "kOk"

    header = core.header()
    assert header["data_offset"] % 32 == 0
    assert header["data_offset"] >= header["header_size"]
    assert header["data_size"] == TINY_TENSOR_BYTES
    assert core.tensors() == [(b"t", [32], GGML_F32, 0, TINY_TENSOR_BYTES)]


def test_version_2_is_read(core):
    assert core.parse(GgufBytes(version=2).kv("a.b", U32, 1).build()) == "kOk"


def test_nonzero_bool_reads_as_true(core):
    # llama.cpp reads any nonzero byte as true (the spec calls it invalid).
    data = GgufBytes().kv_raw(b"b", BOOL, b"\x02").build()

    assert core.parse(data) == "kOk"

    assert core.kvs() == [(b"b", b"7:1;")]


def test_tensor_name_of_63_bytes_is_allowed(core):
    builder = GgufBytes().tensor(b"x" * 63, [TINY_TENSOR_ELEMENTS], GGML_F32, 0)

    assert core.parse(builder.build(data=b"\0" * TINY_TENSOR_BYTES)) == "kOk"


def two_tensors(second_offset: int, second_name: bytes = b"u") -> bytes:
    builder = GgufBytes()
    builder.tensor(b"t", [TINY_TENSOR_ELEMENTS], GGML_F32, 0)
    builder.tensor(second_name, [TINY_TENSOR_ELEMENTS], GGML_F32, second_offset)
    return builder.build(data=b"\0" * (4 * TINY_TENSOR_BYTES))


def tensor_file(name=b"t", dims=(TINY_TENSOR_ELEMENTS,), ggml_type=GGML_F32, offset=0):
    """One tensor info with arbitrary fields (no data needed: it fails earlier)."""
    return GgufBytes().tensor(name, list(dims), ggml_type, offset).build()


GIB = 1 << 30
INVALID_CASES = {
    "bad_magic": (lambda: GgufBytes(magic=b"GGUX").build(), "kBadMagic"),
    "version_0": (lambda: GgufBytes(version=0).build(), "kBadVersion"),
    "version_1": (lambda: GgufBytes(version=1).build(), "kUnsupportedVersion"),
    "version_4": (lambda: GgufBytes(version=4).build(), "kUnsupportedVersion"),
    "byte_swapped_version": (
        lambda: GgufBytes(version=0x03000000).build(),
        "kWrongEndianness",
    ),
    "negative_tensor_count": (
        lambda: GgufBytes().build(n_tensors=1 << 63),
        "kBadCount",
    ),
    "negative_kv_count": (lambda: GgufBytes().build(n_kv=1 << 63), "kBadCount"),
    "kv_count_beyond_file": (lambda: GgufBytes().build(n_kv=1 << 40), "kTruncated"),
    "empty_key": (lambda: GgufBytes().kv_raw(b"", U32, u32(1)).build(), "kEmptyKey"),
    "nul_in_key": (
        lambda: GgufBytes().kv_raw(b"a\0b", U32, u32(1)).build(),
        "kNulInKey",
    ),
    "duplicate_key": (
        lambda: GgufBytes().kv("a.b", U32, 1).kv("a.b", U32, 2).build(),
        "kDuplicateKey",
    ),
    "bad_value_type": (
        lambda: GgufBytes().kv_raw(b"a", 13, b"\0").build(),  # 1 value byte
        "kBadValueType",
    ),
    "bad_array_type": (
        lambda: GgufBytes().kv_array("a", 13, b"", 0).build(),
        "kBadValueType",
    ),
    "nested_array": (
        lambda: GgufBytes().kv_array("a", ARRAY, b"", 0).build(),
        "kNestedArray",
    ),
    "string_too_long": (
        lambda: GgufBytes().kv_raw(b"a", STRING, u64(GIB + 1)).build(),
        "kStringTooLong",
    ),
    "array_too_long": (
        lambda: GgufBytes().kv_array("a", U8, b"", GIB + 1).build(),
        "kArrayTooLong",
    ),
    "alignment_not_u32": (
        lambda: GgufBytes().kv("general.alignment", U64, 64).build(),
        "kBadAlignmentType",
    ),
    "alignment_not_power_of_2": (
        lambda: GgufBytes().kv("general.alignment", U32, 48).build(),
        "kBadAlignment",
    ),
    "alignment_zero": (
        lambda: GgufBytes().kv("general.alignment", U32, 0).build(),
        "kBadAlignment",
    ),
    "nul_in_tensor_name": (lambda: tensor_file(name=b"a\0"), "kNulInTensorName"),
    "tensor_name_64_bytes": (lambda: tensor_file(name=b"x" * 64), "kTensorNameTooLong"),
    "duplicate_tensor_name": (
        lambda: two_tensors(TINY_TENSOR_BYTES, b"t"),
        "kDuplicateTensorName",
    ),
    "five_dims": (lambda: tensor_file(dims=(1, 1, 1, 1, 32)), "kTooManyDims"),
    "negative_dim": (lambda: tensor_file(dims=(1 << 63,)), "kNegativeDim"),
    "element_count_overflow": (
        lambda: tensor_file(dims=(1 << 32, 1 << 32)),
        "kElementCountOverflow",
    ),
    "unknown_type": (lambda: tensor_file(ggml_type=44), "kBadTensorType"),
    "removed_type": (lambda: tensor_file(ggml_type=4), "kBadTensorType"),
    "row_not_block_multiple": (
        lambda: tensor_file(dims=(16,), ggml_type=GGML_Q4_0),
        "kRowNotBlockMultiple",
    ),
    "tensor_bytes_overflow": (
        lambda: tensor_file(dims=(1 << 62,), ggml_type=GGML_F64),
        "kTensorTooLarge",
    ),
    "first_offset_not_zero": (lambda: tensor_file(offset=32), "kBadTensorOffset"),
    "gap_between_tensors": (
        lambda: two_tensors(2 * TINY_TENSOR_BYTES),
        "kBadTensorOffset",
    ),
    "data_missing": (
        lambda: GgufBytes().tensor(b"t", [TINY_TENSOR_ELEMENTS], GGML_F32, 0).build(),
        "kDataTruncated",
    ),
}


@pytest.mark.parametrize("case", INVALID_CASES, ids=list(INVALID_CASES))
def test_invalid_file_is_rejected_with_its_reason(core, case):
    make, expected = INVALID_CASES[case]

    assert core.parse(make()) == expected


def test_error_location_is_reported(native_core):
    data = GgufBytes().kv("a.b", U32, 1).kv("a.c", U32, 2).kv("a.b", U32, 3).build()

    assert native_core.parse(data) == "kDuplicateKey"

    assert native_core.number("odana_gguf_error_index") == 2
    assert 0 < native_core.number("odana_gguf_error_offset") < len(data)


# Incremental reading -------------------------------------------------------


def small_valid_file(tmp_path) -> bytes:
    def add(writer):
        add_scalars_and_strings(writer)
        writer.add_key_value("t.arr.str", ["ab", "c"], V.ARRAY, sub_type=V.STRING)
        writer.add_tensor("f32", np.zeros(32, dtype=np.float32))

    return write_gguf(tmp_path / "small.gguf", add)


def test_every_prefix_asks_for_more(core, tmp_path):
    data = small_valid_file(tmp_path)
    assert core.parse(data) == "kOk"
    header_size = core.header()["header_size"]
    step = 1 if isinstance(core, NativeCore) else WASM_PREFIX_STEP

    for prefix in range(0, header_size, step):
        assert core.parse(data[:prefix], len(data)) == "kNeedMore", prefix
        need = core.number("odana_gguf_need")
        assert prefix < need <= header_size, prefix


def test_following_need_finishes(core, tmp_path):
    data = small_valid_file(tmp_path)
    available, rounds = 1, 0

    while core.parse(data[:available], len(data)) == "kNeedMore":
        available = core.number("odana_gguf_need")
        rounds += 1
        assert rounds < len(data), "reader does not make progress"

    assert core.parse(data[:available], len(data)) == "kOk"


def test_header_beyond_file_size_is_truncated(core, tmp_path):
    data = small_valid_file(tmp_path)

    assert core.parse(data[:40], 40) == "kTruncated"


# ggml types ------------------------------------------------------------------


def test_type_table_matches_ggml(core):
    sizes = core.type_sizes()

    assert len(sizes) == oracle.GGML_TYPE_COUNT
    for ggml_type, block_and_bytes in sizes.items():
        if ggml_type in oracle.REMOVED_TYPES:
            assert block_and_bytes == (0, 0), ggml_type
        else:
            assert block_and_bytes == oracle.TYPE_SIZES[ggml_type], ggml_type


# Real model headers ----------------------------------------------------------


def read_header(core, path: Path) -> tuple[str, bytes]:
    """Parses a file's header, reading more while the reader asks for it.

    Returns (status name, the bytes given to the last parse). Each round reads
    at least READ_GROWTH times more: the reader's `need` only covers its next
    field, so following it exactly re-parses a megabyte vocabulary once per
    field (hours on a 151k-token model); growing geometrically keeps the
    rounds at log2(header / first read)."""
    file_size = path.stat().st_size
    wanted = INITIAL_READ_BYTES
    with path.open("rb") as file:
        while True:
            file.seek(0)
            data = file.read(wanted)
            status = core.parse(data, file_size)
            if status != "kNeedMore" or len(data) >= file_size:
                return status, data
            wanted = max(core.number("odana_gguf_need"), READ_GROWTH * len(data))


class _CreepingNeedCore:
    """Stands in for the reader on a large header: until `header_bytes` are
    given it answers kNeedMore and asks for only NEED_STEP bytes more, the way
    the real reader asks for the next field. Fails after MAX_PARSES calls."""

    NEED_STEP = 8  # bytes: about one small GGUF field
    MAX_PARSES = 64  # far above log2(header / first read) + a few

    def __init__(self, header_bytes: int):
        self.header_bytes = header_bytes
        self.parses = 0
        self.given = 0

    def parse(self, data: bytes, file_size: int) -> str:
        self.parses += 1
        assert self.parses <= self.MAX_PARSES, "read_header re-parses too often"
        self.given = len(data)
        return "kOk" if self.given >= self.header_bytes else "kNeedMore"

    def number(self, name: str) -> int:
        assert name == "odana_gguf_need"
        return self.given + self.NEED_STEP


def test_read_header_grows_reads_geometrically(tmp_path):
    """A reader that asks for a few bytes at a time (a 151k-token vocabulary
    is megabytes of small fields) must not make read_header re-parse the file
    once per field: real-model tests would run for hours."""
    header_bytes = 4 * INITIAL_READ_BYTES
    path = tmp_path / "big_header.gguf"
    with path.open("wb") as file:
        file.truncate(2 * header_bytes)
    core = _CreepingNeedCore(header_bytes)

    status, data = read_header(core, path)

    assert status == "kOk"
    assert len(data) >= header_bytes


MODEL_PARAMS = [pytest.param(p, id=p.name) for p in MODEL_FILES] or [
    pytest.param(
        None, id="none", marks=pytest.mark.skip(reason=f"no models in {MODEL_DIR}")
    )
]


@pytest.mark.real_models
@pytest.mark.parametrize("path", MODEL_PARAMS)
def test_real_model_header_matches_gguf_py(native_core, path):
    status, _ = read_header(native_core, path)
    assert status == "kOk"
    want = oracle.expected(path)

    header = native_core.header()
    assert header["version"] == want["version"]
    assert header["alignment"] == want["alignment"]
    assert header["data_offset"] == want["data_offset"]
    assert header["data_offset"] + header["data_size"] <= path.stat().st_size
    got_kvs = native_core.kvs()
    assert [k for k, _ in got_kvs] == [k for k, _ in want["kvs"]]
    for (key, got), (_, expected) in zip(got_kvs, want["kvs"]):
        assert got == expected, key
    assert native_core.tensors() == want["tensors"]


@pytest.mark.real_models
def test_wasm_reads_a_real_header_like_native(core_builds, native_core, page):
    if not MODEL_FILES:
        pytest.skip(f"no models in {MODEL_DIR}")
    path = min(MODEL_FILES, key=lambda p: p.stat().st_size)
    status, data = read_header(native_core, path)
    assert status == "kOk"
    wasm = WasmCore(page, core_builds["wasm"].read_bytes())

    assert wasm.parse(data, path.stat().st_size) == "kOk"

    assert wasm.fetch("odana_gguf_dump_all") == native_core.fetch("odana_gguf_dump_all")
    wasm.close()
