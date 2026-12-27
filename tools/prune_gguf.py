"""Writes a copy of a mixture-of-experts GGUF with fewer experts per layer
(ARCHITECTURE 19.4). Nothing is decoded or requantized: the kept experts' bytes
are copied as they are.

What it computes: for every layer, the `keep` experts with the highest saliency
score stay, in their original order. A per-expert tensor has the expert as its
last ggml dimension, so one expert is one contiguous byte range; those ranges
are copied. `<arch>.expert_count` becomes `keep`. Because the router normalizes
its weights over the selected experts only, the result equals the original with
the removed experts masked out of the selection (tests/test_prune_gguf.py).

Inputs: a single-file GGUF and a saliency file:
  {"expert_count": E, "scores": [[E numbers] or null, ...]}  one row per layer
(null for a layer without experts; higher score = more important).
Outputs: the new file, plus the metadata array `odana.prune.kept_experts`
(int32, the original ids of the kept experts, layer after layer). It is written
as "<name>.partial" and renamed when complete; an existing file is never
replaced.

Leaves to others: measuring saliency (odana_eval `dbg_saliency`), and judging
the quality of the pruned model. Dropping whole layers is not offered: where the
layer kind follows from the index (Qwen3.5's full_attention_interval), removing
a layer changes the kind of every later one.

Usage:
  python tools/prune_gguf.py MODEL.gguf --saliency S.json --keep 96
      (--out FILE | --out-dir DIR) [--dry-run]

Extending: a new per-expert tensor name goes into PER_EXPERT_SUFFIXES; a new
ggml type is a row in TYPE_BLOCKS (a test compares it with the core's table).
Runs on Python 3.9 (the Windows side), standard library only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys

MAGIC = b"GGUF"
VERSIONS = (2, 3)  # same layout: 64-bit counts and lengths
DEFAULT_ALIGNMENT = 32  # bytes; `general.alignment` overrides it
COPY_BYTES = 16 << 20  # one read / write step, bounds the memory used
KEPT_KEY = "odana.prune.kept_experts"

# gguf_metadata_value_type
_U32, _I32, _STRING, _ARRAY = 4, 5, 8, 9
_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<B",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_INTEGERS = {0, 1, 2, 3, 4, 5, 10, 11}

# ggml type id -> (values per block, bytes per block); core/gguf/ggml_types.h.
TYPE_BLOCKS = {
    0: (1, 4),  # f32
    1: (1, 2),  # f16
    2: (32, 18),  # q4_0
    3: (32, 20),  # q4_1
    6: (32, 22),  # q5_0
    7: (32, 24),  # q5_1
    8: (32, 34),  # q8_0
    9: (32, 36),  # q8_1
    10: (256, 84),  # q2_K
    11: (256, 110),  # q3_K
    12: (256, 144),  # q4_K
    13: (256, 176),  # q5_K
    14: (256, 210),  # q6_K
    15: (256, 292),  # q8_K
    16: (256, 66),  # iq2_xxs
    17: (256, 74),  # iq2_xs
    18: (256, 98),  # iq3_xxs
    19: (256, 50),  # iq1_s
    20: (32, 18),  # iq4_nl
    21: (256, 110),  # iq3_s
    22: (256, 82),  # iq2_s
    23: (256, 136),  # iq4_xs
    24: (1, 1),  # i8
    25: (1, 2),  # i16
    26: (1, 4),  # i32
    27: (1, 8),  # i64
    28: (1, 8),  # f64
    29: (256, 56),  # iq1_m
    30: (1, 2),  # bf16
    34: (256, 54),  # tq1_0
    35: (256, 66),  # tq2_0
    39: (32, 17),  # mxfp4
    40: (64, 36),  # nvfp4
    41: (128, 18),  # q1_0
    42: (64, 18),  # q2_0
    43: (1, 1),  # f8_e4m3
}

# What follows "blk.<layer>." in tensors with one entry per expert. The shared
# expert's tensors (ffn_*_shexp) are not among them.
PER_EXPERT_SUFFIXES = {
    "ffn_gate_inp.weight",  # router rows
    "ffn_gate_inp.bias",
    "exp_probs_b.bias",
    "exp_probs_b.weight",
} | {
    f"ffn_{part}_exps.{kind}"
    for part in ("gate", "up", "down", "gate_up")
    for kind in ("weight", "scale", "bias")
}


class PruneError(ValueError):
    """The request cannot be carried out; nothing was written."""


@dataclass
class Kv:
    """One metadata pair; raw is its exact bytes in the file (key included)."""

    key: str
    vtype: int
    payload: bytes

    @property
    def raw(self) -> bytes:
        return _string(self.key) + struct.pack("<I", self.vtype) + self.payload


@dataclass
class Tensor:
    """One tensor info. dims in ggml order (ne0 first); offset in the data part."""

    name: str
    dims: list[int]
    type: int
    offset: int

    @property
    def nbytes(self) -> int:
        """Size of the data without padding."""
        block, size = TYPE_BLOCKS[self.type]
        return math.prod(self.dims) // block * size


@dataclass
class Header:
    path: Path
    version: int
    kvs: list[Kv] = field(default_factory=list)
    tensors: list[Tensor] = field(default_factory=list)
    alignment: int = DEFAULT_ALIGNMENT
    data_start: int = 0  # file offset of the data part

    def integer(self, key: str) -> int | None:
        """An integer metadata value, or None when absent."""
        for kv in self.kvs:
            if kv.key == key and kv.vtype in _INTEGERS:
                return struct.unpack(_SCALARS[kv.vtype], kv.payload)[0]
        return None

    def text(self, key: str) -> str | None:
        """A string metadata value, or None when absent."""
        for kv in self.kvs:
            if kv.key == key and kv.vtype == _STRING:
                return kv.payload[8:].decode("utf-8")
        return None


def _string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _align(size: int, alignment: int) -> int:
    return (size + alignment - 1) // alignment * alignment


class _Reader:
    """Reads header fields in order; a short file raises PruneError."""

    def __init__(self, f):
        self.f = f

    def take(self, count: int) -> bytes:
        data = self.f.read(count)
        if len(data) != count:
            raise PruneError("not a valid GGUF: the header is cut short")
        return data

    def number(self, fmt: str) -> int:
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> bytes:
        """A length-prefixed string, prefix included."""
        prefix = self.take(8)
        return prefix + self.take(struct.unpack("<Q", prefix)[0])

    def value(self, vtype: int) -> bytes:
        """The payload bytes of a metadata value."""
        if vtype in _SCALARS:
            return self.take(struct.calcsize(_SCALARS[vtype]))
        if vtype == _STRING:
            return self.string()
        if vtype != _ARRAY:
            raise PruneError(f"not a valid GGUF: metadata type {vtype}")
        head = self.take(12)
        subtype, count = struct.unpack("<IQ", head)
        if subtype in _SCALARS:
            return head + self.take(count * struct.calcsize(_SCALARS[subtype]))
        return head + b"".join(self.value(subtype) for _ in range(count))


def read_header(path: Path) -> Header:
    """Parses metadata and tensor infos; reads no tensor data."""
    with open(path, "rb") as f:
        r = _Reader(f)
        if r.take(4) != MAGIC:
            raise PruneError(f"{path} is not a GGUF file")
        header = Header(Path(path), r.number("<I"))
        if header.version not in VERSIONS:
            raise PruneError(f"GGUF version {header.version} is not supported")
        n_tensors, n_kv = r.number("<Q"), r.number("<Q")
        for _ in range(n_kv):
            key = r.string()[8:].decode("utf-8")
            vtype = r.number("<I")
            header.kvs.append(Kv(key, vtype, r.value(vtype)))
        for _ in range(n_tensors):
            name = r.string()[8:].decode("utf-8")
            dims = [r.number("<Q") for _ in range(r.number("<I"))]
            tensor = Tensor(name, dims, r.number("<I"), r.number("<Q"))
            if tensor.type not in TYPE_BLOCKS:
                raise PruneError(f"{name}: unknown tensor type {tensor.type}")
            header.tensors.append(tensor)
        header.alignment = header.integer("general.alignment") or DEFAULT_ALIGNMENT
        header.data_start = _align(f.tell(), header.alignment)
    return header


def _layer_and_suffix(name: str) -> tuple[int, str] | None:
    """("blk.<layer>.<suffix>") -> (layer, suffix); None for other tensors."""
    parts = name.split(".", 2)
    if len(parts) == 3 and parts[0] == "blk" and parts[1].isdigit():
        return int(parts[1]), parts[2]
    return None


def _expert_axis(dims: list[int]) -> int:
    """Index of the expert dimension: the last one, not counting trailing ones
    (a router bias may be stored as [experts, 1])."""
    axis = len(dims) - 1
    while axis > 0 and dims[axis] == 1:
        axis -= 1
    return axis


def _expert_layers(header: Header, experts: int) -> dict[str, int]:
    """Name of every per-expert tensor -> its layer. Refuses a tensor whose name
    says "one entry per expert" and whose shape does not."""
    found = {}
    for t in header.tensors:
        where = _layer_and_suffix(t.name)
        if where is None:
            continue
        layer, suffix = where
        if suffix not in PER_EXPERT_SUFFIXES:
            if "_exps" in suffix or "exp_probs" in suffix:
                raise PruneError(f"{t.name}: unknown per-expert tensor")
            continue
        if t.dims[_expert_axis(t.dims)] != experts or t.nbytes % experts != 0:
            raise PruneError(f"{t.name}: shape {t.dims} has no {experts} experts")
        found[t.name] = layer
    if not found:
        raise PruneError("the file has expert_count but no per-expert tensors")
    return found


def _read_scores(saliency: Path | dict, experts: int) -> list:
    """The "scores" rows of a saliency file, or of its parsed contents."""
    try:
        if not isinstance(saliency, dict):
            saliency = json.loads(Path(saliency).read_text(encoding="utf-8"))
        count, scores = saliency["expert_count"], saliency["scores"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PruneError(f"cannot read the saliency: {error}") from error
    if count != experts:
        raise PruneError(f"saliency has expert_count {count}, the model {experts}")
    return scores


def select_experts(row: list | None, layer: int, experts: int, keep: int) -> list[int]:
    """Ids of the `keep` highest scores of a layer, ascending (ties: lower id)."""
    if row is None or len(row) != experts:
        raise PruneError(f"saliency: layer {layer} needs {experts} scores")
    if not all(isinstance(s, (int, float)) and math.isfinite(s) for s in row):
        raise PruneError(f"saliency: layer {layer} has a score that is not a number")
    return sorted(sorted(range(experts), key=lambda e: (-row[e], e))[:keep])


@dataclass
class Plan:
    """What a prune would write: per tensor, the new info and the expert ids to
    copy (None: the whole tensor)."""

    header: Header
    experts: int
    keep: int
    kvs: list[Kv]
    tensors: list[tuple[Tensor, Tensor, list[int] | None]]
    head: bytes
    out_bytes: int

    def report(self) -> dict:
        """Sizes for a preview (bytes)."""
        return {
            "expert_count": self.experts,
            "keep": self.keep,
            "in_bytes": self.header.path.stat().st_size,
            "out_bytes": self.out_bytes,
        }


def _check_model(header: Header, keep: int) -> tuple[str, int]:
    """(metadata key of the expert count, expert count) of a prunable file."""
    if (header.integer("split.count") or 1) > 1:
        raise PruneError("split GGUF files are not supported; merge them first")
    arch = header.text("general.architecture")
    key = f"{arch}.expert_count"
    experts = header.integer(key) or 0
    if experts <= 0:
        raise PruneError(f"no {key}: this is not a mixture-of-experts model")
    if (header.integer(f"{arch}.expert_group_count") or 1) > 1:
        raise PruneError("expert groups are not supported")
    used = header.integer(f"{arch}.expert_used_count") or 1
    if keep < used:
        raise PruneError(f"keep {keep} < expert_used_count {used}")
    if keep >= experts:
        raise PruneError(f"keep {keep} removes nothing: expert_count is {experts}")
    return key, experts


def make_plan(model: Path, saliency: Path | dict, keep: int) -> Plan:
    """Checks the request and lays out the new file. Reads only the header."""
    header = read_header(model)
    count_key, experts = _check_model(header, keep)
    layers = _expert_layers(header, experts)
    scores = _read_scores(saliency, experts)
    kept = {
        layer: select_experts(
            scores[layer] if layer < len(scores) else None, layer, experts, keep
        )
        for layer in sorted(set(layers.values()))
    }

    tensors, offset = [], 0
    for old in header.tensors:
        ids = kept[layers[old.name]] if old.name in layers else None
        dims = list(old.dims)
        if ids is not None:
            dims[_expert_axis(dims)] = keep
        new = replace(old, dims=dims, offset=offset)
        tensors.append((old, new, ids))
        offset = _align(offset + new.nbytes, header.alignment)

    kvs = []
    for kv in header.kvs:
        if kv.key == count_key:
            kv = replace(kv, payload=struct.pack(_SCALARS[kv.vtype], keep))
        if kv.key != KEPT_KEY:  # an earlier prune's ids no longer apply
            kvs.append(kv)
    flat = [e for layer in sorted(kept) for e in kept[layer]]
    ids_payload = struct.pack(f"<IQ{len(flat)}i", _I32, len(flat), *flat)
    kvs.append(Kv(KEPT_KEY, _ARRAY, ids_payload))

    head = _head_bytes(header, kvs, [new for _, new, _ in tensors])
    return Plan(header, experts, keep, kvs, tensors, head, len(head) + offset)


def _head_bytes(header: Header, kvs: list[Kv], tensors: list[Tensor]) -> bytes:
    """Everything before the data part, padded to the alignment."""
    out = [MAGIC, struct.pack("<IQQ", header.version, len(tensors), len(kvs))]
    out += [kv.raw for kv in kvs]
    for t in tensors:
        shape = struct.pack(f"<I{len(t.dims)}Q", len(t.dims), *t.dims)
        out += [_string(t.name), shape, struct.pack("<IQ", t.type, t.offset)]
    head = b"".join(out)
    return head + bytes(_align(len(head), header.alignment) - len(head))


def _copy(source, target, start: int, count: int) -> None:
    """Copies count bytes from file offset start."""
    source.seek(start)
    while count > 0:
        data = source.read(min(count, COPY_BYTES))
        if not data:
            raise PruneError("the model file is shorter than its header says")
        target.write(data)
        count -= len(data)


def _write(plan: Plan, target) -> None:
    """Writes the header and every tensor, padded to the alignment."""
    target.write(plan.head)
    with open(plan.header.path, "rb") as source:
        for old, new, ids in plan.tensors:
            start = plan.header.data_start + old.offset
            if ids is None:
                _copy(source, target, start, old.nbytes)
            else:
                size = old.nbytes // plan.experts
                for e in ids:
                    _copy(source, target, start + e * size, size)
            target.write(bytes(_align(new.nbytes, plan.header.alignment) - new.nbytes))


def write_plan(plan: Plan, out: Path) -> None:
    """Writes the planned file to out (which must not exist)."""
    out = Path(out)
    if out.exists():
        raise PruneError(f"{out} exists; choose another name")
    out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out.parent).free
    if free < plan.out_bytes:
        raise PruneError(f"{out.parent}: {plan.out_bytes} bytes needed, {free} free")
    partial = out.with_name(out.name + ".partial")
    try:
        with open(partial, "xb") as target:
            _write(plan, target)
    except FileExistsError as error:
        raise PruneError(f"{partial} exists: another export, or a dead one") from error
    except BaseException:
        partial.unlink()
        raise
    os.rename(partial, out)


def prune(model: Path, saliency: Path | dict, keep: int, out: Path) -> dict:
    """Writes model with `keep` experts per layer to out; returns the sizes."""
    plan = make_plan(model, saliency, keep)
    write_plan(plan, out)
    return plan.report()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("--saliency", type=Path, required=True)
    parser.add_argument("--keep", type=int, required=True, help="experts per layer")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--out", type=Path, help="the new file")
    where.add_argument(
        "--out-dir", type=Path, help="folder; the name becomes MODEL-moe<keep>.gguf"
    )
    parser.add_argument("--dry-run", action="store_true", help="only print the sizes")
    args = parser.parse_args(argv)
    out = args.out or args.out_dir / f"{args.model.stem}-moe{args.keep}.gguf"
    try:
        plan = make_plan(args.model, args.saliency, args.keep)
        if not args.dry_run:
            write_plan(plan, out)
    except (PruneError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps({**plan.report(), "out": str(out), "written": not args.dry_run}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
