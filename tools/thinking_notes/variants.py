"""Measures the ideas of docs/research/reasoning_context_ideas.md that are not
just another note text (those are styles of notes.py, run by replay.py).
ARCHITECTURE 4.12 "Fikir ölçümleri", results in RESEARCH 43.7.

Every experiment cuts recorded thinking as replay.py does, asks for the answer
at once and writes replay.py's row format, so replay.table reads all of them:
  kv      no note: what the sliding windows still hold (windows), sentences
          picked by falling entropy with their own keys and values (anchors),
          as many random sentences (random), k-means pooled rows (pool; weighted:
          with cluster sizes counted), every n-th row (stride, the control);
  slots   recompute's context with keep-kv's note rows in chosen full-attention
          slots: which slots carry what the note saw;
  chain   several folds in one thinking: notes pile up (append), one note is
          rewritten (overwrite), the runtime keeps a table and the model writes
          changes (table);
  shadow  a note with 64 or 128 pooled rows of the thinking in front of it: do
          they make up for what the note's text left out;
  second  the note is written by another model that reads the thinking;
  label   the texts of a second run (--texts), fed again without the thinking
          and with a line that says what they are: is a bare list read at all?
  oracle  no note: the sentences that state the judge's right results keep their
          own keys and values, chosen with the answers known: the ceiling of
          every method that picks sentences.

Inputs: as replay.py; second also --writer (a ChatML GGUF). Output: JSON lines
in --out; tasks already there are skipped.
Leaves to others: styles (notes.py), arms and answers (experiment.py,
replay.py), what the rows' bytes are (Model::SaveKvRows).

Extending: an experiment is a function (session, task, thinking, args, scratch)
-> rows and an entry in EXPERIMENTS.
"""

import argparse
import json
import re
import tempfile
import time
from pathlib import Path

import numpy as np

from tools.thinking_notes import experiment as ex
from tools.thinking_notes import notes, replay, tasks

HEAD_DIM = 128  # Inkling2's kHeadDim: columns of one key/value head
# Physical layer of every full-attention slot of Inkling 2 Mini in the order of
# read_kv: the 24 layers first, then the loop (layers 6..17) passed twice more.
SLOT_LAYERS = [5, 11, 17, 23, 11, 17, 11, 17]
CACHES = 2 * len(SLOT_LAYERS)  # keys, then values of each slot
FALL = 3  # tokens after a peak over which the entropy must have fallen
KMEANS_STEPS = 10
PROBE = 32  # forced tokens behind the KL of `slots`
# What stands before and after the same text. "neutral" is the control: another
# sentence that says nothing about the values.
LABELS = {
    "bare": ("", ""),
    "neutral": ("I keep my notes short and write them on one line.\n", ""),
    "label": ("Results so far, each worked out from the task and final. I copy these values as they are:\n", ""),
    "after": ("", "\nThe values above are the results I have worked out so far. I copy them as they are."),
}
ANCHOR_BUDGETS = (150, 540)  # tokens: as the idea says; as large as a scaffolded note
ORACLE_BUDGETS = (540, 1500)  # tokens: as large as a note; nearly every stating sentence
SLOT_GROUPS = {
    **{f"layer {n}": [i for i, layer in enumerate(SLOT_LAYERS) if layer == n] for n in (5, 11, 17, 23)},
    "layers 5+11": [0, 1, 4, 6],
    "layers 17+23": [2, 3, 5, 7],
    "pass 1": [1, 2],
    "pass 2": [4, 5],
    "pass 3": [6, 7],
    "all": list(range(len(SLOT_LAYERS))),
}

COLD = notes.Cut("", "", temperature=0)  # notes without sampling luck

APPEND_CUE = (
    "\n\nI stop to take notes. The thinking since my last notes will be gone; the task and all my notes stay visible. I write "
    "only what is new since the last notes, one short line each.\n"
)
OVERWRITE_CUE = (
    "\n\nI stop to rewrite my notes. The thinking above AND my old notes will be gone, only the task and the new notes stay. So "
    "the new list repeats every result of the old notes and adds the new ones, one short line each.\n"
)
TABLE_CUE = (
    "\n\nI update my table of results. Only changes, one per line: '+name = value' adds or corrects an entry, '-name' removes "
    "one. The rest of the table stays as it is.\n"
)
TABLE_NOTE = "\n\nMy table of results so far:\n{table}End of the table. I go on from here.\n\n"


# --- Anchors (1.3, 3.1) ---


def sentences(pieces: list[str]) -> list[tuple[int, int]]:
    """Token ranges of sentences: they end at a line break, or at closing
    punctuation followed by white space. pieces: the text of each token."""
    spans, start = [], 0
    for i, piece in enumerate(pieces):
        following = pieces[i + 1] if i + 1 < len(pieces) else ""
        broken = "\n" in piece and "\n" not in following
        closed = piece.rstrip().endswith((".", "?", "!")) and following[:1].isspace() and "\n" not in following
        if broken or closed or not following:
            spans.append((start, i + 1))
            start = i + 1
    return spans


def entropies(session, ids: list[int], scratch: Path) -> np.ndarray:
    """Feeds ids one by one; the entropy (nats) of the distribution each token
    was drawn from."""
    out = []
    for token in ids:
        logp = ex.log_softmax(session.logits(scratch)[None])[0]
        out.append(-(np.exp(logp) * logp).sum())
        session.feed([token])
    return np.array(out)


def fitting(ordered: list[tuple[int, int]], budget: int) -> list[tuple[int, int]]:
    """Takes spans in the given order while they fit into `budget` tokens;
    returns them in text order."""
    taken = []
    for start, end in ordered:
        if end - start <= budget:
            taken.append((start, end))
            budget -= end - start
    return sorted(taken)


def anchors(entropy: np.ndarray, spans: list[tuple[int, int]], budget: int) -> list[tuple[int, int]]:
    """The sentences where entropy peaks highest and then falls (3.1)."""
    after = np.array([entropy[t + 1 : t + 1 + FALL].mean() if t + 1 < len(entropy) else entropy[t] for t in range(len(entropy))])
    score = entropy + (entropy - after)
    return fitting(sorted(spans, key=lambda s: -score[s[0] : s[1]].max()), budget)


def stating(pieces: list[str], spans: list[tuple[int, int]], judge, budget: int) -> list[tuple[int, int]]:
    """The first sentence that states each right result, as far as `budget`
    tokens go: what the best possible choice of sentences would keep."""
    seen, first = set(), []
    for a, b in spans:
        new = set(tasks.right(judge("".join(pieces[a:b])))) - seen
        if new:
            seen |= new
            first.append((a, b))
    return fitting(first, budget)


def keep_only(session, first: int, count: int, spans: list[tuple[int, int]]) -> None:
    """Drops positions [first, first + count) except spans (sorted, relative to
    first), last gap first so that earlier positions stay valid."""
    end = count
    for start, stop in [*reversed(spans), (0, 0)]:
        if end > stop:
            session.drop(first + stop, end - stop)
        end = start


# --- Pooled rows (2.1) ---


def _far_apart(points: np.ndarray, count: int) -> np.ndarray:
    """Row numbers of `count` points, each the farthest from those before it
    (evenly spaced seeds can coincide)."""
    chosen, near = [0], ((points - points[0]) ** 2).sum(1)
    while len(chosen) < count:
        chosen.append(int(near.argmax()))
        near = np.minimum(near, ((points - points[chosen[-1]]) ** 2).sum(1))
    return np.array(chosen)


def _cluster_means(owner: np.ndarray, x: np.ndarray, rows: int, empty: np.ndarray) -> np.ndarray:
    """Mean of x per cluster; rows of `empty` where a cluster has no member."""
    count = np.bincount(owner, minlength=rows)[:, None]
    total = np.zeros((rows, x.shape[1]))
    np.add.at(total, owner, x)
    return np.where(count > 0, total / np.maximum(count, 1), empty)


def pool(keys: np.ndarray, values: np.ndarray, rows: int, weighted: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """k-means of the keys per head, values averaged over the same clusters;
    [n, heads, head_dim] -> [rows, heads, head_dim], in the order of the
    clusters' mean position.
    weighted: [n, ...] instead, every row replaced by its cluster's mean. In
    softmax n equal rows weigh what one row with +log n would (CentroidKV,
    2506.11418), so this shows the quality of pooling with that correction,
    not its saving."""
    size = len(keys) if weighted else rows
    out_k, out_v = np.empty((size, *keys.shape[1:])), np.empty((size, *values.shape[1:]))
    for head in range(keys.shape[1]):
        k, v = keys[:, head].astype(np.float64), values[:, head].astype(np.float64)
        centers = k[_far_apart(k, rows)]
        for _ in range(KMEANS_STEPS):
            owner = ((centers**2).sum(1) - 2 * k @ centers.T).argmin(1)
            centers = _cluster_means(owner, k, rows, centers)
        mean_v = _cluster_means(owner, v, rows, np.zeros_like(centers))
        if weighted:
            out_k[:, head], out_v[:, head] = centers[owner], mean_v[owner]
            continue
        place = _cluster_means(owner, np.arange(len(k), dtype=float)[:, None], rows, np.full((rows, 1), len(k)))
        order = np.argsort(place[:, 0], kind="stable")
        out_k[:, head] = centers[order]
        out_v[:, head] = mean_v[order]
    return out_k, out_v


def fold_rows(raw: np.ndarray, count: int, rows: int, how: str) -> np.ndarray:
    """read_kv bytes (FP16) of `count` rows reduced to `rows` rows (to `rows`
    distinct ones for "weighted")."""
    caches = raw.view(np.float16).reshape(CACHES, count, -1, HEAD_DIM)
    out = []
    for keys, values in zip(caches[::2], caches[1::2]):
        if how == "stride":
            at = np.linspace(0, count - 1, rows).round().astype(int)
            out += [keys[at], values[at]]
        else:
            out += pool(keys, values, rows, how == "weighted")
    return np.concatenate([x.astype(np.float16).ravel() for x in out]).view(np.uint8)


# --- Several folds (3.6, 4.1, MemAgent) ---


PROSE = ("how", "example")  # entries of notes.SLEEP_DIFF_METHOD


def patch(table: dict[str, str], line: str) -> None:
    """Applies one '+name = value', '-name' or '=next: ...' line; ignores
    anything else."""
    if m := re.match(r"\+\s*([^=:]+?)\s*[=:]\s*(.+)", line):
        # A remark in brackets is no part of a value, but may be one of a rule.
        table[m[1]] = m[2].strip() if m[1] in PROSE else m[2].split("(")[0].strip()
    elif m := re.match(r"=\s*next\s*:\s*(.+)", line):
        table["next"] = m[1].strip()
    elif m := re.match(r"-\s*(.+)", line):
        table.pop(m[1].strip(), None)


def render(table: dict[str, str]) -> str:
    return "".join(f"{k}: {v}\n" if k == "next" else f"{k} = {v}\n" for k, v in table.items())


def _listing(cue: str, header: str):
    """A chain style: one list under `header`."""
    return lambda session, seed, at=None: notes.fields(
        session, seed, cue, [(header, notes.FINDING_TOKENS, notes.MAX_FINDINGS)], at=COLD)


CHAIN = {
    "append": _listing(APPEND_CUE, notes.FINDINGS),
    "overwrite": _listing(OVERWRITE_CUE, notes.FINDINGS),
    "table": _listing(TABLE_CUE, "Changes:\n- +"),  # fields() continues a list while lines start with "-"
}


def chain(session, mode: str, head: int, parts: list[list[int]], styles=CHAIN) -> list[int]:
    """Feeds the thinking parts and folds after each one; the context (`head`
    tokens, then what is left) stays in the session. Returns each note's size."""
    session.save("start")
    held, sizes, table = 0, [], {}
    for i, part in enumerate(parts):
        session.feed(part)
        session.save("raw")
        note = styles[mode](session, i)
        if mode == "table":
            for line in session.decode(note.ids).split("\n"):
                patch(table, line.removeprefix("-").strip())
            session.restore("start")
            note = notes.fed(session, TABLE_NOTE.format(table=render(table)))
        elif mode == "append":
            session.drop(head + held, len(part))
            held += len(note.ids)
        else:
            session.drop(head, held + len(part))
            held = len(note.ids)
        sizes.append(len(note.ids))
    return sizes


# --- Experiments ---


class Recorder:
    """Answers from the session's present context, as rows of replay.py."""

    def __init__(self, session, task: tasks.Task, args):
        self.session, self.task, self.args, self.rows = session, task, args, []

    def __call__(self, arm: str, cut: int, note: int = 0, style: str = "", **more) -> None:
        self.session.save("arm")
        got = replay.answers(self.session, "arm", self.args.answers, self.task)
        self.rows.append({"task": self.task.name, "cut": cut, "arm": arm, "style": style, "note": note, **more, "answers": got})
        shown = {k: v for k, v in more.items() if not isinstance(v, str)}
        print(f"  {self.task.name} {cut} {style}:{arm} right {[len(a['solved']) for a in got]} {shown}", flush=True)


def _at_cuts(session, task: tasks.Task, thinking: str, args):
    """Yields (cut, prompt length, raw ids) with the slots "start" and "raw"
    saved and the session at the end of the raw thinking."""
    request = {"messages": [{"role": "user", "content": task.prompt}], "reasoning_effort": args.effort}
    head = session.tokenize(session.render(request) + ex.THINK_OPEN)
    ids = session.tokenize(thinking)
    session.feed(head, restart=True)
    session.save("start")
    session.save("raw")
    done = 0
    for cut in replay.cuts(session, ids, args.cuts):
        session.restore("raw")
        session.feed(ids[done:cut])
        session.save("raw")
        done = cut
        yield cut, len(head), ids[:cut]


def run_kv(session, task: tasks.Task, thinking: str, args, scratch: Path) -> list[dict]:
    record, entropy, traced = Recorder(session, task, args), np.empty(0), "start"
    for cut, head, raw in _at_cuts(session, task, thinking, args):
        record("full", cut)
        session.restore(traced)
        entropy = np.concatenate([entropy, entropies(session, raw[len(entropy) :], scratch)])
        traced = "traced"
        session.save(traced)
        session.restore("raw")
        session.drop(head, len(raw))
        record("windows", cut)

        pieces = [session.decode([i]) for i in raw]
        spans = sentences(pieces)
        shuffled = [spans[i] for i in np.random.default_rng(cut).permutation(len(spans))]
        chosen = {f"anchors-{n}": anchors(entropy, spans, n) for n in ANCHOR_BUDGETS}
        chosen[f"random-{ANCHOR_BUDGETS[-1]}"] = fitting(shuffled, ANCHOR_BUDGETS[-1])
        for name, kept in chosen.items():
            session.restore("raw")
            keep_only(session, head, len(raw), kept)
            text = "".join("".join(pieces[a:b]) for a, b in kept)
            record(name, cut, sum(b - a for a, b in kept), held=len(task.judge(text)), text=text)

        session.restore("raw")
        rows = session.read_kv(scratch, head, len(raw))
        for how in ("pool", "weighted", "stride"):
            start = time.monotonic()
            small = fold_rows(rows, len(raw), args.rows, how)
            seconds = round(time.monotonic() - start, 2)
            session.restore("raw")
            if how != "weighted" and len(raw) > args.rows:
                session.drop(head + args.rows, len(raw) - args.rows)
            session.write_kv(scratch, head, small)
            record(f"{how}-{args.rows}", cut, args.rows, seconds=seconds)
    return record.rows


def run_oracle(session, task: tasks.Task, thinking: str, args, scratch: Path) -> list[dict]:
    """The ceiling of every method that keeps chosen sentences without a note."""
    record = Recorder(session, task, args)
    for cut, head, raw in _at_cuts(session, task, thinking, args):
        record("full", cut)
        pieces = [session.decode([i]) for i in raw]
        for budget in ORACLE_BUDGETS:
            session.restore("raw")
            kept = stating(pieces, sentences(pieces), task.judge, budget)
            keep_only(session, head, len(raw), kept)
            text = "".join("".join(pieces[a:b]) for a, b in kept)
            record(f"oracle-{budget}", cut, sum(b - a for a, b in kept), held=len(tasks.right(task.judge(text))), text=text)
    return record.rows


def run_slots(session, task: tasks.Task, thinking: str, args, scratch: Path) -> list[dict]:
    record = Recorder(session, task, args)
    for cut, head, raw in _at_cuts(session, task, thinking, args):
        record("full", cut)
        session.restore("raw")
        note = notes.STYLES[args.style](session, cut, COLD)
        session.save("noted")
        probe = session.generate(PROBE, seed=cut)["ids"]
        reference = ex.forced_logits_from(session, "noted", probe, scratch)
        rows = {}
        for arm in ("keep-kv", "splice", "recompute"):
            ex.enter_arm(session, arm, ex.Branch(head, raw, note.ids), 0)
            session.save(arm)
            rows[arm] = session.read_kv(scratch, head, len(note.ids)).reshape(CACHES, -1)

        def measure(name: str, base: str, donor: str, slots: list[int]) -> None:
            """Context `base` with the note's rows of `slots` from `donor`."""
            mixed = rows[base].copy()
            for s in slots:
                mixed[2 * s : 2 * s + 2] = rows[donor][2 * s : 2 * s + 2]
            session.restore(base)
            session.write_kv(scratch, head, mixed.ravel())
            session.save("mixed")
            kl = ex.divergence(reference, ex.forced_logits_from(session, "mixed", probe, scratch))["kl"]
            session.restore("mixed")
            record(name, cut, len(note.ids), kl=round(kl, 4))

        for arm in rows:
            measure(arm, arm, arm, [])
        for name, slots in SLOT_GROUPS.items():
            measure(f"recompute+{name}", "recompute", "keep-kv", slots)
        measure("keep-kv+all", "keep-kv", "recompute", SLOT_GROUPS["all"])
    return record.rows


def run_chain(session, task: tasks.Task, thinking: str, args, scratch: Path) -> list[dict]:
    """The figure is read at the last cut, after all folds."""
    record, ends, raw, head = Recorder(session, task, args), [0], [], 0
    for cut, head, raw in _at_cuts(session, task, thinking, args):
        ends.append(cut)
    record("full", ends[-1])
    parts = [raw[a:b] for a, b in zip(ends, ends[1:])]
    session.restore("start")
    session.save("prompt")  # chain() saves its own "start"
    for mode in CHAIN:
        session.restore("prompt")
        sizes = chain(session, mode, head, parts)
        record(mode, ends[-1], sum(sizes) if mode == "append" else (sizes[-1] if sizes else 0), sizes=sizes)
    return record.rows


SHADOW_ROWS = (64, 128)


def enter_shadow(session, base: str, branch: ex.Branch, rows, count: int, scratch: Path) -> None:
    """Prompt, `count` pooled rows, note. The note's own rows are those written
    with the raw thinking in view (splice) or written behind the pooled rows
    (recompute). Sliding layers see the first `count` raw tokens, not the tail,
    so what the answer gains comes from the pooled rows."""
    session.restore("start")
    session.feed(branch.raw[:count])
    session.save("short")
    if base == "splice":
        session.restore("noted")
        session.drop(branch.start + count, len(branch.raw) - count, "short")
    session.write_kv(scratch, branch.start, rows)
    if base == "recompute":
        session.feed(branch.note)


def run_shadow(session, task: tasks.Task, thinking: str, args, scratch: Path) -> list[dict]:
    """With --style slots the text is known to miss most results (16 of 97)."""
    record = Recorder(session, task, args)
    for cut, head, raw in _at_cuts(session, task, thinking, args):
        record("full", cut)
        session.restore("raw")
        rows = session.read_kv(scratch, head, len(raw))
        note = notes.STYLES[args.style](session, cut, notes.Cut(task.prompt, session.decode(raw), temperature=0))
        session.save("noted")
        branch = ex.Branch(head, raw, note.ids)
        for arm in ("keep-kv", "splice", "recompute"):
            ex.enter_arm(session, arm, branch, 0)
            record(arm, cut, len(note.ids), args.style)
        for count in SHADOW_ROWS:
            for how in ("pool", "stride"):
                small = fold_rows(rows, len(raw), count, how)
                for base in ("splice", "recompute"):
                    enter_shadow(session, base, branch, small, count, scratch)
                    record(f"{base}+{how}-{count}", cut, len(note.ids) + count, args.style)
            # Counted clusters need every row, so the windows keep the raw tail: compare with keep-kv.
            session.restore("noted")
            session.write_kv(scratch, head, fold_rows(rows, len(raw), count, "weighted"))
            record(f"keep-kv+weighted-{count}", cut, len(note.ids) + count, args.style)
    return record.rows


def write_second(args, texts: dict[str, tuple[str, dict[int, str]]]) -> dict[str, dict[int, str]]:
    """The notes args.writer makes of {task: (prompt, {cut: raw thinking})}."""
    out: dict[str, dict[int, str]] = {}
    with ex.open_session(args.eval, args.writer, args.context) as session:
        stop = session.tokenize("<|im_end|>")
        for name, (prompt, raws) in texts.items():
            for cut, raw in raws.items():
                ask = notes.SLEEP.format(prompt=prompt, raw=raw)
                chat = f"<|im_start|>user\n{ask}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                session.feed(session.tokenize(chat), restart=True)
                out.setdefault(name, {})[cut] = session.generate(notes.SLEEP_TOKENS, temperature=0, stop_ids=stop)["text"]
    return out


def run_second(session, task: tasks.Task, thinking: str, args, scratch: Path) -> list[dict]:
    record = Recorder(session, task, args)
    for cut, head, raw in _at_cuts(session, task, thinking, args):
        record("full", cut)
        text = args.notes[task.name][cut]
        session.restore("raw")
        note = notes.given(text)(session, 0)
        session.save("noted")
        for arm in ("keep-kv", "splice", "recompute"):
            ex.enter_arm(session, arm, ex.Branch(head, raw, note.ids), 0)
            record(arm, cut, len(note.ids), "second", held=len(task.judge(text)), text=text)
    return record.rows


def read_texts(path: Path) -> dict[str, dict[int, str]]:
    """{task: {cut: note text}} of a `second` run's rows."""
    out: dict[str, dict[int, str]] = {}
    for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        if "text" in row:
            out.setdefault(row["task"], {})[row["cut"]] = row["text"]
    return out


def run_label(session, task: tasks.Task, thinking: str, args, scratch: Path) -> list[dict]:
    """args.notes[task][cut] as the only trace of the thinking, under every label."""
    record = Recorder(session, task, args)
    for cut, _, _ in _at_cuts(session, task, thinking, args):
        text = args.notes[task.name][cut].strip()
        for name, (before, after) in LABELS.items():
            session.restore("start")
            note = notes.given(before + text + after)(session, 0)
            record(f"recompute/{name}", cut, len(note.ids), "second", held=len(task.judge(text)))
    return record.rows


EXPERIMENTS = {"kv": run_kv, "slots": run_slots, "chain": run_chain, "second": run_second, "shadow": run_shadow, "label": run_label, "oracle": run_oracle}


def _cut_texts(args, todo: list[tasks.Task], known: dict[str, str]) -> dict[str, tuple[str, dict[int, str]]]:
    """write_second's input; the cuts are counted in args.model's tokens."""
    out = {}
    with ex.open_session(args.eval, args.model, args.context) as session:
        for task in todo:
            ids = session.tokenize(known[task.name])
            out[task.name] = (task.prompt, {cut: session.decode(ids[:cut]) for cut in replay.cuts(session, ids, args.cuts)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("experiment", choices=list(EXPERIMENTS))
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--writer", type=Path, help="second: the model that writes the notes")
    ap.add_argument("--texts", type=Path, help="label: the rows of a second run")
    ap.add_argument("--registers", type=int, nargs="*", default=[])
    ap.add_argument("--generate", nargs="*", default=[], help="other generated tasks by name, e.g. audit-31")
    ap.add_argument("--record", type=Path, required=True, help="recorded thinking; missing ones are generated and added")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cuts", type=int, nargs="+", default=[1500, 3500])
    ap.add_argument("--rows", type=int, default=256, help="kv: rows left by pool and stride")
    ap.add_argument("--style", choices=list(notes.STYLES), default="slots", help="slots, shadow: the note whose rows are swapped")
    ap.add_argument("--answers", type=int, default=1)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--context", type=int, default=16384)
    args = ap.parse_args()

    known = replay.read_thinking([args.record])
    rows = [json.loads(x) for x in args.out.read_text(encoding="utf-8").splitlines()] if args.out.exists() else []
    todo = [t for t in [*map(tasks.registers, args.registers), *map(tasks.make, args.generate)] if t.name not in {r["task"] for r in rows}]
    if args.experiment == "second":
        args.notes = write_second(args, _cut_texts(args, todo, known))
    if args.experiment == "label":
        args.notes = read_texts(args.texts)
    run = EXPERIMENTS[args.experiment]
    # These compute with the rows' numbers, so they need plain FP16 rows.
    session = ex.open_session(args.eval, args.model, args.context, kv_q8=args.experiment not in ("kv", "shadow"))
    with tempfile.TemporaryDirectory(dir=args.eval.parent) as folder, session:
        for task in todo:
            new = run(session, task, replay.thinking_for(session, task, known, args), args, Path(folder) / "row.bin")
            with args.out.open("a", encoding="utf-8") as out:
                out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
            rows += new
    print(replay.table(rows))


if __name__ == "__main__":
    main()
