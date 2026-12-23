"""The arms added for docs/research/reasoning_context_experiments.md (E1-E6):
forced closing, a warm restart after a loop, four gated slots, branches merged
in mid-flight, shadow rows behind a note; contexts and costs only, no model.

Extending: a new arm gets a test of the context it leaves behind.
"""

import sys
import time
from argparse import Namespace

import numpy as np
import pytest

from tests.test_thinking_notes_drive import SAY, TASK, Model, _pad, short_headers  # noqa: F401 (fixture)
from tests.test_thinking_notes_replay import Scripted
from tools.thinking_notes import branches, drive, notes, tasks, variants
from tools.thinking_notes import experiment as ex
from tools.thinking_notes.session import Session, SessionError


def test_forced_closing_asks_for_the_answer_at_the_budget():
    s = Model("aaaaaaa\n\nyes#")
    row = drive.solve(s, TASK, drive.parse_policy("close:6"), limit=500)
    assert (row["policy"], row["answer"], row["solved"], row["folds"]) == ("close:6", "yes", ["x"], 0)
    assert s.decode(s.context).endswith("aaaaaaa\n\n\n\n|<|message_model|>" + ex.TEXT_OPEN + "yes")


def test_forced_closing_also_ends_a_loop():
    row = drive.solve(Model("zzz@yes#"), TASK, drive.parse_policy("close:50"), limit=500)
    assert (row["finish"], row["loops"], row["solved"]) == ("stop", 1, ["x"])


def test_loop_start_is_where_the_repetition_begins():
    assert drive.loop_start([9, 8, 7, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1]) == (6, 3)  # one copy is kept
    assert drive.loop_start([1, 2, 3, 4]) == (4, 0)  # nothing repeats: nothing is cut


def test_a_tonic_restart_rewinds_the_loop_and_heats_a_few_tokens():
    s = Model("good. ababababab@" + "c" * drive.TONIC_TOKENS + "dd|" + _pad(SAY) + "yes#", asleep=["NOTE"])
    row = drive.solve(s, TASK, drive.parse_policy("sleep:append:tonic:50"), limit=5000, temperature=0)
    assert row["loops"] == 1 and row["solved"] == ["x"]
    read = s.requests[-1]["messages"][0]["content"]
    assert "good. ab" in read and "abab" not in read  # the sleeper does not read the circles
    context = s.decode(s.context)
    assert "NOTE" in context and "circles" in context and "good" not in context
    assert s.drops[-1][2]  # spliced: the window forgets the loop too
    hot = [c for c in s.calls if c.get("temperature") == drive.TONIC_TEMPERATURE]
    assert [c["max_tokens"] for c in hot] == [drive.TONIC_TOKENS]


def test_gated_slots_keep_merge_and_overwrite():
    s = Model(asleep=["SLOT_1 OVERWRITE: R1 = 5\nSLOT_2 OVERWRITE: dead end", "SLOT_1 KEEP\nSLOT_2 MERGE: " + "x" * 99 + "\nSLOT_9 OVERWRITE: no"])
    s.feed(s.tokenize("HEAD"), restart=True)
    folder = drive.Folder(s, 4, "TASK", drive.parse_policy("sleep:pbwm:keep-kv:1"))
    for part in ("AAA", "BBB"):
        s.feed(s.tokenize(part))
        folder.fold(s.tokenize(part))
    context = s.decode(s.context)
    assert "R1 = 5" in context and "dead end" not in context and "SLOT_9" not in context and "AAA" not in context
    assert "x" * notes.SLOT_TOKENS in context and "x" * (notes.SLOT_TOKENS + 1) not in context
    assert "SLOT_1: R1 = 5" in s.requests[-1]["messages"][0]["content"]
    assert len(s.context) == 4 + folder.held


def test_a_table_can_carry_the_method():
    table = {}
    variants.patch(table, "+how = add A (first), then halve if even")
    variants.patch(table, "+R1 = 5 (sure)")
    assert table == {"how": "add A (first), then halve if even", "R1": "5"}
    s = Model(asleep=["+R1 = 5"])
    s.feed([1], restart=True)
    folder = drive.Folder(s, 1, "TASK", drive.parse_policy("sleep-method:table:keep-kv:1"))
    s.feed(s.tokenize("AAA"))
    folder.fold(s.tokenize("AAA"))
    assert "+how" in s.requests[-1]["messages"][0]["content"] and notes.FINAL_CLOSE in s.decode(s.context)


def test_opening_text_stays_in_front_of_the_thinking():
    s = Model("aaaaaaa\n\nb|" + _pad(SAY) + "yes#", asleep=["NOTE"])
    row = drive.solve(s, TASK, drive.parse_policy("sleep:append:keep-kv:6"), limit=500, opening="MERGED\n")
    context = s.decode(s.context)
    assert row["folds"] == 1 and "MERGED\n" in context and "aaaaaaa" not in context
    assert row["tokens"] == len("aaaaaaa\n\nb|" + _pad(SAY) + "yes")


def test_midflight_merges_the_branches_and_one_goes_on():
    s = Model("oneoneonetwotwotwotrithrittri" + "end|" + _pad(SAY) + "yes#", asleep=["SHARED"])
    row = branches.midflight(s, TASK, count=3, each=9, limit=200, seed=0)
    read = s.requests[1]["messages"][0]["content"]
    assert all(x in read for x in ("oneoneone", "twotwotwo", "trithritt"))
    assert "SHARED" in s.decode(s.context) and "oneoneone" not in s.decode(s.context)
    assert row["solved"] == ["x"] and row["asleep_tokens"] == len("SHARED")
    assert row["tokens"] == 3 * 9 + len("ri" + "end|" + _pad(SAY) + "yes")
    assert row["policy"] == "midflight:3x9+200"


class Rows(Scripted):
    """Also takes rows: write_kv marks the positions it overwrites."""

    def write_kv(self, path, first, rows):
        self.context[first : first + rows] = [ord("*")] * rows


def test_shadow_rows_stand_between_the_prompt_and_the_note():
    s = Rows()
    s.feed(s.tokenize("PP"), restart=True)
    s.save("start")
    s.feed(s.tokenize("RAWRAW"))
    s.save("raw")
    s.feed(s.tokenize("note"))
    s.save("noted")
    branch = ex.Branch(2, s.tokenize("RAWRAW"), s.tokenize("note"))
    for base in ("splice", "recompute"):
        variants.enter_shadow(s, base, branch, 3, 3, None)
        assert s.decode(s.context) == "PP***note"
    assert s.drops == [(5, 3, "short")]  # the windows hold the short stretch, not the raw tail


def test_slot_groups_cover_the_plan():
    groups = variants.SLOT_GROUPS
    assert groups["layers 5+11"] == sorted(groups["layer 5"] + groups["layer 11"])
    assert groups["layers 17+23"] == sorted(groups["layer 17"] + groups["layer 23"])


def test_long_registers_need_a_long_thought():
    task = tasks.make("long-71")
    assert task.total == len(task.values) == tasks.LONG_ITEMS and task.answer_max > tasks.make("registers-71").answer_max
    assert len(task.judge("\n".join(f"{n} = {v}" for n, v in task.values.items()))) == tasks.LONG_ITEMS
    assert np.unique([len(x) > 20 for x in task.prompt.split("\n") if x.startswith("R1")][1:]).tolist() == [True]


SILENT = "import sys, time; print('{\"max_context\": 9}', flush=True); sys.stdin.readline(); time.sleep(60)"


def test_a_silent_engine_is_ended_after_the_patience():
    began = time.monotonic()
    with Session([sys.executable, "-c", SILENT], patience=0.5) as s, pytest.raises(SessionError, match="no reply"):
        s.save("x")
    assert time.monotonic() - began < 20


def test_a_run_past_its_time_ends_and_keeps_its_row():
    s = Model("aaaaaaa\n\n" * 50, asleep=["N"] * 50)
    row = drive.solve(s, TASK, drive.parse_policy("sleep:append:keep-kv:6"), limit=500, seconds=0)
    assert (row["finish"], row["solved"]) == ("time", [])


def test_a_hang_costs_one_run_and_a_new_session():
    opened = []

    class Dead(Model):
        def generate(self, *_, **__):
            raise SessionError("no reply")

    def fresh():
        opened.append(Dead() if not opened else Model("b|" + _pad(SAY) + "yes#"))
        return opened[-1]

    engine = drive.Engine(fresh)
    first = engine.solve(TASK, None, "full", 0, limit=500)
    second = engine.solve(TASK, None, "full", 1, limit=500)
    assert (first["finish"], first["solved"], first["total"], first["policy"]) == ("hang", [], 1, "full")
    assert second["solved"] == ["x"] and len(opened) == 2
    assert "ended 1/2" in drive.table([first, second])


def test_benchmark_questions_are_chosen_by_name_and_count():
    pytest.importorskip("tools.thinking_notes.benchmarks.loader")
    chosen = drive.chosen_tasks(Namespace(generate=[], key=None, humaneval=[], bench=["aime24:3"]))
    assert [t.name.split("-")[0] for t in chosen] == ["aime24"] * 3
    right = chosen[0].values["answer"]
    assert chosen[0].judge(f"\\boxed{{{right}}}") == ["correct"] and chosen[0].judge(f"\\boxed{{{right + 1}}}") == []


def test_the_label_experiment_feeds_the_same_text_with_and_without_a_label():
    s = Scripted([("no", "stop")] * len(variants.LABELS))
    args = Namespace(cuts=[4], answers=1, effort="high", notes={"t": {4: "x=1, y=2."}})
    seen = []
    s.save = lambda slot, save=s.save: (seen.append(s.decode(s.context)) if slot == "arm" else None, save(slot))[1]
    rows = variants.run_label(s, TASK, "ra\n\nrawraw", args, None)
    assert [r["arm"] for r in rows] == [f"recompute/{name}" for name in variants.LABELS]
    assert all("x=1, y=2." in c and "raw" not in c for c in seen)
    assert [variants.LABELS["label"][0] in c for c in seen] == [name == "label" for name in variants.LABELS]


def test_label_reads_the_texts_of_second(tmp_path):
    path = tmp_path / "second.jsonl"
    path.write_text('{"task": "t", "cut": 4, "arm": "full"}\n{"task": "t", "cut": 4, "arm": "recompute", "text": "x=1"}\n', encoding="utf-8")
    assert variants.read_texts(path) == {"t": {4: "x=1"}}
