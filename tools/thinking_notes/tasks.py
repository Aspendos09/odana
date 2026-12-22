"""Tasks for replay.py, each with an automatic judge.

  registers    ITEMS independent chains of small integer steps. The answer
               needs worked-out intermediate results, so a context that lost
               them cannot answer at once; every item is judged on its own;
  planted_bug  one seeded bug in a file (score.py). Beware: Inkling names 4 of
               the first 6 bugs in 4 of 4 answers without thinking at all
               (2026-12-22), so such a file says nothing about a note.

Leaves to others: running (replay.py), what counts as the bug (score.py).

Extending: a task is a prompt, its number of items and judge(answer) -> names
of the solved items. Measure the arm "none" first: it must be near zero.
"""

import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from tools.thinking_notes import experiment as ex
from tools.thinking_notes import score

ITEMS, STEPS = 40, 9
REGISTERS = """Work out the final value of each register below, in order, R1 first. Every register is independent.
Answer with one line per register and nothing else, no working:
R1 = <value>
Write ? as the value of a register you have not worked out. Do not guess.

{items}"""


@dataclass
class Task:
    name: str
    prompt: str
    total: int
    answer_max: int  # guard in tokens
    judge: Callable[[str], list[str]]
    values: dict[str, int] = field(default_factory=dict)


def _chain(rng: random.Random) -> tuple[str, int]:
    """The text and the final value of one register."""
    x = rng.randint(11, 99)
    text = [f"start with {x}"]
    for i in range(STEPS):
        kind = ("add", "multiply", "remainder", "branch")[i % 4]
        if kind == "add":
            n = rng.randint(12, 98)
            x, step = x + n, f"add {n}"
        elif kind == "multiply":
            n = rng.randint(3, 9)
            x, step = x * n, f"multiply by {n}"
        elif kind == "remainder":
            n = rng.choice((89, 97, 101, 103, 107))
            x, step = x % n, f"take the remainder after division by {n}"
        else:
            n = rng.randint(11, 49)
            x, step = x // 2 if x % 2 == 0 else x + n, f"if even halve it, if odd add {n}"
        text.append(step)
    return "; ".join(text) + ".", x


def registers(seed: int) -> Task:
    rng = random.Random(seed)
    chains = {f"R{i}": _chain(rng) for i in range(1, ITEMS + 1)}
    values = {name: value for name, (_, value) in chains.items()}

    def judge(answer: str) -> list[str]:
        said = dict(re.findall(r"(R\d+)\W+(\d+)", answer))
        return [name for name, value in values.items() if said.get(name) == str(value)]

    prompt = REGISTERS.format(items="\n".join(f"{name}: {text}" for name, (text, _) in chains.items()))
    return Task(f"registers-{seed}", prompt, ITEMS, 12 * ITEMS, judge, values)


def planted_bug(bug: dict, body: str) -> Task:
    """bug: a key entry of score.py; body: the file with line numbers."""
    return Task(bug["file"], ex.TASK.format(name=bug["file"], body=body), 1, 800,
                lambda answer: ["bug"] if score.found(answer, bug) else [])
