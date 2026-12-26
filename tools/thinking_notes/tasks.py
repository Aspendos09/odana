"""Tasks for replay.py, each with an automatic judge. The three generated kinds
differ in what a context must still hold (ARCHITECTURE 4.12, "Görev türleri"):

  registers    ITEMS independent chains of small integer steps. The answer
               needs worked-out intermediate results, so a context that lost
               them cannot answer at once; every item is judged on its own;
  long         registers with LONG_ITEMS items: four and more folds in one run;
  chain        one long run of steps: only the last step reached and its value
               are needed to go on;
  audit        ENTRIES sums, WRONG of them false: only those few are needed,
               and how far the check has come;
  linked       registers of which the last LATE start from an earlier one's
               result: a note is needed long after it was written;
  modules      a file of calls whose functions live elsewhere (Task.library),
               some with a wrong claimed value; package: the same with every
               definition in the prompt;
  planted_bug  one seeded bug in a file (score.py). Beware: Inkling names 4 of
               the first 6 bugs in 4 of 4 answers without thinking at all
               (2026-12-22), so such a file says nothing about a note.

Leaves to others: running (replay.py), what counts as the bug (score.py).

Extending: a task is a prompt, its number of items and judge(answer) -> names
of the solved items. Measure the arm "none" first: it must be near zero.
"""

import ast
import doctest
import random
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from tools.thinking_notes import experiment as ex
from tools.thinking_notes import score

ITEMS, STEPS = 40, 9
LONG_ITEMS = 100
REGISTERS = """Work out the final value of each register below, in order, R1 first. Every register is independent.
Answer with one line per register and nothing else, no working:
R1 = <value>
Write ? as the value of a register you have not worked out. Do not guess.

{items}"""

CHAIN_STEPS = 220
CHAIN = """Start with {start} and apply the steps below in order.
Answer with one line and nothing else, no working: the last step you have worked out and the value after it:
S<number> = <value>
If you have not reached the last step yet, give the last one you have really worked out. Do not guess.

{items}"""

ENTRIES, WRONG, EARLY = 90, 9, 12  # one of the wrong entries is among the first EARLY
AUDIT = """Check every entry of the ledger below, in order. Most are right, a few are wrong.
Answer with one line per wrong entry and one last line, nothing else, no working:
E<number> = <right value>
CHECKED E<number of the last entry you have checked>
Name only entries you have worked out to be wrong. Do not guess. If you have checked none, write CHECKED none.

{items}"""


@dataclass
class Task:
    name: str
    prompt: str
    total: int
    answer_max: int  # guard in tokens
    judge: Callable[[str], list[str]]
    values: dict[str, int] = field(default_factory=dict)
    # Texts that may be shown when their name comes up: name -> (place, text).
    library: dict[str, tuple[str, str]] = field(default_factory=dict)
    # Whether an answer passes the examples in the prompt; None if there are none.
    visible: Callable[[str], bool | None] | None = None
    # The shortest form of the answer (probes.py): the text that leads to it,
    # what ends it, and what a real answer between them looks like (a regular
    # expression). None: the answer has no short form.
    probe: tuple[str, str, str] | None = None
    empty: str = ""  # the whole answer when there is nothing to report
    # A question about a proposed short answer that needs no more than what it
    # is about, "" when there is no such place (probes.fresh_look).
    look: Callable[[str], str] | None = None


def right(solved: list[str]) -> list[str]:
    """The items that are correct, without claims and false alarms."""
    return [x for x in solved if not x.startswith(("said ", "false "))]


def _steps(rng: random.Random, count: int) -> tuple[int, list[str], list[int]]:
    """A start value, the text of each step and the value after it."""
    start = x = rng.randint(11, 99)
    text, values = [], []
    for i in range(count):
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
        values.append(x)
    return start, text, values


def _chain(rng: random.Random) -> tuple[str, int]:
    """The text and the final value of one register."""
    start, text, values = _steps(rng, STEPS)
    return "; ".join([f"start with {start}", *text]) + ".", values[-1]


def registers(seed: int, items: int = ITEMS, kind: str = "registers") -> Task:
    rng = random.Random(seed)
    chains = {f"R{i}": _chain(rng) for i in range(1, items + 1)}
    values = {name: value for name, (_, value) in chains.items()}

    def judge(answer: str) -> list[str]:
        said = dict(re.findall(r"(R\d+)\W+(\d+)", answer))
        return [name for name, value in values.items() if said.get(name) == str(value)]

    prompt = REGISTERS.format(items="\n".join(f"{name}: {text}" for name, (text, _) in chains.items()))
    return Task(f"{kind}-{seed}", prompt, items, 12 * items, judge, values)


def long(seed: int) -> Task:
    return registers(seed, LONG_ITEMS, "long")


def chain(seed: int) -> Task:
    """Solved items: every step up to the last one named, if its value is right;
    and the claim itself, because one early slip makes everything after it
    wrong while a note may still have kept it faithfully."""
    start, text, after = _steps(random.Random(seed), CHAIN_STEPS)
    values = {f"S{i}": value for i, value in enumerate(after, 1)}

    def judge(answer: str) -> list[str]:
        claims = re.findall(r"S(\d+)\W+(\d+)", answer)
        if not claims:
            return []
        step, value = map(int, claims[-1])
        reached = range(1, step + 1) if values.get(f"S{step}") == value else ()
        return [f"S{i}" for i in reached] + [f"said S{step} = {value}"]

    prompt = CHAIN.format(start=start, items="\n".join(f"S{i}: {step}" for i, step in enumerate(text, 1)))
    return Task(f"chain-{seed}", prompt, CHAIN_STEPS, 60, judge, values)


def audit(seed: int) -> Task:
    """Solved items: wrong entries named with their right value, and one item
    per ten entries checked. An entry named without reason is the item "false
    E<n>": it is in no known set, so it shows as extra, never as kept."""
    rng = random.Random(seed)
    wrong = {rng.randint(1, EARLY)}
    while len(wrong) < WRONG:
        wrong.add(rng.randint(1, ENTRIES))
    lines, values = [], {}
    for i in range(1, ENTRIES + 1):
        a, b, c, d = rng.randint(100, 999), rng.randint(12, 98), rng.randint(3, 9), rng.randint(11, 99)
        right = a + b * c - d
        if i in wrong:
            values[f"E{i}"] = right
        shown = right + rng.choice((-20, -10, -9, -2, -1, 1, 2, 9, 10, 20)) * (i in wrong)
        lines.append(f"E{i}: {a} + {b} * {c} - {d} = {shown}")

    def judge(answer: str) -> list[str]:
        named = dict(re.findall(r"(E\d+)\s*=\s*(\d+)", answer))
        out = [name if str(values.get(name)) == value else f"false {name}" for name, value in named.items()]
        checked = re.search(r"CHECKED\W+E?(\d+)", answer)
        return out + [f"to E{n}" for n in range(10, int(checked[1]) + 1 if checked else 0, 10)]

    return Task(f"audit-{seed}", AUDIT.format(items="\n".join(lines)), WRONG + ENTRIES // 10, 300, judge, values)


LATE = 12
LINKED = """Work out the final value of each register below, in order, R1 first. Some start from the result of an earlier one.
Answer with one line for each of the last {late} registers (R{first} to R{last}) and nothing else, no working:
R{first} = <value>
Write ? as the value of a register you have not worked out. Do not guess.

{items}"""


def linked(seed: int) -> Task:
    rng = random.Random(seed)
    values, lines, early = {}, [], ITEMS - LATE
    for i in range(1, ITEMS + 1):
        if i <= early:
            text, value = _chain(rng)
        else:
            other = f"R{rng.randint(1, early)}"
            _, steps, _ = _steps(rng, STEPS)
            value = _apply(values[other], steps)
            text = "; ".join([f"start with the result of {other}", *steps]) + "."
        values[f"R{i}"] = value
        lines.append(f"R{i}: {text}")
    late = [f"R{i}" for i in range(early + 1, ITEMS + 1)]

    def judge(answer: str) -> list[str]:
        said = dict(re.findall(r"(R\d+)\W+(\d+)", answer))
        return [name for name in late if said.get(name) == str(values[name])]

    prompt = LINKED.format(late=LATE, first=early + 1, last=ITEMS, items="\n".join(lines))
    return Task(f"linked-{seed}", prompt, LATE, 200, judge, values)


def _apply(x: int, steps: list[str]) -> int:
    """The value after steps written by _steps."""
    for step in steps:
        n = int(step.rsplit(" ", 1)[1])
        if step.startswith("add"):
            x += n
        elif step.startswith("multiply"):
            x *= n
        elif step.startswith("take"):
            x %= n
        else:
            x = x // 2 if x % 2 == 0 else x + n
    return x


FUNCTIONS, FILES, CALLS, WRONG_CALLS = 40, 8, 16, 5
MODULES = """You review main.py of a package. The comment behind each call states the value the call returns. Most are right, a few are wrong.
The functions are defined in other files of the package{where}.
Answer with one line per wrong call and nothing else, no working:
C<number> = <right value>
Name only calls you have worked out to be wrong. Do not guess. If you cannot tell for any, answer NONE.

File main.py:
{main}{rest}"""


def _function(rng: random.Random, name: str) -> tuple[str, Callable[[int], int]]:
    """Source of a small integer function and the function."""
    a, b, c, d = rng.randint(3, 9), rng.randint(12, 98), rng.randint(11, 49), rng.choice((89, 97, 101, 103, 107))
    source = (f"def {name}(x):\n    y = x * {a} + {b}\n    if y % 2 == 0:\n        y = y // 2\n    else:\n        y = y + {c}\n    return y % {d}")

    def run(x: int) -> int:
        y = x * a + b
        return (y // 2 if y % 2 == 0 else y + c) % d

    return source, run


def modules(seed: int, shown: bool = False) -> Task:
    """shown: every definition is in the prompt (the kind "package")."""
    rng = random.Random(seed)
    names = [f"{rng.choice(('mix', 'scale', 'fold', 'shift'))}_{i}" for i in range(1, FUNCTIONS + 1)]
    made = {name: _function(rng, name) for name in names}
    per_file = FUNCTIONS // FILES
    library, files = {}, []
    for f in range(FILES):
        lines: list[str] = []
        for name in names[f * per_file : (f + 1) * per_file]:
            body = made[name][0].split("\n")
            library[name] = (f"part{f + 1}.py:L{len(lines) + 1}-L{len(lines) + len(body)}", made[name][0])
            lines += [*body, "", ""]
        files.append(f"\n\nFile part{f + 1}.py:\n" + "\n".join(lines).rstrip())
    wrong, main, values = set(rng.sample(range(1, CALLS + 1), WRONG_CALLS)), [], {}
    for i, name in enumerate(rng.sample(names, CALLS), 1):
        x = rng.randint(11, 99)
        right = made[name][1](x)
        if i in wrong:
            values[f"C{i}"] = right
        main.append(f"C{i} = {name}({x})  # {right + (i in wrong) * rng.choice((1, 2, 3, 10))}")

    def judge(answer: str) -> list[str]:
        named = re.findall(r"(C\d+)\s*=\s*(\d+)", answer)
        seen: dict[str, str] = {}
        for name, value in named:
            seen[name] = value
        return [name if str(values.get(name)) == value else f"false {name}" for name, value in seen.items()]

    where = " and follow below" if shown else "; a definition may appear as a [REF] block while you think"
    prompt = MODULES.format(where=where, main="\n".join(main), rest="".join(files) if shown else "")
    return Task(f"{'package' if shown else 'modules'}-{seed}", prompt, WRONG_CALLS, 200, judge, values, library)


def package(seed: int) -> Task:
    return modules(seed, shown=True)


HUMANEVAL = (  # EvalPlus's instruction for chat models
    "Please provide a self-contained Python script that solves the following problem in a markdown code block:\n```python\n{prompt}\n```"
)


def code_of(answer: str) -> str:
    """The first Python block of an answer, or all of it."""
    block = re.search(r"```(?:python|py)?\s*\n(.*?)```", answer, re.S)
    return block[1] if block else answer


EXAMPLES_S = 10  # seconds for the prompt's own examples


def passes_examples(prompt: str, answer: str) -> bool | None:
    """Runs the ">>>" examples of the prompt's docstring on the answer's code in
    a process of its own; None when the prompt has none."""
    examples = doctest.DocTestParser().get_examples(prompt.replace('"""', "\n").replace("'''", "\n"))
    if not examples:
        return None
    checks = "\n".join(
        f"assert ({e.source.strip()}) == ({e.want.strip()})"
        for e in examples
        if e.want.strip()
    )
    if not checks:
        return None
    with tempfile.TemporaryDirectory() as folder:
        try:
            done = subprocess.run([sys.executable, "-I", "-c", f"{code_of(answer)}\n{checks}"], cwd=folder, capture_output=True, timeout=EXAMPLES_S)
        except subprocess.TimeoutExpired:
            return False
    return done.returncode == 0


def humaneval(numbers: list[int] | None = None) -> list[Task]:
    """HumanEval+ problems (all if None). Solved items: "base" and "plus" when
    the original and the extended tests pass. The code runs in EvalPlus's own
    guarded subprocess (Linux only)."""
    from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash
    from evalplus.evaluate import check_correctness, get_groundtruth

    problems = get_human_eval_plus()
    expected = get_groundtruth(problems, get_human_eval_plus_hash(), [])

    def judged(name: str):
        def judge(answer: str) -> list[str]:
            if not answer.strip():
                return []
            result = check_correctness("humaneval", 0, problems[name], code_of(answer), expected[name])
            return [part for part in ("base", "plus") if result[part][0] == "pass"]

        return judge

    names = [f"HumanEval/{n}" for n in numbers] if numbers is not None else list(problems)
    return [Task(n, HUMANEVAL.format(prompt=problems[n]["prompt"].strip()), 2, 1500, judged(n),
                 visible=lambda answer, n=n: passes_examples(problems[n]["prompt"], answer)) for n in names]


KINDS = {"registers": registers, "long": long, "chain": chain, "audit": audit, "linked": linked, "modules": modules, "package": package}


def make(name: str) -> Task:
    """The generated task called "<kind>-<seed>"."""
    kind, seed = name.rsplit("-", 1)
    return KINDS[kind](int(seed))


LIBRARY_LINES = 40  # longer definitions would cost more context than they save


def project_library(root: Path, but: str) -> dict[str, tuple[str, str]]:
    """Functions and classes of a project's Python files except `but`, for
    recall.py: name -> (place, source). Names defined twice are left out, as the
    thinking does not say which one it means, and so are long bodies, files that
    do not parse, and names that are plain words ("read", "level"): they come up
    in every sentence."""
    found: dict[str, tuple[str, str]] = {}
    twice = set()
    for path in sorted(root.rglob("*.py")):
        source, place = path.read_text(encoding="utf-8", errors="replace"), path.relative_to(root).as_posix()
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        lines = source.split("\n")
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if node.name in found or place == but:
                twice.add(node.name)
            found[node.name] = f"{place}:L{node.lineno}-L{node.end_lineno}", "\n".join(lines[node.lineno - 1 : node.end_lineno])
    return {k: v for k, v in found.items() if k not in twice and ("_" in k or not k.islower()) and v[1].count("\n") < LIBRARY_LINES}


LOOK_AROUND = 30  # lines before and after the one in question: a function, mostly
LOOK = (
    "A reviewer claims that line {line} of `{name}` contains a bug: a wrong operator, unit, index, sign or condition that makes the result wrong. "
    "The code may just as well be correct; half of such claims are false.\n\n{body}\n\nLine {line} is:\n{text}\n\nIs the claim true? Answer with yes or no only."
)


def planted_bug(bug: dict, body: str) -> Task:
    """bug: a key entry of score.py; body: the file with line numbers."""
    lines = body.split("\n")

    def look(answer: str) -> str:
        at = int(answer) - 1
        if not 0 <= at < len(lines):
            return ""
        return LOOK.format(line=answer, name=bug["file"], body="\n".join(lines[max(0, at - LOOK_AROUND) : at + LOOK_AROUND + 1]), text=lines[at])

    return Task(bug["file"], ex.TASK.format(name=bug["file"], body=body), 1, 800,
                lambda answer: ["bug"] if score.found(answer, bug) else [], probe=("LINE ", ":", r"\d+"), empty="NONE", look=look)
