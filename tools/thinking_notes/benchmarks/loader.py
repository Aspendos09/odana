"""Zero-cost local dataset loader & optional one-time Hugging Face fetcher.

Emits `tools.thinking_notes.tasks.Task` instances directly from local JSONL
files so replay.py / experiment.py can run AIME 2024/2025, MATH-500,
GPQA-Diamond / MMLU-Pro STEM, and Python coding benchmarks completely offline.

Usage (one-time free download, no API key required):
    python3 -m tools.thinking_notes.benchmarks.loader --fetch aime24 aime25 math500
"""

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

from tools.thinking_notes import tasks
from tools.thinking_notes.benchmarks import judges

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"

AIME_PROMPT = (
    "Solve the following math competition problem. "
    "The final answer is an integer from 0 to 999. "
    "Put your final integer answer inside \\boxed{{}}.\n\n"
    "{problem}"
)

MATH_PROMPT = (
    "Solve the following mathematics problem carefully. "
    "Put your final simplified answer inside \\boxed{{}}.\n\n"
    "{problem}"
)

MCQ_PROMPT = (
    "Answer the following multiple-choice question. "
    "Put only the letter of the correct choice inside \\boxed{{}}.\n\n"
    "{question}\n\n{options}"
)

CODE_PROMPT = (
    "Write a complete, correct Python solution for the problem below. "
    "Return the code inside a ```python ... ``` block.\n\n"
    "{problem}"
)

# Public, free Hugging Face Datasets Server endpoints (no API key required).
HF_SOURCES = {
    "aime24": ("HuggingFaceH4/aime_2024", "default", "train"),
    "aime25": ("yentinglin/aime_2025", "default", "train"),
    "math500": ("HuggingFaceH4/MATH-500", "default", "test"),
    "mmlu_pro_stem": ("TIGER-Lab/MMLU-Pro", "default", "test"),
}


def load_aime(path: Path, prefix: str = "aime", limit: int = 0) -> list[tasks.Task]:
    """Loads AIME JSONL rows: {'id', 'problem', 'answer'}."""
    out: list[tasks.Task] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        pid = row.get("id", idx)
        expected = int(str(row["answer"]).strip())
        prompt = AIME_PROMPT.format(problem=row["problem"].strip())
        out.append(
            tasks.Task(
                name=f"{prefix}-{pid}",
                prompt=prompt,
                total=1,
                answer_max=256,
                judge=lambda ans, exp=expected: judges.judge_aime(ans, exp),
                values={"answer": expected},
                probe=("\\boxed{", "}", r"\d{1,3}"),
            )
        )
        if limit > 0 and len(out) >= limit:
            break
    return out


def load_math(path: Path, levels: tuple[int, ...] = (5,), limit: int = 0) -> list[tasks.Task]:
    """Loads MATH-500 JSONL rows: {'unique_id'|'id', 'problem', 'answer', 'level'}."""
    out: list[tasks.Task] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        lvl = row.get("level")
        if levels and lvl is not None:
            raw_lvl = str(lvl).replace("Level", "").strip()
            if not raw_lvl.isdigit() or int(raw_lvl) not in levels:
                continue
        pid = row.get("unique_id", row.get("id", idx))
        expected = str(row["answer"]).strip()
        prompt = MATH_PROMPT.format(problem=row["problem"].strip())
        out.append(
            tasks.Task(
                name=f"math-{pid}",
                prompt=prompt,
                total=1,
                answer_max=256,
                judge=lambda ans, exp=expected: judges.judge_math(ans, exp),
                values={"answer": expected},
                probe=("\\boxed{", "}", r".+"),
            )
        )
        if limit > 0 and len(out) >= limit:
            break
    return out


def load_mcq(path: Path, prefix: str = "mcq", limit: int = 0) -> list[tasks.Task]:
    """Loads MCQ JSONL rows: {'id', 'question', 'options': list[str], 'answer': 'A'..'J'}."""
    out: list[tasks.Task] = []
    letters = "ABCDEFGHIJ"
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        pid = row.get("id", row.get("question_id", idx))
        opts = row["options"]
        if not opts or len(opts) > len(letters):
            continue
        opt_lines = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(opts))
        expected = str(row["answer"]).strip().upper()
        choices = letters[: len(opts)]
        prompt = MCQ_PROMPT.format(question=row["question"].strip(), options=opt_lines)
        out.append(
            tasks.Task(
                name=f"{prefix}-{pid}",
                prompt=prompt,
                total=1,
                answer_max=128,
                judge=lambda ans, exp=expected, ch=choices: judges.judge_mcq(ans, exp, choices=ch),
                values={"answer": expected},
                probe=("\\boxed{", "}", rf"[{choices}]"),
            )
        )
        if limit > 0 and len(out) >= limit:
            break
    return out


def load_code(path: Path, prefix: str = "code", timeout: float = 5.0, limit: int = 0) -> list[tasks.Task]:
    """Loads Python coding JSONL rows: {'id', 'problem', 'tests'}."""
    out: list[tasks.Task] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        pid = row.get("id", row.get("task_id", idx))
        tests_src = row["tests"]
        prompt = CODE_PROMPT.format(problem=row["problem"].strip())
        out.append(
            tasks.Task(
                name=f"{prefix}-{pid}",
                prompt=prompt,
                total=1,
                answer_max=1024,
                judge=lambda ans, tst=tests_src, t=timeout: judges.judge_code(ans, tst, timeout=t),
            )
        )
        if limit > 0 and len(out) >= limit:
            break
    return out


def fetch_hf_rows(dataset: str, config: str, split: str, max_rows: int = 500, where: str = "") -> list[dict]:
    """Fetches rows from Hugging Face's free public datasets-server API."""
    rows: list[dict] = []
    offset = 0
    page = 100
    endpoint = "filter" if where else "rows"
    while offset < max_rows:
        length = min(page, max_rows - offset)
        q = {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": length,
        }
        if where:
            q["where"] = where
        url = f"https://datasets-server.huggingface.co/{endpoint}?{urllib.parse.urlencode(q)}"
        req = urllib.request.Request(url, headers={"User-Agent": "odana-local-benchmarks/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = [item["row"] for item in payload.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < length:
            break
    return rows


def save_fetched(name: str, out_dir: Path = DEFAULT_DATA_DIR, max_rows: int = 500) -> Path:
    """Downloads a free benchmark to local JSONL in out_dir."""
    if name not in HF_SOURCES:
        raise ValueError(f"Unknown benchmark {name!r}; choose from {sorted(HF_SOURCES)}")
    ds, cfg, split = HF_SOURCES[name]
    if name == "mmlu_pro_stem":
        rows = []
        per_cat = max(1, max_rows // 3)
        for cat in ("math", "physics", "computer science"):
            rows.extend(fetch_hf_rows(ds, cfg, split, max_rows=per_cat, where=f'"category"=\'{cat}\''))
    else:
        rows = fetch_hf_rows(ds, cfg, split, max_rows=max_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{name}.jsonl"
    dest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch or inspect local zero-cost benchmarks.")
    ap.add_argument("--fetch", nargs="+", choices=sorted(HF_SOURCES), help="download datasets to --dir")
    ap.add_argument("--dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--max-rows", type=int, default=500)
    args = ap.parse_args()
    if args.fetch:
        for name in args.fetch:
            dest = save_fetched(name, args.dir, max_rows=args.max_rows)
            n = len(dest.read_text(encoding="utf-8").splitlines())
            print(f"saved {name}: {n} rows -> {dest}")


if __name__ == "__main__":
    main()
