"""Deterministic, zero-cost local verifiers for universal benchmarks.

Supported benchmark types:
  - AIME 2024 / 2025: exact integer in 0..999 (leading zeros normalized)
  - MATH-500: nested \\boxed{...} extraction + LaTeX normalization (+ optional sympy)
  - GPQA-Diamond / MMLU-Pro: exact choice letter extraction (A..J)
  - Code (HumanEval+ / LiveCodeBench): isolated Python subprocess test execution
"""

import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path


def extract_boxed(text: str) -> str | None:
    """Returns the content of the LAST \\boxed{...} block, supporting nested braces."""
    matches = list(re.finditer(r"\\boxed\s*\{", text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def extract_aime_int(answer: str) -> int | None:
    """Extracts the final AIME integer answer (0..999) from model output."""
    boxed = extract_boxed(answer)
    if boxed is not None:
        m_box = re.fullmatch(r"\s*0*(\d{1,3})\s*", boxed)
        if not m_box:
            return None
        val = int(m_box.group(1))
        return val if 0 <= val <= 999 else None
    # Explicit answer line: "ANSWER: 42" or "Final Answer: 042"
    m = re.findall(r"(?:final\s+)?answer\s*[:=]\s*\$?(-?\d+(?:\.\d+)?)\$?(?=\s|$|[.,;])", answer, re.IGNORECASE)
    if m:
        raw = m[-1]
        if re.fullmatch(r"0*(\d{1,3})", raw):
            val = int(raw)
            return val if 0 <= val <= 999 else None
        return None
    # Fallback: last standalone 1-3 digit integer (reject numbers with commas/decimals/signs).
    if re.search(r"\b\d{1,3}(?:,\d{3})+\b", answer):
        return None
    nums = re.findall(r"(?<![.\d,-])\b(\d{1,3})\b(?!(?:\.\d|\d|,))", answer)
    if nums:
        return int(nums[-1])
    return None


def judge_aime(answer: str, expected: int) -> list[str]:
    """Returns ['correct'] iff extracted integer equals expected."""
    got = extract_aime_int(answer)
    return ["correct"] if got is not None and got == int(expected) else []


def _norm_math(expr: str) -> str:
    s = expr.strip()
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace("$", "").strip()
    # Strip thousands separators only (preserve tuple/coordinate commas).
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"\s+", "", s)
    # Remove trailing period
    s = s.rstrip(".")
    return s


def _frac(x: str) -> str:
    """Simple fraction equivalence without sympy: \\frac{a}{b} and (a)/(b) -> a/b."""
    x = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", x)
    x = re.sub(r"\(([^{}()]+)\)/\(([^{}()]+)\)", r"\1/\2", x)
    return x


def _try_sympy_equal(a: str, b: str) -> bool:
    try:
        import sympy  # type: ignore
        from sympy.parsing.latex import parse_latex  # type: ignore

        ea, eb = parse_latex(a), parse_latex(b)
        return bool(sympy.simplify(ea - eb) == 0)
    except (ImportError, SyntaxError, TypeError, ValueError, AttributeError):
        return False


def judge_math(answer: str, expected: str) -> list[str]:
    """Extracts \\boxed{...} (or final ANSWER line) and compares against expected."""
    got = extract_boxed(answer)
    if got is None:
        m = re.findall(r"(?:final\s+)?answer\s*[:=]\s*(.+)", answer, re.IGNORECASE)
        got = m[-1].strip() if m else answer.strip().splitlines()[-1] if answer.strip() else ""
    if not got:
        return []
    na, nb = _norm_math(got), _norm_math(expected)
    if na == nb:
        return ["correct"]
    if _frac(na) == _frac(nb):
        return ["correct"]
    if _try_sympy_equal(got, expected):
        return ["correct"]
    return []


def extract_mcq_letter(answer: str, choices: str = "ABCDEFGHIJ") -> str | None:
    """Extracts the chosen option letter (e.g. A/B/C/D) from model output."""
    cls = f"[{choices}]"
    boxed = extract_boxed(answer)
    if boxed is not None:
        m = re.fullmatch(rf"\s*[\(\[]?({cls})[\)\]\.]?\s*", boxed.upper())
        if m:
            return m.group(1)
    m = re.findall(rf"(?:final\s+)?answer\s*[:=]\s*[\(\[]?({cls})[\)\]\.]?\s*$", answer, re.IGNORECASE | re.MULTILINE)
    if m:
        return m[-1].upper()
    # Last standalone option line like "(B)" or "B." or "B"
    for line in reversed(answer.strip().splitlines()):
        m2 = re.match(rf"^\s*[\(\[]?({cls})[\)\]\.]?\s*$", line.strip(), re.IGNORECASE)
        if m2:
            return m2.group(1).upper()
    return None


def judge_mcq(answer: str, expected_letter: str, choices: str = "ABCDEFGHIJ") -> list[str]:
    got = extract_mcq_letter(answer, choices=choices)
    return ["correct"] if got is not None and got == expected_letter.strip().upper() else []


def extract_python_code(answer: str) -> str:
    """Extracts the last ```python ... ``` (or ``` ... ```) block, or raw text."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", answer, re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return answer.strip()


def judge_code(answer: str, test_code: str, timeout: float = 5.0) -> list[str]:
    """Runs extracted Python code + unit tests in an isolated subprocess."""
    code = extract_python_code(answer)
    if not code:
        return []
    script = f"{code}\n\n{test_code}\n"
    with tempfile.TemporaryDirectory(prefix="odana_eval_") as tmp:
        path = Path(tmp) / "solution_test.py"
        path.write_text(script, encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-I", str(path)],
            cwd=tmp,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=(os.name != "nt"),
        )
        try:
            proc.communicate(timeout=timeout)
            return ["pass"] if proc.returncode == 0 else []
        except subprocess.TimeoutExpired:
            if os.name != "nt":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            proc.communicate()
            return []
