"""tools/run_tests.sh: the one way to run pytest from Windows.

What it checks, on throwaway test files outside the repo: a passing run exits
0 and prints pytest's summary and the log path; the log holds the whole
output; a failing run exits non-zero and names the failing test; extra
arguments reach pytest unchanged.

Extending: a new option of the script gets a case here.
"""

import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "run_tests.sh"
RUN_TIMEOUT_S = 120


def _run(tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
    logs = tmp_path / "logs"
    return subprocess.run(
        [str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_S,
        env={"PATH": "/usr/bin:/bin", "ODANA_TEST_LOG_DIR": str(logs)},
    )


def _log_path(stdout: str) -> Path:
    lines = [line for line in stdout.splitlines() if line.startswith("log: ")]
    assert lines, stdout
    return Path(lines[-1].removeprefix("log: "))


def test_passing_run_prints_summary_and_log(tmp_path):
    case = tmp_path / "test_ok.py"
    case.write_text("def test_ok():\n    print('inside-the-log')\n")

    result = _run(tmp_path, str(case), "-s")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
    log = _log_path(result.stdout)
    assert "inside-the-log" in log.read_text()  # -s reached pytest
    assert "inside-the-log" not in result.stdout  # stdout stays short


def test_failing_run_exits_nonzero_and_names_the_test(tmp_path):
    case = tmp_path / "test_bad.py"
    case.write_text("def test_bad():\n    assert 1 == 2\n")

    result = _run(tmp_path, str(case))

    assert result.returncode != 0
    assert "FAILED" in result.stdout and "test_bad" in result.stdout
    assert _log_path(result.stdout).exists()
