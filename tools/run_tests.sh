#!/usr/bin/env bash
# Runs pytest in the repo's .venv and keeps the full output in a log file.
# Call it with an absolute path and no shell between,
# so nothing re-quotes the arguments:
#   wsl.exe -d ubuntu -e /path/to/odana/tools/run_tests.sh tests/test_x.py -k name
#   (no arguments: the whole suite, tests/)
# Output: stdout gets only the failures and pytest's summary line, then
# "log: PATH"; the exit code is pytest's. Logs go to $ODANA_TEST_LOG_DIR
# (default /tmp/odana_tests), one file per run, latest.log points to the last.
# Environment for the tests (e.g. ODANA_TEST_DEVICE=lavapipe) is passed with
# env: wsl.exe -d ubuntu -e env ODANA_TEST_DEVICE=lavapipe .../run_tests.sh ...
#
# Extending: a new standing pytest option goes into PYTEST_OPTS with its reason.
set -u

repo="$(cd "$(dirname "$0")/.." && pwd)"
log_dir="${ODANA_TEST_LOG_DIR:-/tmp/odana_tests}"
# -q: short progress; -rfE: list failures and errors in the summary;
# no cache provider: no .pytest_cache in the repo (WSL/Windows share it).
PYTEST_OPTS=(-q -rfE -p no:cacheprovider)
# Lines of the summary printed to stdout (failures first, then the counts).
SUMMARY_LINES=40

mkdir -p "$log_dir" || exit 2
log="$log_dir/$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
cd "$repo" || exit 2
if [ "$#" -eq 0 ]; then set -- tests/; fi

"$repo/.venv/bin/python" -m pytest "${PYTEST_OPTS[@]}" "$@" >"$log" 2>&1
status=$?
ln -sf "$log" "$log_dir/latest.log"

grep -E '^(FAILED|ERROR) |[0-9]+ (passed|failed|error|errors|skipped)|no tests ran|ImportError|ModuleNotFoundError|SyntaxError|INTERNALERROR|Traceback' "$log" |
  tail -n "$SUMMARY_LINES"
echo "log: $log"
exit "$status"
