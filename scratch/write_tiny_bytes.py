"""Writes the tests' tiny byte-vocabulary Qwen3.5 model to argv[1]."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import tiny_qwen35  # noqa: E402

print(tiny_qwen35.write(Path(sys.argv[1]), byte_vocab=True))
