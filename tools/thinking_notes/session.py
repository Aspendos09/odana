"""Client of `odana_eval MODEL --session` (native/eval_session.h, ARCHITECTURE
4.12): one JSON request per line on stdin, one JSON reply per line on stdout.

Inputs: the command line, extra environment variables, and a converter from
local paths to paths the process can open (WSL -> Windows for a .exe).
Outputs: plain Python values; a refused request raises SessionError and leaves
the model's state unchanged.
Leaves to others: what to feed, drop and compare (experiment.py).

Extending: a new operation is one method that calls `_call`.
"""

import json
import os
import subprocess
import threading
from pathlib import Path

import numpy as np


class SessionError(RuntimeError):
    """The session refused a request or ended."""


class Session:
    def __init__(self, command: list[str], env: dict[str, str] | None = None, convert=str,
                 patience: float | None = None):
        """patience: seconds to wait for one reply before the process is killed
        (None: for ever). Loading the model counts as a reply."""
        self._convert, self._patience, self._late = convert, patience, False
        self._process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", env={**os.environ, **(env or {})},
        )
        self.info = self._read()  # backend, eos, max_context

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        """Ends the process (end of input); kills it if it does not leave."""
        try:
            self._process.stdin.close()
        except OSError:
            pass  # the process is gone and a request was still unsent
        try:
            self._process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._process.stdout.close()

    def _read(self) -> dict:
        if self._patience is None:
            return self._reply()
        timer = threading.Timer(self._patience, self._give_up)
        timer.start()
        try:
            return self._reply()
        finally:
            timer.cancel()

    def _give_up(self) -> None:
        self._late = True
        self._process.kill()

    def _reply(self) -> dict:
        # The engine may print its own lines; replies start with '{'.
        for line in self._process.stdout:
            if line.startswith("{"):
                reply = json.loads(line)
                if "error" in reply:
                    raise SessionError(reply["error"])
                return reply
        if self._late:
            raise SessionError(f"no reply within {self._patience} s")
        raise SessionError(f"session ended (exit code {self._process.wait()})")

    def _call(self, op: str, **fields) -> dict:
        self._process.stdin.write(json.dumps({"op": op, **fields}) + "\n")
        self._process.stdin.flush()
        return self._read()

    def tokenize(self, text: str) -> list[int]:
        return self._call("tokenize", text=text)["ids"]

    def decode(self, ids: list[int]) -> str:
        return self._call("decode", ids=ids)["text"]

    def render(self, request: dict) -> str:
        """The Inkling prompt text of an OpenAI chat request (other families: dialect.py)."""
        return self._call("render", request=request)["text"]

    def feed(self, ids: list[int], restart: bool = False) -> dict:
        """Appends ids (restart: at position 0); {"position", "ms"}."""
        return self._call("feed", ids=ids, restart=restart)

    def generate(self, max_tokens: int, temperature: float = 1.0, seed: int = 0,
                 stop_ids: list[int] = (), break_after: int = 0, break_on: str = "\n\n",
                 ban_ids: list[int] = (), penalty: float = 0, penalty_ids: list[int] = ()) -> dict:
        """Samples and feeds tokens. {"ids", "text", "finish", "stop_id",
        "position", "ms"}; finish is stop (a stop id, not fed), break (first
        token with break_on in its text once break_after tokens exist, 0 =
        off), loop, context or max. ban_ids are never chosen; penalty is taken
        off the logits of penalty_ids."""
        return self._call("generate", max_tokens=max_tokens, temperature=temperature, seed=seed,
                          stop_ids=list(stop_ids), break_after=break_after, break_on=break_on,
                          ban_ids=list(ban_ids), penalty=penalty, penalty_ids=list(penalty_ids))

    def save(self, slot: str) -> int:
        return self._call("save", slot=slot)["position"]

    def mark(self, within: int) -> int:
        """A cheap place to come back to with rewind() after at most `within`
        more tokens. Marks nest. One is gone when more tokens were fed or rows
        before it replaced (restart, restore, drop, write_kv)."""
        return self._call("mark", within=within)["position"]

    def rewind(self) -> int:
        """Back to the last mark, which is used up."""
        return self._call("rewind")["position"]

    def restore(self, slot: str) -> int:
        return self._call("restore", slot=slot)["position"]

    def forget(self, slot: str) -> None:
        """Frees a saved slot's host memory."""
        self._call("forget", slot=slot)

    def drop(self, first: int, count: int, window_from: str = "") -> int:
        """Forgets positions [first, first + count); the new end position.
        window_from: a slot saved at `first`; sliding layers then see its
        window instead of the dropped range's last tokens."""
        return self._call("drop", first=first, count=count, window_from=window_from)["position"]

    def contrast(self, mode: str, omega: float = 0.0, sure: float = 1.0) -> None:
        """Contrasts loop passes from the next generated token on (LoopCD):
        mode "hidden", "logits" or "off"; sure: "logits" leaves a token alone
        when its two best probabilities are further apart than this (1: never).
        Refused by a model without a loop."""
        self._call("contrast", mode=mode, omega=omega, sure=sure)

    def logits(self, path: Path) -> np.ndarray:
        """The last token's logits (float32), passed through a file."""
        self._call("logits", path=self._convert(path))
        return np.fromfile(path, dtype="<f4")

    def read_kv(self, path: Path, first: int, count: int) -> np.ndarray:
        """Raw bytes of the full-attention rows [first, first + count), passed
        through a file: per slot keys then values, each count rows."""
        self._call("read_kv", path=self._convert(path), first=first, count=count)
        return np.fromfile(path, dtype=np.uint8)

    def write_kv(self, path: Path, first: int, rows: np.ndarray) -> None:
        """Overwrites the rows from `first` on; bytes as read_kv gives them."""
        rows.tofile(path)
        self._call("write_kv", path=self._convert(path), first=first)
