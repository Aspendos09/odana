"""Conversations kept on disk by the server (--cache-disk, ARCHITECTURE 4.7.4).

What it checks, on the CPU backend with the tiny byte-vocabulary Qwen3.5 model:
  - a chat saved while the server is idle resumes after the process was killed;
  - the next turn's save appends rows instead of rewriting the chat;
  - files of another model, and damaged files, are not used;
  - the size limit deletes the least recently used chat;
  - a chat pushed out of host memory continues from disk.
Every resumed reply must equal a fresh run's (the C API reference).

Extending: a new file format version needs no new test here; a new way to lose
the process (or a new kind of stored state) does.
"""

import json
import time
from pathlib import Path

from tests.test_server_http import (  # noqa: F401 (native, model, reference are fixtures)
    _GEN_HEADER_MAX_TOKENS,
    _KW,
    _MAIN1,
    _MAIN2,
    _cached,
    _long_chat,
    _message_fields,
    _next_turn,
    _post,
    _request,
    _start_server,
    model,
    native,
    reference,
)

# Longest wait for an idle save: short idle delay (100 ms in tests) + write.
SAVE_TIMEOUT_S = 20
TEST_IDLE_ENV = {"ODANA_IDLE_DELAY_MS": "100"}
MB = 1 << 20


def _ask(url: str, messages: list[dict]) -> dict:
    status, raw = _post(url, _request(messages=messages, **_KW))
    assert status == 200, raw
    return json.loads(raw)


def _wait_saved(folder: Path, chats: int, newer_than: float = 0.0) -> None:
    """Waits until `chats` chats are committed, the latest after newer_than."""
    deadline = time.monotonic() + SAVE_TIMEOUT_S
    while time.monotonic() < deadline:
        metas = list(folder.glob("*.meta"))
        if len(metas) >= chats and max(m.stat().st_mtime for m in metas) > newer_than:
            return
        time.sleep(0.1)
    raise AssertionError(f"no save in {SAVE_TIMEOUT_S} s: {sorted(p.name for p in folder.iterdir())}")


def _assert_fresh(reply: dict, messages: list[dict], reference) -> None:  # noqa: F811
    ref, *_ = reference(_request(messages=messages, **_KW))
    assert _message_fields(reply["choices"][0]["message"]) == _message_fields(ref)


def _saved_main_chat(native, model, folder: Path) -> int:  # noqa: F811
    """Runs _MAIN1, waits for its save, kills the server; returns the prompt size."""
    proc, url = _start_server(native, model, "--cache-disk", str(folder), env=TEST_IDLE_ENV)
    try:
        prompt = _ask(url, _MAIN1)["usage"]["prompt_tokens"]
        _wait_saved(folder, 1)
    finally:
        proc.kill()
        proc.communicate(timeout=10)
    return prompt


def test_chat_resumes_after_the_server_was_killed(native, model, reference, tmp_path):  # noqa: F811
    folder = tmp_path / "chats"
    prompt = _saved_main_chat(native, model, folder)
    proc, url = _start_server(native, model, "--cache-disk", str(folder), env=TEST_IDLE_ENV)
    try:
        reply = _ask(url, _MAIN2)
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)
    assert _cached(reply) >= prompt - _GEN_HEADER_MAX_TOKENS
    assert " cache=disk " in out, out
    _assert_fresh(reply, _MAIN2, reference)


def test_next_turn_appends_to_the_saved_chat(native, model, tmp_path):  # noqa: F811
    """Only the new turn's rows are written: the first turn's row files stay
    untouched. The chat keeps its last two resume points, not one per turn."""
    folder = tmp_path / "chats"
    proc, url = _start_server(native, model, "--cache-disk", str(folder), env=TEST_IDLE_ENV)
    try:
        _ask(url, _MAIN1)
        _wait_saved(folder, 1)
        before = {p.name: p.stat().st_mtime_ns for p in folder.glob("*.rows")}
        saved_at = max(m.stat().st_mtime for m in folder.glob("*.meta"))
        _ask(url, _MAIN2)
        _wait_saved(folder, 2, newer_than=saved_at)
        after = {p.name: p.stat().st_mtime_ns for p in folder.glob("*.rows")}
        added = sum((folder / name).stat().st_size for name in after.keys() - before.keys())
        saved_at = max(m.stat().st_mtime for m in folder.glob("*.meta"))
        _ask(url, _next_turn(_MAIN2, "And the second one"))
        _wait_saved(folder, 2, newer_than=saved_at)
        time.sleep(0.5)  # the replaced turn's file goes right after the new one came
    finally:
        proc.kill()
        proc.communicate(timeout=10)
    after_third = {p.name: p.stat().st_mtime_ns for p in folder.glob("*.rows")}
    assert len(list(folder.glob("*.meta"))) == 2
    assert before.items() <= after.items() <= after_third.items()
    first = sum((folder / name).stat().st_size for name in before)
    assert 0 < added < first / 2, (added, first)


def test_summarized_chat_resumes_after_the_server_was_killed(native, model, reference, tmp_path):  # noqa: F811
    """The last request of the chat was its background summary: the chat itself must
    resume (both resume points are stored)."""
    folder = tmp_path / "chats"
    chat = _long_chat("Family", 20)
    proc, url = _start_server(native, model, "--cache-disk", str(folder), env=TEST_IDLE_ENV)
    try:
        size = _ask(url, chat)["usage"]["prompt_tokens"]
        _ask(url, _next_turn(chat, "Summarize this chat in one sentence"))
        _ask(url, _long_chat("Other", 10))
        _wait_saved(folder, 3)
    finally:
        proc.kill()
        proc.communicate(timeout=10)
    messages = _next_turn(chat, "Go on")
    proc, url = _start_server(native, model, "--cache-disk", str(folder), env=TEST_IDLE_ENV)
    try:
        reply = _ask(url, messages)
    finally:
        proc.kill()
        proc.communicate(timeout=10)
    assert _cached(reply) >= size - _GEN_HEADER_MAX_TOKENS
    _assert_fresh(reply, messages, reference)


def test_another_models_chats_are_not_used(native, model, tmp_path):  # noqa: F811
    """Same shapes and header, one changed weight byte: the saved rows would be
    wrong for it, so nothing may be reused."""
    folder = tmp_path / "chats"
    _saved_main_chat(native, model, folder)
    data = bytearray(model.read_bytes())
    data[len(data) // 2] ^= 1
    other = tmp_path / "other.gguf"
    other.write_bytes(data)
    proc, url = _start_server(native, other, "--cache-disk", str(folder))
    try:
        assert _cached(_ask(url, _MAIN2)) == 0
    finally:
        proc.kill()
        proc.communicate(timeout=10)


def test_damaged_files_fall_back_to_a_fresh_prefill(native, model, reference, tmp_path):  # noqa: F811
    folder = tmp_path / "chats"
    _saved_main_chat(native, model, folder)
    rows = max(folder.glob("*.rows"), key=lambda p: p.stat().st_size)
    data = bytearray(rows.read_bytes())
    data[len(data) // 2] ^= 0xFF  # right size, wrong content
    rows.write_bytes(data)
    proc, url = _start_server(native, model, "--cache-disk", str(folder), env=TEST_IDLE_ENV)
    try:
        reply = _ask(url, _MAIN2)
    finally:
        proc.kill()
        proc.communicate(timeout=10)
    assert _cached(reply) == 0
    _assert_fresh(reply, _MAIN2, reference)


def test_size_limit_deletes_the_oldest_chat(native, model, tmp_path):  # noqa: F811
    """A ~1000-token chat takes ~1 MB here; 3 MB hold two, not four."""
    folder = tmp_path / "chats"
    limit = ("--cache-disk", str(folder), "--cache-disk-mb", "3")
    proc, url = _start_server(native, model, *limit, env=TEST_IDLE_ENV)
    try:
        saved_at, sizes, chats = 0.0, [], [_long_chat(f"Agent{i}", 30) for i in range(4)]
        for chat in chats:
            sizes.append(_ask(url, chat)["usage"]["prompt_tokens"])
            _wait_saved(folder, 1, newer_than=saved_at)
            saved_at = max(m.stat().st_mtime for m in folder.glob("*.meta"))
    finally:
        proc.kill()
        proc.communicate(timeout=10)
    assert sum(p.stat().st_size for p in folder.iterdir()) <= 3 * MB
    proc, url = _start_server(native, model, *limit, env=TEST_IDLE_ENV)
    try:
        newest = _ask(url, _next_turn(chats[3], "Go on"))
        assert _cached(newest) >= sizes[3] - _GEN_HEADER_MAX_TOKENS
        assert _cached(_ask(url, _next_turn(chats[0], "Go on"))) < sizes[0] / 2
    finally:
        proc.kill()
        proc.communicate(timeout=10)


def test_chat_pushed_out_of_memory_continues_from_disk(native, model, reference, tmp_path):  # noqa: F811
    """--cache-ram 0: an interrupted chat goes straight to disk, without waiting
    for the server to be idle."""
    folder = tmp_path / "chats"
    flags = ("--cache-ram", "0", "--cache-disk", str(folder))
    proc, url = _start_server(native, model, *flags)
    try:
        prompt = _ask(url, _MAIN1)["usage"]["prompt_tokens"]
        _ask(url, _long_chat("Helper", 20))
        reply = _ask(url, _MAIN2)
    finally:
        proc.kill()
        proc.communicate(timeout=10)
    assert _cached(reply) >= prompt - _GEN_HEADER_MAX_TOKENS
    _assert_fresh(reply, _MAIN2, reference)
