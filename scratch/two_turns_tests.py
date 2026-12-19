"""Tests + design: a chat keeps its last two resume points (ARCHITECTURE 4.7.2, 4.7.4)."""

from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/odana")


def edit(name: str, pairs: list[tuple[str, str]]) -> None:
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:70]!r}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


edit(
    "docs/ARCHITECTURE.md",
    [
        (
            "  - Park, sohbetin **son durumunu** da",
            "  - Park (ve disk) sohbetin **son iki** checkpoint'ini tutar (`kKeptCheckpoints = 2`). Open WebUI uzun sohbeti\n"
            "    \"sohbet + özetle\" istemiyle özetler: en uzun checkpoint o isteğindir ve sohbetin sonraki sorusunun öneki\n"
            "    değildir. Yalnız en uzunu tutulduğunda sohbet özetten sonra baştan işleniyordu (ev senaryosu ölçümü,\n"
            "    `scratch/home_scenario.py`).\n"
            "  - Park, sohbetin **son durumunu** da",
        ),
        (
            "- **Ne saklanır:** sohbetin en uzun geçmiş checkpoint'i: token'ları `T` (n tane), özyinelemeli durum ve KV satırları\n"
            "  `[0, n)`.",
            "- **Ne saklanır:** sohbetin son iki checkpoint'inin her biri için token'ları `T` (n tane), özyinelemeli durum ve KV\n"
            "  satırları `[0, n)` (satır parçaları ortaktır; ikincisi yalnız bir durum kadar yer tutar).",
        ),
        (
            "- **Bilinen sınır:** sohbet başına bir checkpoint saklanır. İstemci geçmişin sonunu yeniden yazarsa (ör. şablon yeni\n"
            "  kullanıcı mesajında eski düşünmeyi atarsa) o checkpoint önek olmaktan çıkar ve istem baştan işlenir.\n",
            "- **Bilinen sınır:** sohbet başına iki checkpoint saklanır. İstemci geçmişin daha eski bir yerini yeniden yazarsa (ör.\n"
            "  uzun bir araç döngüsünden sonra şablon eski düşünmeleri atarsa) ikisi de önek olmaktan çıkar, istem baştan işlenir.\n",
        ),
    ],
)
edit(
    "tests/test_server_http.py",
    [
        (
            "def test_parked_chats_are_dropped_oldest_first(server, reference):\n",
            '''def test_summary_of_a_chat_does_not_cost_its_cache(server, reference):
    """Open WebUI summarizes a long chat by sending it with one more question. That
    request's checkpoint is the longest, but the chat's own next turn differs from
    it, so the turn before must stay resumable while other chats run."""
    chat = _long_chat("Family", 20)
    size = _chat(server, chat)["usage"]["prompt_tokens"]
    _chat(server, _next_turn(chat, "Summarize this chat in one sentence"))
    for i in range(3):  # enough checkpoints to push the chat's own one out
        _chat(server, _long_chat(f"Other{i}", 10))
    messages = _next_turn(chat, "Go on")
    reply = _chat(server, messages)
    assert _cached(reply) >= size - _GEN_HEADER_MAX_TOKENS
    ref, *_ = reference(_request(messages=messages, **_KW))
    assert _message_fields(reply["choices"][0]["message"]) == _message_fields(ref)


def test_parked_chats_are_dropped_oldest_first(server, reference):
''',
        )
    ],
)
edit(
    "tests/test_server_cache_disk.py",
    [
        (
            '''    """Only the new turn's rows are written: the first turn's row files stay
    untouched and the chat stays one chat."""
''',
            '''    """Only the new turn's rows are written: the first turn's row files stay
    untouched. The chat keeps its last two resume points, not one per turn."""
''',
        ),
        (
            "        _wait_saved(folder, 1, newer_than=saved_at)\n    finally:\n        proc.kill()\n        proc.communicate(timeout=10)\n    after = {",
            "        _wait_saved(folder, 2, newer_than=saved_at)\n"
            "        after = {p.name: p.stat().st_mtime_ns for p in folder.glob(\"*.rows\")}\n"
            "        added = sum((folder / name).stat().st_size for name in after.keys() - before.keys())\n"
            "        saved_at = max(m.stat().st_mtime for m in folder.glob(\"*.meta\"))\n"
            "        _ask(url, _next_turn(_MAIN2, \"And the second one\"))\n"
            "        _wait_saved(folder, 2, newer_than=saved_at)\n"
            "        time.sleep(0.5)  # the replaced turn's file goes right after the new one came\n"
            "    finally:\n        proc.kill()\n        proc.communicate(timeout=10)\n    after_third = {",
        ),
        (
            '    assert len(list(folder.glob("*.meta"))) == 1\n    assert before.items() <= after.items()\n'
            "    added = sum((folder / name).stat().st_size for name in after.keys() - before.keys())\n",
            '    assert len(list(folder.glob("*.meta"))) == 2\n'
            "    assert before.items() <= after.items() <= after_third.items()\n",
        ),
        (
            "def test_another_models_chats_are_not_used(",
            '''def test_summarized_chat_resumes_after_the_server_was_killed(native, model, reference, tmp_path):  # noqa: F811
    """The last request of the chat was its background summary: the chat itself must
    resume (both resume points are stored)."""
    folder = tmp_path / "chats"
    chat = _long_chat("Family", 20)
    proc, url = _start_server(native, model, "--cache-disk", str(folder))
    try:
        size = _ask(url, chat)["usage"]["prompt_tokens"]
        _ask(url, _next_turn(chat, "Summarize this chat in one sentence"))
        _ask(url, _long_chat("Other", 10))
        _wait_saved(folder, 3)
    finally:
        proc.kill()
        proc.communicate(timeout=10)
    messages = _next_turn(chat, "Go on")
    proc, url = _start_server(native, model, "--cache-disk", str(folder))
    try:
        reply = _ask(url, messages)
    finally:
        proc.kill()
        proc.communicate(timeout=10)
    assert _cached(reply) >= size - _GEN_HEADER_MAX_TOKENS
    _assert_fresh(reply, messages, reference)


def test_another_models_chats_are_not_used(''',
        ),
    ],
)
print("ok")
