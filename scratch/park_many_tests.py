"""Step 1 (TDD): tests + architecture text for several parked conversations."""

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


TESTS = '''def _cached(reply: dict) -> int:
    return reply["usage"]["prompt_tokens_details"]["cached_tokens"]


def _long_chat(name: str, repeats: int) -> list[dict]:
    """First turn of a chat whose prompt differs from the others' from its first
    words on (as an agent's and its subagent's do)."""
    return [
        {"role": "system", "content": f"{name} agent. Work on your own task only."},
        {"role": "user", "content": f"{name}: list what this file does. " * repeats},
    ]


def _next_turn(messages: list[dict], text: str) -> list[dict]:
    return messages + [
        {"role": "assistant", "content": "Done.", "reasoning_content": "Reading it."},
        {"role": "user", "content": text},
    ]


def test_agent_and_subagent_alternate_without_losing_their_cache(server, reference):
    """An agent and its subagent send requests in turn. An older, longer chat that
    never comes back (the agent's history before a compaction) must not keep them
    out of the parking lot: each next turn resumes from its own history, and the
    replies equal fresh runs. Seen on 2026-12-12: cached=0 on every request."""
    _chat(server, _long_chat("Dead", 40))
    agent, sub = _long_chat("Main", 25), _long_chat("Helper", 20)
    size = {}
    for key, messages in (("agent", agent), ("sub", sub)):
        size[key] = _chat(server, messages)["usage"]["prompt_tokens"]
    for turn in range(2):
        agent = _next_turn(agent, f"Go on, part {turn}")
        sub = _next_turn(sub, f"Check part {turn}")
        for key, messages in (("agent", agent), ("sub", sub)):
            reply = _chat(server, messages)
            assert _cached(reply) >= size[key] - _GEN_HEADER_MAX_TOKENS, (turn, key)
            size[key] = reply["usage"]["prompt_tokens"]
            ref, *_ = reference(_request(messages=messages, **_KW))
            assert _message_fields(reply["choices"][0]["message"]) == _message_fields(ref)


def test_parked_chats_are_dropped_oldest_first(server, reference):
    """At most kMaxParked (4) chats wait: after six chats the first one is gone
    (processed again, correctly) and the last ones still resume."""
    chats = [_long_chat(f"Agent{i}", 12) for i in range(6)]
    sizes = [_chat(server, c)["usage"]["prompt_tokens"] for c in chats]
    # Chat 5 is current, 1-4 are parked, 0 was dropped.
    for i, resumes in ((1, True), (0, False)):
        messages = _next_turn(chats[i], "Go on")
        reply = _chat(server, messages)
        assert (_cached(reply) >= sizes[i] - _GEN_HEADER_MAX_TOKENS) == resumes, i
        ref, *_ = reference(_request(messages=messages, **_KW))
        assert _message_fields(reply["choices"][0]["message"]) == _message_fields(ref)


def test_cache_ram_limits_parking(native, model):
    """--cache-ram MB bounds the host memory of parked chats; 0 parks nothing."""
    proc, url = _start_server(native, model, "--cache-ram", "0")
    try:
        for messages in (_MAIN1, _SIDE, _MAIN2):
            status, raw = _post(url, _request(messages=messages, **_KW))
            assert status == 200, raw
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)
    assert not [line for line in out.splitlines() if line.startswith("park ")], out


_LOG_LINE = re.compile('''

edit(
    "tests/test_server_http.py",
    [
        ("_LOG_LINE = re.compile(", TESTS),
        ("def _start_server(native, model):\n", "def _start_server(native, model, *flags):\n"),
        (
            '''    port = _free_port()
    proc = subprocess.Popen(
        [str(native["server"]), str(model), "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for line in proc.stdout:
''',
            '''    port = _free_port()
    proc = subprocess.Popen(
        [str(native["server"]), str(model), "--port", str(port), *flags],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for line in proc.stdout:
''',
        ),
    ],
)
edit(
    "docs/ARCHITECTURE.md",
    [
        (
            "- Tek park yeri (en son ana sohbet). Birden çok sohbeti aynı anda tutmak gerekmiyor: ajanlar tek ana sohbet sürer.\n",
            "- **Birden çok park (2026-12-12; önceki \"tek park yeri\" kararının yerine).** Kodlama ajanları alt ajan açar: ana\n"
            "  oturum ile alt ajan sırayla istek gönderir. Tek yerde kural \"uzun olan kalır\" idi; OpenCode + Inkling ölçümünde\n"
            "  özetlemeden önceki ölü 38K token'lık ana sohbet yeri tuttu, sonraki her istek `cached=0` ile baştan işlendi\n"
            "  (adım 5 s → 60–160 s). Şimdi `parked_` bir liste:\n"
            "  - En çok `kMaxParked = 4` sohbet, toplamı `--cache-ram` MB (varsayılan 4096; llama-server ile aynı ad; 0 = park\n"
            "    yok). Aşılınca en uzun süredir kullanılmayan atılır. Uzunluk artık ölçüt değil.\n"
            "  - Aşağıdaki değişmez her park için ayrı ayrı geçerli: cihazdaki `[0, lo)` satırları onun token'larıdır. `start`'tan\n"
            "    itibaren yazmadan önce `lo > start` olan her park `[start, lo)` ile uzatılır.\n"
            "  - Geri dönüşte yeni isteğin en uzun devam ettiği park seçilir; mevcut sohbet ve öteki parklar önce korunur.\n"
            "  - Bir park, yeni parkın öneki ise (aynı sohbetin eski turu) atılır.\n",
        ),
    ],
)
print("tests and architecture written")
