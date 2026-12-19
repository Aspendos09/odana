"""The parked-reply test compares with a fresh server instead of the C API."""

from pathlib import Path

path = Path("/home/aspendos/claude_zone/odana/tests/test_server_http.py")
text = path.read_text(encoding="utf-8")
PAIRS = [
    (
        "def test_parked_chat_resumes_after_its_reply(server, native, model, reference):\n",
        "def test_parked_chat_resumes_after_its_reply(native, model):\n",
    ),
    (
        "    def run(url: str, with_side: bool) -> dict:\n"
        "        # One token: the sequence ends inside the assistant turn the next prompt\n"
        "        # repeats, past the history checkpoint (the tiny model's own text would\n"
        "        # not survive the round trip through UTF-8).\n"
        "        status, raw = _post(url, _request(messages=_MAIN1, max_tokens=1, **_KW))\n"
        "        assert status == 200, raw\n"
        "        if with_side:\n"
        "            status, raw = _post(url, _request(messages=_SIDE, **_KW))\n"
        "            assert status == 200, raw\n"
        "        status, raw = _post(url, _request(messages=after_tool, **_KW))\n"
        "        assert status == 200, raw\n"
        "        return json.loads(raw)\n\n"
        "    proc, url = _start_server(native, model)\n"
        "    try:\n"
        "        direct = run(url, with_side=False)\n"
        "    finally:\n"
        "        proc.terminate()\n"
        "        proc.communicate(timeout=10)\n"
        "    switched = run(server + \"/v1/chat/completions\", with_side=True)\n"
        "    assert _cached(switched) == _cached(direct)\n"
        "    ref, *_ = reference(_request(messages=after_tool, **_KW))\n"
        "    for reply in (direct, switched):\n"
        "        assert _message_fields(reply[\"choices\"][0][\"message\"]) == _message_fields(ref)\n",
        "    def run(*before: dict) -> dict:\n"
        "        \"\"\"after_tool's reply on a new server that answered `before` first.\"\"\"\n"
        "        proc, url = _start_server(native, model)\n"
        "        try:\n"
        "            for body in (*before, _request(messages=after_tool, **_KW)):\n"
        "                status, raw = _post(url, body)\n"
        "                assert status == 200, raw\n"
        "        finally:\n"
        "            proc.terminate()\n"
        "            proc.communicate(timeout=10)\n"
        "        return json.loads(raw)\n\n"
        "    # One token: the sequence ends inside the assistant turn the next prompt\n"
        "    # repeats, past the history checkpoint (the tiny model's own text would not\n"
        "    # survive the round trip through UTF-8).\n"
        "    main = _request(messages=_MAIN1, max_tokens=1, **_KW)\n"
        "    direct, switched = run(main), run(main, _request(messages=_SIDE, **_KW))\n"
        "    assert _cached(switched) == _cached(direct)\n"
        "    # Not the C API reference: it cuts text at a NUL byte, and this reply has one.\n"
        "    fresh = run()\n"
        "    assert _cached(fresh) == 0\n"
        "    for reply in (direct, switched):\n"
        "        assert reply[\"choices\"][0][\"message\"] == fresh[\"choices\"][0][\"message\"]\n",
    ),
]
for old, new in PAIRS:
    if text.count(old) != 1:
        raise SystemExit(f"{text.count(old)} matches for {old[:70]!r}")
    text = text.replace(old, new)
path.write_text(text, encoding="utf-8")
print("ok")
