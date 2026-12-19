"""Test: a parked chat keeps what it generated (ARCHITECTURE 4.7.2)."""

from pathlib import Path

path = Path("/home/aspendos/claude_zone/odana/tests/test_server_http.py")
text = path.read_text(encoding="utf-8")
ANCHOR = "def test_parked_chats_are_dropped_oldest_first(server, reference):\n"
TEST = '''def test_parked_chat_resumes_after_its_reply(server, native, model, reference):
    """A tool loop sends the reply back unchanged, so without a side request the
    next turn continues after it. A side request in between must not cost that:
    the same number of tokens is cached (seen on 2026-12-12: a subagent's 9235
    generated tokens were processed again after every switch)."""
    call = {"type": "function", "function": {"name": "read", "arguments": "{}"}, "id": "c1"}
    after_tool = _MAIN1 + [
        {"role": "assistant", "content": "", "reasoning_content": "x", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "file text"},
    ]

    def run(url: str, with_side: bool) -> dict:
        # One token: the sequence ends inside the assistant turn the next prompt
        # repeats, past the history checkpoint (the tiny model's own text would
        # not survive the round trip through UTF-8).
        status, raw = _post(url, _request(messages=_MAIN1, max_tokens=1, **_KW))
        assert status == 200, raw
        if with_side:
            status, raw = _post(url, _request(messages=_SIDE, **_KW))
            assert status == 200, raw
        status, raw = _post(url, _request(messages=after_tool, **_KW))
        assert status == 200, raw
        return json.loads(raw)

    proc, url = _start_server(native, model)
    try:
        direct = run(url, with_side=False)
    finally:
        proc.terminate()
        proc.communicate(timeout=10)
    switched = run(server + "/v1/chat/completions", with_side=True)
    assert _cached(switched) == _cached(direct)
    ref, *_ = reference(_request(messages=after_tool, **_KW))
    for reply in (direct, switched):
        assert _message_fields(reply["choices"][0]["message"]) == _message_fields(ref)


'''
assert text.count(ANCHOR) == 1
path.write_text(text.replace(ANCHOR, TEST + ANCHOR), encoding="utf-8")
print("ok")
