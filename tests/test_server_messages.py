"""Anthropic Messages API of odana_server (ARCHITECTURE 4.7.1): POST /v1/messages.

What it checks:
  - the request translation (odana_anthropic_to_chat, C API): system text or
    blocks, text / image / tool_use / tool_result / thinking blocks, tools,
    sampling fields, stop_sequences, thinking on/off, max_tokens required;
  - the reply translation (odana_anthropic_reply): block order thinking ->
    text -> tool_use, tool input as an object, stop_reason per finish;
  - over HTTP with the tiny byte-vocabulary Qwen3.5 (tests/test_server_http.py
    harness): a greedy /v1/messages reply carries the same text as the same
    request through /v1/chat/completions, with usage; the stream is named SSE
    events in Anthropic's order whose deltas join to that text;
    /v1/messages/count_tokens equals the chat prompt tokens; errors have the
    Anthropic shape.

Extending: a new content block type gets a translation case here.
"""

import ctypes
import json

import pytest

from tests.test_server_http import (  # noqa: F401 (fixtures)
    _post,
    model,
    native,
    server,
)

CAPACITY = 1 << 20
MAX_TOKENS = 24
SYSTEM = "You are terse."
TOOLS = [
    {
        "name": "read_file",
        "description": "Reads a file.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    }
]


@pytest.fixture(scope="module")
def lib(native):
    lib = ctypes.CDLL(str(native["lib"]))
    lib.odana_anthropic_to_chat.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_double,
    ]
    lib.odana_anthropic_to_chat.restype = ctypes.c_double
    lib.odana_anthropic_reply.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_double,
    ]
    lib.odana_anthropic_reply.restype = ctypes.c_double
    lib.odana_chat_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_chat_error.restype = ctypes.c_double
    return lib


def _to_chat(lib, request: dict) -> dict | str:
    """The OpenAI request, or the error text."""
    buf = ctypes.create_string_buffer(CAPACITY)
    n = lib.odana_anthropic_to_chat(json.dumps(request).encode(), buf, CAPACITY)
    if n < 0:
        m = lib.odana_chat_error(buf, CAPACITY)
        return buf.raw[: int(m)].decode()
    return json.loads(buf.raw[: int(n)])


def _reply(lib, message: dict, finish: str, stop_sequence: str = "") -> dict:
    buf = ctypes.create_string_buffer(CAPACITY)
    n = lib.odana_anthropic_reply(
        json.dumps(message).encode(),
        finish.encode(),
        stop_sequence.encode(),
        buf,
        CAPACITY,
    )
    return json.loads(buf.raw[: int(n)])


def test_request_translation(lib):
    image = {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}
    request = {
        "model": "claude-x",
        "max_tokens": 100,
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 20,
        "stop_sequences": ["END"],
        "system": [
            {"type": "text", "text": "A"},
            {"type": "text", "text": "B", "cache_control": {}},
        ],
        "tools": TOOLS,
        "thinking": {"type": "enabled", "budget_tokens": 1000},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image", "source": image},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hmm", "signature": "s"},
                    {"type": "text", "text": "reading"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "read_file",
                        "input": {"path": "a.txt"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{"type": "text", "text": "hi"}],
                    },
                    {"type": "text", "text": "next"},
                ],
            },
            {"role": "user", "content": "plain"},
        ],
    }
    chat = _to_chat(lib, request)
    assert chat["max_tokens"] == 100 and chat["temperature"] == 0.2
    assert chat["top_p"] == 0.9 and chat["top_k"] == 20 and chat["stop"] == ["END"]
    assert chat["chat_template_kwargs"] == {"enable_thinking": True}
    assert chat["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Reads a file.",
                "parameters": TOOLS[0]["input_schema"],
            },
        }
    ]
    m = chat["messages"]
    assert m[0] == {"role": "system", "content": "A\n\nB"}
    assert m[1] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "look"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
            },
        ],
    }
    assert m[2]["role"] == "assistant" and m[2]["content"] == "reading"
    call = m[2]["tool_calls"][0]
    assert call["id"] == "toolu_1" and call["type"] == "function"
    assert call["function"]["name"] == "read_file"
    assert json.loads(call["function"]["arguments"]) == {"path": "a.txt"}
    assert m[3] == {"role": "tool", "tool_call_id": "toolu_1", "content": "hi"}
    assert m[4] == {"role": "user", "content": "next"}
    assert m[5] == {"role": "user", "content": "plain"}
    assert len(m) == 6


def test_request_thinking_disabled_and_errors(lib):
    base = {"max_tokens": 5, "messages": [{"role": "user", "content": "x"}]}
    off = _to_chat(lib, {**base, "thinking": {"type": "disabled"}})
    assert off["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in _to_chat(lib, base)  # model default
    assert "max_tokens" in _to_chat(lib, {"messages": base["messages"]})  # error text
    assert isinstance(_to_chat(lib, {"max_tokens": 5}), str)  # messages required


def test_reply_translation(lib):
    message = {
        "role": "assistant",
        "reasoning_content": "think",
        "content": "answer",
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "b"}'},
            }
        ],
    }
    reply = _reply(lib, message, "tool_calls")
    assert reply["type"] == "message" and reply["role"] == "assistant"
    blocks = reply["content"]
    assert [b["type"] for b in blocks] == ["thinking", "text", "tool_use"]
    assert blocks[0]["thinking"] == "think" and blocks[1]["text"] == "answer"
    assert blocks[2]["name"] == "read_file" and blocks[2]["input"] == {"path": "b"}
    # Tool ids come from the message's unique id ("msg_test" here): a client
    # sends them back in its history, and the chat template looks tools up by
    # id, so ids repeated across replies would merge tool names.
    assert blocks[2]["id"] == "toolu_test_0"
    assert reply["stop_reason"] == "tool_use"
    plain = {"role": "assistant", "content": "x"}
    assert _reply(lib, plain, "stop")["stop_reason"] == "end_turn"
    assert _reply(lib, plain, "length")["stop_reason"] == "max_tokens"
    seq = _reply(lib, plain, "stop", "END")
    assert seq["stop_reason"] == "stop_sequence" and seq["stop_sequence"] == "END"
    assert [
        b["type"]
        for b in _reply(lib, {"role": "assistant", "content": ""}, "stop")["content"]
    ] == []


def _anthropic_request(**extra) -> dict:
    return {
        "model": "tiny",
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": "Hello there"}],
        **extra,
    }


def _chat_request() -> dict:
    return {
        "model": "tiny",
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Hello there"},
        ],
    }


def _blocks_text(blocks: list, kind: str) -> str:
    key = "thinking" if kind == "thinking" else "text"
    return "".join(b[key] for b in blocks if b["type"] == kind)


def test_messages_equal_chat_completions(server):
    status, raw = _post(server + "/v1/chat/completions", _chat_request())
    assert status == 200, raw
    chat = json.loads(raw)
    status, raw = _post(server + "/v1/messages", _anthropic_request())
    assert status == 200, raw
    reply = json.loads(raw)
    message = chat["choices"][0]["message"]
    assert _blocks_text(reply["content"], "text") == (message.get("content") or "")
    assert _blocks_text(reply["content"], "thinking") == (
        message.get("reasoning_content") or ""
    )
    finish = chat["choices"][0]["finish_reason"]
    assert reply["stop_reason"] == {"stop": "end_turn", "length": "max_tokens"}[finish]
    usage = reply["usage"]
    assert (
        usage["input_tokens"] + usage["cache_read_input_tokens"]
        == chat["usage"]["prompt_tokens"]
    )
    assert usage["output_tokens"] == chat["usage"]["completion_tokens"]
    assert reply["id"].startswith("msg_")


def _sse_events(raw: bytes) -> list[tuple[str, dict]]:
    events = []
    for chunk in raw.decode().split("\n\n"):
        if not chunk.strip():
            continue
        lines = dict(line.split(": ", 1) for line in chunk.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_messages_stream_events(server):
    status, raw = _post(server + "/v1/messages", _anthropic_request())
    assert status == 200, raw
    whole = json.loads(raw)
    status, raw = _post(server + "/v1/messages", _anthropic_request(stream=True))
    assert status == 200, raw
    events = _sse_events(raw)
    names = [name for name, _ in events]
    assert names[0] == "message_start" and names[-1] == "message_stop"
    assert names[-2] == "message_delta"
    for name, data in events:
        assert data["type"] == name
    open_index = None
    texts: dict[int, list[str]] = {}
    kinds: dict[int, str] = {}
    for name, data in events:
        if name == "content_block_start":
            assert open_index is None
            open_index = data["index"]
            kinds[open_index] = data["content_block"]["type"]
            texts[open_index] = []
        elif name == "content_block_delta":
            assert data["index"] == open_index
            delta = data["delta"]
            texts[open_index].append(delta.get("text") or delta.get("thinking") or "")
        elif name == "content_block_stop":
            assert data["index"] == open_index
            open_index = None
    assert open_index is None
    streamed = [
        {
            "type": kinds[i],
            ("thinking" if kinds[i] == "thinking" else "text"): "".join(texts[i]),
        }
        for i in sorted(kinds)
    ]
    assert _blocks_text(streamed, "text") == _blocks_text(whole["content"], "text")
    assert _blocks_text(streamed, "thinking") == _blocks_text(
        whole["content"], "thinking"
    )
    delta = events[-2][1]
    assert delta["delta"]["stop_reason"] == whole["stop_reason"]
    assert delta["usage"]["output_tokens"] == whole["usage"]["output_tokens"]


def test_count_tokens_and_errors(server):
    status, raw = _post(server + "/v1/chat/completions", _chat_request())
    prompt_tokens = json.loads(raw)["usage"]["prompt_tokens"]
    status, raw = _post(server + "/v1/messages/count_tokens", _anthropic_request())
    assert status == 200, raw
    assert json.loads(raw) == {"input_tokens": prompt_tokens}
    bad = _anthropic_request()
    del bad["max_tokens"]
    status, raw = _post(server + "/v1/messages", bad)
    assert status == 400
    error = json.loads(raw)
    assert (
        error["type"] == "error" and error["error"]["type"] == "invalid_request_error"
    )
