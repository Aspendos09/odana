"""Reply parsing for the local server (ARCHITECTURE 4.7): the model's
generated text becomes an OpenAI assistant message.

What it checks: odana_chat_parse(text, tools_json, thinking) splits Qwen3.5
output into reasoning_content (text before </think> when thinking is on),
content (text before the first <tool_call>, trimmed) and tool_calls (the
XML <tool_call><function=..><parameter=..> blocks of the template in
tests/golden/qwen35_chat_template.jinja). Parameter values lose the one
newline the template puts around them; a value whose schema type is string
stays text, other values are read as JSON when they parse (else text), as
llama.cpp's Qwen3-Coder parser does. Incomplete blocks stay content.
Round trip: a reply rendered by the template from tool_calls parses back to
the same tool_calls.

What it leaves to others: rendering (test_server_chat), streaming deltas and
HTTP (later server tests).

Extending: another architecture's reply format is another parse function
and another set of cases here.
"""

import ctypes
import json

import pytest

from tests.test_server_chat import EDIT_TOOL, WEATHER_TOOL, lib as _chat_lib  # noqa: F401

# Output buffer for one parsed reply (bytes).
PARSE_CAPACITY = 1 << 20


@pytest.fixture(scope="module")
def lib(_chat_lib):  # noqa: F811
    """libodana.so with odana_chat_parse and odana_chat_parse_inkling2 set."""
    for fn in (_chat_lib.odana_chat_parse, _chat_lib.odana_chat_parse_inkling2):
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32,
                       ctypes.c_char_p, ctypes.c_double]
        fn.restype = ctypes.c_double
    return _chat_lib


def parse(lib, text: str, tools=None, thinking: bool = False, fn=None) -> dict:
    """The parsed message, with each call's arguments decoded to an object."""
    out = ctypes.create_string_buffer(PARSE_CAPACITY)
    tools_json = json.dumps(tools or []).encode()
    target = fn or lib.odana_chat_parse
    size = target(text.encode(), tools_json, int(thinking), out, PARSE_CAPACITY)
    assert 0 <= size <= PARSE_CAPACITY
    message = json.loads(out.raw[: int(size)].decode())
    for call in message.get("tool_calls", []):
        assert call["type"] == "function"
        call["function"]["arguments"] = json.loads(call["function"]["arguments"])
    return message


def calls(*pairs) -> list[dict]:
    return [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in pairs]


def test_plain_reply_is_content(lib):
    assert parse(lib, "Merhaba! Nasıl yardımcı olabilirim?") == {
        "content": "Merhaba! Nasıl yardımcı olabilirim?"}


def test_thinking_reply_splits_reasoning(lib):
    got = parse(lib, "Let me add.\n2+2=4\n</think>\n\nThe answer is 4.", thinking=True)
    assert got == {"reasoning_content": "Let me add.\n2+2=4", "content": "The answer is 4."}


def test_thinking_without_close_is_all_reasoning(lib):
    """A reply cut off (max_tokens) inside the thought: no content yet."""
    assert parse(lib, "still thinking", thinking=True) == {"reasoning_content": "still thinking",
                                                           "content": ""}


def test_tool_call_with_typed_parameters(lib):
    text = ("I will check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n123\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")
    got = parse(lib, text, tools=[WEATHER_TOOL])
    # city is a string in the schema: "123" stays text; days is an integer.
    assert got == {"content": "I will check.",
                   "tool_calls": calls(("get_weather", {"city": "123", "days": 3}))}


def test_two_calls_multiline_and_untyped_values(lib):
    text = ("<tool_call>\n<function=edit_file>\n<parameter=path>\na.py\n</parameter>\n"
            "<parameter=old>\nx = 1\n\nif x:\n    pass\n</parameter>\n"
            "<parameter=options>\n{\"dry\": false, \"n\": 2.5}\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=unknown_tool>\n<parameter=a>\n42\n</parameter>\n"
            "<parameter=b>\nnot json\n</parameter>\n<parameter=c>\n[1, 2]\n</parameter>\n"
            "</function>\n</tool_call>")
    got = parse(lib, text, tools=[EDIT_TOOL])
    assert got == {"content": "", "tool_calls": calls(
        ("edit_file", {"path": "a.py", "old": "x = 1\n\nif x:\n    pass", "options": {"dry": False, "n": 2.5}}),
        ("unknown_tool", {"a": 42, "b": "not json", "c": [1, 2]}))}


def test_incomplete_tool_call_stays_content(lib):
    text = "Sure.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nAnk"
    assert parse(lib, text, tools=[WEATHER_TOOL]) == {"content": text.rstrip()}


def test_thinking_then_tool_call(lib):
    text = "need data\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nİzmir\n</parameter>\n</function>\n</tool_call>"
    got = parse(lib, text, tools=[WEATHER_TOOL], thinking=True)
    assert got == {"reasoning_content": "need data", "content": "",
                   "tool_calls": calls(("get_weather", {"city": "İzmir"}))}


def test_round_trip_through_the_template(lib):
    """What the template renders for an assistant's tool calls parses back."""
    from tests.test_server_chat import reference_render

    arguments = {"path": "src/x.py", "old": "a\nb", "new": "", "options": {"k": [1, "z"]}}
    request = {"messages": [{"role": "user", "content": "q"},
                            {"role": "assistant", "content": "ok",
                             "tool_calls": [{"type": "function", "function": {
                                 "name": "edit_file", "arguments": json.dumps(arguments)}}]}],
               "tools": [EDIT_TOOL], "add_generation_prompt": False}
    rendered = reference_render(request)
    reply = rendered.split("<|im_start|>assistant\n<think>\n\n</think>\n\n", 1)[1]
    reply = reply.removesuffix("<|im_end|>\n")
    got = parse(lib, reply, tools=[EDIT_TOOL])
    assert got == {"content": "ok", "tool_calls": calls(("edit_file", arguments))}


def test_inkling2_thinking_content_and_tool_calls(lib):
    text = (
        "<|message_model|><|content_thinking|>Let me check.<|end_message|>"
        "<|message_model|><|content_text|>Running edit.<|end_message|>"
        '<|message_model|>edit_file<|content_invoke_tool_json|>{"name":"edit_file","args":{"new":"y","old":"x","path":"a.py"}}<|end_message|>'
    )
    got = parse(lib, text, tools=[EDIT_TOOL], thinking=True, fn=lib.odana_chat_parse_inkling2)
    assert got == {
        "reasoning_content": "Let me check.",
        "content": "Running edit.",
        "tool_calls": calls(("edit_file", {"new": "y", "old": "x", "path": "a.py"})),
    }


def test_inkling2_streaming_partial_tool_call_does_not_leak(lib):
    partial = (
        "<|message_model|><|content_thinking|>Thinking<|end_message|>"
        "<|message_model|>edit_file<|content_invoke_tool_json|>{\"name\":\"edit"
    )
    got = parse(lib, partial, thinking=True, fn=lib.odana_chat_parse_inkling2)
    assert got == {"reasoning_content": "Thinking", "content": ""}


def test_inkling2_round_trip_through_the_template(lib):
    from tests.test_server_chat import INKLING_TEMPLATE, reference_render

    arguments = {"path": "src/x.py", "old": "a\nb", "new": "", "options": {"k": [1, "z"]}}
    request = {
        "messages": [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "ok",
                "reasoning_content": "thought",
                "tool_calls": [{"type": "function", "function": {"name": "edit_file", "arguments": json.dumps(arguments)}}],
            },
        ],
        "tools": [EDIT_TOOL],
    }
    rendered = reference_render(request, template=INKLING_TEMPLATE)
    tail = rendered.split("Thinking effort level: 0.9<|end_message|>", 1)[1]
    reply = tail.split("<|message_user|><|content_text|>q<|end_message|>", 1)[1]
    got = parse(lib, reply, tools=[EDIT_TOOL], thinking=True, fn=lib.odana_chat_parse_inkling2)
    assert got == {
        "reasoning_content": "thought",
        "content": "ok",
        "tool_calls": calls(("edit_file", arguments)),
    }
