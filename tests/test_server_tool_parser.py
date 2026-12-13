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


def _detect_tool_loop(lib, messages: list[dict], new_calls: list[dict]) -> tuple[int, int, int]:
    """Calls odana_detect_tool_loop and returns (hit, repeats, consecutive)."""
    fn = lib.odana_detect_tool_loop
    fn.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    fn.restype = ctypes.c_int32
    repeats = ctypes.c_int32(0)
    consecutive = ctypes.c_int32(0)
    hit = fn(
        json.dumps(messages).encode(),
        json.dumps(new_calls).encode(),
        ctypes.byref(repeats),
        ctypes.byref(consecutive),
    )
    return int(hit), int(repeats.value), int(consecutive.value)


def _assistant_calls(*pairs) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": calls(*pairs)}


def test_tool_loop_detects_consecutive_identical_call(lib):
    shell_call = ("shell", {"command": "sed -n '10,50p' a.txt"})
    messages = [
        {"role": "user", "content": "check a.txt"},
        _assistant_calls(shell_call),
        {"role": "tool", "content": "line 10..50"},
    ]
    hit, repeats, consecutive = _detect_tool_loop(lib, messages, calls(shell_call))
    assert (hit, repeats, consecutive) == (1, 2, 1)


def test_tool_loop_detects_third_identical_call_with_intervening_reads(lib):
    read_a = ("shell", {"command": "cat a.txt"})
    read_b = ("shell", {"command": "cat b.txt"})
    messages = [
        {"role": "user", "content": "inspect"},
        _assistant_calls(read_a),
        {"role": "tool", "content": "a"},
        _assistant_calls(read_b),
        {"role": "tool", "content": "b"},
        _assistant_calls(read_a),
        {"role": "tool", "content": "a"},
        _assistant_calls(read_b),
        {"role": "tool", "content": "b"},
    ]
    hit, repeats, consecutive = _detect_tool_loop(lib, messages, calls(read_a))
    assert (hit, repeats, consecutive) == (1, 3, 0)


def test_tool_loop_allows_second_non_consecutive_call(lib):
    read_a = ("shell", {"command": "cat a.txt"})
    read_b = ("shell", {"command": "cat b.txt"})
    messages = [
        {"role": "user", "content": "inspect"},
        _assistant_calls(read_a),
        {"role": "tool", "content": "a"},
        _assistant_calls(read_b),
        {"role": "tool", "content": "b"},
    ]
    hit, repeats, consecutive = _detect_tool_loop(lib, messages, calls(read_a))
    assert (hit, repeats, consecutive) == (0, 0, 0)


def test_tool_loop_resets_after_mutating_tool(lib):
    read_a = ("shell", {"command": "cat a.txt"})
    edit_a = ("edit_file", {"path": "a.txt", "old": "1", "new": "2"})
    messages = [
        {"role": "user", "content": "fix a.txt"},
        _assistant_calls(read_a),
        {"role": "tool", "content": "1"},
        _assistant_calls(edit_a),
        {"role": "tool", "content": "edited"},
    ]
    hit, _, _ = _detect_tool_loop(lib, messages, calls(read_a))
    assert hit == 0
    # Repeating a mutating tool itself is also not blocked by the read-loop guard.
    hit_edit, _, _ = _detect_tool_loop(
        lib,
        [
            {"role": "user", "content": "fix a.txt"},
            _assistant_calls(edit_a),
            {"role": "tool", "content": "edited"},
        ],
        calls(edit_a),
    )
    assert hit_edit == 0


def test_tool_loop_resets_after_new_user_message(lib):
    read_a = ("shell", {"command": "cat a.txt"})
    messages = [
        {"role": "user", "content": "turn 1"},
        _assistant_calls(read_a),
        {"role": "tool", "content": "a"},
        _assistant_calls(read_a),
        {"role": "tool", "content": "a"},
        {"role": "user", "content": "turn 2: check again"},
    ]
    hit, _, _ = _detect_tool_loop(lib, messages, calls(read_a))
    assert hit == 0


def test_tool_loop_detects_near_duplicate_sed_range_overlap(lib):
    first = ("shell", {"command": "sed -n '100,200p' a.txt"})
    shifted = ("shell", {"command": "sed -n '105,205p' a.txt"})
    messages = [
        {"role": "user", "content": "inspect a.txt"},
        _assistant_calls(first),
        {"role": "tool", "content": "lines"},
    ]
    hit, repeats, consecutive = _detect_tool_loop(lib, messages, calls(shifted))
    assert (hit, repeats, consecutive) == (1, 2, 1)


def test_tool_loop_allows_disjoint_sed_ranges(lib):
    first = ("shell", {"command": "sed -n '100,200p' a.txt"})
    second = ("shell", {"command": "sed -n '201,300p' a.txt"})
    messages = [
        {"role": "user", "content": "inspect a.txt"},
        _assistant_calls(first),
        {"role": "tool", "content": "lines"},
    ]
    hit, _, _ = _detect_tool_loop(lib, messages, calls(second))
    assert hit == 0


def test_tool_loop_detects_near_duplicate_read_offset_overlap(lib):
    first = ("read", {"filePath": "a.py", "offset": 100, "limit": 100})
    shifted = ("read", {"filePath": "a.py", "offset": 110, "limit": 100})
    disjoint = ("read", {"filePath": "a.py", "offset": 200, "limit": 100})
    messages = [
        {"role": "user", "content": "inspect a.py"},
        _assistant_calls(first),
        {"role": "tool", "content": "lines"},
    ]
    hit, repeats, consecutive = _detect_tool_loop(lib, messages, calls(shifted))
    assert (hit, repeats, consecutive) == (1, 2, 1)
    hit_disjoint, _, _ = _detect_tool_loop(lib, messages, calls(disjoint))
    assert hit_disjoint == 0


def test_tool_loop_detects_ping_pong_with_near_duplicates(lib):
    a1 = ("shell", {"command": "sed -n '100,200p' a.txt"})
    b1 = ("shell", {"command": "sed -n '1,100p' b.txt"})
    a2 = ("shell", {"command": "sed -n '104,204p' a.txt"})
    b2 = ("shell", {"command": "sed -n '3,102p' b.txt"})
    a3 = ("shell", {"command": "sed -n '102,202p' a.txt"})
    messages = [
        {"role": "user", "content": "inspect"},
        _assistant_calls(a1),
        {"role": "tool", "content": "a"},
        _assistant_calls(b1),
        {"role": "tool", "content": "b"},
        _assistant_calls(a2),
        {"role": "tool", "content": "a"},
        _assistant_calls(b2),
        {"role": "tool", "content": "b"},
    ]
    hit, repeats, consecutive = _detect_tool_loop(lib, messages, calls(a3))
    assert (hit, repeats, consecutive) == (1, 3, 0)


def test_mask_tool_observations_preserves_recent_and_short(lib):
    fn = lib.odana_mask_tool_outputs
    fn.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_double,
    ]
    fn.restype = ctypes.c_double

    big_a = "A" * 1500
    big_b = "B" * 1500
    short_c = "short ok"
    big_recent = "R" * 1500
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "check"},
        _assistant_calls(("read", {"path": "a"})),
        {"role": "tool", "tool_call_id": "c1", "content": big_a},
        _assistant_calls(("read", {"path": "b"})),
        {"role": "tool", "tool_call_id": "c2", "content": short_c},
        _assistant_calls(("read", {"path": "c"})),
        {"role": "tool", "tool_call_id": "c3", "content": big_b},
        _assistant_calls(("read", {"path": "d"})),
        {"role": "tool", "tool_call_id": "c4", "content": big_recent},
    ]
    out = ctypes.create_string_buffer(PARSE_CAPACITY)
    # mask_up_to=8 keeps index 9 (big_recent) untouched; min_chars=1024 keeps short_c untouched.
    n = fn(json.dumps(messages).encode(), 8, 1024, out, PARSE_CAPACITY)
    assert n > 0
    masked = json.loads(out.raw[: int(n)].decode())
    assert masked[3]["content"].startswith("[observation masked: 1500 chars omitted; head: AAAA")
    assert len(masked[3]["content"]) < 300
    assert masked[5]["content"] == short_c
    assert masked[7]["content"].startswith("[observation masked: 1500 chars omitted; head: BBBB")
    assert masked[9]["content"] == big_recent
    assert masked[0]["content"] == "sys" and masked[1]["content"] == "check"


def test_soft_nudge_annotates_tail_repeated_tool_result(lib):
    fn = lib.odana_nudge_repeated_tool
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_double]
    fn.restype = ctypes.c_int32

    def run_nudge(messages):
        out = ctypes.create_string_buffer(PARSE_CAPACITY)
        hit = fn(json.dumps(messages).encode(), out, PARSE_CAPACITY)
        if hit <= 0:
            return int(hit), messages
        raw = out.value.decode()
        return int(hit), json.loads(raw)

    read_a = ("shell", {"command": "sed -n '100,200p' a.txt"})
    read_b = ("shell", {"command": "sed -n '1,50p' b.txt"})
    read_a_overlap = ("shell", {"command": "sed -n '105,205p' a.txt"})

    # First-time call must not nudge.
    hit0, _ = run_nudge([
        {"role": "user", "content": "check"},
        _assistant_calls(read_a),
        {"role": "tool", "content": "lines A"},
    ])
    assert hit0 == 0

    # 2nd overlapping call (A -> B -> A') nudges ONLY the newest tool result.
    msgs_repeat = [
        {"role": "user", "content": "check"},
        _assistant_calls(read_a),
        {"role": "tool", "content": "lines A"},
        _assistant_calls(read_b),
        {"role": "tool", "content": "lines B"},
        _assistant_calls(read_a_overlap),
        {"role": "tool", "content": "lines A again"},
    ]
    hit1, nudged = run_nudge(msgs_repeat)
    assert hit1 == 1
    assert nudged[2]["content"] == "lines A"
    assert nudged[4]["content"] == "lines B"
    assert "[odana loop notice:" in nudged[6]["content"]

    # Mutating tool in between resets history so no nudge fires.
    hit_edit, _ = run_nudge([
        {"role": "user", "content": "fix"},
        _assistant_calls(read_a),
        {"role": "tool", "content": "lines A"},
        _assistant_calls(("edit_file", {"path": "a.txt", "old": "x", "new": "y"})),
        {"role": "tool", "content": "edited"},
        _assistant_calls(read_a),
        {"role": "tool", "content": "lines A after edit"},
    ])
    assert hit_edit == 0


def test_inkling2_normalizes_tool_name_coerces_schema_and_repairs_json(lib):
    read_tool = {
        "type": "function",
        "function": {
            "name": "read_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "flag": {"type": "boolean"},
                },
            },
        },
    }
    text = (
        '<|message_model|>ReadFile<|content_invoke_tool_json|>'
        '{"name":"Read_File","args":{"path":"a.py","offset":"100","flag":"true",}<|end_message|>'
    )
    got = parse(lib, text, tools=[read_tool], thinking=False, fn=lib.odana_chat_parse_inkling2)
    assert got["tool_calls"] == calls(("read_file", {"path": "a.py", "offset": 100, "flag": True}))


def test_qwen35_normalizes_tool_name(lib):
    read_tool = {
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                },
            },
        },
    }
    reply = "<tool_call>\n<function=Read>\n<parameter=path>\na.py\n</parameter>\n<parameter=offset>\n42\n</parameter>\n</function>\n</tool_call>"
    got = parse(lib, reply, tools=[read_tool])
    assert got["tool_calls"] == calls(("read", {"path": "a.py", "offset": 42}))


def test_mutating_tool_loop_nudges_on_second_and_stops_on_third_identical_call(lib):
    detect = lib.odana_detect_tool_loop
    detect.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    detect.restype = ctypes.c_int32

    def run_detect(messages, new_calls):
        repeats = ctypes.c_int32(0)
        consec = ctypes.c_int32(0)
        hit = detect(
            json.dumps(messages).encode(),
            json.dumps(new_calls).encode(),
            ctypes.byref(repeats),
            ctypes.byref(consec),
        )
        return int(hit), repeats.value, consec.value

    nudge = lib.odana_nudge_repeated_tool
    nudge.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_double]
    nudge.restype = ctypes.c_int32

    edit_same = ("edit_file", {"path": "a.py", "old": "x", "new": "y"})
    edit_diff = ("edit_file", {"path": "a.py", "old": "y", "new": "z"})
    read_a = ("read", {"path": "a.py"})

    # 2nd identical edit: Stage-2 detect returns 0 (allows retry), Stage-1 nudge returns 1.
    hist_one = [
        {"role": "user", "content": "fix"},
        _assistant_calls(edit_same),
        {"role": "tool", "content": "Error: old not found"},
    ]
    assert run_detect(hist_one, calls(edit_same)) == (0, 0, 0)

    msgs_two = hist_one + [
        _assistant_calls(edit_same),
        {"role": "tool", "content": "Error: old not found again"},
    ]
    out_buf = ctypes.create_string_buffer(PARSE_CAPACITY)
    assert nudge(json.dumps(msgs_two).encode(), out_buf, PARSE_CAPACITY) == 1
    assert "[odana loop notice:" in json.loads(out_buf.value.decode())[-1]["content"]

    # 3rd consecutive identical edit: Stage-2 detect triggers hard stop (repeats == 3).
    assert run_detect(msgs_two, calls(edit_same)) == (1, 3, 1)

    # Distinct consecutive edit does not nudge or stop.
    msgs_distinct = hist_one + [
        _assistant_calls(edit_diff),
        {"role": "tool", "content": "edited"},
    ]
    assert nudge(json.dumps(msgs_distinct).encode(), out_buf, PARSE_CAPACITY) == 0
    assert run_detect(msgs_distinct, calls(edit_diff)) == (0, 0, 0)

    # Reading right after an edit stays allowed.
    assert run_detect(hist_one, calls(read_a)) == (0, 0, 0)
