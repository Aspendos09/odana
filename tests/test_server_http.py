"""The local OpenAI-compatible server (native/server, ARCHITECTURE 4.7) over HTTP.

What it checks: `odana_server` (Linux build, CPU backend) serving the tiny
Qwen3.5 model with a byte-level vocabulary (tests/tiny_qwen35.py,
byte_vocab=True), started as a subprocess on a free port:
  - GET /health and /v1/models;
  - a greedy POST /v1/chat/completions gives the message the C API gives for
    the same request (odana_chat_render -> odana_tokenize -> forward/step until
    EOS or max_tokens -> bytes decoded with errors="replace" -> odana_chat_parse),
    with finish_reason and usage;
  - streaming: the deltas joined equal the non-streamed message, chunks are SSE
    "data:" lines ending with "data: [DONE]";
  - a second turn reuses the cached prefix and still equals a fresh run;
  - seeded sampling repeats; fields that would silently change the meaning
    (n > 1) are a 400 error.

Extending: the Anthropic Messages endpoint gets its own tests here.
"""

import ctypes
import json
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tests import tiny_qwen35

MAX_TOKENS = 24
START_TIMEOUT_S = 60
READY_LINE = "listening on http://"
TEXT_CAPACITY = 1 << 20


@pytest.fixture(scope="module")
def native(tmp_path_factory) -> dict:
    from tools import build

    try:
        return build.build_native(tmp_path_factory.mktemp("srv"))
    except build.ZigNotFoundError as error:
        pytest.skip(f"toolchain missing: {error}")


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> Path:
    return tiny_qwen35.write(
        tmp_path_factory.mktemp("srvmodel") / "tiny-qwen35-bytes.gguf", byte_vocab=True
    )


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def server(native, model):
    """A running server; yields its base URL and stops it afterwards."""
    port = _free_port()
    proc = subprocess.Popen(
        [str(native["server"]), str(model), "--port", str(port), "--alias", "tiny"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.monotonic() + START_TIMEOUT_S
    lines = []
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        lines.append(line)
        if READY_LINE in line:
            break
    else:
        proc.kill()
        pytest.fail("server did not start: " + "".join(lines))
    if proc.poll() is not None:
        pytest.fail("server exited: " + "".join(lines))
    yield f"http://127.0.0.1:{port}"
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.loads(response.read())


def _post(url: str, body: dict) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


@pytest.fixture(scope="module")
def reference(native, model):
    """The C API on the same model: the expected greedy message for a request."""
    lib = ctypes.CDLL(str(native["lib"]))
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_chat_render.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_double]
    lib.odana_chat_render.restype = ctypes.c_double
    lib.odana_tokenize.argtypes = [
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_double,
    ]
    lib.odana_tokenize.restype = ctypes.c_double
    lib.odana_token_text.argtypes = [ctypes.c_int32, ctypes.c_void_p, ctypes.c_double]
    lib.odana_token_text.restype = ctypes.c_double
    lib.odana_model_forward.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_step.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.odana_chat_parse.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_double,
    ]
    lib.odana_chat_parse.restype = ctypes.c_double
    assert lib.odana_model_load(str(model).encode()) == 0

    def expected(request: dict) -> tuple[dict, str, int, int]:
        """(message, finish_reason, prompt tokens, completion tokens)."""
        thinking = request.get("chat_template_kwargs", {}).get("enable_thinking", True)
        render = dict(request, enable_thinking=thinking)
        buf = ctypes.create_string_buffer(TEXT_CAPACITY)
        n = int(lib.odana_chat_render(json.dumps(render).encode(), buf, TEXT_CAPACITY))
        assert n >= 0
        prompt = buf.raw[:n]
        ids = (ctypes.c_int32 * TEXT_CAPACITY)()
        count = int(lib.odana_tokenize(prompt, len(prompt), ids, TEXT_CAPACITY))
        token = lib.odana_model_forward(ids, count, 0)
        generated, finish = [], "length"
        while len(generated) < request.get("max_tokens", MAX_TOKENS):
            if token == tiny_qwen35.BYTE_VOCAB_EOS:
                finish = "stop"
                break
            generated.append(token)
            token = lib.odana_model_step(token, count + len(generated) - 1)
        text = b""
        piece = ctypes.create_string_buffer(64)
        for t in generated:
            size = int(lib.odana_token_text(t, piece, 64))  # write, then read
            text += piece.raw[:size]
        out = ctypes.create_string_buffer(TEXT_CAPACITY)
        size = int(
            lib.odana_chat_parse(
                text.decode("utf-8", errors="replace").encode(),
                b"",
                int(thinking),
                out,
                TEXT_CAPACITY,
            )
        )
        return json.loads(out.raw[:size]), finish, count, len(generated)

    return expected


def _request(**extra) -> dict:
    body = {
        "model": "tiny",
        "messages": [{"role": "user", "content": "Write a sort function."}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
    }
    body.update(extra)
    return body


def _message_fields(message: dict) -> dict:
    return {k: message.get(k) or "" for k in ("content", "reasoning_content")}


def test_health_and_models(server):
    assert _get(server + "/health")["status"] == "ok"
    models = _get(server + "/v1/models")
    assert [m["id"] for m in models["data"]] == ["tiny"]


def test_greedy_reply_equals_the_c_api(server, reference):
    status, body = _post(server + "/v1/chat/completions", _request())
    assert status == 200, body
    reply = json.loads(body)
    message, finish, prompt_tokens, completion_tokens = reference(_request())
    choice = reply["choices"][0]
    assert reply["object"] == "chat.completion"
    assert _message_fields(choice["message"]) == _message_fields(message)
    assert choice["finish_reason"] == finish
    assert reply["usage"]["prompt_tokens"] == prompt_tokens
    assert reply["usage"]["completion_tokens"] == completion_tokens


def test_thinking_off_uses_the_template_switch(server, reference):
    request = _request(chat_template_kwargs={"enable_thinking": False})
    status, body = _post(server + "/v1/chat/completions", request)
    assert status == 200, body
    message, *_ = reference(request)
    assert _message_fields(
        json.loads(body)["choices"][0]["message"]
    ) == _message_fields(message)


def test_stream_deltas_join_to_the_reply(server):
    _, plain = _post(server + "/v1/chat/completions", _request())
    status, body = _post(
        server + "/v1/chat/completions",
        _request(stream=True, stream_options={"include_usage": True}),
    )
    assert status == 200
    events = [line[len("data: ") :] for line in body.decode().split("\n\n") if line]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    joined = {"content": "", "reasoning_content": ""}
    finish = None
    for chunk in chunks:
        assert chunk["object"] == "chat.completion.chunk"
        for choice in chunk["choices"]:
            for key in joined:
                joined[key] += choice["delta"].get(key) or ""
            finish = choice.get("finish_reason") or finish
    want = json.loads(plain)["choices"][0]
    assert joined == _message_fields(want["message"])
    assert finish == want["finish_reason"]
    assert (
        chunks[-1]["usage"]["completion_tokens"]
        == json.loads(plain)["usage"]["completion_tokens"]
    )


def test_second_turn_reuses_the_prefix_and_matches_a_fresh_run(server, reference):
    first = _request()
    _, body = _post(server + "/v1/chat/completions", first)
    answer = json.loads(body)["choices"][0]["message"]
    second = _request(
        messages=first["messages"]
        + [
            {"role": "assistant", "content": answer.get("content") or "ok"},
            {"role": "user", "content": "Now in reverse."},
        ]
    )
    status, body = _post(server + "/v1/chat/completions", second)
    assert status == 200, body
    message, *_ = reference(second)
    assert _message_fields(
        json.loads(body)["choices"][0]["message"]
    ) == _message_fields(message)


def test_seeded_sampling_repeats(server):
    request = _request(temperature=0.9, top_p=0.95, seed=7)
    _, a = _post(server + "/v1/chat/completions", request)
    _, b = _post(server + "/v1/chat/completions", request)
    assert (
        json.loads(a)["choices"][0]["message"] == json.loads(b)["choices"][0]["message"]
    )


def test_unsupported_field_is_an_error(server):
    status, body = _post(server + "/v1/chat/completions", _request(n=2))
    assert status == 400
    assert "n" in json.loads(body)["error"]["message"]


def test_checkpoint_restore_with_stripped_thinking_matches_fresh_run(server, reference):
    """Multi-turn thinking chat strips <think> on older assistant turns; checkpoints
    must restore DeltaNet states and produce identical output to a fresh run."""
    sys_msg = {"role": "system", "content": "You are a helpful coding assistant."}
    turn1 = _request(
        messages=[sys_msg, {"role": "user", "content": "First question"}],
        chat_template_kwargs={"enable_thinking": True},
    )
    status, body1 = _post(server + "/v1/chat/completions", turn1)
    assert status == 200, body1
    ans1 = json.loads(body1)["choices"][0]["message"]

    # Turn 2: adds user message -> RenderQwen35 strips <think> from ans1, breaking
    # the strict prefix of consumed_, triggering sticky/rolling checkpoint restore.
    turn2 = _request(
        messages=[
            sys_msg,
            {"role": "user", "content": "First question"},
            {
                "role": "assistant",
                "content": ans1.get("content") or "ok",
                "reasoning_content": ans1.get("reasoning_content") or "",
            },
            {"role": "user", "content": "Follow up question"},
        ],
        chat_template_kwargs={"enable_thinking": True},
    )
    status, body2 = _post(server + "/v1/chat/completions", turn2)
    assert status == 200, body2
    ref2, *_ = reference(turn2)
    assert _message_fields(
        json.loads(body2)["choices"][0]["message"]
    ) == _message_fields(ref2)

    # Turn 3: alters trailing message while sharing sys_msg -> sticky checkpoint restore.
    turn3 = _request(
        messages=[sys_msg, {"role": "user", "content": "Different branch question"}],
        chat_template_kwargs={"enable_thinking": True},
    )
    status, body3 = _post(server + "/v1/chat/completions", turn3)
    assert status == 200, body3
    ref3, *_ = reference(turn3)
    assert _message_fields(
        json.loads(body3)["choices"][0]["message"]
    ) == _message_fields(ref3)


# Agent-style turns (ARCHITECTURE 4.7, "Geçmiş sınırı"): thinking on (the agent
# default) and a fixed reply whose reasoning the template strips from history, so
# turn 2 shares turn 1's history up to the end of its user message but not turn 1's
# generation header.
_KW = {"chat_template_kwargs": {"enable_thinking": True}}
_SYS_A = {"role": "system", "content": "You are a helpful coding assistant."}
# Long user message: the system-prompt (sticky) checkpoint alone must not reach
# the history threshold below.
_TURN1 = [
    _SYS_A,
    {
        "role": "user",
        "content": "Sort these records by date, then by name, and explain the key.",
    },
]
# Byte vocabulary: "<|im_start|>assistant\n<think>\n" is at most this many tokens.
_GEN_HEADER_MAX_TOKENS = 24
_TURN2 = _TURN1 + [
    {
        "role": "assistant",
        "content": "Here is the answer.",
        "reasoning_content": "Let me think about it.",
    },
    {"role": "user", "content": "Follow up question"},
]
_SIDE = [
    {"role": "system", "content": "Summarize the conversation as a short title. " * 4},
    {"role": "user", "content": "Something else entirely, long enough to cover."},
]


def _chat(server: str, messages: list) -> dict:
    status, body = _post(
        server + "/v1/chat/completions", _request(messages=messages, **_KW)
    )
    assert status == 200, body
    return json.loads(body)


def test_next_turn_restores_the_history_boundary_checkpoint(server, reference):
    """Turn 2 re-renders turn 1's reply without the generation header, so the strict
    prefix fails; the checkpoint taken where turn 1's history ended must serve it."""
    first = _chat(server, _TURN1)
    second = _chat(server, _TURN2)
    history = first["usage"]["prompt_tokens"] - _GEN_HEADER_MAX_TOKENS
    assert second["usage"]["prompt_tokens_details"]["cached_tokens"] >= history
    ref, *_ = reference(_request(messages=_TURN2, **_KW))
    assert _message_fields(second["choices"][0]["message"]) == _message_fields(ref)


def test_reply_ids_are_unique_across_requests_and_restarts(native, model):
    """Tool call ids are built from the reply id (call_<unique>_<i>), and clients
    send them back in their history: the Inkling template looks a tool's name up
    by id and joins every match, so ids repeated across replies (call_0 each
    time) corrupt the prompt and break the prefix cache. Reply ids must differ
    between requests and between server runs (llama-swap restarts servers)."""
    ids = []
    for _ in range(2):
        proc, url = _start_server(native, model)
        try:
            for _ in range(2):
                status, raw = _post(url, _request())
                assert status == 200, raw
                ids.append(json.loads(raw)["id"])
        finally:
            proc.terminate()
            proc.communicate(timeout=30)
    assert len(set(ids)) == len(ids), ids
    assert all(re.fullmatch(r"chatcmpl-[A-Za-z0-9-]+", i) for i in ids), ids


def test_same_prompt_again_reuses_all_but_one_token(server, reference):
    """A template with no generation header (Inkling's; Qwen's with
    add_generation_prompt false) ends its history at the prompt's end. The history
    checkpoint must sit one token before it, so the same prompt again (a retry, a
    regenerate) feeds one token instead of the whole prompt."""
    body = _request(messages=_TURN1, add_generation_prompt=False, **_KW)
    replies = []
    for _ in range(2):
        status, raw = _post(server + "/v1/chat/completions", body)
        assert status == 200, raw
        replies.append(json.loads(raw))
    usage = replies[1]["usage"]
    assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"] - 1
    ref, *_ = reference(body)
    assert _message_fields(replies[1]["choices"][0]["message"]) == _message_fields(ref)


# A second side request that diverges from the others earlier (no system
# message): its rows start below where the first side request's did.
_SIDE2 = [{"role": "user", "content": "Classify this as a new topic or not. " * 3}]
# An agent's main chat is much longer than its side requests (here ~4x).
_MAIN1 = [
    _SYS_A,
    {
        "role": "user",
        "content": "Review this function and list every bug you find. " * 20,
    },
]
_MAIN2 = _MAIN1 + [
    {
        "role": "assistant",
        "content": "Two bugs.",
        "reasoning_content": "Checking the loop bounds.",
    },
    {"role": "user", "content": "Fix the first one"},
]


def test_side_request_parks_the_main_chat(server, reference):
    """A side request (other system prompt, e.g. an agent title call) rewrites the
    attention KV rows past the shared prefix. The server parks the main chat's rows
    first (ARCHITECTURE 4.7.2), so the chat's next turn still resumes from its
    history checkpoint, and its reply equals a fresh run."""
    first = _chat(server, _MAIN1)
    _chat(server, _SIDE)
    second = _chat(server, _MAIN2)
    # The tiny model's replies barely depend on the prompt, so also check the
    # path: turn 1's history checkpoint was restored.
    history = first["usage"]["prompt_tokens"] - _GEN_HEADER_MAX_TOKENS
    assert second["usage"]["prompt_tokens_details"]["cached_tokens"] >= history
    ref, *_ = reference(_request(messages=_MAIN2, **_KW))
    assert _message_fields(second["choices"][0]["message"]) == _message_fields(ref)


def test_parked_chat_survives_several_side_requests(server, reference):
    """Agents send side requests in bursts; the second one starts writing rows
    below the first one's start. The main chat (the longest sequence) stays
    parked, its saved rows extended down to where the second one writes."""
    first = _chat(server, _MAIN1)
    _chat(server, _SIDE)
    _chat(server, _SIDE2)
    second = _chat(server, _MAIN2)
    history = first["usage"]["prompt_tokens"] - _GEN_HEADER_MAX_TOKENS
    assert second["usage"]["prompt_tokens_details"]["cached_tokens"] >= history
    ref, *_ = reference(_request(messages=_MAIN2, **_KW))
    assert _message_fields(second["choices"][0]["message"]) == _message_fields(ref)


def test_side_request_after_resume_still_matches_fresh_runs(server, reference):
    """After the main chat resumes from its parked rows, a repeat of the side
    request (now itself diverging from the main chat) gives a fresh-run reply:
    restoring never leaves foreign rows behind."""
    _chat(server, _MAIN1)
    side = _chat(server, _SIDE)
    _chat(server, _MAIN2)
    again = _chat(server, _SIDE)
    assert _message_fields(again["choices"][0]["message"]) == _message_fields(
        side["choices"][0]["message"]
    )
    ref, *_ = reference(_request(messages=_SIDE, **_KW))
    assert _message_fields(again["choices"][0]["message"]) == _message_fields(ref)


def _cached(reply: dict) -> int:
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


def test_parked_chat_resumes_after_its_reply(native, model):
    """A tool loop sends the reply back unchanged, so without a side request the
    next turn continues after it. A side request in between must not cost that:
    the same number of tokens is cached (seen on 2026-12-12: a subagent's 9235
    generated tokens were processed again after every switch)."""
    call = {"type": "function", "function": {"name": "read", "arguments": "{}"}, "id": "c1"}
    after_tool = _MAIN1 + [
        {"role": "assistant", "content": "", "reasoning_content": "x", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "file text"},
    ]

    def run(*before: dict) -> dict:
        """after_tool's reply on a new server that answered `before` first."""
        proc, url = _start_server(native, model)
        try:
            for body in (*before, _request(messages=after_tool, **_KW)):
                status, raw = _post(url, body)
                assert status == 200, raw
        finally:
            proc.terminate()
            proc.communicate(timeout=10)
        return json.loads(raw)

    # One token: the sequence ends inside the assistant turn the next prompt
    # repeats, past the history checkpoint (the tiny model's own text would not
    # survive the round trip through UTF-8).
    main = _request(messages=_MAIN1, max_tokens=1, **_KW)
    direct, switched = run(main), run(main, _request(messages=_SIDE, **_KW))
    assert _cached(switched) == _cached(direct)
    # Not the C API reference: it cuts text at a NUL byte, and this reply has one.
    fresh = run()
    assert _cached(fresh) == 0
    for reply in (direct, switched):
        assert reply["choices"][0]["message"] == fresh["choices"][0]["message"]


def test_summary_of_a_chat_does_not_cost_its_cache(server, reference):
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


_LOG_LINE = re.compile(
    r"^request id=(?P<id>\S+) route=(?P<route>\S+) prompt=(?P<prompt>\d+) "
    r"cached=(?P<cached>\d+) gen=(?P<gen>\d+) finish=(?P<finish>\S+) "
    r"prefill_ms=(?P<prefill_ms>\d+) decode_tps=(?P<decode_tps>[\d.]+)(?: \S+=\S+)*$"
)

# Fields the request line carries after decode_tps (ARCHITECTURE 4.7.3).
_TIMING_FIELDS = (
    "prefill_tps", "ttft_ms", "total_ms", "prep_ms", "image_ms", "restore_ms", "park_ms",
    "ckpt_ms", "forward_ms", "decode_ms", "sample_ms", "stream_ms", "step_ms",
    "tpot_p50_ms", "tpot_p90_ms", "tpot_max_ms",
)
_FLAG_FIELDS = ("resumed", "stream", "greedy", "gone")
# Times are printed with two decimals: sums of rounded parts may exceed the
# rounded whole by up to 0.005 ms per part (generous bound).
_ROUNDING_MS = 0.3


def _fields(line: str) -> dict:
    """key=value pairs of one log line (the first word is the event)."""
    return dict(part.split("=", 1) for part in line.split()[1:] if "=" in part)


def _metrics(text: str) -> dict:
    """Prometheus text: metric name -> value (comments skipped)."""
    out = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            name, value = line.rsplit(" ", 1)
            out[name] = float(value)
    return out


def _start_server(native, model, *flags, env=None):
    """A fresh server with stdout piped; returns (process, chat completions URL)
    once it listens."""
    import os

    port = _free_port()
    proc_env = None
    if env is not None:
        proc_env = dict(os.environ)
        proc_env.update(env)
    proc = subprocess.Popen(
        [str(native["server"]), str(model), "--port", str(port), *flags],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=proc_env,
    )
    deadline = time.monotonic() + START_TIMEOUT_S
    lines = []
    try:
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            lines.append(line)
            if READY_LINE in line:
                break
        else:
            proc.kill()
            proc.communicate(timeout=5)
            pytest.fail("server did not start: " + "".join(lines))
        if proc.poll() is not None:
            pytest.fail("server exited: " + "".join(lines))
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        raise
    return proc, f"http://127.0.0.1:{port}/v1/chat/completions"


def test_server_logs_one_line_per_request_and_parking(native, model):
    """Each request leaves one log line on stdout (what llama-swap shows), with the
    counts its usage reports; parking and resuming the main chat are logged too
    (ARCHITECTURE 4.7.2), so a GPU run can be checked from the log."""
    proc, url = _start_server(native, model)
    try:
        usages = []
        for messages in (_MAIN1, _SIDE, _MAIN2):
            status, raw = _post(url, _request(messages=messages, **_KW))
            assert status == 200, raw
            usages.append(json.loads(raw)["usage"])
        # A refused request (e.g. a prompt past the context) is logged too.
        status, raw = _post(url, _request(n=2))
        assert status == 400, raw
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)
    lines = out.splitlines()
    requests = [m for m in map(_LOG_LINE.match, lines) if m]
    assert len(requests) == 3, out
    for match, usage in zip(requests, usages):
        assert match["route"] == "chat"
        assert int(match["prompt"]) == usage["prompt_tokens"]
        assert int(match["cached"]) == usage["prompt_tokens_details"]["cached_tokens"]
        assert int(match["gen"]) == usage["completion_tokens"]
    # Where a prompt leaves the cached sequence, with the text around it, to tell
    # a client that rewrites its prompt from a side request.
    diverged = [line for line in lines if line.startswith("diverge ")]
    assert diverged, out
    assert re.match(r'^diverge at=\d+ of=\d+ before="[^"]*" old="[^"]*" new="[^"]*"$', diverged[0])
    refused = [line for line in lines if " refused=" in line]
    assert len(refused) == 1 and "n > 1" in refused[0], out
    assert any(line.startswith("park ") for line in lines), out
    assert any(line.startswith("resume ") for line in lines), out


def test_server_logs_phase_timings_and_serves_metrics(native, model):
    """ARCHITECTURE 4.7.3: a start line with the load facts; each request line
    splits its time into phases (parts never exceed their whole, ttft covers
    prefill, token-time percentiles ordered) and says where prefill started;
    GET /metrics sums what the replies' usage reported."""
    port = _free_port()
    proc = subprocess.Popen(
        [str(native["server"]), str(model), "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    head = []
    for line in proc.stdout:
        head.append(line)
        if READY_LINE in line:
            break
    base = f"http://127.0.0.1:{port}"
    url = base + "/v1/chat/completions"
    try:
        usages = []
        # Streamed main chat, a side request (parks it), the next main turn
        # (resumes it).
        for messages, stream in ((_MAIN1, True), (_SIDE, False), (_MAIN2, False)):
            body = _request(messages=messages, stream=stream, **_KW)
            if stream:
                body["stream_options"] = {"include_usage": True}
            status, raw = _post(url, body)
            assert status == 200, raw
            if stream:
                events = [
                    json.loads(line[len("data: "):])
                    for line in raw.decode().splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"
                ]
                usages.append(next(e["usage"] for e in events if e.get("usage")))
            else:
                usages.append(json.loads(raw)["usage"])
        status, raw = _post(url, _request(n=2))
        assert status == 400, raw
        with urllib.request.urlopen(base + "/metrics", timeout=60) as response:
            assert response.headers["Content-Type"].startswith("text/plain")
            metrics = _metrics(response.read().decode())
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)

    start = [line for line in head if line.startswith("start ")]
    assert len(start) == 1, "".join(head)
    facts = _fields(start[0])
    for key in ("model", "arch", "ctx", "load_ms", "device_mb", "kv_row_bytes", "state_bytes"):
        assert key in facts, start[0]
    assert int(facts["ctx"]) > 0 and int(facts["kv_row_bytes"]) > 0

    lines = [line for line in out.splitlines() if _LOG_LINE.match(line)]
    assert len(lines) == 3, out
    stats = [_fields(line) for line in lines]
    for s, usage, stream in zip(stats, usages, (1, 0, 0)):
        for key in _TIMING_FIELDS:
            assert float(s[key]) >= 0.0, (key, s)
        for key in _FLAG_FIELDS:
            assert s[key] in ("0", "1"), (key, s)
        assert s["cache"] in ("prefix", "ckpt", "none"), s
        assert int(s["stream"]) == stream and s["greedy"] == "1" and s["gone"] == "0"
        assert int(s["prompt"]) == usage["prompt_tokens"]
        f = {k: float(s[k]) for k in _TIMING_FIELDS}
        parts = f["sample_ms"] + f["stream_ms"] + f["step_ms"]
        assert parts <= f["decode_ms"] + _ROUNDING_MS, s
        assert f["restore_ms"] + f["park_ms"] + f["ckpt_ms"] + f["forward_ms"] <= (
            int(s["prefill_ms"]) + 1 + _ROUNDING_MS
        ), s
        assert f["image_ms"] <= f["prep_ms"] + _ROUNDING_MS
        assert int(s["prefill_ms"]) <= f["ttft_ms"] + 1 <= f["total_ms"] + 1 + _ROUNDING_MS, s
        assert f["tpot_p50_ms"] <= f["tpot_p90_ms"] <= f["tpot_max_ms"], s
        assert f["prefill_tps"] > 0 if int(s["prompt"]) > int(s["cached"]) else True
        # Streaming parses and writes each token; a plain reply does neither.
        assert (f["stream_ms"] > 0) == bool(stream), s
    assert stats[0]["cache"] == "none" and stats[0]["resumed"] == "0"
    # After the side request, the main chat comes back from its parked rows and
    # its history checkpoint.
    assert stats[2]["resumed"] == "1" and stats[2]["cache"] == "ckpt", stats[2]

    assert metrics["odana_requests_total"] == 4
    assert metrics["odana_requests_failed_total"] == 1
    prompt = sum(u["prompt_tokens"] for u in usages)
    cached = sum(u["prompt_tokens_details"]["cached_tokens"] for u in usages)
    assert metrics["odana_prompt_tokens_total"] == prompt
    assert metrics["odana_cached_tokens_total"] == cached
    assert metrics["odana_prefill_tokens_total"] == prompt - cached
    assert metrics["odana_generated_tokens_total"] == sum(u["completion_tokens"] for u in usages)
    assert metrics["odana_prefill_seconds_total"] > 0
    assert metrics["odana_decode_seconds_total"] > 0
    assert metrics["odana_parks_total"] >= 1 and metrics["odana_resumes_total"] >= 1
    assert metrics["odana_loops_total"] == 0
    assert metrics["odana_context_max"] == int(facts["ctx"])
    assert metrics["odana_context_tokens"] > 0
    assert metrics["odana_cache_host_bytes"] > 0
    assert metrics["odana_uptime_seconds"] > 0
    assert "odana_parked_tokens" in metrics


def test_server_sampling_and_thinking_flags_set_defaults(native, model, reference):
    """llama-server style flags (ocak's llama-swap profiles): --temp, --top-p,
    --top-k, --min-p are the defaults for requests that send none, and
    --no-thinking renders with thinking off unless the request asks for it."""
    port = _free_port()
    proc = subprocess.Popen(
        [
            str(native["server"]),
            str(model),
            "--port",
            str(port),
            "--temp",
            "0",
            "--top-p",
            "0.9",
            "--top-k",
            "20",
            "--min-p",
            "0.05",
            "--no-thinking",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for line in proc.stdout:
            if READY_LINE in line:
                break
        assert proc.poll() is None, "server refused the flags"
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        body = _request()
        del body["temperature"]
        # --temp 0: greedy, whatever the seed.
        replies = []
        for seed in (1, 2):
            status, raw = _post(url, dict(body, seed=seed))
            assert status == 200, raw
            replies.append(json.loads(raw))
        no_think = {"chat_template_kwargs": {"enable_thinking": False}}
        ref, _, prompt_tokens, _ = reference(_request(**no_think))
        for reply in replies:
            assert _message_fields(reply["choices"][0]["message"]) == _message_fields(ref)
            # --no-thinking: rendered like enable_thinking false.
            assert reply["usage"]["prompt_tokens"] == prompt_tokens
        # The request's own setting still wins.
        status, raw = _post(
            url, _request(chat_template_kwargs={"enable_thinking": True})
        )
        assert status == 200, raw
        _, _, thinking_prompt, _ = reference(_request())
        assert json.loads(raw)["usage"]["prompt_tokens"] == thinking_prompt
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_server_max_tokens_flag_caps_requests_without_their_own(native, model):
    """--max-tokens N is the default cap for requests that give none (agents that
    send no max_tokens and a model stuck in a reasoning loop); a request's own
    max_tokens still wins."""
    port = _free_port()
    proc = subprocess.Popen(
        [str(native["server"]), str(model), "--port", str(port), "--max-tokens", "5"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for line in proc.stdout:
            if READY_LINE in line:
                break
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        body = _request()
        del body["max_tokens"]
        status, raw = _post(url, body)
        assert status == 200, raw
        assert json.loads(raw)["usage"]["completion_tokens"] <= 5
        status, raw = _post(url, _request(max_tokens=7))
        assert status == 200, raw
        reply = json.loads(raw)
        assert (
            reply["usage"]["completion_tokens"] == 7
            or reply["choices"][0]["finish_reason"] == "stop"
        )
        assert (
            reply["usage"]["completion_tokens"] > 5
            or reply["choices"][0]["finish_reason"] == "stop"
        )
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_penalty_fields_accepted_and_affect_output(server):
    """presence_penalty, frequency_penalty, repeat_penalty and repeat_last_n are
    accepted (not 400) and penalize tokens already in the prompt/output."""
    status, raw = _post(server + "/v1/chat/completions", _request())
    assert status == 200, raw
    base = _message_fields(json.loads(raw)["choices"][0]["message"])

    status, raw = _post(
        server + "/v1/chat/completions",
        _request(
            presence_penalty=100.0,
            frequency_penalty=10.0,
            repeat_penalty=1.5,
            repeat_last_n=64,
        ),
    )
    assert status == 200, raw
    penalized = _message_fields(json.loads(raw)["choices"][0]["message"])
    assert penalized != base


def test_server_penalty_cli_flags(native, model):
    """--repeat-penalty, --repeat-last-n, --presence-penalty, --frequency-penalty
    set default sampling penalties and serve requests cleanly."""
    port = _free_port()
    proc = subprocess.Popen(
        [
            str(native["server"]),
            str(model),
            "--port",
            str(port),
            "--temp",
            "0",
            "--repeat-penalty",
            "1.1",
            "--repeat-last-n",
            "64",
            "--presence-penalty",
            "0.5",
            "--frequency-penalty",
            "0.2",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for line in proc.stdout:
            if READY_LINE in line:
                break
        assert proc.poll() is None, "server refused penalty flags"
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        body = _request()
        del body["temperature"]
        status, raw = _post(url, body)
        assert status == 200, raw
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_unpark_skips_unrelated_side_request(native, model):
    """A side request that shares only a few leading tokens with the parked
    main chat (more than with the previous short side request, yet far below half
    of the main chat) must not unpark and immediately re-park the main chat."""
    side_tiny_prefix = [
        {"role": "system", "content": "You are a classification bot."},
        {"role": "user", "content": "Is this urgent?"},
    ]
    proc, url = _start_server(native, model)
    try:
        for messages in (_MAIN1, _SIDE, side_tiny_prefix, _MAIN2):
            status, raw = _post(url, _request(messages=messages, **_KW))
            assert status == 200, raw
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)
    lines = out.splitlines()
    parks = [line for line in lines if line.startswith("park ")]
    resumes = [line for line in lines if line.startswith("resume ")]
    # The main chat (parked first) is parked and resumed once. The first side
    # request may be parked too, as a conversation of its own.
    main_tokens = re.match(r"park tokens=(\d+) ", parks[0])[1]
    assert sum(f"tokens={main_tokens} " in line for line in parks) == 1, out
    assert len(resumes) == 1 and f"tokens={main_tokens} " in resumes[0], out
    # ... and only for its own next turn, the fourth request.
    assert sum(line.startswith("request ") for line in lines[: lines.index(resumes[0])]) == 3, out


def _write_looping_model(path: Path) -> Path:
    """Tiny byte-vocab Qwen3.5 GGUF whose zeroed embedding/head gives equal
    logits at every step, so greedy decoding emits token 0 endlessly."""
    import numpy as np
    from gguf import GGMLQuantizationType as Q
    from gguf import GGUFWriter

    from tests.tiny_qwen3 import norm

    rng = np.random.default_rng(1)
    w = GGUFWriter(path, tiny_qwen35.ARCH)
    tiny_qwen35._metadata(w, tiny_qwen35.HEAD_DIM, byte_vocab=True)
    # Q6_K superblock = 210 bytes for 256 values -> all zeros yields 0.0 logits.
    w.add_tensor(
        "token_embd.weight",
        np.zeros((tiny_qwen35.VOCAB, tiny_qwen35.HIDDEN // 256 * 210), dtype=np.uint8),
        raw_dtype=Q.Q6_K,
    )
    w.add_tensor("output_norm.weight", norm(rng, tiny_qwen35.HIDDEN))
    for layer in range(tiny_qwen35.LAYERS):
        p = f"blk.{layer}."
        w.add_tensor(p + "attn_norm.weight", norm(rng, tiny_qwen35.HIDDEN))
        if tiny_qwen35.is_full_attention(layer):
            tiny_qwen35._attention_layer(w, rng, p, tiny_qwen35.HEAD_DIM)
        else:
            tiny_qwen35._delta_net_layer(w, rng, p)
        w.add_tensor(p + "post_attention_norm.weight", norm(rng, tiny_qwen35.HIDDEN))
        w.add_tensor(
            p + "ffn_gate.weight",
            tiny_qwen35._q4k(rng, tiny_qwen35.FFN, tiny_qwen35.HIDDEN),
            raw_dtype=Q.Q4_K,
        )
        w.add_tensor(
            p + "ffn_up.weight",
            tiny_qwen35._q4k(rng, tiny_qwen35.FFN, tiny_qwen35.HIDDEN),
            raw_dtype=Q.Q4_K,
        )
        w.add_tensor(
            p + "ffn_down.weight",
            tiny_qwen35._q6k(rng, tiny_qwen35.HIDDEN, tiny_qwen35.FFN),
            raw_dtype=Q.Q6_K,
        )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _send_and_hang_up(url: str, body: dict) -> None:
    """Sends a whole request and closes the connection without reading the reply."""
    host, port = url.split("/")[2].split(":")
    data = json.dumps(body).encode()
    with socket.create_connection((host, int(port)), timeout=10) as s:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                  + f"Content-Length: {len(data)}\r\n\r\n".encode() + data)


@pytest.mark.parametrize("stream", [False, True])
def test_generation_stops_when_the_client_has_gone(native, model, stream):
    """A stopped chat must not keep the GPU busy (2026-12-12: 3.5 minutes for nobody)."""
    proc, url = _start_server(native, model)
    try:
        _send_and_hang_up(url, _request(stream=stream, max_tokens=MAX_TOKENS))
        status, raw = _post(url, _request())  # the next client is served as usual
        assert status == 200, raw
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)
    requests = [_fields(line) for line in out.splitlines() if _LOG_LINE.match(line)]
    assert [r["finish"] == "abort" for r in requests] == [True, False], out
    assert int(requests[0]["gen"]) <= 1, out


def test_long_prompt_stops_when_the_client_has_gone_and_goes_on_later(native, model):
    """The part already read is kept: the same prompt continues from there and its
    reply equals a server's that never saw the aborted request."""
    chat = _request(messages=[{"role": "user", "content": "long prompt " * 250}])
    replies = []
    for hang_up in (False, True):
        proc, url = _start_server(native, model)
        try:
            if hang_up:
                _send_and_hang_up(url, chat)
            status, raw = _post(url, chat)
            assert status == 200, raw
            replies.append(json.loads(raw))
        finally:
            proc.terminate()
            out, _ = proc.communicate(timeout=10)
    assert _message_fields(replies[0]["choices"][0]["message"]) == _message_fields(replies[1]["choices"][0]["message"])
    aborted = [_fields(line) for line in out.splitlines() if line.startswith("abort ")]
    assert len(aborted) == 1, out
    assert 0 < int(aborted[0]["fed"]) < int(aborted[0]["prompt"])
    assert _cached(replies[1]) >= int(aborted[0]["fed"]) and _cached(replies[0]) == 0


def test_loop_guard_stops_repeating_generation(native, tmp_path):
    """When greedy generation loops for >= 128 tokens, the loop guard stops
    early with finish_reason='length' and logs a loop line."""
    loop_model = _write_looping_model(tmp_path / "looping.gguf")
    proc, url = _start_server(native, loop_model)
    try:
        status, raw = _post(
            url,
            _request(
                messages=[{"role": "user", "content": "Repeat."}],
                max_tokens=512,
                temperature=0,
            ),
        )
        assert status == 200, raw
        reply = json.loads(raw)
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)
    lines = out.splitlines()
    assert any(line.startswith("loop ") for line in lines), (out, reply)
    assert reply["choices"][0]["finish_reason"] == "length"
    assert reply["usage"]["completion_tokens"] == 128


def test_server_reasoning_budget_closes_thinking_early(native, model):
    """--reasoning-budget N injects </think> after N thinking tokens so the
    model stops rambling and emits content within the same reply."""
    port = _free_port()
    proc = subprocess.Popen(
        [
            str(native["server"]),
            str(model),
            "--port",
            str(port),
            "--temp",
            "0",
            "--reasoning-budget",
            "4",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for line in proc.stdout:
            if READY_LINE in line:
                break
        assert proc.poll() is None, "server refused --reasoning-budget"
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        status, raw = _post(url, _request(max_tokens=20))
        assert status == 200, raw
        reply = json.loads(raw)
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)
    msg = reply["choices"][0]["message"]
    assert msg.get("reasoning_content"), msg
    assert msg.get("content"), msg
    assert any(
        line.startswith("reasoning_budget ") and "tokens=4" in line
        for line in out.splitlines()
    ), out


def test_server_reasoning_effort_cli_flag(native, model):
    """--reasoning-effort is accepted as a server default and serves cleanly."""
    port = _free_port()
    proc = subprocess.Popen(
        [
            str(native["server"]),
            str(model),
            "--port",
            str(port),
            "--temp",
            "0",
            "--reasoning-effort",
            "low",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for line in proc.stdout:
            if READY_LINE in line:
                break
        assert proc.poll() is None, "server refused --reasoning-effort"
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        status, raw = _post(url, _request())
        assert status == 200, raw
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_server_mask_tool_outputs_reduces_prompt_and_keeps_cache(native, model):
    """--mask-tool-outputs masks old large tool results once prompt reaches
    --mask-trigger-pct while pinning the watermark so turn 2 reuses KV cache."""
    port = _free_port()
    proc = subprocess.Popen(
        [
            str(native["server"]),
            str(model),
            "--port",
            str(port),
            "--ctx",
            "4096",
            "--temp",
            "0",
            "--mask-tool-outputs",
            "--mask-keep-recent",
            "1",
            "--mask-trigger-pct",
            "25",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for line in proc.stdout:
            if READY_LINE in line:
                break
        assert proc.poll() is None, "server refused --mask-tool-outputs"
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        big_1 = "X" * 1150
        big_2 = "Y" * 1150
        turn1_messages = [
            {"role": "user", "content": "inspect"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "id": "c1", "function": {"name": "read", "arguments": "{\"path\":\"a\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": big_1},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "id": "c2", "function": {"name": "read", "arguments": "{\"path\":\"b\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c2", "content": big_2},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "id": "c3", "function": {"name": "read", "arguments": "{\"path\":\"c\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c3", "content": "recent ok"},
        ]
        st1, raw1 = _post(url, _request(messages=turn1_messages, max_tokens=8))
        assert st1 == 200, raw1
        rep1 = json.loads(raw1)
        prompt1 = rep1["usage"]["prompt_tokens"]
        assert prompt1 < 1200, rep1

        turn2_messages = turn1_messages + [
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "id": "c4", "function": {"name": "read", "arguments": "{\"path\":\"d\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c4", "content": "next ok"},
        ]
        st2, raw2 = _post(url, _request(messages=turn2_messages, max_tokens=8))
        assert st2 == 200, raw2
        rep2 = json.loads(raw2)
        assert _cached(rep2) > 400, rep2
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)
    assert any(line.startswith("obs_mask ") for line in out.splitlines()), out


def test_server_tool_output_with_checkpoint_headings_does_not_nudge(native, model):
    """Reading source files containing '## Work State' and '## Next Move' in
    tool outputs must not be misclassified as a compaction user checkpoint or
    trigger spurious tool_nudge invalidations."""
    proc, url = _start_server(native, model, "--ctx", "4096", "--temp", "0")
    try:
        turn1 = [
            {"role": "user", "content": "read source code " + ("word " * 25)},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "id": "c1", "function": {"name": "read", "arguments": "{\"path\":\"chat_api.cpp\"}"}}
            ]},
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": (
                    "bool IsCheckpointMsg() { return MsgContains(m, \"## Work State\") "
                    "&& MsgContains(m, \"## Next Move\"); }\n" + ("code line\n" * 20)
                ),
            },
        ]
        st1, raw1 = _post(url, _request(messages=turn1, max_tokens=8))
        assert st1 == 200, raw1

        turn2 = turn1 + [
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "id": "c2", "function": {"name": "read", "arguments": "{\"path\":\"http.cpp\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c2", "content": "http ok"},
        ]
        st2, raw2 = _post(url, _request(messages=turn2, max_tokens=8))
        assert st2 == 200, raw2
        rep2 = json.loads(raw2)
        assert _cached(rep2) > 50, rep2
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)
    assert not any(line.startswith("tool_nudge ") for line in out.splitlines()), out


def test_server_tool_nudge_preserves_kv_cache_and_post_compaction_no_self_match(native, model):
    """A stage-1 tool_nudge must be re-applied deterministically on subsequent
    turns so KV cache stays warm, and a real user compaction checkpoint must
    not self-match the tail tool call."""
    proc, url = _start_server(native, model, "--ctx", "4096", "--temp", "0")
    try:
        turn1 = [
            {"role": "user", "content": "inspect project " + ("item " * 25)},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "id": "c1", "function": {"name": "read", "arguments": "{\"path\":\"a.cpp\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "content of a " * 20},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "id": "c2", "function": {"name": "read", "arguments": "{\"path\":\"a.cpp\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c2", "content": "content of a again"},
        ]
        st1, raw1 = _post(url, _request(messages=turn1, max_tokens=8))
        assert st1 == 200, raw1

        turn2 = turn1 + [
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "id": "c3", "function": {"name": "read", "arguments": "{\"path\":\"b.cpp\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c3", "content": "content of b"},
        ]
        st2, raw2 = _post(url, _request(messages=turn2, max_tokens=8))
        assert st2 == 200, raw2
        rep2 = json.loads(raw2)
        assert _cached(rep2) > 50, rep2

        turn3 = [
            {"role": "user", "content": "## Work State\nDone a.cpp\n\n## Next Move\nInspect new1.cpp"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "id": "c4", "function": {"name": "read", "arguments": "{\"path\":\"new1.cpp\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c4", "content": "new1 body"},
        ]
        st3, raw3 = _post(url, _request(messages=turn3, max_tokens=8))
        assert st3 == 200, raw3
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)
    nudge_lines = [line for line in out.splitlines() if line.startswith("tool_nudge ")]
    assert len(nudge_lines) == 1, (nudge_lines, out)
