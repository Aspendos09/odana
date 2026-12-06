"""Chat formatting for the local server (ARCHITECTURE 4.7): the C++ Qwen3.5
template must render exactly what the model's own Jinja template renders.

What it checks: odana_chat_render(request JSON) from libodana.so against the
GGUF's chat template (tests/golden/qwen35_chat_template.jinja, copied from
Qwen3.5-9B-Q4_K_M.gguf; Apache-2.0) rendered by jinja2 with the settings
Hugging Face transformers uses (trim_blocks, lstrip_blocks, loopcontrols,
tojson = json.dumps(ensure_ascii=False), raise_exception). OpenAI requests
carry tool-call arguments as JSON text; the server parses them to objects
before rendering, as llama-server does, so the reference gets objects.

What it leaves to others: tokenization of the rendered text (test_inference),
HTTP and sampling (later server tests).

Extending: another architecture's template is another golden template file
and another parametrize entry with its own cases.
"""

import ctypes
import json
from pathlib import Path

import jinja2
import jinja2.ext
import jinja2.sandbox
import pytest

TEMPLATE = Path(__file__).parent / "golden/qwen35_chat_template.jinja"
INKLING_TEMPLATE = Path(__file__).parent / "golden/inkling2_chat_template.jinja"
# Output buffer for one rendered prompt (bytes); the cases are a few KB.
RENDER_CAPACITY = 1 << 20

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Bir şehrin hava durumunu verir.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "Şehir adı"},
                "days": {"type": "integer", "minimum": 1, "maximum": 7},
            },
            "required": ["city"],
        },
    },
}
EDIT_TOOL = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": 'Replaces text in a file.\nUse "exact" text.',
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old": {"type": "string"},
                "new": {"type": "string"},
                "options": {"type": "object"},
            },
        },
    },
}


def tool_call(name: str, arguments: dict, call_id: str = "call_1") -> dict:
    """An OpenAI assistant tool call; arguments as JSON text, as clients send."""
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


CASES = {
    "plain": {"messages": [{"role": "system", "content": "Kısa cevap ver."},
                           {"role": "user", "content": "Merhaba, nasılsın?"}]},
    "thinking": {"messages": [{"role": "user", "content": "2+2?"}], "enable_thinking": True},
    "no_generation_prompt": {"messages": [{"role": "user", "content": "hi"}],
                             "add_generation_prompt": False},
    "tools": {
        "messages": [{"role": "system", "content": "  You are a coding agent.  "},
                     {"role": "user", "content": "İstanbul'da hava?"}],
        "tools": [WEATHER_TOOL, EDIT_TOOL],
    },
    "tools_no_system": {"messages": [{"role": "user", "content": "x"}], "tools": [WEATHER_TOOL]},
    "tool_loop": {
        "messages": [
            {"role": "system", "content": "Agent."},
            {"role": "user", "content": "Fix the bug and check the weather."},
            {"role": "assistant", "content": "I will look.",
             "tool_calls": [tool_call("edit_file", {"path": "a.py", "old": "x = 1\n", "new": "x = 2\n",
                                                    "options": {"dry": False, "n": 2.5, "tags": ["a", "b"]}}),
                            tool_call("get_weather", {"city": "İzmir", "days": 3}, "call_2")]},
            {"role": "tool", "tool_call_id": "call_1", "content": "ok: 1 replacement"},
            {"role": "tool", "tool_call_id": "call_2", "content": "{\"temp\": 21}"},
            {"role": "assistant", "content": "Done. It is 21°C."},
            {"role": "user", "content": "Thanks! Now run tests."},
            {"role": "assistant", "content": "", "tool_calls": [tool_call("get_weather", {"city": "Ankara"})]},
            {"role": "tool", "tool_call_id": "call_1", "content": "rainy"},
        ],
        "tools": [WEATHER_TOOL, EDIT_TOOL],
    },
    "reasoning_history": {
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "<think>\nold thoughts\n</think>\n\nold answer"},
            {"role": "user", "content": "second"},
            {"role": "assistant", "content": "new answer", "reasoning_content": " new thoughts "},
            {"role": "tool", "content": "<tool_response>x</tool_response>"},
        ],
    },
    "content_parts": {
        "messages": [{"role": "system", "content": [{"type": "text", "text": "Sys "}, {"type": "text", "text": "part"}]},
                     {"role": "user", "content": [{"type": "text", "text": "Çok parçalı "},
                                                  {"type": "text", "text": "içerik"}]}],
    },
    "escapes": {
        "messages": [{"role": "user", "content": "tab\tquote\" backslash\\ ctrl\u0001 emoji 🙂"}],
        "tools": [{"type": "function", "function": {"name": "t", "description": "a/b \"q\" \\ \u0007 é",
                                                    "parameters": {"type": "object", "properties": {}}}}],
    },
}

ERROR_CASES = {
    "no_user_query": {"messages": [{"role": "system", "content": "s"}]},
    "system_not_first": {"messages": [{"role": "user", "content": "u"}, {"role": "system", "content": "s"}]},
}


class _GenerationExtension(jinja2.ext.Extension):
    """Minimal {% generation %}...{% endgeneration %} tag from transformers."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


def reference_render(request: dict, template: Path = TEMPLATE) -> str:
    """The template rendered as Hugging Face transformers renders it."""

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
                          sort_keys=sort_keys)

    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True,
        extensions=[jinja2.ext.loopcontrols, _GenerationExtension])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    messages = json.loads(json.dumps(request["messages"]))
    for message in messages:  # the server parses argument text before rendering
        for call in message.get("tool_calls") or []:
            arguments = call["function"]["arguments"]
            if isinstance(arguments, str):
                call["function"]["arguments"] = json.loads(arguments)
    variables = {"messages": messages,
                 "add_generation_prompt": request.get("add_generation_prompt", True)}
    if "tools" in request:
        variables["tools"] = request["tools"]
    if "enable_thinking" in request:
        variables["enable_thinking"] = request["enable_thinking"]
    if "reasoning_effort" in request:
        variables["reasoning_effort"] = request["reasoning_effort"]
    return env.from_string(template.read_text(encoding="utf-8")).render(**variables)


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    """libodana.so with the chat functions' argument types set."""
    from tools import build

    try:
        paths = build.build_native(tmp_path_factory.mktemp("native_chat"))
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")
    library = ctypes.CDLL(str(paths["lib"]))
    for fn in (library.odana_chat_render, library.odana_chat_render_inkling2):
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_double]
        fn.restype = ctypes.c_double
    library.odana_chat_error.argtypes = [ctypes.c_char_p, ctypes.c_double]
    library.odana_chat_error.restype = ctypes.c_double
    return library


def render(lib, request: dict, fn=None) -> tuple[str | None, str]:
    """(rendered prompt or None on error, error text) from the C++ template."""
    out = ctypes.create_string_buffer(RENDER_CAPACITY)
    target = fn or lib.odana_chat_render
    size = target(json.dumps(request).encode(), out, RENDER_CAPACITY)
    if size < 0:
        err = ctypes.create_string_buffer(4096)
        n = int(lib.odana_chat_error(err, 4096))
        return None, err.raw[:n].decode()
    assert size <= RENDER_CAPACITY
    return out.raw[: int(size)].decode("utf-8"), ""


@pytest.mark.parametrize("name", list(CASES))
def test_qwen35_template_matches_jinja(lib, name):
    """Byte-identical prompt to the model's own template for each case."""
    got, error = render(lib, CASES[name])
    assert error == ""
    assert got == reference_render(CASES[name])


@pytest.mark.parametrize("name", list(ERROR_CASES))
def test_qwen35_template_rejects_what_jinja_rejects(lib, name):
    """Requests the template raises on are errors, with the template's message."""
    with pytest.raises(jinja2.exceptions.TemplateError) as expected:
        reference_render(ERROR_CASES[name])
    got, error = render(lib, ERROR_CASES[name])
    assert got is None
    assert error == str(expected.value)


def test_malformed_request_is_an_error(lib):
    """Bad JSON or a missing messages array is reported, not rendered."""
    out = ctypes.create_string_buffer(64)
    assert lib.odana_chat_render(b"{\"messages\": [", out, 64) < 0
    assert lib.odana_chat_render(b"{}", out, 64) < 0


INKLING_CASES = {
    "plain": CASES["plain"],
    "effort_none": {**CASES["plain"], "reasoning_effort": "none"},
    "effort_medium": {**CASES["plain"], "reasoning_effort": "medium"},
    "effort_numeric": {**CASES["plain"], "reasoning_effort": 0.4},
    "tools": CASES["tools"],
    "tools_no_system": CASES["tools_no_system"],
    "tool_loop": CASES["tool_loop"],
    "reasoning_history": {
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "old answer", "reasoning_content": "old thoughts"},
            {"role": "user", "content": "second"},
        ],
    },
    "content_parts": CASES["content_parts"],
    "escapes": CASES["escapes"],
}

INKLING_ERROR_CASES = {
    "unknown_effort": {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "ultra"},
    "bad_effort_range": {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": 1.0},
    "unknown_role": {"messages": [{"role": "developer", "content": "hi"}]},
}


@pytest.mark.parametrize("name", list(INKLING_CASES))
def test_inkling2_template_matches_jinja(lib, name):
    got, error = render(lib, INKLING_CASES[name], fn=lib.odana_chat_render_inkling2)
    assert error == ""
    assert got == reference_render(INKLING_CASES[name], template=INKLING_TEMPLATE)


@pytest.mark.parametrize("name", list(INKLING_ERROR_CASES))
def test_inkling2_template_rejects_what_jinja_rejects(lib, name):
    with pytest.raises(jinja2.exceptions.TemplateError) as expected:
        reference_render(INKLING_ERROR_CASES[name], template=INKLING_TEMPLATE)
    got, error = render(lib, INKLING_ERROR_CASES[name], fn=lib.odana_chat_render_inkling2)
    assert got is None
    assert error == str(expected.value)
