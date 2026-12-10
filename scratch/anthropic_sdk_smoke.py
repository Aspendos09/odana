"""End-to-end check of odana_server's /v1/messages with Anthropic's own SDK
(ARCHITECTURE 4.7.1), the client library Claude Code's API contract follows.

Runs (Windows Python): a plain message, a streamed
message through the SDK's event accumulator, and a tool round trip
(tool_use -> tool_result -> final answer). Prints what each returned.

usage: python anthropic_sdk_smoke.py http://127.0.0.1:PORT
"""

import sys
import time

import anthropic

TOOLS = [
    {
        "name": "read_file",
        "description": "Returns the text of a file in the project.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "File path"}},
            "required": ["path"],
        },
    }
]
MAX_TOKENS = 2048


def main(base_url: str) -> None:
    client = anthropic.Anthropic(base_url=base_url, api_key="local")

    t = time.time()
    msg = client.messages.create(
        model="inkling",
        max_tokens=MAX_TOKENS,
        temperature=0,
        thinking={"type": "disabled"},
        messages=[{"role": "user", "content": "Write a one-line Python function that adds two numbers."}],
    )
    print(f"[plain] {time.time() - t:.1f}s stop={msg.stop_reason} usage={msg.usage}")
    print("  ", [b.type for b in msg.content], msg.content[-1].text[:200] if msg.content else "")

    t = time.time()
    with client.messages.stream(
        model="inkling",
        max_tokens=MAX_TOKENS,
        temperature=0,
        messages=[{"role": "user", "content": "In one sentence: what is a hash map?"}],
    ) as stream:
        text = "".join(stream.text_stream)
        final = stream.get_final_message()
    print(f"[stream] {time.time() - t:.1f}s stop={final.stop_reason} blocks={[b.type for b in final.content]}")
    print("   text:", text[:200])

    t = time.time()
    question = [{"role": "user", "content": "What is the version number in VERSION.txt? Use the read_file tool."}]
    first = client.messages.create(
        model="inkling", max_tokens=MAX_TOKENS, temperature=0, tools=TOOLS, messages=question
    )
    uses = [b for b in first.content if b.type == "tool_use"]
    print(f"[tool 1] {time.time() - t:.1f}s stop={first.stop_reason} tool_use={[(u.name, u.input) for u in uses]}")
    if not uses:
        return
    t = time.time()
    followup = question + [
        {"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in first.content]},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": uses[0].id, "content": "version 4.2.0"}],
        },
    ]
    with client.messages.stream(
        model="inkling", max_tokens=MAX_TOKENS, temperature=0, tools=TOOLS, messages=followup
    ) as stream:
        second = stream.get_final_message()
    texts = [b.text for b in second.content if b.type == "text"]
    print(f"[tool 2] {time.time() - t:.1f}s stop={second.stop_reason} usage={second.usage}")
    print("   text:", texts[0][:200] if texts else "")


if __name__ == "__main__":
    main(sys.argv[1])
