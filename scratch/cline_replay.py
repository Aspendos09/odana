"""Replays a stored Cline session (messages.json) against an OpenAI-compatible
server up to message N and samples the model's next turn several times, to see
which tool arguments it writes (e.g. read_files start_line / end_line).

Usage (Windows Python, the server is on Windows):
  python -I cline_replay.py MESSAGES.json --upto 24 --trials 4 [--temp 0.5]
      [--min-p 0.05] [--shrink 4000] [--url http://127.0.0.1:8088/v1]
      [--model inkling-2-mini]
--upto N: send messages[0:N] (the model then writes message N).
--shrink C: tool results longer than C chars are cut to C chars (shallow
context, same conversation shape).
Tools: Cline 4.1.28 names (run_commands, read_files, search_codebase); the
schemas are approximations (Cline does not store them in the session file).
"""

import argparse
import json
import time
import urllib.error
import urllib.request

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_commands",
            "description": "Run shell commands in the workspace. Returns each command's output.",
            "parameters": {
                "type": "object",
                "properties": {"commands": {"type": "array", "items": {"type": "string"}}},
                "required": ["commands"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_files",
            "description": "Read files. Optional 1-based inclusive line range start_line..end_line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "files": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "start_line": {"type": "integer"},
                                "end_line": {"type": "integer"},
                            },
                            "required": ["path"],
                        },
                    }
                },
                "required": ["files"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_codebase",
            "description": "Search the codebase with regex queries; returns matching lines.",
            "parameters": {
                "type": "object",
                "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                "required": ["queries"],
            },
        },
    },
]


def to_openai(system_prompt, messages, shrink):
    """Cline's stored messages as an OpenAI chat message list."""
    out = [{"role": "system", "content": system_prompt}]
    for m in messages:
        parts = m["content"] if isinstance(m["content"], list) else [
            {"type": "text", "text": m["content"]}
        ]
        if m["role"] == "assistant":
            text = "".join(p.get("text", "") for p in parts if p["type"] == "text")
            calls = [
                {
                    "id": p["id"],
                    "type": "function",
                    "function": {"name": p["name"], "arguments": json.dumps(p["input"])},
                }
                for p in parts
                if p["type"] == "tool_use"
            ]
            msg = {"role": "assistant", "content": text}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            continue
        texts = [p["text"] for p in parts if p["type"] == "text"]
        if texts:
            out.append({"role": "user", "content": "\n".join(texts)})
        for p in parts:
            if p["type"] != "tool_result":
                continue
            content = json.dumps(p["content"], ensure_ascii=False)
            if shrink and len(content) > shrink:
                content = content[:shrink] + "…(cut)"
            out.append({"role": "tool", "tool_call_id": p["tool_use_id"], "content": content})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("messages")
    ap.add_argument("--upto", type=int, required=True)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--temp", type=float, default=None)
    ap.add_argument("--min-p", type=float, default=None)
    ap.add_argument("--shrink", type=int, default=0)
    ap.add_argument("--drop", default="", help="a:b drops messages[a:b]")
    ap.add_argument("--compaction", default="", help="Cline compaction.json")
    ap.add_argument("--url", default="http://127.0.0.1:8088/v1")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()

    data = json.load(open(args.messages, encoding="utf-8"))
    kept = data["messages"][: args.upto]
    if args.compaction:  # Cline's summary + the messages it kept, then newer
        comp = json.load(open(args.compaction, encoding="utf-8"))
        ids = [m.get("id") for m in data["messages"]]
        first_kept = ids.index(comp["messages"][1]["id"])
        kept = [comp["messages"][0]] + data["messages"][first_kept : args.upto]
    if args.drop:  # Cline-style truncation: drop messages[a:b]
        a, b = map(int, args.drop.split(":"))
        kept = kept[:a] + kept[b:]
    msgs = to_openai(data["system_prompt"], kept, args.shrink)
    if args.upto < len(data["messages"]):
        expected = data["messages"][args.upto]
        print("original:", json.dumps(
            [p.get("input") for p in expected["content"] if p["type"] == "tool_use"]))
    for trial in range(args.trials):
        body = {"model": args.model, "messages": msgs, "tools": TOOLS,
                "max_tokens": args.max_tokens, "seed": trial + 1}
        if args.temp is not None:
            body["temperature"] = args.temp
        if args.min_p is not None:
            body["min_p"] = args.min_p
        req = urllib.request.Request(
            args.url + "/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                reply = json.loads(r.read())
        except urllib.error.HTTPError as e:
            print(f"trial {trial + 1}: HTTP {e.code}: {e.read()[:500]!r}")
            return
        m = reply["choices"][0]["message"]
        calls = [(c["function"]["name"], c["function"]["arguments"])
                 for c in m.get("tool_calls") or []]
        u = reply.get("usage", {})
        print(f"trial {trial + 1}: {time.time() - t0:.1f}s prompt={u.get('prompt_tokens')} "
              f"cached={(u.get('prompt_tokens_details') or {}).get('cached_tokens')} "
              f"gen={u.get('completion_tokens')}")
        print("  think:", (m.get("reasoning_content") or "")[:300].replace("\n", " "))
        print("  text :", (m.get("content") or "")[:200].replace("\n", " "))
        for name, a in calls:
            print("  CALL :", name, a[:300])


if __name__ == "__main__":
    main()
