"""Where the server's time went in a multi-agent run, from an odana server log.

Two parts:
1. every "request" line's milliseconds summed by phase (decode step, sampling,
   prompt forward, restore / park / checkpoint copies, disk), and by how much of
   the prompt was new;
2. an upper estimate of what prompt lookup could give: the texts the agents
   really wrote (OpenCode's store), cut into pieces close to tokens, replayed
   with "the last NGRAM pieces occurred before: propose the DRAFT pieces that
   followed them". Pieces are not the model's tokens, so this is a guide only.

usage: agent_time_budget.py LOG [OPENCODE_DB]   (Windows or Linux Python)
"""

import json
import re
import sqlite3
import sys

NGRAM, DRAFT = 3, 8
PIECE = re.compile(r"\s?[A-Za-z]{1,7}|\d{1,3}|\s+|[^\w\s]{1,2}|\w")


def budget(path):
    """Sums the phases of all requests and prints them in seconds and percent."""
    total, n, new_tokens, gen = {}, 0, 0, 0
    sizes = {"<1K": [0, 0.0], "1-4K": [0, 0.0], "4-8K": [0, 0.0], ">8K": [0, 0.0]}
    disk = {"disk load": 0.0, "save": 0.0}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"(disk load|save) .*?\bms=([\d.]+)", line)
        if m:
            disk[m[1]] += float(m[2]) / 1000
        if not (line.startswith("request ") and "prompt=" in line):
            continue
        f = dict(p.split("=", 1) for p in line.split() if "=" in p)
        n += 1
        for key in ("total_ms", "prefill_ms", "forward_ms", "restore_ms", "park_ms", "ckpt_ms", "decode_ms", "step_ms", "sample_ms", "stream_ms"):
            total[key] = total.get(key, 0.0) + float(f.get(key) or 0) / 1000
        fresh = int(f["prompt"]) - int(f["cached"])
        new_tokens += fresh
        gen += int(f["gen"])
        box = sizes["<1K" if fresh < 1000 else "1-4K" if fresh < 4000 else "4-8K" if fresh < 8000 else ">8K"]
        box[0] += 1
        box[1] += float(f["prefill_ms"]) / 1000
    print(f"requests={n} new prompt tokens={new_tokens} generated={gen}")
    for key, value in total.items():
        print(f"  {key:11s} {value:8.1f} s  {value / total['total_ms']:6.1%}")
    print("  disk events:", {k: round(v, 1) for k, v in disk.items()}, "s")
    print("  prefill by new tokens:", {k: (c, round(s, 1)) for k, (c, s) in sizes.items()})
    print(f"  mean decode {gen / total['decode_ms']:.1f} t/s, sampling {1000 * total['sample_ms'] / gen:.2f} ms/token, "
          f"forward {new_tokens / total['forward_ms']:.0f} t/s")


def lookup(path):
    """Replays n-gram lookup over each session; prints tokens per model step."""
    db = sqlite3.connect(path)
    rows = db.execute(
        "select m.session_id, m.type, p.type, p.data from session_part p join session_message m on p.message_id=m.id order by m.session_id, m.seq, p.ordinal"
    ).fetchall()
    seen, session, pieces, steps = {}, None, 0, 0
    history = []
    for sid, role, kind, data in rows:
        if sid != session:
            session, seen, history = sid, {}, []
        d = json.loads(data)
        state = d.get("state") or {}
        wrote = d.get("text") or "" if kind in ("text", "reasoning") else json.dumps(state.get("input") or d.get("input") or {}, ensure_ascii=False)
        output = "" if kind in ("text", "reasoning") else json.dumps(state, ensure_ascii=False).replace("\\n", "\n")
        new = PIECE.findall(wrote)
        i = 0
        while role == "assistant" and i < len(new):
            at = seen.get(tuple(history[-NGRAM:]))
            hit = 0
            if at is not None:
                while hit < DRAFT and i + hit < len(new) and at + hit < len(history) and history[at + hit] == new[i + hit]:
                    hit += 1
            take = min(hit + 1, len(new) - i)
            for piece in new[i : i + take]:
                if len(history) >= NGRAM:
                    seen[tuple(history[-NGRAM:])] = len(history)
                history.append(piece)
            i += take
            pieces += take
            steps += 1
        for piece in PIECE.findall(output if role == "assistant" else wrote):
            if len(history) >= NGRAM:
                seen[tuple(history[-NGRAM:])] = len(history)
            history.append(piece)
    print(f"prompt lookup, n={NGRAM} draft={DRAFT}: {pieces} pieces in {steps} steps = {pieces / max(steps, 1):.2f} per step")


budget(sys.argv[1])
if len(sys.argv) > 2:
    lookup(sys.argv[2])
