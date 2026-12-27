"""Neural debugger server: one engine session shared by the owner's browser and
an agent's scripts (ARCHITECTURE 19.3).

What it does: owns the only `odana_eval --session` process, runs one command at
a time on it, and publishes every command and its measurements to the page as
server-sent events. The user can take over at any moment: the agent's commands
then wait, also between the tokens of a run.

Inputs: HTTP on 127.0.0.1.
  GET  /             the page (index.html)
  GET  /api/state    everything the page needs to draw itself
  GET  /api/history  the last measured steps (for replay)
  GET  /events       the event stream: {"type": log | step | state | ab, ...}
  POST /api/<name>   a JSON object; the reply is a JSON object, or
                     {"error": text} with a 4xx status. Names: `COMMANDS`.
The header X-Ndbg-Role says who asks: "user" (the page) or "agent" (default).
It is a courtesy between cooperating programs, not a security boundary.

Outputs: nothing on disk, except a pruned GGUF the user confirmed.
Leaves to others: the measurements themselves (engine, 19.2), the file format
(tools/prune_gguf.py), drawing (index.html).

Usage:
  python -m tools.neural_debugger.server --demo
  python -m tools.neural_debugger.server --engine dist/odana_eval.exe \
      --model /mnt/c/.../model.gguf [--port 8765] [--out-dir DIR]

Extending: a new command is a method `do_<name>(role, request)` of Debugger and
its name in COMMANDS, then a method in client.py. Standard library only (numpy
comes with the session client); works on Python 3.9.
"""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time

from tools import prune_gguf
from tools.thinking_notes.session import Session, SessionError

DEFAULT_PORT = 8765
PAGE = Path(__file__).with_name("index.html")
LOG_LENGTH = 1000  # log lines kept in RAM
HISTORY_LENGTH = 256  # measured steps kept in RAM for replay
SUBSCRIBER_EVENTS = 1000  # events a slow page may lag behind before it is cut
HEARTBEAT_S = 15  # silence after which a comment line checks the connection
MAX_BODY = 16 << 20  # bytes of one request
KL_TOP = 256  # tokens of A's distribution that the A/B comparison keeps apart
ALL = -1  # pass / layer: every one
MAX_ALPHA = 8.0  # a larger gain is a typing mistake

COMMANDS = (
    "feed",
    "step",
    "run",
    "mark",
    "rewind",
    "rule",
    "clear_rules",
    "watch",
    "dump",
    "patch",
    "ab_compare",
    "saliency",
    "mask_lowest",
    "takeover",
    "note",
    "export_preview",
    "export_pruned",
    "confirm_export",
)


class RequestError(ValueError):
    """A request that cannot be carried out; the text goes to the client."""


class Gate:
    """The engine's lock. A waiting user goes before waiting agents; while
    `takeover` is on, agents wait."""

    def __init__(self):
        self._changed = threading.Condition()
        self._busy = False
        self._users = 0  # users waiting
        self.takeover = False

    @contextmanager
    def hold(self, role: str):
        with self._changed:
            if role == "user":
                self._users += 1
                self._changed.wait_for(lambda: not self._busy)
                self._users -= 1
            else:
                self._changed.wait_for(
                    lambda: not (self._busy or self.takeover or self._users)
                )
            self._busy = True
        try:
            yield
        finally:
            with self._changed:
                self._busy = False
                self._changed.notify_all()

    def set_takeover(self, on: bool) -> None:
        with self._changed:
            self.takeover = on
            self._changed.notify_all()


def _number(request: dict, key: str, default: float, low: float, high: float) -> float:
    """A finite number in [low, high]."""
    value = request.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RequestError(f"{key} must be a number")
    if not low <= value <= high:
        raise RequestError(f"{key} must be in {low} .. {high}")
    return value


def _integer(request: dict, key: str, default: int, low: int, high: int) -> int:
    value = _number(request, key, default, low, high)
    if value != int(value):
        raise RequestError(f"{key} must be an integer")
    return int(value)


def kl_lower_bound(p: list[float], q: list[float]) -> float:
    """KL(P||Q) in nats, with everything outside the listed tokens merged into
    one bucket. Merging can only lower a KL divergence, so this is a lower
    bound; it is close when the listed tokens hold most of P."""
    tiny = 1e-12
    pairs = [*zip(p, q), (max(0.0, 1 - sum(p)), max(0.0, 1 - sum(q)))]
    kl = sum(a * math.log(a / max(b, tiny)) for a, b in pairs if a > tiny)
    return max(0.0, kl)


def local_path(text: str, wsl: bool) -> str:
    r"""A path typed on the page, as this process can open it: under WSL,
    C:\x becomes /mnt/c/x."""
    drive = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if not wsl or not drive:
        return text
    return f"/mnt/{drive[1].lower()}/" + drive[2].replace("\\", "/")


def _in_wsl() -> bool:
    version = Path("/proc/version")
    return version.exists() and "microsoft" in version.read_text().lower()


class Debugger:
    """The state shared by all clients, and the commands. Methods do_* are
    called from request threads; the engine is only touched inside the gate."""

    def __init__(self, session, model: Path | None = None, out_dir: Path | None = None):
        """session: an open Session (or fake). model: the GGUF for exports.
        out_dir: the suggested export folder (default: "pruned" next to it)."""
        self.session = session
        self.model = model
        self.out_dir = out_dir or (model.parent / "pruned" if model else None)
        self.gate = Gate()
        self._lock = threading.Lock()  # guards everything below
        self._subscribers: list[queue.Queue] = []
        self._log: deque = deque(maxlen=LOG_LENGTH)
        self._history: deque = deque(maxlen=HISTORY_LENGTH)
        self._position = 0
        self._rules: list[dict] = []
        self._watches: list[dict] = []
        self._pending: dict[int, dict] = {}
        self._next_id = 1
        self._saliency: dict | None = None
        self.topology = self._read_topology()

    def _read_topology(self) -> dict | None:
        """The model's structure; None when the engine has no dbg_* commands."""
        try:
            return self.session._call("dbg_topology")
        except SessionError as error:
            if "unknown op" in str(error):
                return None
            raise

    # --- state and events ---

    def state(self) -> dict:
        with self._lock:
            return {
                **self._small_state(),
                "info": self.session.info,
                "debug": self.topology is not None,
                "topology": self.topology,
                "model": str(self.model) if self.model else None,
                "out_dir": str(self.out_dir) if self.out_dir else "",
                "watchers": len(self._subscribers),
                "saliency": self._saliency,
                "log": list(self._log),
            }

    def _small_state(self) -> dict:
        """The part of the state that commands change."""
        return {
            "position": self._position,
            "rules": list(self._rules),
            "watches": list(self._watches),
            "takeover": self.gate.takeover,
            "pending_exports": [
                {k: p[k] for k in ("id", "keep", "out", "report")}
                for p in self._pending.values()
            ],
        }

    def history(self) -> dict:
        with self._lock:
            return {"steps": list(self._history)}

    def subscribe(self) -> queue.Queue:
        subscriber: queue.Queue = queue.Queue(SUBSCRIBER_EVENTS)
        with self._lock:
            self._subscribers.append(subscriber)
        return subscriber

    def unsubscribe(self, subscriber: queue.Queue) -> None:
        with self._lock:
            if subscriber in self._subscribers:
                self._subscribers.remove(subscriber)

    def is_subscribed(self, subscriber: queue.Queue) -> bool:
        with self._lock:
            return subscriber in self._subscribers

    def _publish(self, kind: str, **fields) -> None:
        """Sends an event to every page. Call with the lock held. A page that
        lags too far behind is cut; it reconnects and reads the whole state."""
        event = {"type": kind, "time": time.time(), **fields}
        if kind == "log":
            self._log.append(event)
        if kind == "step":
            self._history.append(event)
        for subscriber in list(self._subscribers):
            try:
                subscriber.put_nowait(event)
            except queue.Full:
                self._subscribers.remove(subscriber)

    def _say(self, role: str, text: str) -> None:
        with self._lock:
            self._publish("log", role=role, text=text)

    def _changed(self) -> None:
        with self._lock:
            self._publish("state", **self._small_state())

    def _measured(self, reply: dict, ids: list[int], text: str) -> None:
        """Records a step: position, tokens and, with watches on, the engine's
        report. Call inside the gate."""
        with self._lock:
            watching = bool(self._watches)
        entries = self.session._call("dbg_report")["entries"] if watching else []
        top = self.session.topk_logits(10)
        with self._lock:
            self._position = reply["position"]
            self._publish(
                "step",
                position=reply["position"],
                ms=reply.get("ms"),
                ids=ids,
                text=text,
                entries=entries,
                top={"ids": top["ids"], "probs": top["probs"]},
                top_text=[self.session.decode([i]) for i in top["ids"]],
            )

    # --- running the model ---

    def do_feed(self, role: str, request: dict) -> dict:
        ids, text = request.get("ids"), request.get("text")
        if (ids is None) == (text is None):
            raise RequestError("feed needs either ids or text")
        if text is not None and not isinstance(text, str):
            raise RequestError("text must be a string")
        if ids is not None and not (
            isinstance(ids, list) and all(type(i) is int for i in ids)
        ):
            raise RequestError("ids must be a list of integers")
        with self.gate.hold(role):
            if ids is None:
                ids = self.session.tokenize(text)
            restart = request.get("restart") is True
            self._say(role, f"{len(ids)} kelime okundu" + " (yeni metin)" * restart)
            reply = self.session.feed(ids, restart=restart)
            self._measured(reply, ids, self.session.decode(ids))
        self._changed()
        return {"position": reply["position"], "ids": ids}

    def do_step(self, role: str, request: dict) -> dict:
        return self.do_run(role, {**request, "tokens": 1})

    def do_run(self, role: str, request: dict) -> dict:
        """Generates token by token; the gate opens between tokens."""
        tokens = _integer(request, "tokens", 1, 1, 1 << 20)
        temperature = _number(request, "temperature", 0, 0, 10)
        seed = _integer(request, "seed", 0, 0, 1 << 31)
        stop_ids = request.get("stop_ids", [self.session.info["eos"]])
        self._say(role, f"{tokens} kelime yazdırılıyor (sıcaklık {temperature:g})")
        ids, text, finish, reply = [], "", "max", {}
        for n in range(tokens):
            with self.gate.hold(role):
                # Each call starts its own sampler: another seed per token.
                reply = self.session.generate(
                    1, temperature=temperature, seed=seed + n, stop_ids=stop_ids
                )
                if reply["ids"]:
                    ids += reply["ids"]
                    text += reply["text"]
                    self._measured(reply, reply["ids"], reply["text"])
            if reply["finish"] != "max":
                finish = reply["finish"]
                break
        self._changed()
        position = reply["position"]
        return {"ids": ids, "text": text, "finish": finish, "position": position}

    def do_mark(self, role: str, request: dict) -> dict:
        within = _integer(request, "within", 256, 1, 1 << 20)
        with self.gate.hold(role):
            position = self.session.mark(within)
        self._say(role, f"işaret kondu: konum {position}, {within} token geçerli")
        return {"position": position}

    def do_rewind(self, role: str, request: dict) -> dict:
        with self.gate.hold(role):
            position = self.session.rewind()
            with self._lock:
                self._position = position
        self._say(role, f"konum {position}'e geri dönüldü")
        self._changed()
        return {"position": position}

    # --- rules and watches ---

    def _need_debug(self) -> dict:
        if self.topology is None:
            raise RequestError("this engine build has no dbg_* commands")
        return self.topology

    def _place(self, request: dict) -> dict:
        """The checked {pass, layer, sub} of a request."""
        topology = self._need_debug()
        layers = {row["layer"]: row for row in topology["layers"]}
        where = {
            "pass": _integer(request, "pass", ALL, ALL, topology["n_loops"] - 1),
            "layer": _integer(request, "layer", ALL, ALL, max(layers)),
            "sub": request.get("sub", "all"),
        }
        rows = layers.values() if where["layer"] == ALL else [layers[where["layer"]]]
        if where["sub"] != "all" and not any(where["sub"] in r["subs"] for r in rows):
            raise RequestError(f"no sub-block {where['sub']!r} there")
        return where

    def _apply_rules(self, rules: list[dict]) -> None:
        """Makes `rules` the engine's rules; the old ones stay when it refuses.
        Call inside the gate."""
        try:
            self._send_rules(rules)
        except SessionError:
            with self._lock:
                old = list(self._rules)
            self._send_rules(old)
            raise
        with self._lock:
            self._rules = rules

    def _send_rules(self, rules: list[dict]) -> None:
        self.session._call("dbg_clear", what="rules")
        for rule in rules:
            self.session._call("dbg_rule", **rule)

    def _put_rule(self, role: str, rule: dict, neutral: bool, text: str) -> dict:
        """Adds a rule in place of one of the same kind and place; a neutral
        rule (one that changes nothing) only removes it."""
        key = ("kind", "pass", "layer", "sub")
        with self.gate.hold(role):
            with self._lock:
                rules = [
                    r for r in self._rules if any(r.get(k) != rule.get(k) for k in key)
                ]
            self._apply_rules(rules if neutral else [*rules, rule])
        self._say(role, text)
        self._changed()
        return {}

    @staticmethod
    def _where_text(where: dict) -> str:
        text = "tüm katmanlar" if where["layer"] == ALL else f"katman {where['layer']}"
        if where["pass"] != ALL:
            text += f", tur {where['pass'] + 1}"  # counted from 1, as on the page
        return text if where["sub"] == "all" else f"{text}, {where['sub']}"

    def do_rule(self, role: str, request: dict) -> dict:
        where = self._place(request)
        alpha = _number(request, "alpha", 0, -MAX_ALPHA, MAX_ALPHA)
        rule = {"kind": "scale", **where, "alpha": alpha}
        text = f"{self._where_text(where)}: çıkışı × {alpha:g}"
        return self._put_rule(role, rule, alpha == 1, text)

    def do_patch(self, role: str, request: dict) -> dict:
        where = self._place(request)
        mix = _number(request, "mix", 1, 0, 1)
        slot = self._slot(request)
        rule = {"kind": "patch", **where, "slot": slot, "mix": mix}
        text = f"yama: {self._where_text(where)} ← {slot} (karışım {mix:g})"
        return self._put_rule(role, rule, mix == 0, text)

    @staticmethod
    def _slot(request: dict) -> str:
        slot = request.get("slot")
        if not isinstance(slot, str) or not re.fullmatch(r"[\w.-]{1,64}", slot):
            raise RequestError("slot must be a short name")
        return slot

    def do_dump(self, role: str, request: dict) -> dict:
        where, slot = self._place(request), self._slot(request)
        with self.gate.hold(role):
            self.session._call("dbg_dump", **where, slot=slot)
        self._say(role, f"kayıt: {self._where_text(where)} → {slot} (sonraki adım)")
        return {}

    def do_clear_rules(self, role: str, request: dict) -> dict:
        self._need_debug()
        with self.gate.hold(role):
            self._apply_rules([])
        self._say(role, "her şey normale döndü")
        self._changed()
        return {}

    def do_watch(self, role: str, request: dict) -> dict:
        """Watches one place (default: every layer's output) from now on;
        {"off": true} stops all watches."""
        self._need_debug()
        watches = []
        if request.get("off") is not True:
            options = {k: request.get(k) is True for k in ("logit_lens", "experts")}
            watches = [{**self._place(request), **options}]
        with self.gate.hold(role):
            self.session._call("dbg_clear", what="watches")
            for watch in watches:
                self.session._call("dbg_watch", **watch)
            with self._lock:
                self._watches = watches
        where = self._where_text(watches[0]) if watches else "kapalı"
        self._say(role, f"ölçüm: {where}")
        self._changed()
        return {}

    # --- A/B comparison ---

    def do_ab_compare(self, role: str, request: dict) -> dict:
        """From the current position: A = greedy without the rules, B = with
        them. KL and agreement are measured on A's tokens, so both sides see
        the same text; ids_b is what B writes when left alone. Position and
        rules are as before afterwards."""
        self._need_debug()
        tokens = _integer(request, "tokens", 16, 1, 4096)
        self._say(role, f"normal ve değişmiş model kıyaslanıyor: {tokens} kelime")
        with self.gate.hold(role):
            with self._lock:
                rules = list(self._rules)
            try:
                self._send_rules([])
                a = self._branch(tokens, None)
                self._send_rules(rules)
                forced = self._branch(tokens, a)
                free = self._branch(tokens, None)
            finally:
                self._send_rules(rules)
            words = {
                k: [self.session.decode([i]) for i in r["ids"]]
                for k, r in (("a", a), ("b", free))
            }
            text = {
                k: self.session.decode(r["ids"]) for k, r in (("a", a), ("b", free))
            }
        kl = [kl_lower_bound(p["probs"], q) for p, q in zip(a["top"], forced["probs"])]
        agree = sum(p["ids"][0] == i for p, i in zip(a["top"], forced["best"]))
        result = {
            "rules": rules,
            "kl": kl,
            "kl_mean": sum(kl) / tokens,
            "kl_max": max(kl),
            "top1_agreement": agree / tokens,
            "ids_a": a["ids"],
            "ids_b": free["ids"],
            "words_a": words["a"],
            "words_b": words["b"],
            "text_a": text["a"],
            "text_b": text["b"],
            "tok_s_a": tokens / a["seconds"],
            "tok_s_b": tokens / free["seconds"],
        }
        with self._lock:
            self._publish("ab", **result)
        summary = (
            f"KL ≥ {result['kl_mean']:.4g}, ilk sıra aynı %{100 * agree / tokens:.0f}"
        )
        self._say(role, f"kıyas sonucu: {summary}")
        return result

    def _branch(self, tokens: int, follow: dict | None) -> dict:
        """Feeds `tokens` tokens from here and comes back: greedy ones, or those
        of the run `follow`, then with the probabilities of its top tokens."""
        out = {"ids": [], "top": [], "probs": [], "best": [], "seconds": 0.0}
        self.session.mark(tokens)
        try:
            token = self.session.topk_logits(1)["ids"][0]
            for n in range(tokens):
                token = follow["ids"][n] if follow else token
                out["ids"].append(token)
                start = time.perf_counter()
                self.session.feed([token])
                out["seconds"] += time.perf_counter() - start
                top = self.session.topk_logits(1 if follow else KL_TOP)
                token = top["ids"][0]
                if follow:
                    ids = follow["top"][n]["ids"]
                    out["best"].append(token)
                    out["probs"].append(self.session.choice_probs(ids)["probs"])
                else:
                    out["top"].append(top)
        finally:
            self.session.rewind()
        out["seconds"] = max(out["seconds"], 1e-9)
        return out

    # --- experts and export ---

    def _read_saliency(self, refresh: bool) -> dict:
        """The expert scores so far. Kept until refreshed, so that an export
        removes exactly the experts a masked test ran without. Call inside the
        gate."""
        self._need_debug()
        with self._lock:
            known = self._saliency
            masked = any(r["kind"] == "mask_experts" for r in self._rules)
        if known is not None and not refresh:
            return known
        if masked:  # masked experts score nothing: they would never come back
            raise RequestError("remove the expert masks before reading new scores")
        saliency = self.session._call("dbg_saliency")
        with self._lock:
            self._saliency = saliency
        return saliency

    def do_saliency(self, role: str, request: dict) -> dict:
        with self.gate.hold(role):
            saliency = self._read_saliency(refresh=request.get("refresh") is True)
        self._say(role, "uzman puanları okundu")
        return saliency

    def do_mask_lowest(self, role: str, request: dict) -> dict:
        """Masks the experts that pruning to `keep` would remove."""
        with self.gate.hold(role):
            saliency = self._read_saliency(refresh=False)
            experts = saliency["expert_count"]
            keep = _integer(request, "keep", experts, 1, experts)
            masks = []
            for layer, row in enumerate(saliency["scores"]):
                if row is None or keep == experts:
                    continue
                kept = set(prune_gguf.select_experts(row, layer, experts, keep))
                off = [e for e in range(experts) if e not in kept]
                masks.append(
                    {"kind": "mask_experts", "pass": ALL, "layer": layer, "off": off}
                )
            with self._lock:
                others = [r for r in self._rules if r["kind"] != "mask_experts"]
            self._apply_rules([*others, *masks])
        self._say(role, f"maske: katman başına {keep}/{experts} uzman açık")
        self._changed()
        return {}

    def _plan(self, role: str, request: dict) -> prune_gguf.Plan:
        if self.model is None:
            raise RequestError("the server was started without --model")
        with self.gate.hold(role):
            saliency = self._read_saliency(refresh=False)
        keep = _integer(request, "keep", 0, 1, 1 << 16)
        return prune_gguf.make_plan(self.model, saliency, keep)

    def do_export_preview(self, role: str, request: dict) -> dict:
        return self._plan(role, request).report()

    def do_export_pruned(self, role: str, request: dict) -> dict:
        """Prepares an export and asks the user; writes nothing yet."""
        plan = self._plan(role, request)
        out = request.get("out")
        if out is not None and not (isinstance(out, str) and out.strip()):
            raise RequestError("out must be a path")
        path = Path(local_path(out.strip(), _in_wsl())) if out else self.out_dir
        if path.suffix != ".gguf":  # a folder
            path = path / f"{self.model.stem}-moe{plan.keep}.gguf"
        if path.exists():
            raise RequestError(f"{path} exists; choose another name")
        with self._lock:
            number, self._next_id = self._next_id, self._next_id + 1
            self._pending[number] = {
                "id": number,
                "keep": plan.keep,
                "out": str(path),
                "report": plan.report(),
                "plan": plan,
            }
        self._say(role, f"GGUF kaydı onay bekliyor: {path}")
        self._changed()
        return {"pending": True, "id": number, "out": str(path)}

    def do_confirm_export(self, role: str, request: dict) -> dict:
        if role != "user":
            raise RequestError("only the user confirms an export")
        with self._lock:
            pending = self._pending.pop(request.get("id"), None)
        if pending is None:
            raise RequestError("no such export")
        if request.get("yes") is True:
            self._say(role, f"GGUF yazılıyor: {pending['out']}")
            threading.Thread(target=self._export, args=(pending,)).start()
        else:
            self._say(role, f"GGUF kaydı reddedildi: {pending['out']}")
        self._changed()
        return {}

    def _export(self, pending: dict) -> None:
        try:
            prune_gguf.write_plan(pending["plan"], Path(pending["out"]))
        except (prune_gguf.PruneError, OSError) as error:
            self._say("server", f"GGUF yazılamadı: {error}")
        else:
            self._say("server", f"GGUF yazıldı: {pending['out']}")

    # --- talking to each other ---

    def do_takeover(self, role: str, request: dict) -> dict:
        if role != "user":
            raise RequestError("only the user takes over")
        on = request.get("on") is True
        self.gate.set_takeover(on)
        self._say(role, "ajan duraklatıldı" if on else "ajan devam ediyor")
        self._changed()
        return {"takeover": on}

    def do_note(self, role: str, request: dict) -> dict:
        text = request.get("text")
        if not isinstance(text, str) or not text.strip():
            raise RequestError("text must not be empty")
        self._say(role, text)
        return {}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: DebugServer

    def log_message(self, *_) -> None:
        """Requests are in the page's log already."""

    def _reply(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value: dict) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self._reply(status, body, "application/json; charset=utf-8")

    def _from_here(self) -> bool:
        """Whether the request names this server: another web page (or a name
        that resolves to 127.0.0.1) must not reach the engine."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (
            origin is None or origin in {"http://" + h for h in hosts}
        )

    def do_GET(self) -> None:
        debugger = self.server.debugger
        if not self._from_here():
            self._json(403, {"error": "not for this host"})
        elif self.path == "/":
            self._reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self._json(200, debugger.state())
        elif self.path == "/api/history":
            self._json(200, debugger.history())
        elif self.path == "/events":
            self._stream(debugger)
        else:
            self._json(404, {"error": "no such page"})

    def _stream(self, debugger: Debugger) -> None:
        """Sends events until the page leaves or lags too far behind."""
        self.close_connection = True
        subscriber = debugger.subscribe()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b": open\n\n")
            while debugger.is_subscribed(subscriber):
                try:
                    event = subscriber.get(timeout=HEARTBEAT_S)
                    text = "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
                except queue.Empty:
                    text = ": still here\n\n"
                self.wfile.write(text.encode("utf-8"))
        except OSError:
            pass  # the page was closed
        finally:
            debugger.unsubscribe(subscriber)

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY:
            self.close_connection = True
            self._json(400, {"error": "bad Content-Length"})
            return
        body = self.rfile.read(length)
        kind = (self.headers.get("Content-Type") or "").split(";")[0].strip()
        if not self._from_here() or kind != "application/json":
            self._json(403, {"error": "JSON requests from this host only"})
            return
        name = self.path[len("/api/") :] if self.path.startswith("/api/") else ""
        if name not in COMMANDS:
            self._json(404, {"error": f"no such command: {name}"})
            return
        role = "user" if self.headers.get("X-Ndbg-Role") == "user" else "agent"
        self._json(*self._run(name, role, body))

    def _run(self, name: str, role: str, body: bytes) -> tuple[int, dict]:
        """(status, reply) of one command."""
        try:
            request = json.loads(body)
            if not isinstance(request, dict):
                raise RequestError("the request must be a JSON object")
            return 200, getattr(self.server.debugger, "do_" + name)(role, request)
        except (SessionError, OSError) as error:
            return 409, {"error": str(error)}
        except ValueError as error:  # RequestError, PruneError, bad JSON
            return 400, {"error": str(error)}


class DebugServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, debugger: Debugger):
        super().__init__(address, _Handler)
        self.debugger = debugger


def make_server(debugger: Debugger, port: int = DEFAULT_PORT) -> DebugServer:
    """A server on 127.0.0.1 (port 0: any free one), not yet running."""
    return DebugServer(("127.0.0.1", port), debugger)


def _open_session(engine: Path, model: Path, flags: list[str]) -> Session:
    """Starts odana_eval; a Windows build started from WSL gets Windows paths."""

    def windows(path) -> str:
        command = ["wslpath", "-w", str(path)]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        return result.stdout.strip()

    convert = windows if engine.suffix == ".exe" and _in_wsl() else str
    command = [str(engine.resolve()), convert(model.resolve()), "--session", *flags]
    return Session(command, convert=convert)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--demo", action="store_true", help="made-up engine, no GPU")
    parser.add_argument("--engine", type=Path, help="odana_eval binary")
    parser.add_argument("--model", type=Path, help="GGUF file")
    parser.add_argument("--exact", action="store_true", help="FP32 path (no --fast)")
    parser.add_argument("--out-dir", type=Path, help="suggested export folder")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    if args.demo:
        from tools.neural_debugger.fake_session import FakeSession

        session = FakeSession(token_seconds=0.05)
    elif args.engine and args.model:
        flags = ["--vulkan"] + ([] if args.exact else ["--fast"])
        print("loading the model ...", flush=True)
        session = _open_session(args.engine, args.model, flags)
    else:
        parser.error("give --engine and --model, or --demo")
    server = make_server(Debugger(session, args.model, args.out_dir), args.port)
    print(f"listening on http://127.0.0.1:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        session.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
