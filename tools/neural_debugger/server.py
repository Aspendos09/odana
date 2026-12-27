"""Neural debugger server: one engine session shared by the owner's browser and
an agent's scripts (ARCHITECTURE 19.3).

What it does: owns the only `odana_eval --session` process, runs one command at
a time on it, and publishes every command and its measurements to the page as
server-sent events. The user can take over at any moment: the agent's commands
then wait, also between the tokens of a run. If the user edits context (restart,
rewind, restore) during takeover, an interrupted agent run stops cleanly with
`finish: "interrupted"` instead of corrupting the new sequence.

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
LOG_LENGTH = 1000
HISTORY_LENGTH = 256
SUBSCRIBER_EVENTS = 1000
HEARTBEAT_S = 15
MAX_BODY = 16 << 20
KL_TOP = 256
ALL = -1
MAX_ALPHA = 8.0
MAX_PER_TOKEN_FEED = 64

COMMANDS = (
    "feed",
    "step",
    "run",
    "mark",
    "rewind",
    "save",
    "restore",
    "forget",
    "contrast",
    "token_stats",
    "rule",
    "clear_rules",
    "watch",
    "dump",
    "patch",
    "ab_compare",
    "saliency",
    "mask_experts",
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
        self._users = 0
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
    value = request.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RequestError(f"{key} must be a number")
    if not math.isfinite(value) or not low <= value <= high:
        raise RequestError(f"{key} must be in {low} .. {high}")
    return value


def _integer(request: dict, key: str, default: int, low: int, high: int) -> int:
    value = _number(request, key, default, low, high)
    if value != int(value):
        raise RequestError(f"{key} must be an integer")
    return int(value)


def _int_list(value, key: str) -> list[int]:
    if not isinstance(value, list) or not all(type(i) is int for i in value):
        raise RequestError(f"{key} must be a list of integers")
    return list(value)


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
        self.session = session
        self.model = model
        self.out_dir = out_dir or (model.parent / "pruned" if model else None)
        self.gate = Gate()
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue] = []
        self._log: deque = deque(maxlen=LOG_LENGTH)
        self._history: deque = deque(maxlen=HISTORY_LENGTH)
        self._position = 0
        self._context_rev = 0
        self._rules: list[dict] = []
        self._watches: list[dict] = []
        self._slots: list[str] = []
        self._snapshots: list[str] = []
        self._contrast: dict = {"mode": "off", "omega": 0.0, "sure": 1.0}
        self._pending: dict[int, dict] = {}
        self._active_exports: set[str] = set()
        self._next_id = 1
        self._saliency: dict | None = None
        self.topology = self._read_topology()

    def _read_topology(self) -> dict | None:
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
        return {
            "position": self._position,
            "rules": list(self._rules),
            "watches": list(self._watches),
            "slots": list(self._slots),
            "snapshots": list(self._snapshots),
            "contrast": dict(self._contrast),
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

    def close_streams(self) -> None:
        with self._lock:
            self._subscribers.clear()

    def is_subscribed(self, subscriber: queue.Queue) -> bool:
        with self._lock:
            return subscriber in self._subscribers

    def _publish(self, kind: str, **fields) -> None:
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

    def _measured(self, reply: dict, ids: list[int], text: str, source: str) -> None:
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
                source=source,
                entries=entries,
                top={"ids": top["ids"], "probs": top["probs"]},
                top_text=[self.session.decode([i]) for i in top["ids"]],
            )

    def _bump_rev(self) -> None:
        with self._lock:
            self._context_rev += 1

    # --- running the model ---

    def _resolve_ids(self, request: dict) -> list[int]:
        ids, text = request.get("ids"), request.get("text")
        if (ids is None) == (text is None):
            raise RequestError("need either ids or text")
        if text is not None:
            if not isinstance(text, str) or not text:
                raise RequestError("text must be a non-empty string")
            resolved = self.session.tokenize(text)
            if not resolved:
                raise RequestError("text produced no tokens")
            return resolved
        resolved = _int_list(ids, "ids")
        if not resolved:
            raise RequestError("ids must not be empty")
        return resolved

    def do_feed(self, role: str, request: dict) -> dict:
        ids_in, text_in = request.get("ids"), request.get("text")
        if (ids_in is None) == (text_in is None):
            raise RequestError("feed needs either ids or text")
        if text_in is not None and (not isinstance(text_in, str) or not text_in):
            raise RequestError("text must be a non-empty string")
        if ids_in is not None:
            ids_in = _int_list(ids_in, "ids")
            if not ids_in:
                raise RequestError("ids must not be empty")
        per_token = request.get("per_token") is True
        restart = request.get("restart") is True
        with self.gate.hold(role):
            ids = self.session.tokenize(text_in) if ids_in is None else ids_in
            if not ids:
                raise RequestError("text produced no tokens")
            if restart:
                self._bump_rev()
            if per_token and len(ids) <= MAX_PER_TOKEN_FEED:
                self._say(
                    role,
                    f"{len(ids)} token okunuyor (token-token)"
                    + (" (yeni metin)" if restart else ""),
                )
                reply = {}
                for idx, tok in enumerate(ids):
                    reply = self.session.feed([tok], restart=(restart and idx == 0))
                    self._measured(
                        reply, [tok], self.session.decode([tok]), source="prompt"
                    )
            else:
                self._say(
                    role,
                    f"{len(ids)} token okundu" + (" (yeni metin)" if restart else ""),
                )
                reply = self.session.feed(ids, restart=restart)
                self._measured(reply, ids, self.session.decode(ids), source="prompt")
        self._changed()
        return {"position": reply["position"], "ids": ids}

    def do_step(self, role: str, request: dict) -> dict:
        return self.do_run(role, {**request, "tokens": 1})

    def do_run(self, role: str, request: dict) -> dict:
        """Generates token by token; the gate opens between tokens. Stops with
        finish='interrupted' if another action resets/rewinds the context."""
        tokens = _integer(request, "tokens", 1, 1, 1 << 20)
        temperature = _number(request, "temperature", 0, 0, 10)
        seed = _integer(request, "seed", 0, 0, 1 << 31)
        top_k = _integer(request, "top_k", 0, 0, 1 << 20)
        top_p = _number(request, "top_p", 1.0, 0.0, 1.0)
        min_p = _number(request, "min_p", 0.0, 0.0, 1.0)
        raw_stops = request.get("stop_ids")
        stop_ids = (
            [self.session.info["eos"]]
            if raw_stops is None
            else _int_list(raw_stops, "stop_ids")
        )
        self._say(role, f"{tokens} token üretiliyor (T={temperature:g}, seed={seed})")
        with self._lock:
            start_rev = self._context_rev
            position = self._position
        ids, text, finish, reply = [], "", "max", {"position": position}
        interrupted = False
        for n in range(tokens):
            with self.gate.hold(role):
                with self._lock:
                    if self._context_rev != start_rev:
                        finish = "interrupted"
                        position = self._position
                        interrupted = True
                        break
                reply = (
                    self.session.generate(
                        1,
                        temperature=temperature,
                        seed=seed + n,
                        stop_ids=stop_ids,
                        top_k=top_k,
                        top_p=top_p,
                        min_p=min_p,
                    )
                    if (top_k or top_p != 1.0 or min_p != 0.0)
                    else self.session.generate(
                        1,
                        temperature=temperature,
                        seed=seed + n,
                        stop_ids=stop_ids,
                    )
                )
                position = reply["position"]
                if reply["ids"]:
                    ids += reply["ids"]
                    text += reply["text"]
                    self._measured(
                        reply, reply["ids"], reply["text"], source="generated"
                    )
            if reply["finish"] != "max":
                finish = reply["finish"]
                break
        if interrupted:
            self._say(role, "üretim kesildi (bağlam değişti)")
        self._changed()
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
                self._context_rev += 1
        self._say(role, f"konum {position}'e geri dönüldü")
        self._changed()
        return {"position": position}

    # --- snapshots, LoopCD & token stats ---

    @staticmethod
    def _slot(request: dict) -> str:
        slot = request.get("slot")
        if not isinstance(slot, str) or not re.fullmatch(r"[\w.-]{1,64}", slot):
            raise RequestError("slot must be a short name")
        return slot

    def do_save(self, role: str, request: dict) -> dict:
        slot = self._slot(request)
        with self.gate.hold(role):
            position = self.session.save(slot)
            with self._lock:
                if slot not in self._snapshots:
                    self._snapshots.append(slot)
        self._say(role, f"anlık görüntü kaydedildi: {slot} (konum {position})")
        self._changed()
        return {"slot": slot, "position": position}

    def do_restore(self, role: str, request: dict) -> dict:
        slot = self._slot(request)
        with self.gate.hold(role):
            position = self.session.restore(slot)
            with self._lock:
                self._position = position
                self._context_rev += 1
        self._say(role, f"anlık görüntü geri yüklendi: {slot} (konum {position})")
        self._changed()
        return {"slot": slot, "position": position}

    def do_forget(self, role: str, request: dict) -> dict:
        slot = self._slot(request)
        with self.gate.hold(role):
            self.session.forget(slot)
            with self._lock:
                if slot in self._snapshots:
                    self._snapshots.remove(slot)
        self._say(role, f"anlık görüntü silindi: {slot}")
        self._changed()
        return {"slot": slot}

    def do_contrast(self, role: str, request: dict) -> dict:
        mode = request.get("mode", "off")
        if mode not in ("off", "hidden", "logits", "aitken"):
            raise RequestError("mode must be off, hidden, logits or aitken")
        omega = _number(request, "omega", 0.0, 0.0, 8.0)
        sure = _number(request, "sure", 1.0, 0.0, 1.0)
        with self.gate.hold(role):
            self.session.contrast(mode, omega=omega, sure=sure)
            with self._lock:
                self._contrast = {"mode": mode, "omega": omega, "sure": sure}
        self._say(role, f"LoopCD: {mode} (ω={omega:g}, sure={sure:g})")
        self._changed()
        return dict(self._contrast)

    def do_token_stats(self, role: str, request: dict) -> dict:
        restart = request.get("restart") is True
        score_from = _integer(request, "score_from", 0, 0, 1 << 20)
        with self.gate.hold(role):
            ids = self._resolve_ids(request)
            if restart:
                self._bump_rev()
            stats = self.session.token_stats(
                ids, restart=restart, score_from=score_from
            )
            tokens_text = [self.session.decode([i]) for i in ids]
            with self._lock:
                self._position = stats["position"]
        self._say(role, f"token_stats: {len(ids)} token ölçüldü")
        self._changed()
        return {**stats, "ids": ids, "tokens": tokens_text}

    # --- rules and watches ---

    def _need_debug(self) -> dict:
        if self.topology is None:
            raise RequestError("this engine build has no dbg_* commands")
        return self.topology

    def _place(self, request: dict) -> dict:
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
        try:
            self._send_rules(rules)
        except SessionError:
            with self._lock:
                old = list(self._rules)
            try:
                self._send_rules(old)
            except SessionError:
                pass  # preserve original failure when session is broken
            raise
        with self._lock:
            self._rules = rules

    def _send_rules(self, rules: list[dict]) -> None:
        self.session._call("dbg_clear", what="rules")
        for rule in rules:
            self.session._call("dbg_rule", **rule)

    def _send_watches(self, watches: list[dict]) -> None:
        self.session._call("dbg_clear", what="watches")
        for watch in watches:
            self.session._call("dbg_watch", **watch)

    def _put_rule(self, role: str, rule: dict, neutral: bool, text: str) -> dict:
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
        text = "tüm katmanlar" if where["layer"] == ALL else f"L{where['layer']}"
        if where["pass"] != ALL:
            text += f" P{where['pass'] + 1}"
        return text if where["sub"] == "all" else f"{text} {where['sub']}"

    def do_rule(self, role: str, request: dict) -> dict:
        where = self._place(request)
        alpha = _number(request, "alpha", 0, -MAX_ALPHA, MAX_ALPHA)
        rule = {"kind": "scale", **where, "alpha": alpha}
        text = f"kural {self._where_text(where)}: ×{alpha:g}"
        return self._put_rule(role, rule, alpha == 1, text)

    def do_patch(self, role: str, request: dict) -> dict:
        where = self._place(request)
        mix = _number(request, "mix", 1, 0, 1)
        slot = self._slot(request)
        rule = {"kind": "patch", **where, "slot": slot, "mix": mix}
        text = f"yama {self._where_text(where)} ← {slot} (mix={mix:g})"
        return self._put_rule(role, rule, mix == 0, text)

    def do_dump(self, role: str, request: dict) -> dict:
        where, slot = self._place(request), self._slot(request)
        with self.gate.hold(role):
            self.session._call("dbg_dump", **where, slot=slot)
            with self._lock:
                if slot not in self._slots:
                    self._slots.append(slot)
        self._say(role, f"dump: {self._where_text(where)} → {slot} (sonraki adım)")
        self._changed()
        return {"slot": slot}

    def do_clear_rules(self, role: str, request: dict) -> dict:
        self._need_debug()
        with self.gate.hold(role):
            self._apply_rules([])
        self._say(role, "tüm kurallar temizlendi")
        self._changed()
        return {}

    def do_watch(self, role: str, request: dict) -> dict:
        """Watches places from now on. replace=True (default) replaces earlier
        watches; replace=False appends. {"off": true} stops all watches."""
        self._need_debug()
        off = request.get("off") is True
        replace = request.get("replace", True) is not False
        with self.gate.hold(role):
            if off:
                watches: list[dict] = []
            else:
                options = {k: request.get(k) is True for k in ("logit_lens", "experts")}
                entry = {**self._place(request), **options}
                with self._lock:
                    watches = [entry] if replace else [*self._watches, entry]
            self._send_watches(watches)
            with self._lock:
                self._watches = watches
        where = (
            "kapalı"
            if not watches
            else ", ".join(self._where_text(w) for w in watches)
        )
        self._say(role, f"izleme: {where}")
        self._changed()
        return {"watches": watches}

    # --- A/B comparison (anchor-aligned, watches disabled during timing) ---

    def do_ab_compare(self, role: str, request: dict) -> dict:
        """From the current position: reads one anchor token, runs A (no rules,
        greedy), B_forced (rules active, teacher-forced on A's tokens), and
        B_free (rules active, greedy). Active watches are disabled during
        branching so timings stay clean."""
        self._need_debug()
        tokens = _integer(request, "tokens", 16, 1, 4096)
        stop_ids = [self.session.info["eos"]]
        self._say(role, f"A/B kıyası: {tokens} token")
        with self.gate.hold(role):
            with self._lock:
                if self._position == 0:
                    raise RequestError("feed text before A/B compare")
                rules = list(self._rules)
                watches = list(self._watches)
            try:
                if watches:
                    self._send_watches([])
                self._send_rules([])
                anchor = self.session.topk_logits(1)["ids"][0]
                anchor_text = self.session.decode([anchor])
                a = self._branch(tokens, anchor, None, stop_ids)
                self._send_rules(rules)
                forced = self._branch(len(a["ids"]), anchor, a, stop_ids)
                free = self._branch(tokens, anchor, None, stop_ids)
            finally:
                try:
                    self._send_rules(rules)
                    if watches:
                        self._send_watches(watches)
                except SessionError:
                    pass
            words = {
                k: [self.session.decode([i]) for i in r["ids"]]
                for k, r in (("a", a), ("b", free))
            }
            text = {
                k: self.session.decode(r["ids"]) for k, r in (("a", a), ("b", free))
            }
        n_cmp = len(a["ids"])
        kl = [kl_lower_bound(p["probs"], q) for p, q in zip(a["top"], forced["probs"])]
        agree = sum(p["ids"][0] == i for p, i in zip(a["top"], forced["best"]))
        result = {
            "anchor_id": anchor,
            "anchor_text": anchor_text,
            "rules": rules,
            "kl": kl,
            "kl_mean": sum(kl) / n_cmp if n_cmp else 0.0,
            "kl_max": max(kl) if kl else 0.0,
            "top1_agreement": agree / n_cmp if n_cmp else 1.0,
            "ids_a": a["ids"],
            "ids_b": free["ids"],
            "words_a": words["a"],
            "words_b": words["b"],
            "text_a": text["a"],
            "text_b": text["b"],
            "tok_s_a": n_cmp / a["seconds"],
            "tok_s_b": len(free["ids"]) / free["seconds"],
        }
        with self._lock:
            self._publish("ab", **result)
        self._say(
            role,
            f"A/B sonucu: KL ≥ {result['kl_mean']:.4g} (max {result['kl_max']:.4g}), "
            f"top-1 %{100 * result['top1_agreement']:.0f}",
        )
        return result

    def _branch(
        self, tokens: int, anchor: int, follow: dict | None, stop_ids: list[int]
    ) -> dict:
        """Runs from the current position starting by feeding `anchor`.
        At step n: feeds `prev` (anchor on n=0, previous token after), reads
        the distribution under the active rules, and compares/selects ids[n].
        Stops cleanly after recording a stop token so EOS is never fed."""
        out = {"ids": [], "top": [], "probs": [], "best": [], "seconds": 0.0}
        if tokens <= 0:
            out["seconds"] = 1e-9
            return out
        self.session.mark(tokens)
        try:
            prev = anchor
            for n in range(tokens):
                start = time.perf_counter()
                self.session.feed([prev])
                out["seconds"] += time.perf_counter() - start
                top = self.session.topk_logits(1 if follow else KL_TOP)
                chosen = top["ids"][0]
                if follow:
                    ids = follow["top"][n]["ids"]
                    out["best"].append(chosen)
                    out["probs"].append(self.session.choice_probs(ids)["probs"])
                    prev = follow["ids"][n]
                else:
                    out["ids"].append(chosen)
                    out["top"].append(top)
                    prev = chosen
                if not follow and chosen in stop_ids:
                    break
        finally:
            self.session.rewind()
        out["seconds"] = max(out["seconds"], 1e-9)
        return out

    # --- experts and export ---

    def _read_saliency(self, refresh: bool) -> dict:
        self._need_debug()
        with self._lock:
            known = self._saliency
            masked = any(r["kind"] == "mask_experts" for r in self._rules)
        if known is not None and not refresh:
            return known
        if masked:
            raise RequestError("remove the expert masks before reading new scores")
        saliency = self.session._call("dbg_saliency")
        with self._lock:
            self._saliency = saliency
        return saliency

    def do_saliency(self, role: str, request: dict) -> dict:
        if request.get("reset") is True:
            self._need_debug()
            with self.gate.hold(role):
                self.session._call("dbg_clear", what="saliency")
                with self._lock:
                    self._saliency = None
            self._say(role, "uzman saliency sayaçları sıfırlandı")
            self._changed()
            return {"reset": True}
        with self.gate.hold(role):
            saliency = self._read_saliency(refresh=request.get("refresh") is True)
        self._say(role, "uzman puanları okundu")
        self._changed()
        return saliency

    def do_mask_experts(self, role: str, request: dict) -> dict:
        topology = self._need_debug()
        experts = topology.get("experts", 0)
        if experts <= 0:
            raise RequestError("this model has no MoE experts")
        layer = _integer(request, "layer", 0, 0, len(topology["layers"]) - 1)
        pass_ = _integer(request, "pass", ALL, ALL, topology["n_loops"] - 1)
        off = _int_list(request.get("off", []), "off")
        if any(not 0 <= e < experts for e in off):
            raise RequestError("expert id out of range")
        off_sorted = sorted(set(off))
        rule = {"kind": "mask_experts", "pass": pass_, "layer": layer, "off": off_sorted}
        text = (
            f"L{layer}: uzman maskesi kaldırıldı"
            if not off_sorted
            else f"L{layer}: {len(off_sorted)} uzman maskelendi"
        )
        return self._put_rule(role, rule, len(off_sorted) == 0, text)

    def do_mask_lowest(self, role: str, request: dict) -> dict:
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
        plan = self._plan(role, request)
        out = request.get("out")
        if out is not None and not (isinstance(out, str) and out.strip()):
            raise RequestError("out must be a path")
        path = Path(local_path(out.strip(), _in_wsl())) if out else self.out_dir
        if path is None:
            raise RequestError("choose an output path")
        if path.suffix != ".gguf":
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
            resolved = str(Path(pending["out"]).resolve())
            if request.get("yes") is True and resolved in self._active_exports:
                raise RequestError("an export to that file is already running")
            if request.get("yes") is True:
                self._active_exports.add(resolved)
        if request.get("yes") is True:
            self._say(role, f"GGUF yazılıyor: {pending['out']}")
            threading.Thread(
                target=self._export, args=(pending, resolved), daemon=True
            ).start()
        else:
            self._say(role, f"GGUF kaydı reddedildi: {pending['out']}")
        self._changed()
        return {}

    def _export(self, pending: dict, resolved: str) -> None:
        try:
            prune_gguf.write_plan(pending["plan"], Path(pending["out"]))
        except (prune_gguf.PruneError, OSError) as error:
            self._say("server", f"GGUF yazılamadı: {error}")
        else:
            self._say("server", f"GGUF yazıldı: {pending['out']}")
        finally:
            with self._lock:
                self._active_exports.discard(resolved)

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
        pass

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
            pass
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
        try:
            request = json.loads(body)
            if not isinstance(request, dict):
                raise RequestError("the request must be a JSON object")
            return 200, getattr(self.server.debugger, "do_" + name)(role, request)
        except (SessionError, OSError) as error:
            return 409, {"error": str(error)}
        except ValueError as error:
            return 400, {"error": str(error)}


class DebugServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, debugger: Debugger):
        super().__init__(address, _Handler)
        self.debugger = debugger

    def server_close(self) -> None:
        self.debugger.close_streams()
        super().server_close()


def make_server(debugger: Debugger, port: int = DEFAULT_PORT) -> DebugServer:
    return DebugServer(("127.0.0.1", port), debugger)


def _open_session(engine: Path, model: Path, flags: list[str]) -> Session:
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
