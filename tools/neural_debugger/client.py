"""Client of the neural debugger server, for agents and experiment scripts
(ARCHITECTURE 19.3).

Inputs: the server's address and, per call, plain Python values. Outputs: the
server's JSON replies as dicts; a refused request raises ServerError. A call
waits as long as the user holds the engine (takeover), so there is no timeout.

  dbg = Client()
  dbg.note("aime24-63: pass 2, L8 FFN bypass")
  dbg.set_rule(layer=8, sub="ffn", alpha=0, pass_=2)
  print(dbg.ab_compare(tokens=32)["kl_mean"])

Extending: one method per server command. Standard library only, Python 3.9.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

ALL = -1  # pass / layer: every one


class ServerError(RuntimeError):
    """The server refused a request; the text is its reason."""


class Client:
    def __init__(self, url: str = "http://127.0.0.1:8765", role: str = "agent"):
        """role: "agent" for scripts; "user" is the page's."""
        self._url, self._role = url, role
        # A proxy from the environment must not see a local connection.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _open(self, path: str, body: bytes | None = None) -> dict:
        headers = {"Content-Type": "application/json", "X-Ndbg-Role": self._role}
        request = urllib.request.Request(self._url + path, body, headers)
        try:
            with self._opener.open(request) as reply:
                return json.load(reply)
        except urllib.error.HTTPError as error:
            raise ServerError(json.load(error)["error"]) from error

    def _post(self, name: str, **fields) -> dict:
        return self._open("/api/" + name, json.dumps(fields).encode("utf-8"))

    def state(self) -> dict:
        return self._open("/api/state")

    def history(self) -> list[dict]:
        """The last measured steps, oldest first."""
        return self._open("/api/history")["steps"]

    def note(self, text: str) -> None:
        """Writes a line to the log the user reads."""
        self._post("note", text=text)

    def feed(
        self,
        ids: list[int] | None = None,
        text: str | None = None,
        restart: bool = False,
        per_token: bool = False,
    ) -> dict:
        """Appends tokens (or text); {"position", "ids"}."""
        what = {"text": text} if ids is None else {"ids": ids}
        return self._post("feed", restart=restart, per_token=per_token, **what)

    def run(
        self,
        tokens: int,
        temperature: float = 0,
        seed: int = 0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
    ) -> dict:
        """Generates; {"ids", "text", "finish", "position"}. The user may act
        between two tokens."""
        return self._post(
            "run",
            tokens=tokens,
            temperature=temperature,
            seed=seed,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
        )

    def mark(self, within: int = 256) -> dict:
        """A place to rewind() to after at most `within` more tokens."""
        return self._post("mark", within=within)

    def rewind(self) -> dict:
        return self._post("rewind")

    def save(self, slot: str) -> dict:
        """Saves full KV + recurrent state snapshot into engine RAM."""
        return self._post("save", slot=slot)

    def restore(self, slot: str) -> dict:
        """Restores a saved KV + recurrent state snapshot."""
        return self._post("restore", slot=slot)

    def forget(self, slot: str) -> dict:
        """Frees a saved snapshot slot."""
        return self._post("forget", slot=slot)

    def contrast(self, mode: str, omega: float = 0.0, sure: float = 1.0) -> dict:
        """Configures LoopCD (off, hidden, logits, aitken)."""
        return self._post("contrast", mode=mode, omega=omega, sure=sure)

    def token_stats(
        self,
        ids: list[int] | None = None,
        text: str | None = None,
        restart: bool = False,
        score_from: int = 0,
    ) -> dict:
        """Runs in-process token_stats (lp, ent, top1, margin, optional early JSD/flip)."""
        what = {"text": text} if ids is None else {"ids": ids}
        return self._post(
            "token_stats", restart=restart, score_from=score_from, **what
        )

    def set_rule(
        self, layer: int, sub: str = "all", alpha: float = 0, pass_: int = ALL
    ) -> None:
        """Scales a sub-block's output: 0 skips it, 1 removes the rule."""
        self._post("rule", layer=layer, sub=sub, alpha=alpha, **{"pass": pass_})

    def clear_rules(self) -> None:
        self._post("clear_rules")

    def watch(
        self,
        layer: int = ALL,
        sub: str = "all",
        pass_: int = ALL,
        logit_lens: bool = False,
        experts: bool = False,
        replace: bool = True,
    ) -> None:
        """Measures these places at every step (replace=False appends)."""
        place = {"layer": layer, "sub": sub, "pass": pass_}
        self._post(
            "watch",
            logit_lens=logit_lens,
            experts=experts,
            replace=replace,
            **place,
        )

    def unwatch(self) -> None:
        self._post("watch", off=True)

    def dump(self, slot: str, layer: int, sub: str = "all", pass_: int = 0) -> None:
        """Keeps the next step's activation there in the engine's RAM."""
        self._post("dump", slot=slot, layer=layer, sub=sub, **{"pass": pass_})

    def patch(
        self,
        slot: str,
        layer: int,
        sub: str = "all",
        pass_: int = ALL,
        mix: float = 1,
    ) -> None:
        """Puts a dumped activation in: mix * slot + (1 - mix) * x."""
        place = {"layer": layer, "sub": sub, "pass": pass_}
        self._post("patch", slot=slot, mix=mix, **place)

    def ab_compare(self, tokens: int = 16) -> dict:
        """Without the rules (A) against with them (B), from here; the
        position stays. kl values are lower bounds in nats."""
        return self._post("ab_compare", tokens=tokens)

    def saliency(self, refresh: bool = False, reset: bool = False) -> dict:
        """{"expert_count", "scores"}: the input of tools/prune_gguf.py."""
        return self._post("saliency", refresh=refresh, reset=reset)

    def mask_experts(self, layer: int, off: list[int], pass_: int = ALL) -> None:
        """Sets or clears (off=[]) the 256-bit expert mask of one layer."""
        self._post("mask_experts", layer=layer, off=off, **{"pass": pass_})

    def mask_lowest(self, keep: int) -> None:
        """Runs as if pruned to `keep` experts per layer (all: no mask)."""
        self._post("mask_lowest", keep=keep)

    def export_preview(self, keep: int) -> dict:
        """The sizes a pruned file would have."""
        return self._post("export_preview", keep=keep)

    def export_pruned(self, keep: int, out: str | None = None) -> dict:
        """Asks the user to allow writing the pruned file; {"id", "out"}."""
        fields = {} if out is None else {"out": out}
        return self._post("export_pruned", keep=keep, **fields)

    def confirm_export(self, number: int, yes: bool) -> None:
        """The user's answer to export_pruned (refused for agents)."""
        self._post("confirm_export", id=number, yes=yes)

    def takeover(self, on: bool) -> None:
        """Holds the agents back (refused for agents)."""
        self._post("takeover", on=on)
