"""A stand-in for `odana_eval --session` with made-up numbers: it lets the
server, the page and their tests run without a model or a GPU
(ARCHITECTURE 19.2 is the contract it follows).

What it computes: the "model" recites a short Turkish story; a rule pushes it
towards other words, `rewind` restores it, and two equal runs agree. The logit
lens starts with unrelated words and settles on the final guess in the later
layers. The other watch entries are smooth invented curves. None of
it says anything about a real model; the page shows a banner in this mode.

Inputs / outputs: the methods of tools/thinking_notes/session.py that the server
uses, with the same reply fields. `debug=False` acts as an engine without the
dbg_* commands.

Extending: a new session command the server uses gets a branch in `_call`.
"""

from __future__ import annotations

import copy
import math
import time

from tools.thinking_notes.session import SessionError

# Every word once, so that a word has one successor.
STORY = (
    "Küçük kedi sabah erkenden uyandı ve pencereden dışarı baktı. Bahçede kar "
    "yağıyordu, her yer bembeyaz olmuştu. Sonra mutfağa koştu; sıcak süt onu "
    "bekliyordu. Annesi gülümseyerek kapıyı açtı, birlikte oyun oynadılar. Akşam "
    "olunca yorgun ama mutlu bir şekilde ateşin yanında uyudu."
).split()
OTHERS = "köpek kuş deniz yağmur hızlı yavaş büyük eski gece ağaç kitap masa".split()
WORDS = [*STORY, *OTHERS]  # what the model can say
EOS = len(WORDS)
TYPED = EOS + 1  # ids from here on stand for words the user typed
VOCAB = TYPED + 256
LAYERS = 12
LOOP = (4, 8)  # layers [4, 8) run N_LOOPS times
N_LOOPS = 3
EXPERTS = 128
USED = 8
MAX_CONTEXT = 4096


def _visits() -> list[tuple[int, int]]:
    """(pass, layer) in the order they run."""
    core = [(p, i) for p in range(N_LOOPS) for i in range(*LOOP)]
    return (
        [(0, i) for i in range(LOOP[0])]
        + core
        + [(0, i) for i in range(LOOP[1], LAYERS)]
    )


class FakeSession:
    def __init__(self, debug: bool = True, token_seconds: float = 0.0):
        """token_seconds: how long one token takes (0 in tests)."""
        self.info = {"backend": "demo", "eos": EOS, "max_context": MAX_CONTEXT}
        self._debug, self._token_seconds = debug, token_seconds
        self._fed: list[int] = []
        self._marks: list[tuple[int, list[int]]] = []
        self._typed: list[str] = []
        self._rules: list[dict] = []
        self._watches: list[dict] = []
        self.calls: list[str] = []  # op names, for tests
        self.closed = False

    def close(self) -> None:
        self.closed = True

    # --- the session methods the server calls ---

    def tokenize(self, text: str) -> list[int]:
        """One token per word; unknown words get an id of their own."""
        return [self._id_of(word) for word in text.split()]

    def _id_of(self, word: str) -> int:
        if word in WORDS:
            return WORDS.index(word)
        if word not in self._typed:
            self._typed.append(word)
        return TYPED + self._typed.index(word) % (VOCAB - TYPED)

    def decode(self, ids: list[int]) -> str:
        names = [*WORDS, "<son>", *self._typed]
        return "".join(" " + (names[i] if i < len(names) else "?") for i in ids)

    def feed(self, ids: list[int], restart: bool = False) -> dict:
        if not ids or any(not 0 <= i < VOCAB for i in ids):
            raise SessionError("bad ids")
        if restart:
            self._fed, self._marks = [], []
        self._fed += ids
        self._marks = [m for m in self._marks if len(self._fed) - len(m[1]) <= m[0]]
        time.sleep(self._token_seconds)
        self.calls.append("feed")
        return self._at()

    def generate(self, max_tokens: int, stop_ids=(), **_) -> dict:
        ids, finish, stop_id = [], "max", -1
        for _ in range(max_tokens):
            token = self.topk_logits(1)["ids"][0]
            if token in stop_ids:
                finish, stop_id = "stop", token
                break
            self.feed([token])
            ids.append(token)
        out = {"ids": ids, "text": self.decode(ids), "finish": finish}
        return {**out, "stop_id": stop_id, **self._at()}

    def mark(self, within: int) -> int:
        self._marks.append((within, list(self._fed)))
        return len(self._fed)

    def rewind(self) -> int:
        if not self._marks:
            raise SessionError("no mark")
        self._fed = self._marks.pop()[1]
        return len(self._fed)

    def topk_logits(self, k: int = 16) -> dict:
        probs = self._probs()
        ids = sorted(range(len(probs)), key=lambda i: -probs[i])[:k]
        return {"ids": ids, "probs": [probs[i] for i in ids], **self._at()}

    def choice_probs(self, ids: list[int]) -> dict:
        probs = self._probs()
        known = [probs[i] if i < len(probs) else 0.0 for i in ids]
        return {"probs": known, **self._at()}

    def _call(self, op: str, **fields) -> dict:
        self.calls.append(op)
        if not self._debug or not op.startswith("dbg_"):
            raise SessionError("unknown op: " + op)
        return getattr(self, "_" + op)(**fields)

    # --- dbg_* ---

    def _dbg_topology(self) -> dict:
        def region(i: int) -> str:
            if i < LOOP[0]:
                return "prologue"
            return "loop" if i < LOOP[1] else "epilogue"

        layers = [
            {"layer": i, "region": region(i), "subs": ["attn", "ffn"], "moe": True}
            for i in range(LAYERS)
        ]
        shape = {"arch": "demo", "dim": 256, "n_loops": N_LOOPS}
        return {**shape, "experts": EXPERTS, "used": USED, "layers": layers}

    def _dbg_clear(self, what: str = "all") -> dict:
        if what in ("rules", "all"):
            self._rules = []
        if what in ("watches", "all"):
            self._watches = []
        return {}

    def _dbg_rule(self, **rule) -> dict:
        self._rules.append(copy.deepcopy(rule))
        return {}

    def _dbg_watch(self, **watch) -> dict:
        self._watches.append(watch)
        return {}

    def _dbg_dump(self, **_) -> dict:
        return {}

    def _dbg_report(self) -> dict:
        entries = []
        for order, (p, i) in enumerate(_visits()):
            watch = self._watch_of(p, i)
            if watch is not None:
                entries.append(self._entry(order, p, i, watch))
        return {"entries": entries, **self._at()}

    def _dbg_saliency(self) -> dict:
        scores = [
            [round(1 + math.sin(e * 0.7 + i) + (e % 9 == 0), 4) for e in range(EXPERTS)]
            for i in range(LAYERS)
        ]
        return {"expert_count": EXPERTS, "scores": scores}

    # --- the invented model ---

    def _at(self) -> dict:
        return {"position": len(self._fed), "ms": int(self._token_seconds * 1000)}

    def _strength(self, p: int = N_LOOPS, i: int = LAYERS) -> float:
        """How far the rules in force up to layer i of pass p push the output
        away from the plain one (default: up to the end)."""
        total = 0.0
        for rule in self._rules:
            if rule["layer"] > i or rule["pass"] > p:
                continue
            if rule["kind"] == "mask_experts":
                total += len(rule["off"]) / EXPERTS / LAYERS
            else:
                total += abs(1 - rule.get("alpha", 0.5)) * (1 + rule["layer"] % 3) / 2
        return total

    def _logits(self, push: float) -> list[float]:
        """Scores of WORDS: the story's next word, a rival that `push` helps,
        and small noise for the rest."""
        last = self._fed[-1] if self._fed else 0
        n = len(self._fed)
        follow = (last + 1 if last < len(STORY) else 7 * n) % len(STORY)
        rival = (5 * follow + 3) % len(WORDS)
        logits = [1.2 * math.sin(0.37 * i * (1 + n % 13)) for i in range(len(WORDS))]
        logits[follow] += 5 + math.sin(n)
        logits[rival] += 1 + 3 * push * (1 + math.sin(2.3 * n))
        return logits

    def _probs(self, depth: float = 1.0, order: int = 0, push=None) -> list[float]:
        """The distribution after a share `depth` of the layers."""
        final = self._logits(self._strength() if push is None else push)
        noise = 4 * (1 - depth)
        logits = [
            depth * depth * x
            + noise * math.sin(i * (order // 3 + 2.3) + len(self._fed))
            for i, x in enumerate(final)
        ]
        total = sum(math.exp(x) for x in logits)
        return [math.exp(x) / total for x in logits]

    def _watch_of(self, p: int, i: int) -> dict | None:
        for w in self._watches:
            if w["pass"] in (-1, p) and w["layer"] in (-1, i):
                return w
        return None

    def _entry(self, order: int, p: int, i: int, watch: dict) -> dict:
        phase = 0.5 * order + 0.3 * len(self._fed)
        entry = {
            "pass": p,
            "layer": i,
            "sub": watch["sub"],
            "norm_x": 20 + 3 * order + 2 * math.sin(phase),
            "norm_dx": 6 + 4 * math.sin(phase) + self._strength(),
            "block_influence": 0.15 + 0.12 * math.sin(0.9 * i + 0.4 * p),
            "cos_pass_delta": 0.5 + 0.4 * math.sin(i + p) if p > 0 else None,
        }
        if watch.get("logit_lens"):
            depth = (order + 1) / len(_visits())
            probs = self._probs(depth, order, self._strength(p, i))
            ids = sorted(range(len(probs)), key=lambda t: -probs[t])[:5]
            entry["lens"] = {
                "entropy": -sum(q * math.log(q) for q in probs if q > 0),
                "top": [
                    {"id": t, "prob": probs[t], "text": self.decode([t])} for t in ids
                ],
            }
        if watch.get("experts"):
            ids = [(7 * i + 13 * k + len(self._fed)) % EXPERTS for k in range(USED)]
            entry["experts"] = {"ids": ids, "weights": [1 / USED] * USED}
        return entry
