"""A stand-in for `odana_eval --session` with made-up numbers: it lets the
server, the page and their tests run without a model or a GPU
(ARCHITECTURE 19.2 is the contract it follows).

What it computes: the "model" recites a short Turkish story; rules (scale,
patch, mask_experts) push it towards other words, `rewind` restores it, and two
equal runs agree. The logit lens starts with unrelated words and settles on the
final guess in the later layers. The other watch entries are smooth invented
curves. None of it says anything about a real model; the page shows a banner in
this mode.

Extending: a new session command the server uses gets a branch in `_call`.
"""

from __future__ import annotations

import copy
import math
import time

from tools.thinking_notes.session import SessionError

STORY = (
    "Küçük kedi sabah erkenden uyandı ve pencereden dışarı baktı. Bahçede kar "
    "yağıyordu, her yer bembeyaz olmuştu. Sonra mutfağa koştu; sıcak süt onu "
    "bekliyordu. Annesi gülümseyerek kapıyı açtı, birlikte oyun oynadılar. Akşam "
    "olunca yorgun ama mutlu bir şekilde ateşin yanında uyudu."
).split()
OTHERS = "köpek kuş deniz yağmur hızlı yavaş büyük eski gece ağaç kitap masa".split()
WORDS = [*STORY, *OTHERS]
EOS = len(WORDS)
TYPED = EOS + 1
VOCAB = TYPED + 256
LAYERS = 12
LOOP = (4, 8)
N_LOOPS = 3
EXPERTS = 128
USED = 8
MAX_CONTEXT = 4096


def _visits() -> list[tuple[int, int]]:
    core = [(p, i) for p in range(N_LOOPS) for i in range(*LOOP)]
    return (
        [(0, i) for i in range(LOOP[0])]
        + core
        + [(0, i) for i in range(LOOP[1], LAYERS)]
    )


class FakeSession:
    def __init__(self, debug: bool = True, token_seconds: float = 0.0):
        self.info = {"backend": "demo", "eos": EOS, "max_context": MAX_CONTEXT}
        self._debug, self._token_seconds = debug, token_seconds
        self._fed: list[int] = []
        self._marks: list[tuple[int, list[int]]] = []
        self._snapshots: dict[str, list[int]] = {}
        self._typed: list[str] = []
        self._rules: list[dict] = []
        self._watches: list[dict] = []
        self._dumps: dict[str, float] = {}
        self._saliency_zero = False
        self._contrast = {"mode": "off", "omega": 0.0, "sure": 1.0}
        self.calls: list[str] = []
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def tokenize(self, text: str) -> list[int]:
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

    def save(self, slot: str) -> int:
        self._snapshots[slot] = list(self._fed)
        return len(self._fed)

    def restore(self, slot: str) -> int:
        if slot not in self._snapshots:
            raise SessionError("no such slot")
        self._fed = list(self._snapshots[slot])
        self._marks = []
        return len(self._fed)

    def forget(self, slot: str) -> None:
        if slot not in self._snapshots:
            raise SessionError("no such slot")
        del self._snapshots[slot]

    def contrast(self, mode: str, omega: float = 0.0, sure: float = 1.0) -> None:
        if mode not in ("off", "hidden", "logits", "aitken"):
            raise SessionError("unknown contrast mode")
        self._contrast = {"mode": mode, "omega": float(omega), "sure": float(sure)}

    def token_stats(
        self, ids: list[int], restart: bool = False, score_from: int = 0
    ) -> dict:
        if not ids or any(not 0 <= i < VOCAB for i in ids):
            raise SessionError("bad ids")
        if restart:
            self._fed, self._marks = [], []
        lp, ent, top1, margin = [], [], [], []
        early_lp, delta_p, jsd, flip = [], [], [], []
        start_i = max(0, min(score_from, len(ids)))
        if start_i > 0:
            self._fed += ids[:start_i]
        for tok in ids[start_i:]:
            if self._fed:
                probs = self._probs()
                t = tok if tok < len(probs) else 0
                p = max(probs[t], 1e-12)
                lp.append(math.log(p))
                ent.append(-sum(q * math.log(max(q, 1e-12)) for q in probs))
                sp = sorted(probs, reverse=True)
                top1.append(sp[0])
                margin.append(sp[0] - (sp[1] if len(sp) > 1 else 0.0))
                if self._contrast["mode"] != "off":
                    ep = max(self._probs(depth=0.45)[t], 1e-12)
                    early_lp.append(math.log(ep))
                    delta_p.append(p - ep)
                    jsd.append(abs(p - ep) * 0.5)
                    flip.append(1 if abs(p - ep) > 0.2 else 0)
            self._fed.append(tok)
        return {
            **self._at(),
            "lp": lp,
            "ent": ent,
            "top1": top1,
            "margin": margin,
            "early_lp": early_lp,
            "delta_p": delta_p,
            "jsd": jsd,
            "flip": flip,
        }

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

    def _dbg_topology(self) -> dict:
        def region(i: int) -> str:
            if i < LOOP[0]:
                return "prologue"
            return "loop" if i < LOOP[1] else "epilogue"

        layers = [
            {
                "layer": i,
                "region": region(i),
                "subs": (
                    ["loop_ctrl", "attn", "ffn"]
                    if region(i) == "loop"
                    else ["attn", "ffn"]
                ),
                "moe": True,
            }
            for i in range(LAYERS)
        ]
        shape = {"arch": "demo", "dim": 256, "n_loops": N_LOOPS}
        return {**shape, "experts": EXPERTS, "used": USED, "layers": layers}

    def _dbg_clear(self, what: str = "all") -> dict:
        if what in ("rules", "all"):
            self._rules = []
        if what in ("watches", "all"):
            self._watches = []
        if what in ("saliency", "all"):
            self._saliency_zero = True
        if what in ("dumps", "all"):
            self._dumps = {}
        return {}

    def _dbg_rule(self, **rule) -> dict:
        if rule.get("kind") == "patch" and rule.get("slot") not in self._dumps:
            raise SessionError(f"unknown or empty slot: {rule.get('slot')}")
        self._rules.append(copy.deepcopy(rule))
        return {}

    def _dbg_watch(self, **watch) -> dict:
        self._watches.append(watch)
        return {}

    def _dbg_dump(self, slot: str, **_) -> dict:
        self._dumps[slot] = 1.5
        return {}

    def _dbg_report(self) -> dict:
        entries = []
        for order, (p, i) in enumerate(_visits()):
            watch = self._watch_of(p, i)
            if watch is not None:
                entries.append(self._entry(order, p, i, watch))
        return {"entries": entries, **self._at()}

    def _dbg_saliency(self) -> dict:
        if self._saliency_zero:
            scores = [[0.0] * EXPERTS for _ in range(LAYERS)]
            self._saliency_zero = False
        else:
            scores = [
                [
                    round(1 + math.sin(e * 0.7 + i) + (e % 9 == 0), 4)
                    for e in range(EXPERTS)
                ]
                for i in range(LAYERS)
            ]
        return {"expert_count": EXPERTS, "scores": scores}

    def _at(self) -> dict:
        return {"position": len(self._fed), "ms": int(self._token_seconds * 1000)}

    def _strength(self, p: int = N_LOOPS, i: int = LAYERS) -> float:
        total = 0.0
        for rule in self._rules:
            rl = rule.get("layer", -1)
            rp = rule.get("pass", -1)
            if rl != -1 and rl > i:
                continue
            if rp != -1 and rp > p:
                continue
            kind = rule.get("kind")
            if kind == "mask_experts":
                total += len(rule["off"]) / EXPERTS / LAYERS
            elif kind == "patch":
                total += rule.get("mix", 1.0) * self._dumps.get(rule["slot"], 1.0)
            else:
                total += abs(1 - rule.get("alpha", 0.5)) * (1 + max(rl, 0) % 3) / 2
        return total

    def _logits(self, push: float) -> list[float]:
        last = self._fed[-1] if self._fed else 0
        n = len(self._fed)
        follow = (last + 1 if last < len(STORY) else 7 * n) % len(STORY)
        rival = (5 * follow + 3) % len(WORDS)
        logits = [1.2 * math.sin(0.37 * i * (1 + n % 13)) for i in range(len(WORDS))]
        logits[follow] += 5 + math.sin(n)
        logits[rival] += 1 + 3 * push * (1 + 0.5 * abs(math.sin(2.3 * n)))
        return logits

    def _probs(self, depth: float = 1.0, order: int = 0, push=None) -> list[float]:
        final = self._logits(self._strength() if push is None else push)
        noise = 4 * (1 - depth)
        logits = [
            depth * depth * x
            + noise * math.sin(i * (order // 3 + 2.3) + len(self._fed))
            for i, x in enumerate(final)
        ]
        top = max(logits)
        exps = [math.exp(x - top) for x in logits]
        total = sum(exps)
        return [v / total for v in exps]

    def _watch_of(self, p: int, i: int) -> dict | None:
        merged = None
        for w in self._watches:
            if w["pass"] in (-1, p) and w["layer"] in (-1, i):
                if merged is None:
                    merged = dict(w)
                else:
                    merged["logit_lens"] = merged.get("logit_lens") or w.get(
                        "logit_lens"
                    )
                    merged["experts"] = merged.get("experts") or w.get("experts")
        return merged

    def _entry(self, order: int, p: int, i: int, watch: dict) -> dict:
        phase = 0.5 * order + 0.3 * len(self._fed)
        entry = {
            "pass": p,
            "layer": i,
            "sub": watch["sub"],
            "norm_x": 20 + 3 * order + 2 * math.sin(phase),
            "norm_dx": 6 + 4 * math.sin(phase) + self._strength(p, i),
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
