"""Feeds a short text into the thinking when its name comes up (ARCHITECTURE
4.12, "Geri çağırma"): definitions that live in other files, and lines of notes
that have left the context.

Inputs: entries name -> (place, text); the thinking's newest text. Output: the
block to feed, or "". An entry is given once until forget() (called when the
part that holds the block is folded away).
Leaves to others: when to ask and where to feed (drive.py).

Extending: another source only needs entries; another way of finding them (for
instance BM25 over whole notes) replaces `_named`.
"""

import re
from collections.abc import Iterable

NAME = re.compile(r"[A-Za-z_]\w*")
# "R12 = 45", "limit_ms: 20": a label with a digit or underscore, and its value.
LINE = re.compile(r"\b([A-Za-z_]\w*[\d_]\w*|[A-Za-z]\d+)\s*[=:]\s*([^;,\n]+)")


class Recall:
    def __init__(self, entries: dict[str, tuple[str, str]] | None = None):
        self.entries = dict(entries or {})
        self._given: set[str] = set()

    def add_note(self, text: str) -> None:
        """Every "label = value" of a note; a later note's value wins."""
        self.entries |= {m[1]: ("", f"{m[1]} = {m[2].strip()}") for m in LINE.finditer(text)}

    def forget(self) -> None:
        self._given.clear()

    def _named(self, text: str) -> Iterable[str]:
        """Known names in the text; one that ends the text may still grow."""
        return (m[0] for m in NAME.finditer(text) if m.end() < len(text) and m[0] in self.entries)

    def refs(self, text: str) -> str:
        """The blocks of all names in `text` that were not given yet."""
        out = ""
        for name in self._named(text):
            if name not in self._given:
                self._given.add(name)
                place, body = self.entries[name]
                out += f"\n[REF {place}]\n{body}\n[/REF]\n" if place else f"\n[NOTE] {body} [/NOTE]\n"
        return out
