"""How a model's chat text opens and closes thinking, so that folding (drive.py,
notes.py) works on every family (ARCHITECTURE 4.12, "Ek kollar").

Inputs: a session (tokenize, render). Outputs: prompt texts for one user
message and the markers that end the thinking and the reply.
The dialect is chosen by the markers the vocabulary holds as single tokens,
never by the model's name.
Leaves to others: whole conversations and tools (native/server/chat_template).

Extending: a new family is an entry in DIALECTS, taken from the chat template
in its GGUF header, and a case in tests/test_thinking_notes_dialect.py.
"""

from collections.abc import Callable
from dataclasses import dataclass

from tools.thinking_notes import experiment as ex


@dataclass(frozen=True)
class Dialect:
    name: str
    end_thought: str  # the marker that ends the thinking, one token
    end_reply: str
    answer_open: str  # fed to end the thinking now and ask for the answer
    prompt: Callable[[object, str, str], str]  # (session, content, effort) -> text; effort "none": the answer comes at once
    efforts: tuple[str, ...]
    headed: bool = False  # a generated header after end_thought says what follows
    never: tuple[str, ...] = ()  # markers that must not be generated

    def thinking(self, session, content: str, effort: str = "high") -> str:
        """The prompt up to where the model's thinking begins. ValueError for
        an effort the family does not have."""
        if effort not in self.efforts:
            raise ValueError(f"{self.name} has no reasoning effort {effort}, only {', '.join(self.efforts)}")
        return self.prompt(session, content, effort)

    def plain(self, session, content: str) -> str:
        """The prompt up to where an answer without thinking begins."""
        return self.prompt(session, content, "none")

    def stops(self, session) -> list[int]:
        return session.tokenize(self.end_thought) + session.tokenize(self.end_reply)

    def banned(self, session) -> list[int]:
        return [i for marker in self.never for i in session.tokenize(marker)]


def _inkling(session, content: str, effort: str) -> str:
    request = {"messages": [{"role": "user", "content": content}], "reasoning_effort": effort}
    return session.render(request) + ("<|message_model|>" + ex.TEXT_OPEN if effort == "none" else ex.THINK_OPEN)


def _tags(session, content: str, effort: str) -> str:
    return f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n" + "\n</think>\n\n" * (effort == "none")


def _gemma(session, content: str, effort: str) -> str:
    # Its template leaves the opening of the thought to the model; it is fed
    # here so that every thinking starts at the same place.
    think = "<|turn>system\n<|think|>\n<turn|>\n" * (effort != "none")
    return f"<bos>{think}<|turn>user\n{content}<turn|>\n<|turn>model\n<|channel>thought\n" + "<channel|>" * (effort == "none")


DIALECTS = (
    Dialect("messages", ex.END_MESSAGE, ex.END_REPLY, f"\n\n{ex.END_MESSAGE}<|message_model|>{ex.TEXT_OPEN}", _inkling,
            ("low", "medium", "high"), headed=True, never=("<|content_invoke_tool_json|>",)),
    Dialect("think tags", "</think>", "<|im_end|>", "\n</think>\n\n", _tags, ("high",)),
    Dialect("channels", "<channel|>", "<turn|>", "\n<channel|>", _gemma, ("high",)),
)


def of(session) -> Dialect:
    """The dialect whose end markers are single tokens of the session's model;
    ValueError when there is none."""
    for d in DIALECTS:
        if len(session.tokenize(d.end_thought)) == len(session.tokenize(d.end_reply)) == 1:
            return d
    raise ValueError("the vocabulary has none of the known thinking markers")
