"""tools/thinking_notes/dialect.py picks how a model opens and closes its
thinking from the vocabulary alone; no model.

Extending: a new dialect is a row of the parameters.
"""

import pytest

from tools.thinking_notes import dialect


class Vocabulary:
    """tokenize gives one id for the known markers, else one per character."""

    def __init__(self, *markers):
        self.markers = markers

    def tokenize(self, text):
        return [1] if text in self.markers else [ord(c) for c in text]

    def render(self, request):
        return f"<{request['reasoning_effort']}>{request['messages'][0]['content']}"


INKLING = ("<|end_message|>", "<|content_model_end_sampling|>", "<|content_invoke_tool_json|>")
TAGS = ("</think>", "<|im_end|>")
GEMMA = ("<channel|>", "<turn|>")


@pytest.mark.parametrize(("markers", "thinking", "plain"), [
    (INKLING, "<high>Q<|message_model|><|content_thinking|>", "<none>Q<|message_model|><|content_text|>"),
    (TAGS, "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\n",
     "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    (GEMMA, "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nQ<turn|>\n<|turn>model\n<|channel>thought\n",
     "<bos><|turn>user\nQ<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"),
], ids=["inkling", "tags", "gemma"])
def test_prompts(markers, thinking, plain):
    d = dialect.of(Vocabulary(*markers))
    s = Vocabulary(*markers)
    assert d.thinking(s, "Q", "high") == thinking and d.plain(s, "Q") == plain
    assert d.end_thought in markers and d.end_reply in markers


def test_an_unknown_model_is_refused():
    with pytest.raises(ValueError):
        dialect.of(Vocabulary("</s>"))


def test_only_known_markers_are_banned():
    """A marker the vocabulary lacks would ban its single characters."""
    assert dialect.of(Vocabulary(*TAGS)).banned(Vocabulary(*TAGS)) == []
    assert dialect.of(Vocabulary(*INKLING)).banned(Vocabulary(*INKLING)) == [1]
