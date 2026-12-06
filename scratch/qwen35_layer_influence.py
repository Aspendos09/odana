"""How much each mixer of the tiny qwen35 model moves the logits: the relative
logit change when a layer's mixer output is zeroed (oracle only)."""

import tempfile
from pathlib import Path
import numpy as np
from tests import tiny_qwen35
from tests.qwen35_reference import Qwen35Reference
from tests.test_qwen35 import PROMPT

model = tiny_qwen35.write(Path(tempfile.mkdtemp()) / "t.gguf")
base = Qwen35Reference(model).run(PROMPT)[-1]
for layer in range(tiny_qwen35.LAYERS):
    ref = Qwen35Reference(model)
    kind = "_attention" if ref.full_attention(layer) else "_delta_net"
    original = getattr(ref, kind)
    setattr(
        ref, kind, lambda l, h, o=original, L=layer: 0 * o(l, h) if l == L else o(l, h)
    )
    out = ref.run(PROMPT)[-1]
    print(layer, kind, "%.2e" % (np.abs(out - base).max() / np.abs(base).max()))
