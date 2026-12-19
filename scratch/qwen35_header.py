import sys
from gguf import GGUFReader

r = GGUFReader(sys.argv[1])
for f in r.fields.values():
    if f.name.startswith("tokenizer.ggml.") and f.name not in (
        "tokenizer.ggml.model",
        "tokenizer.ggml.pre",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.padding_token_id",
    ):
        continue
    if f.name == "tokenizer.chat_template":
        continue
    try:
        v = f.contents()
    except Exception:
        v = "?"
    print(f.name, "=", v)
seen = set()
for t in r.tensors:
    n = t.name
    import re

    k = re.sub(r"blk\.\d+\.", "blk.N.", n)
    blk = re.match(r"blk\.(\d+)\.", n)
    if blk and int(blk.group(1)) not in (0, 3):
        continue
    print(n, list(t.shape), t.tensor_type.name)
