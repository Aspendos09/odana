"""tests/tiny_qwen35.py: write(..., layout=, mtp=) for the GGUF packing
variants (ARCHITECTURE 4.6.1). The default stays byte-identical."""

from pathlib import Path

p = Path(__file__).resolve().parents[1] / "tests/tiny_qwen35.py"
s = p.read_text()


def rep(old: str, new: str) -> None:
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)


rep('''def _delta_net_layer(w: GGUFWriter, rng, p: str) -> None:
    w.add_tensor(
        p + "attn_qkv.weight", _q5k(rng, CONV_CHANNELS, HIDDEN), raw_dtype=Q.Q5_K
    )
    w.add_tensor(p + "attn_gate.weight", _q4k(rng, INNER, HIDDEN), raw_dtype=Q.Q4_K)
    w.add_tensor(p + "ssm_alpha.weight", q8_0(rng, V_HEADS, HIDDEN), raw_dtype=Q.Q8_0)
    w.add_tensor(p + "ssm_beta.weight", q8_0(rng, V_HEADS, HIDDEN), raw_dtype=Q.Q8_0)
''', '''# GGUF packing variants of the DeltaNet inputs (ARCHITECTURE 4.6.1):
#   "legacy": attn_qkv Q5_K + attn_gate Q4_K (the original tiny model)
#   "split":  attn_qkv + attn_gate, both Q5_K (same weights as "fused")
#   "fused":  attn_qkv_gate = [attn_qkv | attn_gate] and
#             ssm_beta_alpha = [ssm_beta | ssm_alpha], as newer converters
LAYOUTS = ("legacy", "split", "fused")


def _delta_net_layer(w: GGUFWriter, rng, p: str, layout: str = "legacy") -> None:
    qkv = _q5k(rng, CONV_CHANNELS, HIDDEN)
    if layout == "legacy":
        gate, gate_type = _q4k(rng, INNER, HIDDEN), Q.Q4_K
    else:
        gate, gate_type = _q5k(rng, INNER, HIDDEN), Q.Q5_K
    alpha = q8_0(rng, V_HEADS, HIDDEN)
    beta = q8_0(rng, V_HEADS, HIDDEN)
    if layout == "fused":
        w.add_tensor(p + "attn_qkv_gate.weight", np.concatenate([qkv, gate]),
                     raw_dtype=Q.Q5_K)
        w.add_tensor(p + "ssm_beta_alpha.weight", np.concatenate([beta, alpha]),
                     raw_dtype=Q.Q8_0)
    else:
        w.add_tensor(p + "attn_qkv.weight", qkv, raw_dtype=Q.Q5_K)
        w.add_tensor(p + "attn_gate.weight", gate, raw_dtype=gate_type)
        w.add_tensor(p + "ssm_alpha.weight", alpha, raw_dtype=Q.Q8_0)
        w.add_tensor(p + "ssm_beta.weight", beta, raw_dtype=Q.Q8_0)
''')

rep('''def _metadata(w: GGUFWriter, head_dim: int, byte_vocab: bool) -> None:
    for key, value in [
        ("block_count", LAYERS),''', '''def _metadata(w: GGUFWriter, head_dim: int, byte_vocab: bool, mtp: bool = False) -> None:
    if mtp:  # one MTP (NextN) block after the main body, as converters write it
        w.add_key_value(f"{ARCH}.nextn_predict_layers", 1, GGUFValueType.UINT32)
    for key, value in [
        ("block_count", LAYERS + (1 if mtp else 0)),''')

rep('''def write(
    path: Path, seed: int = 20261205, head_dim: int = HEAD_DIM, byte_vocab: bool = False
) -> Path:
    """Writes the tiny model to path and returns path. head_dim: attention head
    size (the kernels specialize on 128 and 256)."""
    rng = np.random.default_rng(seed)
    w = GGUFWriter(path, ARCH)
    _metadata(w, head_dim, byte_vocab)''', '''# Seed offset of the MTP block's weights, so adding the block leaves every
# main-body weight unchanged.
MTP_SEED_OFFSET = 1000


def _mtp_layer(w: GGUFWriter, seed: int, head_dim: int) -> None:
    """blk.LAYERS: an attention block plus the nextn.* tensors (llama.cpp
    names), like the MTP block of real Qwen3.5 GGUFs."""
    rng = np.random.default_rng(seed + MTP_SEED_OFFSET)
    p = f"blk.{LAYERS}."
    w.add_tensor(p + "attn_norm.weight", norm(rng, HIDDEN))
    _attention_layer(w, rng, p, head_dim)
    w.add_tensor(p + "post_attention_norm.weight", norm(rng, HIDDEN))
    w.add_tensor(p + "ffn_gate.weight", _q4k(rng, FFN, HIDDEN), raw_dtype=Q.Q4_K)
    w.add_tensor(p + "ffn_up.weight", _q4k(rng, FFN, HIDDEN), raw_dtype=Q.Q4_K)
    w.add_tensor(p + "ffn_down.weight", _q6k(rng, HIDDEN, FFN), raw_dtype=Q.Q6_K)
    w.add_tensor(p + "nextn.eh_proj.weight", _q4k(rng, HIDDEN, 2 * HIDDEN), raw_dtype=Q.Q4_K)
    w.add_tensor(p + "nextn.enorm.weight", norm(rng, HIDDEN))
    w.add_tensor(p + "nextn.hnorm.weight", norm(rng, HIDDEN))
    w.add_tensor(p + "nextn.shared_head_norm.weight", norm(rng, HIDDEN))


def write(
    path: Path,
    seed: int = 20261205,
    head_dim: int = HEAD_DIM,
    byte_vocab: bool = False,
    layout: str = "legacy",
    mtp: bool = False,
) -> Path:
    """Writes the tiny model to path and returns path. head_dim: attention head
    size (the kernels specialize on 128 and 256). layout: one of LAYOUTS
    (DeltaNet input packing); mtp: append one MTP block (block_count + 1,
    nextn_predict_layers = 1)."""
    assert layout in LAYOUTS, layout
    rng = np.random.default_rng(seed)
    w = GGUFWriter(path, ARCH)
    _metadata(w, head_dim, byte_vocab, mtp)''')

rep('''            _delta_net_layer(w, rng, p)''', '''            _delta_net_layer(w, rng, p, layout)''')
rep('''        w.add_tensor(p + "ffn_down.weight", _q6k(rng, HIDDEN, FFN), raw_dtype=Q.Q6_K)
    w.write_header_to_file()''', '''        w.add_tensor(p + "ffn_down.weight", _q6k(rng, HIDDEN, FFN), raw_dtype=Q.Q6_K)
    if mtp:
        _mtp_layer(w, seed, head_dim)
    w.write_header_to_file()''')
p.write_text(s)
print("ok")
