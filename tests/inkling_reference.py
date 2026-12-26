"""Float64 numpy oracle of the inkling2_loop forward pass (Inkling 2 Mini).

What it computes: the logits of every position of a token sequence, written
from llama.cpp master `src/models/inkling2.cpp` and `inkling2-loop.cpp`
(RESEARCH 13.1), not from odana's code, so a shared misreading is unlikely:
  - input: token_embd row, RMSNorm with token_embd_norm;
  - layer (build_layer): depth mix of the blocks for the attention inputs,
    loop controllers, norms, Q / K / V with causal short convolutions, clips,
    log-scaled positions on full-attention layers, relative bias minus the
    sink logit plus a zero-logit sink, sigmoid gate, post convolution; a block
    layer pushes its input and drops the residual; MoE FFN on the depth mix
    with post convolution and residual;
  - loop: prelude once, the core LOOP_COUNT times from the prelude output
    (later passes get messages from the previous pass's bank), coda once;
  - output: depth mix, output_norm, output, softcap, the unpadded vocabulary.
Everything is causal and per position, so one pass over the whole sequence
gives the logits a step-by-step decoder sees after each token.

Inputs: the weights of tests/tiny_inkling.py (name -> array, numpy shape =
reversed ggml dims), the shape constants of that module, token ids.
Outputs: logits [tokens, VOCAB_UNPADDED] float64, and the smallest MoE
selection margin seen (ties of the top-k flip under float32 noise).

Extending: a variant with another loop schedule changes `forward` only.
"""

import numpy as np

from tests import tiny_inkling as m

MIX_EPS = 1e-6  # llama.cpp mix_stack / control: a constant, not a hyperparameter
EXPERT_NORM_EPS = 1e-20  # expert_weights_norm_eps


def rms(x: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def norm(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return rms(x, m.EPS) * weight


def lead(row: np.ndarray) -> float:
    """How much more probable the best token is than the second."""
    p = np.exp(row - row.max())
    second, best = np.sort(p / p.sum())[-2:]
    return float(best - second)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class Oracle:
    def __init__(self, weights: dict[str, np.ndarray]):
        self.w = weights
        self.selection_margin = np.inf
        self.drop: tuple[int, int, int] | None = None  # set by forward
        self.splice = False  # a drop also clears the range from sliding windows

    def get(self, name: str) -> np.ndarray:
        return self.w[name].astype(np.float64)

    def has(self, name: str) -> bool:
        return name in self.w

    def mix(self, blocks: list[np.ndarray], cur: np.ndarray, query: np.ndarray) -> np.ndarray:
        """[T, queries, DIM]: softmax(S q / sqrt(DIM)) weighted sum of the
        normalized states S = rms(blocks..., cur)."""
        states = np.stack([rms(b, MIX_EPS) for b in blocks] + [rms(cur, MIX_EPS)], axis=1)
        scores = np.einsum("tnd,qd->tqn", states, query) / np.sqrt(m.DIM)
        scores -= scores.max(axis=-1, keepdims=True)
        p = np.exp(scores)
        p /= p.sum(axis=-1, keepdims=True)
        return np.einsum("tqn,tnd->tqd", p, states)

    def control(self, x, message, p: str, ctrl: str):
        """x - tanh(forget g) x + tanh(gain g) message, g = down [rms x; rms m]."""
        both = np.concatenate([rms(x, MIX_EPS), rms(message, MIX_EPS)], axis=-1)
        g = both @ self.get(p + f"loop_{ctrl}_ctrl_down.weight").T
        gain = np.tanh(g @ self.get(p + f"loop_{ctrl}_ctrl_gain.weight").T)
        forget = np.tanh(g @ self.get(p + f"loop_{ctrl}_ctrl_forget.weight").T)
        return x - forget * x + gain * message

    @staticmethod
    def convolve(x: np.ndarray, weight: np.ndarray, dynamic: np.ndarray | None) -> np.ndarray:
        """Causal per-channel conv of x [T, C] (zero history) plus residual;
        weight [C, CONV] (last tap = current token); dynamic [T, heads * CONV]
        adds dyn[t, h * CONV + lag] * x[t - lag] on head h = c / HEAD_DIM."""
        t_len, channels = x.shape
        pad = np.concatenate([np.zeros((m.CONV - 1, channels)), x], axis=0)
        out = np.zeros_like(x)
        for k in range(m.CONV):
            out += weight[:, k] * pad[k : k + t_len]
        if dynamic is not None:
            heads = dynamic.shape[1] // m.CONV
            per_head = channels // heads
            for lag in range(m.CONV):
                shifted = pad[m.CONV - 1 - lag : m.CONV - 1 - lag + t_len]
                tap = np.repeat(dynamic[:, lag::m.CONV], per_head, axis=1)
                out += tap * shifted
        branches = (2 if dynamic is not None else 1) * m.CONV + 1
        return (x + out) / np.sqrt(branches)

    @staticmethod
    def clip(x: np.ndarray, threshold: float) -> np.ndarray:
        """Rows (last axis) scaled to an L2 norm of at most threshold."""
        n = np.linalg.norm(x, axis=-1, keepdims=True)
        return threshold * x / np.maximum(n, threshold)

    def keys_seen_by(self, t: int, sliding: bool) -> tuple[np.ndarray, np.ndarray]:
        """(position, present) of keys 0..t as query t sees them. With a drop
        (ARCHITECTURE 4.12) queries from `at` on see later keys moved back by
        count; full attention forgets the dropped range, while a sliding layer
        keeps its last window as it was (positions below 0 do not exist),
        or forgets the range too with `splice`."""
        index = np.arange(t + 1)
        if self.drop is None or t < self.drop[0]:
            return index, np.ones(t + 1, dtype=bool)
        _, first, count = self.drop
        if sliding and not self.splice:
            return index - count, index >= count
        return np.where(index < first, index, index - count), (index < first) | (index >= first + count)

    def attention(self, i: int, inputs, positions):
        p, sliding = f"blk.{i}.", m.SLIDING[i]
        t_len = len(positions)
        q = (inputs[0] @ self.get(p + "attn_q.weight").T).reshape(t_len, m.HEADS, m.HEAD_DIM)
        dyn_k = dyn_v = None
        if not sliding:
            dyn_k = inputs[1] @ self.get(p + "attn_k_conv_proj.weight").T
            dyn_v = inputs[2] @ self.get(p + "attn_v_conv_proj.weight").T
        k = self.convolve(inputs[1] @ self.get(p + "attn_k.weight").T, self.get(p + "attn_k_conv.weight"), dyn_k)
        v = self.convolve(inputs[2] @ self.get(p + "attn_v.weight").T, self.get(p + "attn_v_conv.weight"), dyn_v)
        r = (inputs[0] @ self.get(p + "attn_rel.weight").T).reshape(t_len, m.HEADS, m.N_REL)
        k = k.reshape(t_len, m.KV_HEADS, m.HEAD_DIM)
        v = v.reshape(t_len, m.KV_HEADS, m.HEAD_DIM)
        q = self.clip(q * self.get(p + "attn_q_clip.weight"), m.QK_CLIP)
        k = self.clip(k, m.QK_CLIP)
        v = rms(v, m.EPS)
        r = self.clip(r * self.get(p + "attn_rel_clip.weight"), m.REL_CLIP)
        if not sliding:
            tau = 1 + m.LOG_ALPHA * np.log(np.maximum(1.0, (positions + 1) / m.LOG_FLOOR))
            q = q * tau[:, None, None]
            r = r * tau[:, None, None]
        sinks = inputs[0] @ self.get(p + "attn_sink_proj.weight").T  # [T, H]
        rel_bias = self.get(p + "attn_rel_bias.weight")  # [extent, N_REL]
        extent = rel_bias.shape[0]
        table = np.einsum("dj,thj->thd", rel_bias, r)
        table = np.concatenate([table, np.zeros((t_len, m.HEADS, 1))], axis=-1)
        group = m.HEADS // m.KV_HEADS
        out = np.zeros((t_len, m.HEADS, m.HEAD_DIM))
        for t in range(t_len):
            key_positions, present = self.keys_seen_by(t, sliding)
            d = positions[t] - key_positions
            keep = present & (d < m.WINDOW if sliding else np.ones_like(d, dtype=bool))
            idx = np.where((d >= 0) & (d < extent), d, extent)
            for h in range(m.HEADS):
                kv = h // group
                logits = k[: t + 1, kv] @ q[t, h] / np.sqrt(m.HEAD_DIM)
                logits = logits + table[t, h, idx] - sinks[t, h]
                logits = np.where(keep, logits, -np.inf)
                top = max(logits.max(), 0.0)
                e = np.exp(logits - top)
                out[t, h] = e @ v[: t + 1, kv] / (e.sum() + np.exp(-top))
        out = out.reshape(t_len, -1) * sigmoid(inputs[0] @ self.get(p + "attn_gate.weight").T)
        proj = out @ self.get(p + "attn_output.weight").T
        return self.convolve(proj, self.get(p + "attn_post_conv.weight"), None)

    def moe(self, i: int, x: np.ndarray) -> np.ndarray:
        p = f"blk.{i}."
        router = self.get(p + "ffn_gate_inp.weight")
        bias = self.get(p + "exp_probs_b.bias")
        gate_up = self.w[p + "ffn_gate_up_exps.weight"]  # [E, 2FF, DIM] float32
        down = self.w[p + "ffn_down_exps.weight"]  # [E, DIM, FF]
        gu_scale = self.get(p + "ffn_gate_up_exps.scale") if self.has(p + "ffn_gate_up_exps.scale") else np.ones(m.EXPERTS)
        d_scale = self.get(p + "ffn_down_exps.scale") if self.has(p + "ffn_down_exps.scale") else np.ones(m.EXPERTS)
        out = np.zeros_like(x)
        for t, row in enumerate(x):
            probs = sigmoid(router @ row)
            score = probs + bias
            ranked = np.sort(score)[::-1]
            self.selection_margin = min(self.selection_margin, ranked[m.USED - 1] - ranked[m.USED])
            chosen = np.argsort(-score, kind="stable")[: m.USED]
            weights = probs[chosen] / (probs[chosen].sum() + EXPERT_NORM_EPS) * m.WEIGHTS_SCALE
            for e, we in zip(chosen, weights):
                gu = gate_up[e].astype(np.float64) @ row * gu_scale[e]
                g, u = gu[: m.FF], gu[m.FF :]
                act = m.SITU_BETA * np.tanh(g / m.SITU_BETA) * sigmoid(g)
                act *= m.SITU_LINEAR_BETA * np.tanh(u / m.SITU_LINEAR_BETA)
                out[t] += we * d_scale[e] * (down[e].astype(np.float64) @ act)
        return out

    def layer(self, i: int, cur, blocks: list, positions, messages=None):
        """One layer application (physical layer i); blocks is updated."""
        p, sliding = f"blk.{i}.", m.SLIDING[i]
        inp_sa = cur
        inputs = [cur, cur, cur]
        if self.has(p + "attn_res_query.weight"):
            mixed = self.mix(blocks, cur, self.get(p + "attn_res_query.weight"))
            inputs = [mixed[:, 0 if sliding else j] for j in range(3)]
        if messages is not None:
            inputs = [self.control(inputs[j], messages[:, j], p, c) for j, c in enumerate("qkv")]
        if sliding:
            inputs = [norm(x, self.get(p + "attn_norm.weight")) for x in inputs]
        else:
            inputs = [
                norm(inputs[j], self.get(p + f"attn_{c}_inp_norm.weight")) for j, c in enumerate("qkv")
            ]
        cur = self.attention(i, inputs, positions)
        if i % m.BLOCK == 0:
            blocks.append(inp_sa)
        else:
            cur = inp_sa + cur
        ffn_inp = cur
        x = self.mix(blocks, cur, self.get(p + "ffn_res_query.weight"))[:, 0]
        if messages is not None:
            x = self.control(x, messages[:, 3], p, "ffn")
        x = norm(x, self.get(p + "ffn_norm.weight"))
        moe = self.moe(i, x)
        return ffn_inp + self.convolve(moe, self.get(p + "ffn_post_conv.weight"), None)

    def coda(self, cur, blocks: list, positions) -> np.ndarray:
        """Epilogue layers and the output head: capped logits of every row."""
        blocks = list(blocks)
        for i in range(m.LOOP_END, m.LAYERS):
            cur = self.layer(i, cur, blocks, positions)
        x = self.mix(blocks, cur, self.get("output_res_query.weight"))[:, 0]
        x = norm(x, self.get("output_norm.weight"))
        logits = x @ self.get("output.weight").T
        return (m.SOFTCAP * np.tanh(logits / m.SOFTCAP))[:, : m.VOCAB_UNPADDED]

    def contrasted(self, first, last, positions, mode: str, omega: float, at: int, sure: float = 1) -> np.ndarray:
        """LoopCD (arXiv 2610.02185) on the rows from `at` on. first, last:
        (stream, blocks) after the first and the last loop pass. sure: rows whose
        two best tokens are further apart than this stay as they are (logits)."""
        streams = [np.stack([a, *b]) for (a, b) in (first, last)]  # [1 + blocks, T, D]
        if mode == "hidden":
            moved = streams[1].copy()
            moved[:, at:] += omega * (streams[1] - streams[0])[:, at:]
            return self.coda(moved[0], list(moved[1:]), positions)
        logits = self.coda(last[0], last[1], positions)
        out = logits.copy()
        self.early_logits = np.full_like(logits, np.nan)
        for t in range(at, len(positions)):
            if lead(logits[t]) > sure:
                continue
            # Only row t comes from the first pass; the past is the real one.
            early = streams[1][:, : t + 1].copy()
            early[:, t] = streams[0][:, t]
            z1 = self.coda(early[0], list(early[1:]), positions[: t + 1])[t]
            self.early_logits[t] = z1
            out[t] = logits[t] + omega * (1 - lead(logits[t])) * (logits[t] - z1)
        return out

    def forward(self, tokens: list[int], drop: tuple[int, int, int] | None = None,
                contrast: tuple | None = None, return_passes: bool = False) -> np.ndarray:
        """Logits [len(tokens), VOCAB_UNPADDED] after each position. drop =
        (at, first, count): after the first `at` tokens, positions
        [first, first + count) are forgotten and later ones move back.
        contrast = (mode, omega, at[, sure]): see contrasted()."""
        self.drop = drop
        positions = np.arange(len(tokens))
        if drop is not None:
            positions[drop[0] :] -= drop[2]
        cur = norm(self.get("token_embd.weight")[tokens], self.get("token_embd_norm.weight"))
        blocks: list[np.ndarray] = []
        for i in range(m.LOOP_START):
            cur = self.layer(i, cur, blocks, positions)
        prelude, prelude_blocks = cur, list(blocks)
        first = second = None
        for pass_index in range(m.LOOP_COUNT):
            bank = bank_out = None
            if pass_index > 0:
                bank = blocks[len(prelude_blocks) + 1 :]
                bank_out = cur
                cur, blocks = prelude, list(prelude_blocks)
            for i in range(m.LOOP_START, m.LOOP_END):
                messages = None
                if pass_index > 0:
                    messages = self.mix(bank, bank_out, self.get(f"blk.{i}.loop_msg_query.weight"))
                cur = self.layer(i, cur, blocks, positions, messages)
            if pass_index == 0:
                first = cur, list(blocks)
            elif pass_index == 1:
                second = cur, list(blocks)
        if return_passes:
            streams = [np.stack([a, *b]) for (a, b) in (first, second, (cur, blocks))]
            t = len(positions) - 1
            z3 = self.coda(cur, blocks, positions)[t]
            e1 = streams[2].copy()
            e1[:, t] = streams[0][:, t]
            e2 = streams[2].copy()
            e2[:, t] = streams[1][:, t]
            return (
                self.coda(e1[0], list(e1[1:]), positions)[t],
                self.coda(e2[0], list(e2[1:]), positions)[t],
                z3,
            )
        if contrast is not None:
            return self.contrasted(first, (cur, blocks), positions, *contrast)
        return self.coda(cur, blocks, positions)
