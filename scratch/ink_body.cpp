InitStatus Inkling2::AllocateTensors(Allocator& allocator) {
  backend::Backend& b = *backend_;
  const Inkling2Config& c = config_;
  const int64_t batch = max_batch_;
  const int64_t q_cols = c.heads * c.head_dim;
  const int64_t kv_cols = c.kv_heads * c.head_dim;
  bool ok = true;
  const auto tensor = [&](int64_t rows, int64_t cols) {
    const backend::Tensor t = b.Allocate(rows, cols);
    ok = ok && t.valid();
    return t;
  };
  const auto cache = [&](int64_t rows, int64_t cols) {
    const backend::Tensor t = b.AllocateKv(rows, cols);
    ok = ok && t.valid();
    return t;
  };
  x_ = tensor(batch, c.dim);
  embed_rows_ = tensor(batch, c.dim);
  stack_ = tensor(kMaxBlocks * batch, c.dim);
  mixed_ = tensor(kInputs * batch, c.dim);
  ctl_ = tensor(kInputs * batch, c.dim);
  messages_ = tensor(kControllers * batch, c.dim);
  bank_ = tensor(kMaxBlocks * batch, c.dim);
  bank_out_ = tensor(batch, c.dim);
  prelude_x_ = tensor(batch, c.dim);
  q_ = tensor(batch, q_cols);
  k_raw_ = tensor(batch, kv_cols);
  v_raw_ = tensor(batch, kv_cols);
  k_ = tensor(batch, kv_cols);
  v_ = tensor(batch, kv_cols);
  k_dyn_ = tensor(batch, c.kv_heads * c.conv);
  v_dyn_ = tensor(batch, c.kv_heads * c.conv);
  r_ = tensor(batch, c.heads * c.n_rel);
  sinks_ = tensor(batch, c.heads);
  gate_ = tensor(batch, q_cols);
  attention_ = tensor(batch, q_cols);
  proj_ = tensor(batch, c.dim);
  ffn_in_ = tensor(batch, c.dim);
  moe_out_ = tensor(batch, c.dim);
  logits_ = tensor(1, c.vocab);
  // Slot s applies physical layer s (s < layers) or a loop core layer.
  const int64_t core = c.loop_end - c.loop_start;
  for (int64_t s = 0; s < c.applications(); ++s) {
    const int64_t layer =
        s < c.layers ? s : c.loop_start + (s - c.layers) % core;
    const bool sliding = c.sliding[layer];
    // A sliding layer keeps the window plus one chunk (ring); a full one
    // every position.
    const int64_t rows = sliding ? c.window + batch : int64_t(max_context_);
    Slot& slot = slots_[uint64_t(s)];
    slot.keys = cache(rows, kv_cols);
    slot.values = cache(rows, kv_cols);
    slot.k_state = tensor(c.conv - 1, kv_cols);
    slot.v_state = tensor(c.conv - 1, kv_cols);
    slot.attn_state = tensor(c.conv - 1, c.dim);
    slot.ffn_state = tensor(c.conv - 1, c.dim);
  }
  if (!ok) return InitStatus::kOutOfMemory;
  logits_host_ = AllocateSpan<float>(allocator, uint64_t(c.vocab_unpadded));
  zeros_ = AllocateSpan<float>(allocator, uint64_t((c.conv - 1) * c.dim));
  if (logits_host_.empty() || zeros_.empty()) return InitStatus::kOutOfMemory;
  return InitStatus::kOk;
}

void Inkling2::ResetStates() {
  // KV rows need no clearing: attention reads only positions already written.
  for (const Slot& s : slots_) {
    for (const backend::Tensor& t :
         {s.k_state, s.v_state, s.attn_state, s.ffn_state}) {
      backend_->Upload(t, zeros_.Sub(0, uint64_t(t.size())));
    }
  }
}

void Inkling2::PushBlock(int64_t n) {
  backend_->CopyRows(x_, n, {stack_, blocks_ * max_batch_});
  ++blocks_;
}

void Inkling2::ApplyLayer(const Visit& visit, int64_t n, int32_t first_position,
                          bool messages) {
  backend::Backend& b = *backend_;
  const Inkling2Config& c = config_;
  const Layer& l = layers_[uint64_t(visit.layer)];
  const Slot& s = slots_[uint64_t(visit.slot)];
  const int64_t batch = max_batch_;
  using backend::Output;
  using backend::Rows;
  using backend::Tensor;

  // Cross-pass messages for the Q, K, V and FFN controllers.
  if (messages) {
    b.DepthMix(bank_, bank_blocks_, batch, bank_out_, n, l.msg_query, kMixEps,
               messages_, batch);
  }
  // Attention inputs: the depth mix (one query, or Q/K/V on full layers).
  Rows in[kInputs] = {{x_, 0}, {x_, 0}, {x_, 0}};
  if (l.attn_res_query.rows != 0) {
    b.DepthMix(stack_, blocks_, batch, x_, n, l.attn_res_query, kMixEps,
               mixed_, batch);
    for (int64_t j = 0; j < kInputs; ++j) {
      in[j] = {mixed_, (l.sliding ? 0 : j) * batch};
    }
  }
  if (messages) {
    for (int j = 0; j < kInputs; ++j) {
      const Rows out{ctl_, j * batch};
      b.LoopControl(in[j], {messages_, j * batch}, n, l.ctrl_down[j],
                    l.ctrl_gain[j], l.ctrl_forget[j], kMixEps, out);
      in[j] = out;
    }
  }
  const backend::Norm nq = NormOf(l.sliding ? l.attn_norm : l.q_norm);
  const backend::Norm nk = NormOf(l.sliding ? l.attn_norm : l.k_norm);
  const backend::Norm nv = NormOf(l.sliding ? l.attn_norm : l.v_norm);

  // Projections.
  b.Linear(l.q, in[0], n, nq, Output::kOverwrite, {q_});
  b.Linear(l.rel, in[0], n, nq, Output::kOverwrite, {r_});
  b.Linear(l.sink, in[0], n, nq, Output::kOverwrite, {sinks_});
  b.Linear(l.gate, in[0], n, nq, Output::kOverwrite, {gate_});
  b.Linear(l.k, in[1], n, nk, Output::kOverwrite, {k_raw_});
  b.Linear(l.v, in[2], n, nv, Output::kOverwrite, {v_raw_});
  Tensor k_dyn{}, v_dyn{};
  if (!l.sliding) {
    b.Linear(l.k_conv_proj, in[1], n, nk, Output::kOverwrite, {k_dyn_});
    b.Linear(l.v_conv_proj, in[2], n, nv, Output::kOverwrite, {v_dyn_});
    k_dyn = k_dyn_;
    v_dyn = v_dyn_;
  }
  b.ShortConv(k_raw_, n, l.k_conv, k_dyn, c.head_dim, s.k_state, Tensor{},
              {k_});
  b.ShortConv(v_raw_, n, l.v_conv, v_dyn, c.head_dim, s.v_state, Tensor{},
              {v_});

  // Clipping, the KV cache, attention, gate, output projection.
  const backend::ClipShape clip{c.heads,
                                c.kv_heads,
                                c.n_rel,
                                float(c.qk_clip),
                                float(c.rel_clip),
                                float(c.eps),
                                !l.sliding,
                                float(c.log_alpha),
                                float(c.log_floor)};
  b.ClipQKV(q_, r_, k_, v_, n, l.q_clip, l.rel_clip, clip, first_position,
            s.keys, s.values);
  const backend::RelAttentionShape attention{
      c.heads,
      c.kv_heads,
      c.n_rel,
      l.sliding ? c.window : c.extent,
      l.sliding ? c.window : 0,
      1.0f / Sqrt(float(c.head_dim))};
  b.RelAttention(q_, r_, sinks_, n, s.keys, s.values, l.rel_bias, attention,
                 first_position, attention_);
  b.SigmoidGate(attention_, n, {gate_, 0, c.head_dim}, c.head_dim);
  b.Linear(l.out, {attention_}, n, backend::Norm::None(), Output::kOverwrite,
           {proj_});

  // Residual, or a new block: its input joins the stack, the stream restarts.
  if (visit.layer % c.block_size == 0) {
    PushBlock(n);
    b.ShortConv(proj_, n, l.attn_post_conv, Tensor{}, c.dim, s.attn_state,
                Tensor{}, {x_});
  } else {
    b.ShortConv(proj_, n, l.attn_post_conv, Tensor{}, c.dim, s.attn_state, x_,
                {x_});
  }

  // MoE FFN on the depth mix.
  b.DepthMix(stack_, blocks_, batch, x_, n, l.ffn_res_query, kMixEps, ffn_in_,
             batch);
  if (messages) {
    b.LoopControl({ffn_in_}, {messages_, kInputs * batch}, n,
                  l.ctrl_down[kInputs], l.ctrl_gain[kInputs],
                  l.ctrl_forget[kInputs], kMixEps, {ffn_in_});
  }
  const backend::MoeShape moe{c.experts,
                              c.used,
                              c.ff,
                              float(c.weights_scale),
                              float(c.situ_beta),
                              float(c.situ_linear_beta)};
  b.MoeFfn(ffn_in_, n, NormOf(l.ffn_norm), l.router, l.probs_bias, l.gate_up,
           l.gate_up_scale, l.down, l.down_scale, moe, Output::kOverwrite,
           {moe_out_});
  b.ShortConv(moe_out_, n, l.ffn_post_conv, Tensor{}, c.dim, s.ffn_state, x_,
              {x_});
}

void Inkling2::Chunk(Span<const int32_t> tokens, int32_t first_position) {
  backend::Backend& b = *backend_;
  const Inkling2Config& c = config_;
  const int64_t n = int64_t(tokens.size);
  b.Embed(embed_, tokens, embed_rows_);
  b.RmsNormRows(embed_rows_, n, NormOf(embed_norm_), {x_});
  blocks_ = 0;
  for (int64_t i = 0; i < c.loop_start; ++i) {
    ApplyLayer({i, i, 0}, n, first_position, false);
  }
  const int64_t core = c.loop_end - c.loop_start;
  const int64_t prelude_blocks = blocks_;
  if (core > 0) b.CopyRows(x_, n, {prelude_x_});
  for (int64_t pass = 0; pass < c.loop_count && core > 0; ++pass) {
    if (pass > 0) {
      // The bank: the previous pass's blocks after its first, and its output.
      bank_blocks_ = blocks_ - (prelude_blocks + 1);
      for (int64_t j = 0; j < bank_blocks_; ++j) {
        b.CopyRowRange({stack_, (prelude_blocks + 1 + j) * max_batch_}, n,
                       {bank_, j * max_batch_});
      }
      b.CopyRows(x_, n, {bank_out_});
      b.CopyRows(prelude_x_, n, {x_});
      blocks_ = prelude_blocks;
    }
    for (int64_t i = c.loop_start; i < c.loop_end; ++i) {
      const int64_t slot =
          pass == 0 ? i : c.layers + (pass - 1) * core + (i - c.loop_start);
      ApplyLayer({i, slot, pass}, n, first_position, pass > 0);
    }
  }
  for (int64_t i = c.loop_end; i < c.layers; ++i) {
    ApplyLayer({i, i, 0}, n, first_position, false);
  }
  last_row_ = int32_t(n - 1);
}

int32_t Inkling2::Forward(Span<const int32_t> tokens, int32_t first_position) {
  if (tokens.empty() || first_position < 0 ||
      (first_position != 0 && first_position != next_position_) ||
      int64_t(first_position) + int64_t(tokens.size) > max_context_) {
    return kInvalidInput;
  }
  for (const int32_t token : tokens) {
    if (token < 0 || token >= config_.vocab_unpadded) return kInvalidInput;
  }
  if (first_position == 0) ResetStates();
  for (uint64_t done = 0; done < tokens.size;) {
    const uint64_t left = tokens.size - done;
    const uint64_t count =
        left < uint64_t(max_batch_) ? left : uint64_t(max_batch_);
    Chunk(tokens.Sub(done, count), first_position + int32_t(done));
    done += count;
  }
  next_position_ = first_position + int32_t(tokens.size);
  backend::Backend& b = *backend_;
  // The output depth mix of the last token only, then lm_head and softcap.
  b.DepthMix(stack_, blocks_, max_batch_, x_, last_row_ + 1,
             output_res_query_, kMixEps, mixed_, max_batch_);
  b.Linear(output_, {mixed_, last_row_}, 1, NormOf(output_norm_),
           backend::Output::kOverwrite, {logits_});
  if (config_.softcap > 0) {
    b.Softcap(logits_, config_.vocab_unpadded, float(config_.softcap));
  }
  // Only the unpadded vocabulary: padded rows are zero and could win.
  return b.Argmax({logits_.id, 1, config_.vocab_unpadded}, 0);
}

Span<const float> Inkling2::Logits() {
  backend_->Read({logits_.id, 1, config_.vocab_unpadded}, 0, logits_host_);
  return logits_host_;
}
