"""One-off edit: Inkling2 chained decode (ARCHITECTURE 5.3.10)."""


def rep(path, a, b, count=1):
    s = open(path).read()
    assert s.count(a) == count, (path, a)
    open(path, "w").write(s.replace(a, b))


IH = "core/models/inkling2.h"
rep(IH, """  [[nodiscard]] bool RestoreState(Span<const uint8_t> src,
                                  int32_t position) override;

 private:""", """  [[nodiscard]] bool RestoreState(Span<const uint8_t> src,
                                  int32_t position) override;
  [[nodiscard]] bool CanChain() const override;
  [[nodiscard]] bool ChainStep(int32_t position) override;
  [[nodiscard]] int32_t ChainWait() override;

 private:
  // Decode steps queued at once by ChainStep (ARCHITECTURE 5.3.10): fewer
  // than the backend's device token ring (4 slots).
  static constexpr int kMaxChain = 3;
""")
rep(IH, """  void Chunk(Span<const int32_t> tokens, int32_t first_position);""",
    """  /// Embeds tokens (or, when tokens is empty, one row from the device
  /// token) and runs all layer applications on n rows.
  void Chunk(Span<const int32_t> tokens, int64_t n, int32_t first_position);
  /// Output head of the last chunk's last row: depth mix, lm_head, softcap.
  void Head();""")
rep(IH, """  int32_t last_row_ = 0;
};""", """  int32_t last_row_ = 0;
  // Queued chained steps, oldest at chain_head_ (a ring of kMaxChain).
  backend::StepTicket chain_[kMaxChain] = {};
  int chain_head_ = 0, chain_count_ = 0;
};""")

IC = "core/models/inkling2.cpp"
rep(IC, """void Inkling2::Chunk(Span<const int32_t> tokens, int32_t first_position) {
  backend::Backend& b = *backend_;
  const Inkling2Config& c = config_;
  const int64_t n = int64_t(tokens.size);
  b.Embed(embed_, tokens, embed_rows_);""", """void Inkling2::Chunk(Span<const int32_t> tokens, int64_t n,
                     int32_t first_position) {
  backend::Backend& b = *backend_;
  const Inkling2Config& c = config_;
  if (tokens.empty()) {
    b.EmbedFromDevice(embed_, embed_rows_);
  } else {
    b.Embed(embed_, tokens, embed_rows_);
  }""")
rep(IC, """    Chunk(tokens.Sub(done, count), first_position + int32_t(done));""",
    """    Chunk(tokens.Sub(done, count), int64_t(count),
          first_position + int32_t(done));""")
rep(IC, """  next_position_ = first_position + int32_t(tokens.size);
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
}""", """  next_position_ = first_position + int32_t(tokens.size);
  chain_head_ = chain_count_ = 0;  // a Forward ends any chain
  Head();
  backend::Backend& b = *backend_;
  const backend::Tensor row{logits_.id, 1, config_.vocab_unpadded};
  if (b.Supports(backend::Feature::kDeviceTokens)) {
    // The token also stays on the device for a following ChainStep.
    b.ArgmaxToDevice(row, 0);
    return b.WaitToken(b.SubmitStep());
  }
  return b.Argmax(row, 0);
}

void Inkling2::Head() {
  backend::Backend& b = *backend_;
  // The output depth mix of the last token only, then lm_head and softcap.
  b.DepthMix(stack_, blocks_, max_batch_, x_, last_row_ + 1,
             output_res_query_, kMixEps, mixed_, max_batch_);
  b.Linear(output_, {mixed_, last_row_}, 1, NormOf(output_norm_),
           backend::Output::kOverwrite, {logits_});
  if (config_.softcap > 0) {
    b.Softcap(logits_, config_.vocab_unpadded, float(config_.softcap));
  }
  // Only the unpadded vocabulary (argmax): padded rows are zero and could win.
}

bool Inkling2::CanChain() const {
  return backend_->Supports(backend::Feature::kDeviceTokens) &&
         backend_->CanEmbedFromDevice(embed_.type);
}

bool Inkling2::ChainStep(int32_t position) {
  if (!CanChain() || chain_count_ == kMaxChain || position <= 0 ||
      position != next_position_ || position >= max_context_) {
    return false;
  }
  Chunk({}, 1, position);
  next_position_ = position + 1;
  Head();
  backend::Backend& b = *backend_;
  b.ArgmaxToDevice({logits_.id, 1, config_.vocab_unpadded}, 0);
  chain_[(chain_head_ + chain_count_) % kMaxChain] = b.SubmitStep();
  ++chain_count_;
  return true;
}

int32_t Inkling2::ChainWait() {
  if (chain_count_ == 0) return kInvalidInput;
  const backend::StepTicket ticket = chain_[chain_head_];
  chain_head_ = (chain_head_ + 1) % kMaxChain;
  --chain_count_;
  return backend_->WaitToken(ticket);
}""")
print("inkling ok")
