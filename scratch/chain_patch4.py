"""One-off edit: engine chain API and odana_eval --chain (ARCHITECTURE 5.3.10)."""


def rep(path, a, b, count=1):
    s = open(path).read()
    assert s.count(a) == count, (path, a)
    open(path, "w").write(s.replace(a, b))


E = "native/engine/engine.h"
rep(E, """  [[nodiscard]] int32_t Step(int32_t token, int32_t position) {
    return model_->Step(token, position);
  }""", """  [[nodiscard]] int32_t Step(int32_t token, int32_t position) {
    return model_->Step(token, position);
  }
  // Chained greedy decode (Model::CanChain, ARCHITECTURE 5.3.10).
  [[nodiscard]] bool CanChain() const { return model_->CanChain(); }
  [[nodiscard]] bool ChainStep(int32_t position) {
    return model_->ChainStep(position);
  }
  [[nodiscard]] int32_t ChainWait() { return model_->ChainWait(); }
  /// Vulkan host waits since ResetHostWaits: {waits, overlapped} (zeros on
  /// the CPU backend).
  [[nodiscard]] std::pair<int64_t, int64_t> HostWaits() const {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) {
      const auto w = vk_backend_->host_waits();
      return {w.waits, w.overlapped};
    }
#endif
    return {0, 0};
  }
  void ResetHostWaits() {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) vk_backend_->ResetHostWaits();
#endif
  }""")

V = "native/eval.cpp"
rep(V, """// Usage: odana_eval MODEL.gguf IDS STEPS OUT.bin [--vulkan] [--fast]""",
    """// Usage: odana_eval MODEL.gguf IDS STEPS OUT.bin [--vulkan] [--fast] [--chain]""")
rep(V, """// Prints "tokens: a,b,..." (the STEPS + 1 greedy tokens) and "backend: ...".""",
    """// Prints "tokens: a,b,..." (the STEPS + 1 greedy tokens) and "backend: ...".
// --chain: chained decode (ARCHITECTURE 5.3.10): the host queues step i + 1
// before it waits for step i; OUT.bin then holds only the prompt's row, and
// "host waits: W overlapped: O" counts the decode's host waits.""")
rep(V, """                 "usage: %s MODEL.gguf IDS STEPS OUT.bin [--vulkan] [--fast]\\n",""",
    """                 "usage: %s MODEL.gguf IDS STEPS OUT.bin [--vulkan] [--fast] "
                 "[--chain]\\n",""")
rep(V, """  bool use_vulkan = false, fast = false;
  for (int i = 5; i < argc; ++i) {""", """  bool use_vulkan = false, fast = false, chain = false;
  for (int i = 5; i < argc; ++i) {
    chain = chain || std::strcmp(argv[i], "--chain") == 0;""")
rep(V, """  std::string tokens;
  int32_t token = engine.Forward(ids, 0);
  int32_t position = int32_t(ids.size());
  for (int step = 0;; ++step) {""", """  std::string tokens;
  int32_t token = engine.Forward(ids, 0);
  int32_t position = int32_t(ids.size());
  if (chain) return RunChained(engine, token, position, steps, out);
  for (int step = 0;; ++step) {""")
rep(V, """}  // namespace

int main(""", """/// --chain: STEPS chained steps after the prompt's token `first`, at most
/// two queued; writes the prompt's logits row and prints tokens and waits.
int RunChained(odana::engine::Engine& engine, int32_t first, int32_t position,
               int steps, FILE* out) {
  if (!engine.CanChain()) {
    std::fprintf(stderr, "chained decode unsupported\\n");
    return 1;
  }
  const auto logits = engine.Logits();
  std::fwrite(logits.data(), sizeof(float), logits.size(), out);
  std::fclose(out);
  std::string tokens = std::to_string(first);
  engine.ResetHostWaits();
  int queued = 0;
  for (int step = 1; step <= steps; ++step) {
    // Keep one step ahead: queue step + 1 before waiting for step.
    while (queued < steps && queued < step + 1) {
      if (!engine.ChainStep(position++)) {
        std::fprintf(stderr, "chain step failed at %d\\n", queued);
        return 1;
      }
      ++queued;
    }
    const int32_t token = engine.ChainWait();
    if (token < 0) {
      std::fprintf(stderr, "chain wait failed at step %d\\n", step);
      return 1;
    }
    tokens += "," + std::to_string(token);
  }
  const auto [waits, overlapped] = engine.HostWaits();
  std::printf("backend: %s\\ntokens: %s\\nhost waits: %lld overlapped: %lld\\n",
              engine.backend_info().c_str(), tokens.c_str(),
              static_cast<long long>(waits),
              static_cast<long long>(overlapped));
  return 0;
}

}  // namespace

int main(""")
print("engine/eval ok")
