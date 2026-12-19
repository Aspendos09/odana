"""One-off edit: CLI generation and --bench tg use chained decode
(ARCHITECTURE 5.3.10) through one helper, DecodeGreedy."""


def rep(path, a, b, count=1):
    s = open(path).read()
    assert s.count(a) == count, (path, a)
    open(path, "w").write(s.replace(a, b))


C = "native/cli.cpp"
rep(C, """void PrintBenchProfiles(odana::engine::Engine& model,""", """/// Greedy decode after `next` (the token the last Forward picked) from
/// `position`: at most max_steps steps, each fed the previous token.
/// keep(token) runs for every token before it is fed (print it there) and
/// returns false to stop; itl_ms, when given, gets each step's latency.
/// Chained (ARCHITECTURE 5.3.10) when the model can: the step after the one
/// being waited for is already queued, so one extra step may run at the end.
/// Returns the steps run.
template <class Keep>
int DecodeGreedy(odana::engine::Engine& model, int32_t next, int32_t position,
                 int max_steps, Keep&& keep,
                 std::vector<double>* itl_ms = nullptr) {
  const bool chain = model.CanChain();
  int steps = 0, queued = 0;
  auto last = std::chrono::steady_clock::now();
  while (steps < max_steps && next >= 0 && keep(next)) {
    if (chain) {
      // Queue this step and the following one, then wait for this one.
      while (queued < max_steps && queued <= steps + 1 &&
             model.ChainStep(position + queued)) {
        ++queued;
      }
      next = queued > steps ? model.ChainWait() : -1;
    } else {
      next = model.Step(next, position + steps);
    }
    ++steps;
    if (itl_ms != nullptr) {
      itl_ms->push_back(Seconds(last) * 1000.0);
      last = std::chrono::steady_clock::now();
    }
  }
  return steps;
}

void PrintBenchProfiles(odana::engine::Engine& model,""")
rep(C, """  for (int r = 0; r < kReps; ++r) {
    int32_t cur = 100;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kGenN; ++i) {
      const auto s0 = std::chrono::steady_clock::now();
      cur = model.Step(cur, i);
      itl_ms.push_back(Seconds(s0) * 1000.0);
    }
    tg_ts.push_back(double(kGenN) / Seconds(t0));
  }""", """  const auto always = [](int32_t) { return true; };
  for (int r = 0; r < kReps; ++r) {
    // Token 100 at position 0, then kGenN - 1 greedy steps.
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t first = model.Forward(std::vector<int32_t>{100}, 0);
    itl_ms.push_back(Seconds(t0) * 1000.0);
    (void)DecodeGreedy(model, first, 1, kGenN - 1, always, &itl_ms);
    tg_ts.push_back(double(kGenN) / Seconds(t0));
  }""")
rep(C, """    (void)model.Forward(depth_ids, 0);
    int32_t cur = 100;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kGenN; ++i) cur = model.Step(cur, bench_depth + i);
    tg_d_ts.push_back(double(kGenN) / Seconds(t0));""", """    (void)model.Forward(depth_ids, 0);
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t first =
        model.Forward(std::vector<int32_t>{100}, int32_t(bench_depth));
    (void)DecodeGreedy(model, first, int32_t(bench_depth) + 1, kGenN - 1,
                       always);
    tg_d_ts.push_back(double(kGenN) / Seconds(t0));""")
rep(C, """  int generated = 0;
  while (generated < max_new && next != model.tokenizer().eos() &&
         next != kImEnd && next >= 0) {
    std::fputs(model.tokenizer().Decode(next).c_str(), stdout);
    std::fflush(stdout);
    next = model.Step(next, position++);
    ++generated;
  }""", """  const int generated = DecodeGreedy(
      model, next, position, max_new, [&](int32_t token) {
        if (token == model.tokenizer().eos() || token == kImEnd) return false;
        std::fputs(model.tokenizer().Decode(token).c_str(), stdout);
        std::fflush(stdout);
        return true;
      });""")
print("cli ok")
