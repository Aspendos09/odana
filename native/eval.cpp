// odana_eval: runs a model on token ids and writes its logits, for tests that
// compare a whole model with an oracle on the real GPU (ARCHITECTURE 5.3.8
// step 4).
//
// Usage: odana_eval MODEL.gguf IDS STEPS OUT.bin [--vulkan] [--fast] [--chain]
//   IDS     comma-separated prompt token ids
//   STEPS   greedy decode steps after the prompt
//   OUT.bin written: (STEPS + 1) rows of vocab float32 logits: after the
//           prompt, then after each step's token
// Prints "tokens: a,b,..." (the STEPS + 1 greedy tokens) and "backend: ...".
// --chain: chained decode (ARCHITECTURE 5.3.10): the host queues step i + 1
// before it waits for step i; OUT.bin then holds only the prompt's row, and
// "host waits: W overlapped: O" counts the decode's host waits.
//        odana_eval MODEL.gguf --session [--vulkan] [--fast]
// --session: JSON requests on stdin, replies on stdout (eval_session.h).
// ODANA_MAX_CONTEXT and ODANA_MAX_BATCH apply as in the engine.
// Leaves to others: the expected values (the Python tests).
//
// Extending: teacher forcing (given continuation ids) is another argument.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "engine/engine.h"
#include "eval_session.h"

namespace {

/// "1,2,3" -> {1, 2, 3}.
std::vector<int32_t> ParseIds(const char* text) {
  std::vector<int32_t> ids;
  for (const char* p = text; *p != '\0';) {
    char* end = nullptr;
    ids.push_back(int32_t(std::strtol(p, &end, 10)));
    if (end == p) break;
    p = (*end == ',') ? end + 1 : end;
  }
  return ids;
}

/// --chain: STEPS chained steps after the prompt's token `first`, at most
/// two queued; writes the prompt's logits row and prints tokens and waits.
int RunChained(odana::engine::Engine& engine, int32_t first, int32_t position,
               int steps, FILE* out) {
  if (!engine.CanChain()) {
    std::fprintf(stderr, "chained decode unsupported\n");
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
        std::fprintf(stderr, "chain step failed at %d\n", queued);
        return 1;
      }
      ++queued;
    }
    const int32_t token = engine.ChainWait();
    if (token < 0) {
      std::fprintf(stderr, "chain wait failed at step %d\n", step);
      return 1;
    }
    tokens += "," + std::to_string(token);
  }
  const auto [waits, overlapped] = engine.HostWaits();
  std::printf("backend: %s\ntokens: %s\nhost waits: %lld overlapped: %lld\n",
              engine.backend_info().c_str(), tokens.c_str(),
              static_cast<long long>(waits),
              static_cast<long long>(overlapped));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const bool session = argc >= 3 && std::strcmp(argv[2], "--session") == 0;
  if (argc < 5 && !session) {
    std::fprintf(stderr,
                 "usage: %s MODEL.gguf IDS STEPS OUT.bin [--vulkan] [--fast] "
                 "[--chain]\n",
                 argv[0]);
    return 2;
  }
  bool use_vulkan = false, fast = false, chain = false;
  for (int i = session ? 3 : 5; i < argc; ++i) {
    chain = chain || std::strcmp(argv[i], "--chain") == 0;
    use_vulkan = use_vulkan || std::strcmp(argv[i], "--vulkan") == 0;
    fast = fast || std::strcmp(argv[i], "--fast") == 0;
  }
  static odana::engine::Engine engine;  // large: keep it off the stack
  if (std::string err = engine.Load(argv[1], use_vulkan, fast); !err.empty()) {
    std::fprintf(stderr, "load failed: %s\n", err.c_str());
    return 1;
  }
  if (session) return odana::eval::Session(engine).Run();
  const std::vector<int32_t> ids = ParseIds(argv[2]);
  const int steps = std::atoi(argv[3]);
  if (steps < 0 || ids.empty()) {
    std::fprintf(stderr, "bad ids or steps\n");
    return 1;
  }
  FILE* out = std::fopen(argv[4], "wb");
  if (out == nullptr) {
    std::fprintf(stderr, "bad output path\n");
    return 1;
  }
  std::string tokens;
  int32_t token = engine.Forward(ids, 0);
  int32_t position = int32_t(ids.size());
  if (chain) return RunChained(engine, token, position, steps, out);
  for (int step = 0;; ++step) {
    if (token < 0) {
      std::fprintf(stderr, "forward failed at step %d\n", step);
      std::fclose(out);
      return 1;
    }
    const auto logits = engine.Logits();
    if (std::fwrite(logits.data(), sizeof(float), logits.size(), out) !=
        logits.size()) {
      std::fprintf(stderr, "write failed at step %d\n", step);
      std::fclose(out);
      return 1;
    }
    tokens += (step > 0 ? "," : "") + std::to_string(token);
    if (step == steps) break;
    token = engine.Step(token, position++);
  }
  if (std::fclose(out) != 0) {
    std::fprintf(stderr, "close failed\n");
    return 1;
  }
  std::printf("backend: %s\ntokens: %s\n", engine.backend_info().c_str(),
              tokens.c_str());
  return 0;
}
