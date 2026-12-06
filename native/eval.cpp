// odana_eval: runs a model on token ids and writes its logits, for tests that
// compare a whole model with an oracle on the real GPU (ARCHITECTURE 5.3.8
// step 4).
//
// Usage: odana_eval MODEL.gguf IDS STEPS OUT.bin [--vulkan] [--fast]
//   IDS     comma-separated prompt token ids
//   STEPS   greedy decode steps after the prompt
//   OUT.bin written: (STEPS + 1) rows of vocab float32 logits: after the
//           prompt, then after each step's token
// Prints "tokens: a,b,..." (the STEPS + 1 greedy tokens) and "backend: ...".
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

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr,
                 "usage: %s MODEL.gguf IDS STEPS OUT.bin [--vulkan] [--fast]\n",
                 argv[0]);
    return 2;
  }
  bool use_vulkan = false, fast = false;
  for (int i = 5; i < argc; ++i) {
    use_vulkan = use_vulkan || std::strcmp(argv[i], "--vulkan") == 0;
    fast = fast || std::strcmp(argv[i], "--fast") == 0;
  }
  static odana::engine::Engine engine;  // large: keep it off the stack
  if (std::string err = engine.Load(argv[1], use_vulkan, fast); !err.empty()) {
    std::fprintf(stderr, "load failed: %s\n", err.c_str());
    return 1;
  }
  const std::vector<int32_t> ids = ParseIds(argv[2]);
  const int steps = std::atoi(argv[3]);
  FILE* out = std::fopen(argv[4], "wb");
  if (out == nullptr || ids.empty()) {
    std::fprintf(stderr, "bad ids or output path\n");
    return 1;
  }
  std::string tokens;
  int32_t token = engine.Forward(ids, 0);
  int32_t position = int32_t(ids.size());
  for (int step = 0;; ++step) {
    if (token < 0) {
      std::fprintf(stderr, "forward failed at step %d\n", step);
      return 1;
    }
    const auto logits = engine.Logits();
    std::fwrite(logits.data(), sizeof(float), logits.size(), out);
    tokens += (step > 0 ? "," : "") + std::to_string(token);
    if (step == steps) break;
    token = engine.Step(token, position++);
  }
  std::fclose(out);
  std::printf("backend: %s\ntokens: %s\n", engine.backend_info().c_str(),
              tokens.c_str());
  return 0;
}
