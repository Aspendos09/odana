// odana: command line text generation with the minimal native engine.
//
// Usage: odana MODEL.gguf "prompt" [max_new_tokens] [--raw] [--ids]
// --ids prints the prompt's token ids (comma separated) and exits, for the
// WebGL2 demo page. Without --raw the prompt is wrapped in Qwen's ChatML turn
// with thinking switched off (empty <think></think>). Greedy decoding, stops
// at the end-of-sequence token. Prints the text as it is generated and the
// prompt/generation speed (tokens/s) to stderr. CPU only.
//
// Extending: options (temperature, context) move here once the engine has
// them.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "engine/engine.h"

namespace {
constexpr int kDefaultNewTokens = 64;
constexpr int32_t kImEnd = 151645;  // <|im_end|> in Qwen vocabularies

double Seconds(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since)
      .count();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s MODEL.gguf \"prompt\" [max_new_tokens] [--raw]\n",
                 argv[0]);
    return 2;
  }
  const int max_new =
      argc > 3 && argv[3][0] != '-' ? std::atoi(argv[3]) : kDefaultNewTokens;
  bool raw = false, ids_only = false;
  for (int i = 3; i < argc; ++i) {
    raw = raw || std::strcmp(argv[i], "--raw") == 0;
    ids_only = ids_only || std::strcmp(argv[i], "--ids") == 0;
  }
  std::string prompt = argv[2];
  if (!raw) {
    prompt = "<|im_start|>user\n" + prompt +
             "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
  }
  odana::engine::Engine model;
  const std::string error = model.Load(argv[1]);
  if (!error.empty()) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return 1;
  }
  const auto ids = model.tokenizer().Encode(prompt);
  if (ids_only) {  // for web/demo.html, which has no tokenizer yet
    for (size_t i = 0; i < ids.size(); ++i) {
      std::printf("%s%d", i == 0 ? "" : ",", ids[i]);
    }
    std::printf("\n");
    return 0;
  }
  auto start = std::chrono::steady_clock::now();
  int32_t next = model.Forward(ids, 0);  // the whole prompt in one call
  int32_t position = int32_t(ids.size());
  const double prompt_s = Seconds(start);
  start = std::chrono::steady_clock::now();
  int generated = 0;
  while (generated < max_new && next != model.tokenizer().eos() &&
         next != kImEnd && next >= 0) {
    std::fputs(model.tokenizer().Decode(next).c_str(), stdout);
    std::fflush(stdout);
    next = model.Step(next, position++);
    ++generated;
  }
  std::fprintf(stderr,
               "\n[prompt %zu tok, %.2f tok/s; generated %d tok, %.2f tok/s]\n",
               ids.size(), double(ids.size()) / prompt_s, generated,
               generated / Seconds(start));
  return 0;
}
