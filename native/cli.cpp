// odana: command line text generation with the minimal native engine.
//
// Usage: odana MODEL.gguf "prompt" [max_new_tokens] [--raw] [--ids]
// --ids prints the prompt's token ids (comma separated) and exits, for the
// WebGL2 demo page. Without --raw the prompt is wrapped in Qwen's ChatML turn
// with thinking switched off (empty <think></think>). Greedy decoding, stops
// at the end-of-sequence token. Prints the text as it is generated and the
// prompt/generation speed (tokens/s) to stderr.
// --vulkan [--fast] runs on the GPU; --bench [--profile] prints the standard
// benchmark (and per-kernel profiles; --depth N sets the context of the
// @dN tests, default 1024); --roofline prints the GPU's measured
// ceilings (ARCHITECTURE 5.3.3) and exits.
//
// Extending: options (temperature, context) move here once the engine has
// them.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "engine/engine.h"

namespace {
constexpr int kDefaultNewTokens = 64;
constexpr int32_t kDefaultBenchDepth = 1024;  // llama-bench style d1024
constexpr int32_t kImEnd = 151645;            // <|im_end|> in Qwen vocabularies

double Seconds(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since)
      .count();
}

/// After the timed runs: one profiled run of each bench test, printed per
/// kernel and shape (ARCHITECTURE 5.3.1). Separate so the two timestamps per
/// dispatch do not touch the timed numbers. Context fill runs unprofiled.
/// Greedy decode after `next` (the token the last Forward picked) from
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

void PrintBenchProfiles(odana::engine::Engine& model,
                        const std::vector<int32_t>& prompt_ids,
                        const std::vector<int32_t>& depth_ids, int gen_n) {
  const int32_t depth = int32_t(depth_ids.size());
  const auto decode = [&](int32_t first) {
    int32_t cur = 100;
    for (int i = 0; i < gen_n; ++i) cur = model.Step(cur, first + i);
  };
  std::fprintf(stderr, "\n== profile: pp512 @ d0 ==");
  model.EnableProfiling(true);
  (void)model.Forward(prompt_ids, 0);
  model.PrintProfile(1);
  std::fprintf(stderr, "\n== profile: tg128 @ d0 ==");
  model.EnableProfiling(true);
  decode(0);
  model.PrintProfile(gen_n);
  model.EnableProfiling(false);
  (void)model.Forward(depth_ids, 0);
  std::fprintf(stderr, "\n== profile: pp512 @ d%d ==", int(depth));
  model.EnableProfiling(true);
  (void)model.Forward(prompt_ids, depth);
  model.PrintProfile(1);
  model.EnableProfiling(false);
  (void)model.Forward(depth_ids, 0);
  std::fprintf(stderr, "\n== profile: tg128 @ d%d ==", int(depth));
  model.EnableProfiling(true);
  decode(depth);
  model.PrintProfile(gen_n);
  model.EnableProfiling(false);
}

void RunStandardBench(odana::engine::Engine& model, bool profile,
                      int32_t bench_depth) {
  constexpr int kReps = 5;
  constexpr int kPromptN = 512;
  constexpr int kGenN = 128;
  std::vector<int32_t> prompt_ids(kPromptN, 100);
  std::vector<int32_t> depth_ids(bench_depth, 100);

  auto stats = [](const std::vector<double>& vals) {
    double mean = 0.0;
    for (double v : vals) mean += v;
    mean /= double(vals.size());
    double var = 0.0;
    for (double v : vals) var += (v - mean) * (v - mean);
    const double sd = std::sqrt(var / double(vals.size()));
    return std::pair<double, double>{mean, sd};
  };

  // Warm-up (unmeasured): stabilize GPU clocks and driver caches.
  (void)model.Forward(prompt_ids, 0);
  int32_t tok = 100;
  for (int i = 0; i < 8; ++i) tok = model.Step(tok, kPromptN + i);

  // 1. pp512 @ d=0
  std::vector<double> pp_ts;
  for (int r = 0; r < kReps; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    (void)model.Forward(prompt_ids, 0);
    pp_ts.push_back(double(kPromptN) / Seconds(t0));
  }
  const auto [pp_mean, pp_sd] = stats(pp_ts);

  // 2. tg128 @ d=0 (with ITL p50/p95/p99)
  std::vector<double> tg_ts;
  std::vector<double> itl_ms;
  itl_ms.reserve(size_t(kReps * kGenN));
  const auto always = [](int32_t) { return true; };
  for (int r = 0; r < kReps; ++r) {
    // Token 100 at position 0, then kGenN - 1 greedy steps.
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t first = model.Forward(std::vector<int32_t>{100}, 0);
    itl_ms.push_back(Seconds(t0) * 1000.0);
    (void)DecodeGreedy(model, first, 1, kGenN - 1, always, &itl_ms);
    tg_ts.push_back(double(kGenN) / Seconds(t0));
  }
  const auto [tg_mean, tg_sd] = stats(tg_ts);
  std::sort(itl_ms.begin(), itl_ms.end());
  const double p50 = itl_ms[itl_ms.size() / 2];
  const double p95 = itl_ms[(itl_ms.size() * 95) / 100];
  const double p99 = itl_ms[(itl_ms.size() * 99) / 100];

  // 3. pp512 @ d=1024
  std::vector<double> pp_d_ts;
  for (int r = 0; r < kReps; ++r) {
    (void)model.Forward(depth_ids, 0);
    const auto t0 = std::chrono::steady_clock::now();
    (void)model.Forward(prompt_ids, bench_depth);
    pp_d_ts.push_back(double(kPromptN) / Seconds(t0));
  }
  const auto [ppd_mean, ppd_sd] = stats(pp_d_ts);

  // 4. tg128 @ d=1024
  std::vector<double> tg_d_ts;
  for (int r = 0; r < kReps; ++r) {
    (void)model.Forward(depth_ids, 0);
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t first =
        model.Forward(std::vector<int32_t>{100}, int32_t(bench_depth));
    (void)DecodeGreedy(model, first, int32_t(bench_depth) + 1, kGenN - 1,
                       always);
    tg_d_ts.push_back(double(kGenN) / Seconds(t0));
  }
  const auto [tgd_mean, tgd_sd] = stats(tg_d_ts);

  std::printf("| test | t/s (mean +/- sd) | ITL ms (p50 / p95 / p99) |\n");
  std::printf("|---|---:|---:|\n");
  std::printf("| pp512 @ d0 | %7.2f +/- %5.2f | - |\n", pp_mean, pp_sd);
  std::printf("| tg128 @ d0 | %7.2f +/- %5.2f | %.2f / %.2f / %.2f |\n",
              tg_mean, tg_sd, p50, p95, p99);
  std::printf("| pp512 @ d%d | %7.2f +/- %5.2f | - |\n", int(bench_depth),
              ppd_mean, ppd_sd);
  std::printf("| tg128 @ d%d | %7.2f +/- %5.2f | - |\n", int(bench_depth),
              tgd_mean, tgd_sd);
  std::fflush(stdout);
  if (profile) PrintBenchProfiles(model, prompt_ids, depth_ids, kGenN);
}
// Prints the device ceilings (Engine::RooflineCsv) as a table: GB/s for the
// read bandwidth, TFLOPS/TOPS for the compute peaks, us per tiny dispatch.
void PrintRoofline(odana::engine::Engine& model) {
  const std::string csv = model.RooflineCsv();
  if (csv.empty()) {
    std::fprintf(stderr,
                 "roofline needs --vulkan on a device with timestamps\n");
    return;
  }
  constexpr double kGigaPerTera = 1e3;
  std::printf("| ceiling | value | checksum |\n|---|---:|---|\n");
  size_t start = csv.find('\n') + 1;  // skip the header
  while (start < csv.size()) {
    const size_t end = csv.find('\n', start);
    const std::string line = csv.substr(start, end - start);
    start = end + 1;
    std::array<char, 32> kernel{}, unit{};
    double work = 0, us = 0, rate = 0;
    int ok = 0;
    if (std::sscanf(line.c_str(), "%31[^,],%31[^,],%lf,%lf,%lf,%d",
                    kernel.data(), unit.data(), &work, &us, &rate, &ok) != 6) {
      continue;
    }
    const bool bytes = std::strcmp(unit.data(), "byte") == 0;
    if (std::strcmp(unit.data(), "dispatch") == 0) {  // GPU time per dispatch
      std::printf("| %s | %8.2f us/dispatch | %s |\n", kernel.data(),
                  us / work, ok ? "ok" : "MISMATCH");
      continue;
    }
    std::printf("| %s | %8.2f %s | %s |\n", kernel.data(),
                bytes ? rate : rate / kGigaPerTera,
                bytes
                    ? "GB/s"
                    : (std::strcmp(unit.data(), "op") == 0 ? "TOPS" : "TFLOPS"),
                ok ? "ok" : "MISMATCH");
  }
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
  bool raw = false, ids_only = false, use_vulkan = false, fast_math = false,
       profile = false, bench = false, roofline = false;
  int32_t depth = kDefaultBenchDepth;  // --depth N: context before d tests
  for (int i = 2; i < argc; ++i) {
    raw = raw || std::strcmp(argv[i], "--raw") == 0;
    ids_only = ids_only || std::strcmp(argv[i], "--ids") == 0;
    use_vulkan = use_vulkan || std::strcmp(argv[i], "--vulkan") == 0;
    fast_math = fast_math || std::strcmp(argv[i], "--fast") == 0;
    profile = profile || std::strcmp(argv[i], "--profile") == 0;
    bench = bench || std::strcmp(argv[i], "--bench") == 0;
    roofline = roofline || std::strcmp(argv[i], "--roofline") == 0;
    if (std::strcmp(argv[i], "--kv-q8") == 0) {
#ifdef _WIN32
      _putenv_s("ODANA_KV_Q8", "1");
#else
      setenv("ODANA_KV_Q8", "1", 1);
#endif
    }
    if (std::strcmp(argv[i], "--depth") == 0 && i + 1 < argc) {
      depth = std::max(1, std::atoi(argv[i + 1]));
    }
  }
  std::string prompt = argv[2];
  if (!raw) {
    prompt = "<|im_start|>user\n" + prompt +
             "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
  }
  odana::engine::Engine model;
  auto load_start = std::chrono::steady_clock::now();
  const std::string error = model.Load(argv[1], use_vulkan, fast_math);
  if (!error.empty()) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return 1;
  }
  std::fprintf(stderr, "[backend: %s, load %.2f s]\n",
               model.backend_info().c_str(), Seconds(load_start));
  std::fflush(stderr);
  if (roofline) {
    PrintRoofline(model);
    return 0;
  }
  if (bench) {
    RunStandardBench(model, profile, depth);
    return 0;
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
  if (profile) model.EnableProfiling(true);
  start = std::chrono::steady_clock::now();
  const int generated = DecodeGreedy(
      model, next, position, max_new, [&](int32_t token) {
        if (token == model.tokenizer().eos() || token == kImEnd) return false;
        std::fputs(model.tokenizer().Decode(token).c_str(), stdout);
        std::fflush(stdout);
        return true;
      });
  std::fprintf(stderr,
               "\n[prompt %zu tok, %.2f tok/s; generated %d tok, %.2f tok/s]\n",
               ids.size(), double(ids.size()) / prompt_s, generated,
               generated / Seconds(start));
  if (profile) model.PrintProfile(generated);
  return 0;
}
