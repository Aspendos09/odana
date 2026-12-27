// odana: command line text generation with the minimal native engine.
//
// Usage: odana MODEL.gguf "prompt" [max_new_tokens] [--raw] [--ids]
// --ids prints the prompt's token ids (comma separated) and exits, for the
// WebGL2 demo page. Without --raw the prompt is wrapped in Qwen's ChatML turn
// with thinking switched off (empty <think></think>). Greedy decoding, stops
// at the end-of-sequence token. Prints the text as it is generated and the
// prompt/generation speed (tokens/s) to stderr.
// --mmproj FILE --image IMAGE (PNG or PPM) puts the image before the prompt
// (Qwen3.5: <|vision_start|> image tokens <|vision_end|>, ARCHITECTURE 4.8);
// --image-tokens N caps its merged tokens (default kDefaultImageTokens). The
// encoder runs on the same backend kind as the model.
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
#include "engine/audio.h"
#include "engine/image_file.h"
#include "engine/speculative.h"
#include "engine/vision.h"
#include "vulkan/vk_plan.h"
#include "vulkan/vk_tune.h"
#ifdef ODANA_WITH_VULKAN
#include "vulkan/vk_bench_ops.h"
#endif

namespace {
constexpr int kDefaultNewTokens = 64;
constexpr int32_t kDefaultBenchDepth = 1024;  // llama-bench style d1024
constexpr int32_t kImEnd = 151645;            // <|im_end|> in Qwen vocabularies
// Image token budget: Qwen's processor allows 64 .. 16384 merged tokens; 1024
// keeps a 1024 x 1024 image whole and bounds encoder time and memory.
constexpr int64_t kMinImageTokens = 64;
constexpr int64_t kDefaultImageTokens = 1024;

/// An image's encoder output, its merged-token grid, and load/encode timings.
struct ImageInput {
  std::vector<float> rows;  // tokens x hidden
  odana::vision::ImageSize grid;
  double load_seconds = 0;
  double encode_seconds = 0;
};

/// Reads a whole file; empty on error.
std::vector<uint8_t> ReadFile(const char* path) {
  std::vector<uint8_t> bytes;
  std::FILE* f = std::fopen(path, "rb");
  if (f == nullptr) return bytes;
  uint8_t buf[1 << 16];
  for (size_t got; (got = std::fread(buf, 1, sizeof(buf), f)) > 0;) {
    bytes.insert(bytes.end(), buf, buf + got);
  }
  std::fclose(f);
  return bytes;
}

/// Decodes image_path and runs the mmproj encoder on it; "" or the error.
std::string EncodeImageFile(const char* mmproj, const char* image_path,
                            bool use_vulkan, bool fast_math, bool profile,
                            int64_t max_tokens, int64_t hidden,
                            ImageInput* image) {
  const std::vector<uint8_t> file = ReadFile(image_path);
  odana::vision::ImageSize size;
  std::vector<uint8_t> rgb;
  if (!odana::engine::DecodeImageFile({file.data(), file.size()}, &size,
                                      &rgb)) {
    return "cannot read image (PNG, JPEG, or PPM)";
  }
  odana::engine::VisionEngine vision;
  const auto load_start = std::chrono::steady_clock::now();
  if (std::string err = vision.Load(mmproj, use_vulkan, fast_math);
      !err.empty()) {
    return "mmproj: " + err;
  }
  image->load_seconds = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - load_start)
                            .count();
  const auto& c = vision.config();
  if (c.projection != hidden) {
    return "mmproj projects to " + std::to_string(c.projection) +
           " values, the model's width is " + std::to_string(hidden);
  }
  const int64_t token_pixels = c.factor() * c.factor();
  const int64_t min_pixels = kMinImageTokens * token_pixels;
  const int64_t max_pixels = max_tokens * token_pixels;
  const int64_t tokens = vision.ImageTokens(size, min_pixels, max_pixels);
  if (tokens <= 0) return "image too large or empty";
  image->rows.resize(size_t(tokens * c.projection));
  if (profile) vision.EnableProfiling(true);
  const auto encode_start = std::chrono::steady_clock::now();
  const int64_t floats =
      vision.EncodeImage({rgb.data(), rgb.size()}, size, min_pixels, max_pixels,
                         {image->rows.data(), image->rows.size()});
  image->encode_seconds = std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - encode_start)
                              .count();
  if (profile && floats >= 0) {
    std::fprintf(stderr, "\n== profile: vision encoder ==\n");
    vision.PrintProfile(1);
  }
  if (floats < 0) return "image encoding failed";
  image->rows.resize(size_t(floats));
  image->grid = vision.last_grid();
  return "";
}

/// Runs prefix text, the image rows (M-RoPE grid positions) and suffix
/// text; returns the greedy token after the suffix and sets *position.
int32_t ForwardWithImage(odana::engine::Engine& model, const ImageInput& image,
                         const std::string& prefix, const std::string& suffix,
                         int32_t* position) {
  const auto head = model.tokenizer().Encode(prefix);
  int32_t pos = 0;
  if (!head.empty()) {
    (void)model.Forward(head, 0);
    pos = int32_t(head.size());
  }
  const int64_t n = int64_t(image.grid.width) * image.grid.height;
  std::vector<int32_t> positions;
  positions.reserve(size_t(3 * n));
  for (int32_t y = 0; y < image.grid.height; ++y) {
    for (int32_t x = 0; x < image.grid.width; ++x) {
      positions.insert(positions.end(), {0, y, x});
    }
  }
  const odana::models::EmbeddingInput input{
      {image.rows.data(), image.rows.size()},
      n,
      {positions.data(), positions.size()},
      std::max(image.grid.width, image.grid.height),
      model.architecture() == "gemma4"};
  int32_t next = model.ForwardEmbeddings(input, pos);
  pos += int32_t(n);
  const auto tail = model.tokenizer().Encode(suffix);
  if (!tail.empty()) {
    next = model.Forward(tail, pos);
    pos += int32_t(tail.size());
  }
  *position = pos;
  return next;
}

/// Runs optional audio embeddings (causal, sequential 1D positions) followed
/// by prompt tokens; returns the greedy token after the prompt.
int32_t ForwardWithAudio(odana::engine::Engine& model,
                         const std::vector<float>& audio_rows,
                         const std::string& prompt, int32_t* position) {
  const int64_t n = int64_t(audio_rows.size() / size_t(model.hidden()));
  std::vector<int32_t> positions;
  positions.reserve(size_t(3 * n));
  for (int32_t i = 0; i < int32_t(n); ++i) {
    positions.insert(positions.end(), {i, i, i});
  }
  const odana::models::EmbeddingInput input{
      {audio_rows.data(), audio_rows.size()},
      n,
      {positions.data(), positions.size()},
      int32_t(n),
      false};
  int32_t next = model.ForwardEmbeddings(input, 0);
  int32_t pos = int32_t(n);
  const auto tail = model.tokenizer().Encode(prompt);
  if (!tail.empty()) {
    next = model.Forward(tail, pos);
    pos += int32_t(tail.size());
  }
  *position = pos;
  return next;
}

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

/// Splits user_text into (prefix, prompt) around an image, matching the model's
/// chat template (Qwen3.5 ChatML or Inkling 2 message tokens).
void WrapPrompt(const std::string& arch, bool raw, bool has_image,
                const std::string& user_text, std::string* prefix,
                std::string* prompt) {
  prefix->clear();
  *prompt = user_text;
  if (arch == "inkling2_loop") {
    if (raw) return;
    const std::string sys =
        "<|message_system|><|content_text|>Thinking effort level: "
        "0<|end_message|>";
    if (has_image) {
      *prefix = sys + "<|message_user|><|content_image|>";
      *prompt = "<|end_message|><|message_user|><|content_text|>" + user_text +
                "<|end_message|><|message_model|><|content_text|>";
    } else {
      *prompt = sys + "<|message_user|><|content_text|>" + user_text +
                "<|end_message|><|message_model|><|content_text|>";
    }
    return;
  }
  if (!raw) {
    *prefix = "<|im_start|>user\n";
    *prompt += "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
  }
  if (has_image) {
    *prefix += "<|vision_start|>";
    *prompt = "<|vision_end|>" + *prompt;
  } else {
    *prompt = *prefix + *prompt;
    prefix->clear();
  }
}

/// Standard VLM benchmark across fixed resolution buckets (512x512, 1024x768,
/// 1024x1024): reports vision encode, LLM prefill, and combined TTFT (ms).
void RunVisionBench(odana::engine::Engine& model, const char* mmproj,
                    bool use_vulkan, bool fast_math, bool profile) {
  constexpr int kReps = 5;
  struct Bucket {
    int32_t width, height;
  };
  constexpr std::array<Bucket, 3> kBuckets = {
      {{512, 512}, {1024, 768}, {1024, 1024}}};

  odana::engine::VisionEngine vision;
  const auto load_start = std::chrono::steady_clock::now();
  if (const std::string err = vision.Load(mmproj, use_vulkan, fast_math);
      !err.empty()) {
    std::fprintf(stderr, "error: mmproj: %s\n", err.c_str());
    return;
  }
  const auto& c = vision.config();
  if (c.projection != model.hidden()) {
    std::fprintf(stderr,
                 "error: mmproj projects to %lld values, model width is %lld\n",
                 static_cast<long long>(c.projection),
                 static_cast<long long>(model.hidden()));
    return;
  }
  std::fprintf(stderr, "[mmproj load %.2f s]\n", Seconds(load_start));
  std::fflush(stderr);

  const int64_t token_pixels = c.factor() * c.factor();
  const int64_t min_pixels = kMinImageTokens * token_pixels;
  const int64_t max_pixels = kDefaultImageTokens * token_pixels;
  std::string prefix, suffix;
  WrapPrompt(model.architecture(), /*raw=*/false, /*has_image=*/true, "x",
             &prefix, &suffix);

  auto make_rgb = [](int32_t w, int32_t h) {
    std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3);
    for (int32_t y = 0; y < h; ++y) {
      for (int32_t x = 0; x < w; ++x) {
        const size_t at = (size_t(y) * size_t(w) + size_t(x)) * 3;
        rgb[at + 0] = uint8_t((x * 255) / std::max(1, w - 1));
        rgb[at + 1] = uint8_t((y * 255) / std::max(1, h - 1));
        rgb[at + 2] = uint8_t(((x + y) * 127) / std::max(1, w + h - 2));
      }
    }
    return rgb;
  };
  auto stats = [](const std::vector<double>& vals) {
    double mean = 0.0;
    for (double v : vals) mean += v;
    mean /= double(vals.size());
    double var = 0.0;
    for (double v : vals) var += (v - mean) * (v - mean);
    return std::pair<double, double>{mean,
                                     std::sqrt(var / double(vals.size()))};
  };

  // Warm-up (unmeasured): stabilize GPU clocks and shader caches.
  {
    const auto rgb = make_rgb(512, 512);
    const odana::vision::ImageSize sz{512, 512};
    const int64_t toks = vision.ImageTokens(sz, min_pixels, max_pixels);
    ImageInput img;
    img.rows.resize(size_t(toks * c.projection));
    (void)vision.EncodeImage({rgb.data(), rgb.size()}, sz, min_pixels,
                             max_pixels, {img.rows.data(), img.rows.size()});
    img.grid = vision.last_grid();
    int32_t pos = 0;
    (void)ForwardWithImage(model, img, prefix, suffix, &pos);
  }

  std::printf(
      "| test | tokens (grid) | encode ms (mean +/- sd) | "
      "prefill ms (mean +/- sd) | ttft ms (mean +/- sd) |\n");
  std::printf("|---|---:|---:|---:|---:|\n");

  for (const Bucket b : kBuckets) {
    const auto rgb = make_rgb(b.width, b.height);
    const odana::vision::ImageSize sz{b.width, b.height};
    const int64_t toks = vision.ImageTokens(sz, min_pixels, max_pixels);
    ImageInput img;
    img.rows.resize(size_t(toks * c.projection));
    std::vector<double> enc_ms, pre_ms, ttft_ms;
    for (int r = 0; r < kReps; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      const int64_t floats =
          vision.EncodeImage({rgb.data(), rgb.size()}, sz, min_pixels,
                             max_pixels, {img.rows.data(), img.rows.size()});
      const double e_ms = Seconds(t0) * 1000.0;
      if (floats < 0) {
        std::fprintf(stderr, "error: encode failed for %dx%d\n", b.width,
                     b.height);
        return;
      }
      img.grid = vision.last_grid();
      const auto t1 = std::chrono::steady_clock::now();
      int32_t pos = 0;
      (void)ForwardWithImage(model, img, prefix, suffix, &pos);
      const double p_ms = Seconds(t1) * 1000.0;
      enc_ms.push_back(e_ms);
      pre_ms.push_back(p_ms);
      ttft_ms.push_back(e_ms + p_ms);
    }
    const auto [em, esd] = stats(enc_ms);
    const auto [pm, psd] = stats(pre_ms);
    const auto [tm, tsd] = stats(ttft_ms);
    std::printf(
        "| %dx%d | %lld (%dx%d) | %7.2f +/- %5.2f | %7.2f +/- %5.2f | "
        "%7.2f +/- %5.2f |\n",
        b.width, b.height, static_cast<long long>(toks), img.grid.width,
        img.grid.height, em, esd, pm, psd, tm, tsd);
  }
  std::fflush(stdout);

  if (profile) {
    const auto rgb = make_rgb(1024, 768);
    const odana::vision::ImageSize sz{1024, 768};
    const int64_t toks = vision.ImageTokens(sz, min_pixels, max_pixels);
    std::vector<float> rows(size_t(toks * c.projection));
    vision.EnableProfiling(true);
    (void)vision.EncodeImage({rgb.data(), rgb.size()}, sz, min_pixels,
                             max_pixels, {rows.data(), rows.size()});
    std::fprintf(stderr, "\n== profile: vision 1024x768 ==\n");
    vision.PrintProfile(1);
  }
}
// Prints the device ceilings (Engine::RooflineCsv) as a table: GB/s for the
// read bandwidth, TFLOPS/TOPS for the compute peaks, us per tiny dispatch.
void PrintRoofline(odana::engine::Engine& model) {
  const std::string csv = model.RooflineCsv();
  if (csv.empty()) {
    std::fprintf(stderr,
                 "roofline needs --fast (CPU) or --vulkan on a device with "
                 "timestamps\n");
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
      std::printf("| %s | %8.2f us/dispatch | %s |\n", kernel.data(), us / work,
                  ok ? "ok" : "MISMATCH");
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
  // Model-free primitive benchmark and GPU autotuner (ARCHITECTURE 18.5).
  if (argc >= 2 && (std::strcmp(argv[1], "--bench-ops") == 0 ||
                    std::strcmp(argv[1], "--tune-ops") == 0)) {
#ifdef ODANA_WITH_VULKAN
    const bool is_tune = std::strcmp(argv[1], "--tune-ops") == 0;
    bool fast_math = false;
    bool quick = false;
    bool as_csv = false;
    bool as_json = false;
    bool emit_system_db = false;
    std::string ops_filter;
    std::string perfdb_path;
    for (int i = 2; i < argc; ++i) {
      if (std::strcmp(argv[i], "--fast") == 0) fast_math = true;
      if (std::strcmp(argv[i], "--quick") == 0) quick = true;
      if (std::strcmp(argv[i], "--csv") == 0) as_csv = true;
      if (std::strcmp(argv[i], "--json") == 0) as_json = true;
      if (std::strcmp(argv[i], "--emit-system-db") == 0) emit_system_db = true;
      if (std::strcmp(argv[i], "--ops") == 0 && i + 1 < argc) {
        ops_filter = argv[++i];
      }
      if (std::strcmp(argv[i], "--perfdb") == 0 && i + 1 < argc) {
        perfdb_path = argv[++i];
      }
    }
    std::string err;
    if (is_tune) {
      odana::vulkan::TuneOpsOptions opts{};
      opts.fast_math = fast_math;
      opts.quick = quick;
      opts.ops_filter = ops_filter;
      opts.perfdb_path = perfdb_path;
      opts.emit_system_db = emit_system_db;
      const std::string out = odana::vulkan::RunTuneOpsGpu(opts, &err);
      if (!err.empty()) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
      }
      std::fputs(out.c_str(), stdout);
      return 0;
    }
    odana::vulkan::BenchOpsOptions opts{};
    opts.fast_math = fast_math;
    opts.quick = quick;
    opts.ops_filter = ops_filter;
    opts.format = as_json ? odana::vulkan::BenchOutputFormat::kJson
                          : (as_csv ? odana::vulkan::BenchOutputFormat::kCsv
                                    : odana::vulkan::BenchOutputFormat::kTable);
    const std::string out = odana::vulkan::RunBenchOps(opts, &err);
    if (!err.empty()) {
      std::fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    std::fputs(out.c_str(), stdout);
    return 0;
#else
    std::fprintf(stderr,
                 "error: --bench-ops/--tune-ops require the Vulkan build "
                 "(odana_vk)\n");
    return 2;
#endif
  }
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: %s MODEL.gguf \"prompt\" [max_new_tokens] [--raw]\n",
                 argv[0]);
    return 2;
  }
  // Dry-run --recipe, --plan and --tune need only the model path (no prompt).
  for (int i = 2; i < argc; ++i) {
    if (std::strcmp(argv[i], "--recipe") == 0) {
      bool as_json = false;
      for (int j = 2; j < argc; ++j) {
        if (std::strcmp(argv[j], "--json") == 0) as_json = true;
      }
      std::string header;
      odana::gguf::File file{};
      if (const std::string err =
              odana::vulkan::ReadGgufHeaderOnly(argv[1], &header, &file);
          !err.empty()) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
      }
      bool supported = false;
      const std::string report =
          odana::vulkan::FormatRecipeReport(file, as_json, &supported);
      std::fputs(report.c_str(), stdout);
      return supported ? 0 : 2;
    }
    if (std::strcmp(argv[i], "--plan") == 0 ||
        std::strcmp(argv[i], "--tune") == 0) {
      const bool do_tune = std::strcmp(argv[i], "--tune") == 0;
      bool fast_plan = false;
      int32_t plan_ctx = odana::engine::kMaxContextVulkanFast;
      const char* profile_name = "rdna2";
      std::string perfdb_path;
      for (int j = 2; j < argc; ++j) {
        if (std::strcmp(argv[j], "--fast") == 0) fast_plan = true;
        if (std::strcmp(argv[j], "--ctx") == 0 && j + 1 < argc) {
          plan_ctx = std::max(1, std::atoi(argv[j + 1]));
        }
        if (std::strcmp(argv[j], "--device-profile") == 0 && j + 1 < argc) {
          profile_name = argv[j + 1];
        }
        if (std::strcmp(argv[j], "--perfdb") == 0 && j + 1 < argc) {
          perfdb_path = argv[j + 1];
        }
      }
      bool ok = false;
      const odana::vulkan::DeviceFacts facts =
          odana::vulkan::SyntheticProfile(profile_name, &ok);
      if (!ok) {
        std::fprintf(stderr, "error: unknown --device-profile '%s'\n",
                     profile_name);
        return 2;
      }
      std::string header;
      odana::gguf::File file{};
      if (const std::string err =
              odana::vulkan::ReadGgufHeaderOnly(argv[1], &header, &file);
          !err.empty()) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
      }
      odana::vulkan::PerfDb db;
      db.LoadSystemDefaults();
      if (perfdb_path.empty()) {
        perfdb_path = odana::vulkan::PerfDb::UserDbPath(profile_name);
      }
      if (do_tune) {
        bool tune_vk = false;
        bool emit_sys = false;
        for (int j = 2; j < argc; ++j) {
          if (std::strcmp(argv[j], "--vulkan") == 0) tune_vk = true;
          if (std::strcmp(argv[j], "--emit-system-db") == 0) emit_sys = true;
        }
#ifdef ODANA_WITH_VULKAN
        if (tune_vk) {
          odana::vulkan::TuneOpsOptions opts{};
          opts.fast_math = fast_plan;
          opts.perfdb_path = perfdb_path;
          opts.emit_system_db = emit_sys;
          std::string err;
          const std::string summary = odana::vulkan::RunTuneModelGpu(
              file, fast_plan, plan_ctx, opts, &err);
          if (!err.empty()) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
          }
          std::fputs(summary.c_str(), stdout);
          return 0;
        }
#else
        (void)tune_vk;
        (void)emit_sys;
#endif
        const std::string summary = odana::vulkan::RunTuneForModel(
            file, facts, odana::vulkan::TuningFor(facts), fast_plan, plan_ctx,
            perfdb_path, &db);
        std::fputs(summary.c_str(), stdout);
        return 0;
      }
      (void)db.LoadUserFile(perfdb_path);
      int unsupported = 0;
      const std::string report = odana::vulkan::RunPlan(
          file, facts, odana::vulkan::TuningFor(facts), fast_plan, plan_ctx,
          &db, &unsupported, nullptr);
      std::fputs(report.c_str(), stdout);
      return unsupported > 0 ? 2 : 0;
    }
  }
  const int max_new =
      argc > 3 && argv[3][0] != '-' ? std::atoi(argv[3]) : kDefaultNewTokens;
  bool raw = false, ids_only = false, use_vulkan = false, fast_math = false,
       profile = false, bench = false, roofline = false;
  bool spec_ngram = false, spec_mtp = false;
  int32_t spec_draft = 4;
  int32_t depth = kDefaultBenchDepth;  // --depth N: context before d tests
  const char* mmproj = nullptr;
  const char* image_path = nullptr;
  const char* audio_mmproj = nullptr;
  const char* audio_path = nullptr;
  int64_t image_tokens = kDefaultImageTokens;
  for (int i = 2; i < argc; ++i) {
    if (std::strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) {
      mmproj = argv[i + 1];
    }
    if (std::strcmp(argv[i], "--image") == 0 && i + 1 < argc) {
      image_path = argv[i + 1];
    }
    if (std::strcmp(argv[i], "--audio-mmproj") == 0 && i + 1 < argc) {
      audio_mmproj = argv[i + 1];
    }
    if (std::strcmp(argv[i], "--audio") == 0 && i + 1 < argc) {
      audio_path = argv[i + 1];
    }
    if (std::strcmp(argv[i], "--image-tokens") == 0 && i + 1 < argc) {
      image_tokens =
          std::max<int64_t>(kMinImageTokens, std::atoll(argv[i + 1]));
    }
    raw = raw || std::strcmp(argv[i], "--raw") == 0;
    ids_only = ids_only || std::strcmp(argv[i], "--ids") == 0;
    use_vulkan = use_vulkan || std::strcmp(argv[i], "--vulkan") == 0;
    fast_math = fast_math || std::strcmp(argv[i], "--fast") == 0;
    profile = profile || std::strcmp(argv[i], "--profile") == 0;
    bench = bench || std::strcmp(argv[i], "--bench") == 0;
    roofline = roofline || std::strcmp(argv[i], "--roofline") == 0;
    spec_ngram = spec_ngram || std::strcmp(argv[i], "--spec-ngram") == 0;
    spec_mtp = spec_mtp || std::strcmp(argv[i], "--spec-mtp") == 0;
    if (std::strcmp(argv[i], "--spec-draft") == 0 && i + 1 < argc) {
      spec_draft = std::max(1, std::atoi(argv[i + 1]));
    }
    if (std::strcmp(argv[i], "--kv-q8") == 0) {
#ifdef _WIN32
      _putenv_s("ODANA_KV_Q8", "1");
#else
      setenv("ODANA_KV_Q8", "1", 1);
#endif
    }
    if (std::strcmp(argv[i], "--kv-turbo") == 0) {
#ifdef _WIN32
      _putenv_s("ODANA_KV_TURBO", "1");
#else
      setenv("ODANA_KV_TURBO", "1", 1);
#endif
    }
    if (std::strcmp(argv[i], "--gdn-fp16") == 0) {
#ifdef _WIN32
      _putenv_s("ODANA_GDN_FP16", "1");
#else
      setenv("ODANA_GDN_FP16", "1", 1);
#endif
    }
    if (std::strcmp(argv[i], "--kv-gpu-layers") == 0 && i + 1 < argc) {
#ifdef _WIN32
      _putenv_s("ODANA_KV_GPU_LAYERS", argv[i + 1]);
#else
      setenv("ODANA_KV_GPU_LAYERS", argv[i + 1], 1);
#endif
    }
    if (std::strcmp(argv[i], "--depth") == 0 && i + 1 < argc) {
      depth = std::max(1, std::atoi(argv[i + 1]));
    }
    if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
#ifdef _WIN32
      _putenv_s("ODANA_THREADS", argv[i + 1]);
#else
      setenv("ODANA_THREADS", argv[i + 1], 1);
#endif
    }
    if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
#ifdef _WIN32
      _putenv_s("ODANA_MAX_CONTEXT", argv[i + 1]);
#else
      setenv("ODANA_MAX_CONTEXT", argv[i + 1], 1);
#endif
    }
  }
  if ((mmproj == nullptr && image_path != nullptr) ||
      (!bench && mmproj != nullptr && image_path == nullptr)) {
    std::fprintf(stderr, "error: --mmproj and --image go together\n");
    return 2;
  }
  odana::engine::Engine model;
  auto load_start = std::chrono::steady_clock::now();
  const std::string error =
      model.Load(argv[1], use_vulkan, fast_math, "", spec_mtp);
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
    if (mmproj != nullptr) {
      RunVisionBench(model, mmproj, use_vulkan, fast_math, profile);
    } else {
      RunStandardBench(model, profile, depth);
    }
    return 0;
  }
  // With an image the prompt is split around it: prefix, image, suffix.
  std::string prefix, prompt;
  WrapPrompt(model.architecture(), raw, image_path != nullptr, argv[2], &prefix,
             &prompt);
  ImageInput image;
  if (image_path != nullptr) {
    const std::string err =
        EncodeImageFile(mmproj, image_path, use_vulkan, fast_math, profile,
                        image_tokens, model.hidden(), &image);
    if (!err.empty()) {
      std::fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    std::fprintf(
        stderr,
        "[image %dx%d tokens, encoded in %.3f s (mmproj load %.2f s)]\n",
        image.grid.width, image.grid.height, image.encode_seconds,
        image.load_seconds);
  }
  std::vector<float> audio_rows;
  if (audio_path != nullptr || audio_mmproj != nullptr) {
    if (audio_path == nullptr || audio_mmproj == nullptr) {
      std::fprintf(stderr, "error: --audio-mmproj and --audio go together\n");
      return 1;
    }
    const std::vector<uint8_t> wav = ReadFile(audio_path);
    odana::engine::AudioEngine audio;
    if (const std::string err = audio.Load(audio_mmproj, use_vulkan, fast_math);
        !err.empty()) {
      std::fprintf(stderr, "error: audio-mmproj: %s\n", err.c_str());
      return 1;
    }
    const auto& ac = audio.config();
    if (ac.projection != model.hidden()) {
      std::fprintf(stderr,
                   "error: audio-mmproj projects to %lld values, model width "
                   "is %lld\n",
                   static_cast<long long>(ac.projection),
                   static_cast<long long>(model.hidden()));
      return 1;
    }
    audio_rows.resize(size_t(odana::engine::kMaxAudioFrames * ac.projection));
    const int64_t floats = audio.EncodeWav(
        {wav.data(), wav.size()}, {audio_rows.data(), audio_rows.size()});
    if (floats <= 0) {
      std::fprintf(stderr, "error: audio encoding failed\n");
      return 1;
    }
    audio_rows.resize(size_t(floats));
  }
  const auto ids = model.tokenizer().Encode(prompt);
  if (ids_only) {  // for web/demo.html, which has no tokenizer yet
    for (size_t i = 0; i < ids.size(); ++i) {
      std::printf("%s%d", i == 0 ? "" : ",", ids[i]);
    }
    std::printf("\n");
    return 0;
  }
  const bool prof_prompt =
      profile && std::getenv("ODANA_PROF_PROMPT") != nullptr &&
      std::strcmp(std::getenv("ODANA_PROF_PROMPT"), "1") == 0;
  if (prof_prompt) model.EnableProfiling(true);
  auto start = std::chrono::steady_clock::now();
  int32_t position = int32_t(ids.size());
  const int32_t next =
      image_path != nullptr
          ? ForwardWithImage(model, image, prefix, prompt, &position)
      : audio_path != nullptr
          ? ForwardWithAudio(model, audio_rows, prompt, &position)
          : model.Forward(ids, 0);  // the whole prompt in one call
  const double prompt_s = Seconds(start);
  if (prof_prompt) {
    std::fprintf(stderr, "\n== profile: prompt %zu tok ==\n", ids.size());
    model.PrintProfile(1);
    model.EnableProfiling(false);
  }
  if (profile && !prof_prompt) model.EnableProfiling(true);
  start = std::chrono::steady_clock::now();
  int generated = 0;
  odana::engine::SpecStats spec_stats{};
  if (spec_ngram || (spec_mtp && model.HasMtp())) {
    std::vector<int32_t> history(ids.begin(), ids.end());
    odana::engine::SpecConfig cfg{};
    cfg.mode = spec_mtp && model.HasMtp() ? odana::engine::SpecMode::kMtp
                                          : odana::engine::SpecMode::kNgram;
    cfg.max_draft = spec_draft;
    generated = odana::engine::DecodeSpeculative(
        model, history, next, position, max_new, model.tokenizer().eos(), cfg,
        &spec_stats, [&](int32_t token) {
          if (token == model.tokenizer().eos() || token == kImEnd) return false;
          std::fputs(model.tokenizer().Decode(token).c_str(), stdout);
          std::fflush(stdout);
          return true;
        });
    std::fprintf(stderr,
                 "\n[spec mode=%s drafted=%lld accepted=%lld steps=%lld]",
                 cfg.mode == odana::engine::SpecMode::kMtp ? "mtp" : "ngram",
                 static_cast<long long>(spec_stats.drafted),
                 static_cast<long long>(spec_stats.accepted),
                 static_cast<long long>(spec_stats.steps));
  } else {
    generated =
        DecodeGreedy(model, next, position, max_new, [&](int32_t token) {
          if (token == model.tokenizer().eos() || token == kImEnd) return false;
          std::fputs(model.tokenizer().Decode(token).c_str(), stdout);
          std::fflush(stdout);
          return true;
        });
  }
  std::fprintf(stderr,
               "\n[prompt %zu tok, %.2f tok/s; generated %d tok, %.2f tok/s]\n",
               ids.size(), double(ids.size()) / prompt_s, generated,
               generated / Seconds(start));
  if (profile && !prof_prompt) model.PrintProfile(generated);
  return 0;
}
