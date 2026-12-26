// odana_server: the local OpenAI-compatible server (ARCHITECTURE 4.7).
//
// Usage: odana_server MODEL.gguf [--host 127.0.0.1] [--port 8080] [--vulkan]
//        [--fast] [--ctx N] [--alias NAME] [--mmproj FILE] [--max-tokens N]
//        [--cache-ram MB] [--cache-disk DIR] [--cache-disk-mb MB]
// Loads the model, prints a "start ..." line with the load facts
// (ARCHITECTURE 4.7.3), then "listening on http://HOST:PORT" when ready (tests
// and scripts wait for that line) and serves until killed.
// --ctx sets the context length (ODANA_MAX_CONTEXT); --alias the model id
// clients see (default: the file name without .gguf); --mmproj loads a vision
// encoder so image_url parts work (ARCHITECTURE 4.9 A); --max-tokens caps
// replies of requests that give no max_tokens (a model stuck in a reasoning
// loop would otherwise run to the context end).
// Leaves to others: everything per request (chat_api), sockets (http).
//
// Extending: options that llama-server has (--threads, -np) map here.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "engine/engine.h"
#include "engine/runtime_config.h"
#include "engine/speculative.h"
#include "server/chat_api.h"
#include "server/http.h"
#include "server/metrics.h"

namespace {

constexpr uint16_t kDefaultPort = 8080;
constexpr const char* kDefaultHost = "127.0.0.1";
constexpr double kBytesPerMb = 1024.0 * 1024.0;  // device_mb in the start line

/// The file name of path without directories and a ".gguf" suffix.
std::string ModelName(const std::string& path) {
  const size_t slash = path.find_last_of("/\\");
  std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
  const std::string suffix = ".gguf";
  if (name.size() > suffix.size() &&
      name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
    name.resize(name.size() - suffix.size());
  }
  return name;
}

/// Sets an environment variable on both platforms.
void SetEnv(const char* key, const std::string& value) {
#ifdef _WIN32
  _putenv_s(key, value.c_str());
#else
  setenv(key, value.c_str(), 1);
#endif
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argv[1][0] == '-') {
    std::fprintf(stderr,
                 "usage: %s MODEL.gguf [--host H] [--port P] [--vulkan] "
                 "[--fast] [--kv-q8] [--kv-turbo] [--ctx N] [--alias NAME] [--mmproj F] "
                 "[--max-tokens N] [--cache-ram MB] [--cache-disk DIR] "
                 "[--cache-disk-mb MB] [--temp T] [--top-p P] [--top-k K] "
                 "[--min-p P] [--repeat-penalty R] [--repeat-last-n N] "
                 "[--presence-penalty P] [--frequency-penalty F] "
                 "[--reasoning-budget N] [--reasoning-effort E] "
                 "[--mask-tool-outputs] [--mask-keep-recent N] "
                 "[--mask-trigger-pct P] [--no-thinking] "
                 "[--spec-ngram] [--spec-mtp] [--spec-draft N] "
                 "[--loop-cd-omega W] [--loop-cd-sure S]\n",
                 argv[0]);
    return 2;
  }
  const std::string model_path = argv[1];
  std::string host = kDefaultHost;
  uint16_t port = kDefaultPort;
  bool use_vulkan = false, fast = false;
  std::string alias = ModelName(model_path);
  std::string mmproj;      // --mmproj: vision encoder for image_url parts
  int64_t max_tokens = 0;  // --max-tokens: default cap per request, 0 = none
  // --cache-ram: host MB for parked conversations (llama-server's flag name);
  // a 75K-token Inkling chat takes ~1.5 GB (Q8 KV).
  int64_t cache_ram_mb = 4096;
  // --cache-disk: folder for conversations that outlive the process
  // (ARCHITECTURE 4.7.4), "" = off; --cache-disk-mb: its size limit.
  std::string cache_disk;
  int64_t cache_disk_mb = 8192;
  // --temp / --top-p / --top-k / --min-p / penalty flags ("" = keep default).
  std::string temperature, top_p, top_k, min_p;
  std::string repeat_penalty, repeat_last_n, presence_penalty,
      frequency_penalty;
  std::string reasoning_effort;
  int64_t reasoning_budget = 0;
  bool mask_tool_outputs = false;
  size_t mask_keep_recent = 4;
  int64_t mask_trigger_pct = 70;
  bool thinking = true;  // --no-thinking
  bool spec_ngram = false, spec_mtp = false;
  int32_t spec_draft = 4;
  std::string loop_cd_omega, loop_cd_sure;
  const auto require_value = [&](int& i, const char* flag,
                                 std::string* out) -> bool {
    if (i + 1 >= argc) {
      std::fprintf(stderr, "missing value for %s\n", flag);
      return false;
    }
    *out = argv[++i];
    return true;
  };
  const auto require_int = [&](int& i, const char* flag, int64_t* out) -> bool {
    std::string raw;
    if (!require_value(i, flag, &raw)) return false;
    const auto parsed = odana::engine::ParseInt64Strict(raw);
    if (!parsed) {
      std::fprintf(stderr, "invalid integer for %s: %s\n", flag, raw.c_str());
      return false;
    }
    *out = *parsed;
    return true;
  };
  const auto require_float = [&](int& i, const char* flag,
                                 std::string* out) -> bool {
    if (!require_value(i, flag, out)) return false;
    double parsed = 0.0;
    if (!odana::engine::ParseDecimalC(*out, &parsed)) {
      std::fprintf(stderr, "invalid number for %s: %s\n", flag, out->c_str());
      return false;
    }
    return true;
  };
  for (int i = 2; i < argc; ++i) {
    std::string raw;
    int64_t parsed_int = 0;
    if (std::strcmp(argv[i], "--host") == 0) {
      if (!require_value(i, "--host", &host)) return 2;
    } else if (std::strcmp(argv[i], "--port") == 0) {
      if (!require_int(i, "--port", &parsed_int) || parsed_int < 0 ||
          parsed_int > 65535) {
        std::fprintf(stderr, "port out of range: %lld\n",
                     (long long)parsed_int);
        return 2;
      }
      port = uint16_t(parsed_int);
    } else if (std::strcmp(argv[i], "--vulkan") == 0)
      use_vulkan = true;
    else if (std::strcmp(argv[i], "--fast") == 0)
      fast = true;
    else if (std::strcmp(argv[i], "--kv-q8") == 0)
      SetEnv("ODANA_KV_Q8", "1");
    else if (std::strcmp(argv[i], "--kv-turbo") == 0)
      SetEnv("ODANA_KV_TURBO", "1");
    else if (std::strcmp(argv[i], "--gdn-fp16") == 0)
      SetEnv("ODANA_GDN_FP16", "1");
    else if (std::strcmp(argv[i], "--kv-gpu-layers") == 0) {
      if (!require_int(i, "--kv-gpu-layers", &parsed_int)) return 2;
      SetEnv("ODANA_KV_GPU_LAYERS", std::to_string(parsed_int));
    } else if (std::strcmp(argv[i], "--ctx") == 0) {
      if (!require_int(i, "--ctx", &parsed_int) || parsed_int <= 0) return 2;
      SetEnv("ODANA_MAX_CONTEXT", std::to_string(parsed_int));
    } else if (std::strcmp(argv[i], "--alias") == 0) {
      if (!require_value(i, "--alias", &alias)) return 2;
    } else if (std::strcmp(argv[i], "--mmproj") == 0) {
      if (!require_value(i, "--mmproj", &mmproj)) return 2;
    } else if (std::strcmp(argv[i], "--max-tokens") == 0) {
      if (!require_int(i, "--max-tokens", &max_tokens)) return 2;
    } else if (std::strcmp(argv[i], "--cache-ram") == 0) {
      if (!require_int(i, "--cache-ram", &cache_ram_mb)) return 2;
    } else if (std::strcmp(argv[i], "--cache-disk") == 0) {
      if (!require_value(i, "--cache-disk", &cache_disk)) return 2;
    } else if (std::strcmp(argv[i], "--cache-disk-mb") == 0) {
      if (!require_int(i, "--cache-disk-mb", &cache_disk_mb)) return 2;
    } else if (std::strcmp(argv[i], "--temp") == 0) {
      if (!require_float(i, "--temp", &temperature)) return 2;
    } else if (std::strcmp(argv[i], "--top-p") == 0) {
      if (!require_float(i, "--top-p", &top_p)) return 2;
    } else if (std::strcmp(argv[i], "--top-k") == 0) {
      if (!require_int(i, "--top-k", &parsed_int)) return 2;
      top_k = std::to_string(parsed_int);
    } else if (std::strcmp(argv[i], "--min-p") == 0) {
      if (!require_float(i, "--min-p", &min_p)) return 2;
    } else if (std::strcmp(argv[i], "--repeat-penalty") == 0) {
      if (!require_float(i, "--repeat-penalty", &repeat_penalty)) return 2;
    } else if (std::strcmp(argv[i], "--repeat-last-n") == 0) {
      if (!require_int(i, "--repeat-last-n", &parsed_int)) return 2;
      repeat_last_n = std::to_string(parsed_int);
    } else if (std::strcmp(argv[i], "--presence-penalty") == 0) {
      if (!require_float(i, "--presence-penalty", &presence_penalty)) return 2;
    } else if (std::strcmp(argv[i], "--frequency-penalty") == 0) {
      if (!require_float(i, "--frequency-penalty", &frequency_penalty))
        return 2;
    } else if (std::strcmp(argv[i], "--reasoning-budget") == 0) {
      if (!require_int(i, "--reasoning-budget", &reasoning_budget)) return 2;
    } else if (std::strcmp(argv[i], "--reasoning-effort") == 0) {
      if (!require_value(i, "--reasoning-effort", &reasoning_effort)) return 2;
    } else if (std::strcmp(argv[i], "--mask-tool-outputs") == 0)
      mask_tool_outputs = true;
    else if (std::strcmp(argv[i], "--mask-keep-recent") == 0) {
      if (!require_int(i, "--mask-keep-recent", &parsed_int)) return 2;
      mask_keep_recent = parsed_int > 0 ? size_t(parsed_int) : 0;
    } else if (std::strcmp(argv[i], "--mask-trigger-pct") == 0) {
      if (!require_int(i, "--mask-trigger-pct", &parsed_int)) return 2;
      if (parsed_int > 0 && parsed_int <= 100) mask_trigger_pct = parsed_int;
    } else if (std::strcmp(argv[i], "--no-thinking") == 0)
      thinking = false;
    else if (std::strcmp(argv[i], "--spec-ngram") == 0)
      spec_ngram = true;
    else if (std::strcmp(argv[i], "--spec-mtp") == 0)
      spec_mtp = true;
    else if (std::strcmp(argv[i], "--spec-draft") == 0) {
      if (!require_int(i, "--spec-draft", &parsed_int) || parsed_int < 1) {
        return 2;
      }
      spec_draft = int32_t(parsed_int);
    } else if (std::strcmp(argv[i], "--loop-cd-omega") == 0) {
      if (!require_float(i, "--loop-cd-omega", &loop_cd_omega)) return 2;
    } else if (std::strcmp(argv[i], "--loop-cd-sure") == 0) {
      if (!require_float(i, "--loop-cd-sure", &loop_cd_sure)) return 2;
    } else {
      std::fprintf(stderr, "unknown option %s\n", argv[i]);
      return 2;
    }
  }

  static odana::engine::Engine engine;  // large: keep it off the stack
  const auto load_start = std::chrono::steady_clock::now();
  if (const std::string error =
          engine.Load(model_path.c_str(), use_vulkan, fast, "", spec_mtp);
      !error.empty()) {
    std::fprintf(stderr, "load failed: %s\n", error.c_str());
    return 1;
  }
  const double load_ms =
      odana::server::MsBetween(load_start, std::chrono::steady_clock::now());
  odana::server::ChatApi api(engine, alias, engine.max_context());
  if (max_tokens > 0) api.SetDefaultMaxTokens(max_tokens);
  api.SetParkLimit(size_t(cache_ram_mb < 0 ? 0 : cache_ram_mb) << 20);
  if (!cache_disk.empty()) {
    // Only a cache: without it the server still answers.
    const uint64_t limit = uint64_t(cache_disk_mb < 0 ? 0 : cache_disk_mb);
    if (const std::string error = api.SetDiskCache(cache_disk, limit << 20);
        !error.empty()) {
      std::fprintf(stderr, "disk cache off: %s\n", error.c_str());
    }
  }
  odana::server::SamplingParams sampling = api.default_sampling();
  const auto parse_f = [](const std::string& s) {
    double v = 0.0;
    (void)odana::engine::ParseDecimalC(s, &v);
    return float(v);
  };
  const auto parse_i = [](const std::string& s) {
    const auto v = odana::engine::ParseInt64Strict(s);
    return v ? int32_t(*v) : int32_t{0};
  };
  if (!temperature.empty()) sampling.temperature = parse_f(temperature);
  if (!top_p.empty()) sampling.top_p = parse_f(top_p);
  if (!top_k.empty()) sampling.top_k = parse_i(top_k);
  if (!min_p.empty()) sampling.min_p = parse_f(min_p);
  if (!repeat_penalty.empty())
    sampling.repeat_penalty = parse_f(repeat_penalty);
  if (!repeat_last_n.empty()) sampling.repeat_last_n = parse_i(repeat_last_n);
  if (!presence_penalty.empty())
    sampling.presence_penalty = parse_f(presence_penalty);
  if (!frequency_penalty.empty())
    sampling.frequency_penalty = parse_f(frequency_penalty);
  if (!loop_cd_omega.empty()) {
    const float omega = parse_f(loop_cd_omega);
    const float sure = loop_cd_sure.empty() ? 0.9f : parse_f(loop_cd_sure);
    if (!engine.SetLoopContrast(odana::models::LoopContrast::kLogits, omega,
                                sure)) {
      std::fprintf(stderr, "loop-cd rejected (no loop or bad omega/sure)\n");
      return 2;
    }
  }
  api.SetDefaultSampling(sampling);
  api.SetDefaultThinking(thinking);
  if (reasoning_budget > 0) api.SetReasoningBudget(reasoning_budget);
  if (!reasoning_effort.empty()) {
    api.SetDefaultReasoningEffort(reasoning_effort);
  }
  if (mask_tool_outputs) {
    api.SetMaskToolOutputs(true, mask_keep_recent, mask_trigger_pct);
  }
  if (spec_ngram || spec_mtp) {
    odana::engine::SpecConfig cfg{};
    cfg.mode = spec_mtp ? odana::engine::SpecMode::kMtp
                        : odana::engine::SpecMode::kNgram;
    cfg.max_draft = spec_draft;
    api.SetSpecConfig(cfg);
  }
  static odana::engine::VisionEngine vision;  // --mmproj (ARCHITECTURE 4.9 A)
  if (!mmproj.empty()) {
    if (const std::string error = vision.Load(mmproj.c_str(), use_vulkan, fast);
        !error.empty()) {
      std::fprintf(stderr, "mmproj load failed: %s\n", error.c_str());
      return 1;
    }
    if (vision.config().projection != engine.hidden()) {
      std::fprintf(stderr, "mmproj width does not match the model\n");
      return 1;
    }
    api.SetVision(&vision);
  }
  odana::server::http::Server server;
  if (const std::string error = server.Listen(host, port); !error.empty()) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  std::printf("[backend: %s, context %lld]\n", engine.backend_info().c_str(),
              static_cast<long long>(engine.max_context()));
  // Load facts for the log (ARCHITECTURE 4.7.3); device_mb is 0 on the CPU
  // backend (no device tensors).
  std::printf(
      "start model=%s arch=%s ctx=%lld load_ms=%.0f device_mb=%.1f "
      "kv_row_bytes=%lld state_bytes=%lld\n",
      alias.c_str(), engine.architecture().c_str(),
      static_cast<long long>(engine.max_context()), load_ms,
      double(engine.tensor_bytes()) / kBytesPerMb,
      static_cast<long long>(engine.KvRowBytes()),
      static_cast<long long>(engine.StateBytes()));
  std::printf("listening on http://%s:%u\n", host.c_str(), unsigned(port));
  std::fflush(stdout);
  server.Serve(
      [&](const odana::server::http::Request& request,
          odana::server::http::Responder& out) { api.Handle(request, out); },
      [&] { return api.IdleStep(); });
}
