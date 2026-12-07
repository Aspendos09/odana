// odana_server: the local OpenAI-compatible server (ARCHITECTURE 4.7).
//
// Usage: odana_server MODEL.gguf [--host 127.0.0.1] [--port 8080] [--vulkan]
//        [--fast] [--kv-q8] [--ctx N] [--alias NAME] [--mmproj FILE]
//        [--temp F] [--top-p F] [--top-k K] [--min-p F]
//        [--no-thinking] [--reasoning-budget N]
// Loads the model, prints "listening on http://HOST:PORT" when ready (tests
// and scripts wait for that line) and serves until killed.
// --ctx sets the context length (ODANA_MAX_CONTEXT); --alias the model id
// clients see (default: the file name without .gguf); --mmproj loads a vision
// encoder so image_url parts work (ARCHITECTURE 4.9 A).
// Leaves to others: everything per request (chat_api), sockets (http).
//
// Extending: options that llama-server has (--threads, -np) map here.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "engine/engine.h"
#include "server/chat_api.h"
#include "server/http.h"

namespace {

constexpr uint16_t kDefaultPort = 8080;
constexpr const char* kDefaultHost = "127.0.0.1";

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
                 "[--fast] [--kv-q8] [--ctx N] [--alias NAME] [--mmproj FILE] "
                 "[--temp F] [--top-p F] [--top-k K] [--min-p F] "
                 "[--no-thinking] [--reasoning-budget N]\n",
                 argv[0]);
    return 2;
  }
  const std::string model_path = argv[1];
  std::string host = kDefaultHost;
  uint16_t port = kDefaultPort;
  bool use_vulkan = false, fast = false;
  std::string alias = ModelName(model_path);
  std::string mmproj;  // --mmproj: vision encoder for image_url parts
  odana::server::ChatApi::Defaults defaults;
  for (int i = 2; i < argc; ++i) {
    const auto value = [&]() -> std::string {
      return i + 1 < argc ? argv[++i] : std::string();
    };
    if (std::strcmp(argv[i], "--host") == 0) host = value();
    else if (std::strcmp(argv[i], "--port") == 0) port = uint16_t(std::atoi(value().c_str()));
    else if (std::strcmp(argv[i], "--vulkan") == 0) use_vulkan = true;
    else if (std::strcmp(argv[i], "--fast") == 0) fast = true;
    else if (std::strcmp(argv[i], "--kv-q8") == 0) SetEnv("ODANA_KV_Q8", "1");
    else if (std::strcmp(argv[i], "--ctx") == 0) SetEnv("ODANA_MAX_CONTEXT", value());
    else if (std::strcmp(argv[i], "--alias") == 0) alias = value();
    else if (std::strcmp(argv[i], "--mmproj") == 0) mmproj = value();
    else if (std::strcmp(argv[i], "--temp") == 0)
      defaults.sampling.temperature = std::strtof(value().c_str(), nullptr);
    else if (std::strcmp(argv[i], "--top-p") == 0)
      defaults.sampling.top_p = std::strtof(value().c_str(), nullptr);
    else if (std::strcmp(argv[i], "--top-k") == 0)
      defaults.sampling.top_k = std::atoi(value().c_str());
    else if (std::strcmp(argv[i], "--min-p") == 0)
      defaults.sampling.min_p = std::strtof(value().c_str(), nullptr);
    else if (std::strcmp(argv[i], "--no-thinking") == 0)
      defaults.thinking = false;
    else if (std::strcmp(argv[i], "--reasoning-budget") == 0) {
      defaults.reasoning_budget = std::atoll(value().c_str());
      if (defaults.reasoning_budget == 0) defaults.thinking = false;
    } else {
      std::fprintf(stderr, "unknown option %s\n", argv[i]);
      return 2;
    }
  }

  static odana::engine::Engine engine;  // large: keep it off the stack
  if (const std::string error = engine.Load(model_path.c_str(), use_vulkan, fast);
      !error.empty()) {
    std::fprintf(stderr, "load failed: %s\n", error.c_str());
    return 1;
  }
  odana::server::ChatApi api(engine, alias, engine.max_context());
  api.SetDefaults(defaults);
  static odana::engine::VisionEngine vision;  // --mmproj (ARCHITECTURE 4.9 A)
  if (!mmproj.empty()) {
    if (const std::string error = vision.Load(mmproj.c_str(), use_vulkan);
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
  std::printf("[backend: %s, context %lld]\nlistening on http://%s:%u\n",
              engine.backend_info().c_str(),
              static_cast<long long>(engine.max_context()), host.c_str(),
              unsigned(port));
  std::fflush(stdout);
  server.Serve([&](const odana::server::http::Request& request,
                   odana::server::http::Responder& out) {
    api.Handle(request, out);
  });
}
