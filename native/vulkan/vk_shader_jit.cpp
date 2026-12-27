// Runtime GLSL -> SPIR-V shader JIT (see vk_shader_jit.h).
// Zero raw owning pointers; no shell invocation (fork/execvp + stdin pipe).

#include "vulkan/vk_shader_jit.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace odana::vulkan {
namespace {

namespace fs = std::filesystem;

constexpr uint64_t kFnvOffset = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

uint64_t FnvUpdate(uint64_t h, std::string_view s) {
  for (unsigned char c : s) {
    h ^= uint64_t(c);
    h *= kFnvPrime;
  }
  return h;
}

std::string Hex16(uint64_t v) {
  char buf[17]{};
  std::snprintf(buf, sizeof(buf), "%016llx",
                static_cast<unsigned long long>(v));
  return buf;
}

std::string Trim(std::string_view s) {
  while (!s.empty() &&
         (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' ||
          s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() &&
         (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' ||
          s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return std::string(s);
}

std::vector<std::pair<std::string, std::string>> CanonicalDefines(
    std::vector<std::pair<std::string, std::string>> defs) {
  std::sort(defs.begin(), defs.end());
  defs.erase(std::unique(defs.begin(), defs.end()), defs.end());
  return defs;
}

bool ValidSpirv(const std::vector<uint32_t>& words) {
  return words.size() >= 5 && words[0] == kSpirvMagic;
}

std::optional<std::vector<uint32_t>> ReadSpirvFile(const fs::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return std::nullopt;
  const std::streamsize sz = in.tellg();
  if (sz < 20 || (sz % 4) != 0) return std::nullopt;
  in.seekg(0, std::ios::beg);
  std::vector<uint32_t> words(size_t(sz / 4));
  if (!in.read(reinterpret_cast<char*>(words.data()), sz)) {
    return std::nullopt;
  }
  if (!ValidSpirv(words)) return std::nullopt;
  return words;
}

#ifndef _WIN32
struct ScopedUnlink {
  fs::path path;
  ~ScopedUnlink() {
    std::error_code ec;
    if (!path.empty()) fs::remove(path, ec);
  }
};

struct ScopedFd {
  int fd = -1;
  ~ScopedFd() {
    if (fd >= 0) ::close(fd);
  }
  void Close() {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
};

std::atomic<uint64_t> g_jit_seq{0};

std::optional<std::vector<uint32_t>> RunGlslangInRam(
    const std::string& glslang, const std::string& shader_dir,
    std::string_view glsl_source,
    const std::vector<std::pair<std::string, std::string>>& defines,
    std::string* err_out) {
  // Prefer /dev/shm (RAM tmpfs, zero NVMe wear).
  fs::path tmp_dir = fs::path("/dev/shm");
  std::error_code ec;
  if (!fs::is_directory(tmp_dir, ec)) {
    tmp_dir = fs::temp_directory_path(ec);
  }
  const uint64_t seq = g_jit_seq.fetch_add(1, std::memory_order_relaxed);
  const fs::path spv_path =
      tmp_dir / ("odana_jit_" + std::to_string(static_cast<long>(::getpid())) +
                 "_" + std::to_string(seq) + ".spv");
  ScopedUnlink cleanup{spv_path};

  int in_pipe[2] = {-1, -1};
  int err_pipe[2] = {-1, -1};
  if (::pipe(in_pipe) != 0) {
    if (err_out) *err_out = "pipe() failed for shader JIT";
    return std::nullopt;
  }
  if (::pipe(err_pipe) != 0) {
    ::close(in_pipe[0]);
    ::close(in_pipe[1]);
    if (err_out) *err_out = "pipe() failed for shader JIT stderr";
    return std::nullopt;
  }

  std::vector<std::string> args;
  args.push_back(glslang);
  args.push_back("--stdin");
  args.push_back("-S");
  args.push_back("comp");
  args.push_back("-V");
  args.push_back("--target-env");
  args.push_back("vulkan1.2");
  if (!shader_dir.empty()) {
    args.push_back("-I" + shader_dir);
  }
  for (const auto& [k, v] : defines) {
    if (k.empty()) continue;
    if (v.empty()) {
      args.push_back("-D" + k);
    } else {
      args.push_back("-D" + k + "=" + v);
    }
  }
  args.push_back("-o");
  args.push_back(spv_path.string());

  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(in_pipe[0]);
    ::close(in_pipe[1]);
    ::close(err_pipe[0]);
    ::close(err_pipe[1]);
    if (err_out) *err_out = "fork() failed for glslangValidator";
    return std::nullopt;
  }
  if (pid == 0) {
    ::dup2(in_pipe[0], STDIN_FILENO);
    ::dup2(err_pipe[1], STDOUT_FILENO);
    ::dup2(err_pipe[1], STDERR_FILENO);
    ::close(in_pipe[0]);
    ::close(in_pipe[1]);
    ::close(err_pipe[0]);
    ::close(err_pipe[1]);
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (std::string& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    ::execvp(argv[0], argv.data());
    _exit(127);
  }

  ScopedFd write_fd{in_pipe[1]};
  ScopedFd err_read_fd{err_pipe[0]};
  ::close(in_pipe[0]);
  ::close(err_pipe[1]);

  size_t written = 0;
  while (written < glsl_source.size()) {
    const ssize_t n = ::write(write_fd.fd, glsl_source.data() + written,
                              glsl_source.size() - written);
    if (n <= 0) break;
    written += size_t(n);
  }
  write_fd.Close();

  std::string diag;
  char buf[512];
  for (;;) {
    const ssize_t n = ::read(err_read_fd.fd, buf, sizeof(buf));
    if (n <= 0) break;
    diag.append(buf, size_t(n));
  }
  err_read_fd.Close();

  int status = 0;
  (void)::waitpid(pid, &status, 0);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    if (err_out) {
      *err_out = "glslangValidator failed (exit " +
                 std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1) +
                 "): " + diag;
    }
    return std::nullopt;
  }

  auto words = ReadSpirvFile(spv_path);
  if (!words) {
    if (err_out) *err_out = "invalid SPIR-V emitted by glslangValidator";
    return std::nullopt;
  }
  return words;
}
#endif

}  // namespace

ShaderJitKey MakeFusedPointwiseKey(uint32_t flags) {
  ShaderJitKey key{};
  key.template_name = "fused_pointwise.comp";
  if ((flags & kFpWithBias) != 0) key.defines.emplace_back("WITH_BIAS", "1");
  if ((flags & kFpActSilu) != 0) key.defines.emplace_back("ACT_SILU", "1");
  if ((flags & kFpActGeluTanh) != 0) {
    key.defines.emplace_back("ACT_GELU_TANH", "1");
  }
  if ((flags & kFpActRelu2) != 0) key.defines.emplace_back("ACT_RELU2", "1");
  if ((flags & kFpWithScale) != 0) key.defines.emplace_back("WITH_SCALE", "1");
  if ((flags & kFpWithSoftcap) != 0) {
    key.defines.emplace_back("WITH_SOFTCAP", "1");
  }
  if ((flags & kFpWithResidual) != 0) {
    key.defines.emplace_back("WITH_RESIDUAL_ADD", "1");
  }
  return key;
}

std::vector<std::pair<std::string, std::string>> ParseDefinesCsv(
    std::string_view csv) {
  std::vector<std::pair<std::string, std::string>> out;
  size_t pos = 0;
  while (pos < csv.size()) {
    const size_t comma = csv.find(',', pos);
    const std::string_view token =
        comma == std::string_view::npos ? csv.substr(pos)
                                        : csv.substr(pos, comma - pos);
    const std::string trimmed = Trim(token);
    if (!trimmed.empty()) {
      const size_t eq = trimmed.find('=');
      if (eq == std::string::npos) {
        out.emplace_back(trimmed, "");
      } else {
        out.emplace_back(Trim(std::string_view(trimmed).substr(0, eq)),
                         Trim(std::string_view(trimmed).substr(eq + 1)));
      }
    }
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return out;
}

ShaderJit::ShaderJit(std::string shader_dir, std::string disk_cache_dir)
    : shader_dir_(std::move(shader_dir)),
      disk_cache_dir_(std::move(disk_cache_dir)) {
  if (disk_cache_dir_.empty()) {
    if (const char* env = std::getenv("ODANA_SHADER_CACHE_DIR")) {
      disk_cache_dir_ = env;
    }
  }
}

std::string ShaderJit::ResolveShaderDir() const {
  if (!shader_dir_.empty()) return shader_dir_;
  if (const char* env = std::getenv("ODANA_SHADER_DIR")) {
    if (env[0] != '\0') return env;
  }
  std::error_code ec;
  const fs::path local = fs::path("native/vulkan/shaders");
  if (fs::is_directory(local, ec)) return local.string();
  const fs::path parent = fs::path("../native/vulkan/shaders");
  if (fs::is_directory(parent, ec)) return parent.string();
  return local.string();
}

std::string ShaderJit::ResolveGlslang() const {
  if (const char* env = std::getenv("ODANA_GLSLANG")) {
    if (env[0] != '\0') return env;
  }
  if (const char* home = std::getenv("HOME")) {
    const fs::path pinned =
        fs::path(home) / ".local/opt/glslang-16.7.0/bin/glslangValidator";
    std::error_code ec;
    if (fs::exists(pinned, ec)) return pinned.string();
  }
  return "glslangValidator";
}

uint64_t ShaderJit::HashKey(const ShaderJitKey& key,
                            std::string_view source) const {
  const auto sorted = CanonicalDefines(key.defines);
  uint64_t h = kFnvOffset;
  h = FnvUpdate(h, key.template_name);
  h = FnvUpdate(h, "\0src\0");
  h = FnvUpdate(h, source);
  for (const auto& [k, v] : sorted) {
    h = FnvUpdate(h, "\0def\0");
    h = FnvUpdate(h, k);
    h = FnvUpdate(h, "=");
    h = FnvUpdate(h, v);
  }
  return h;
}

std::string ShaderJit::DiskCachePath(uint64_t hash) const {
  if (disk_cache_dir_.empty()) return {};
  return (fs::path(disk_cache_dir_) / (Hex16(hash) + ".spv")).string();
}

std::optional<std::vector<uint32_t>> ShaderJit::LoadFromDisk(
    uint64_t hash) const {
  const std::string p = DiskCachePath(hash);
  if (p.empty()) return std::nullopt;
  return ReadSpirvFile(p);
}

void ShaderJit::SaveToDisk(uint64_t hash,
                           const std::vector<uint32_t>& words) const {
  const std::string p = DiskCachePath(hash);
  if (p.empty() || !ValidSpirv(words)) return;
  std::error_code ec;
  fs::create_directories(fs::path(disk_cache_dir_), ec);
  if (ec) return;
  const fs::path tmp = p + ".tmp";
  std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
  if (!out) return;
  out.write(reinterpret_cast<const char*>(words.data()),
            std::streamsize(words.size() * sizeof(uint32_t)));
  out.close();
  if (!out.fail()) {
    fs::rename(tmp, p, ec);
  }
}

std::optional<std::vector<uint32_t>> ShaderJit::CompileFile(
    const ShaderJitKey& key, std::string* err_out, uint64_t* hash_out) {
  const std::string dir = ResolveShaderDir();
  const fs::path full = fs::path(dir) / key.template_name;
  std::ifstream in(full, std::ios::binary);
  if (!in) {
    if (err_out) *err_out = "shader template not found: " + full.string();
    return std::nullopt;
  }
  const std::string src((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
  return CompileSource(key.template_name, src, key.defines, err_out, hash_out);
}

std::optional<std::vector<uint32_t>> ShaderJit::CompileSource(
    std::string_view cache_tag, std::string_view glsl_source,
    const std::vector<std::pair<std::string, std::string>>& defines,
    std::string* err_out, uint64_t* hash_out) {
  ShaderJitKey canon{};
  canon.template_name.assign(cache_tag.data(), cache_tag.size());
  canon.defines = CanonicalDefines(defines);
  const uint64_t hash = HashKey(canon, glsl_source);
  if (hash_out != nullptr) *hash_out = hash;

  if (auto it = mem_cache_.find(hash); it != mem_cache_.end()) {
    ++stats_.mem_hits;
    return it->second;
  }
  if (auto from_disk = LoadFromDisk(hash)) {
    ++stats_.disk_hits;
    auto [it, _] = mem_cache_.emplace(hash, std::move(*from_disk));
    return it->second;
  }

#ifdef _WIN32
  if (err_out) {
    *err_out = "runtime shader JIT requires Linux glslangValidator";
  }
  return std::nullopt;
#else
  auto compiled = RunGlslangInRam(ResolveGlslang(), ResolveShaderDir(),
                                  glsl_source, canon.defines, err_out);
  if (!compiled) return std::nullopt;
  ++stats_.compiles;
  SaveToDisk(hash, *compiled);
  auto [it, _] = mem_cache_.emplace(hash, std::move(*compiled));
  return it->second;
#endif
}

}  // namespace odana::vulkan
