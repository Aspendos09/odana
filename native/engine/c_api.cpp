// C API of the minimal native engine (tests via ctypes, native/cli.cpp).
//
// One model at a time. Sizes as doubles, text through (out, capacity) ->
// bytes needed, as in core/gguf/gguf_c_api.cpp.
//   odana_model_load(path) -> 0 ok, 1 error (odana_model_error explains)
//   odana_model_load_override(path, overrides, use_vulkan)  same, with
//                                            --override-kv "K=T:V,..." lines
//   odana_dequantize(type, src, n, dst)      rows to float32 (tests)
//   odana_tokenize(text, len, out_ids, cap)  -> number of ids
//   odana_token_text(id, out, cap)           -> bytes of the token
//   odana_model_step(token, position)        -> greedy next token
//   odana_model_forward(ids, n, first_pos)   -> greedy next token after n
//                                               tokens (prompt in one call)
//   odana_model_eos()                        -> end-of-sequence id
//   odana_model_logits(out, cap)             -> vocab size; logits of last step
//   odana_profile_enable(on)                 Vulkan per-kernel GPU profile
//   on/off odana_profile_report(out, cap)           -> bytes of the profile CSV
//   odana_roofline_report(out, cap)          -> bytes of the device ceilings
//   CSV
//
// Extending: sampling options and chat templates come with the API module
// (ARCHITECTURE 4.1); this file stays a thin wrapper.

#include <algorithm>
#include <cstring>
#include <optional>
#include <span>
#include <string>

#include "base/export.h"
#include "engine/engine.h"
#include "quants/dequant.h"

namespace {
std::optional<odana::engine::Engine> g_model;
std::string g_error;

double Copy(const std::string& text, uint8_t* out, double capacity) {
  if (double(text.size()) <= capacity)
    std::memcpy(out, text.data(), text.size());
  return double(text.size());
}
}  // namespace

ODANA_EXPORT(odana_model_load) int32_t odana_model_load(const char* path) {
  g_model.emplace();
  g_error = g_model->Load(path, false);
  return g_error.empty() ? 0 : 1;
}

ODANA_EXPORT(odana_model_load_vulkan)
int32_t odana_model_load_vulkan(const char* path) {
  g_model.emplace();
  g_error = g_model->Load(path, true);
  return g_error.empty() ? 0 : 1;
}

/// Loads path with llama.cpp-style metadata overrides (ARCHITECTURE 4.1):
/// overrides is "KEY=TYPE:VALUE[,KEY=TYPE:VALUE...]" or "" (nullptr = none),
/// use_vulkan 0 = CPU reference backend, 1 = Vulkan exact. 0 ok, 1 error.
ODANA_EXPORT(odana_model_load_override)
int32_t odana_model_load_override(const char* path, const char* overrides,
                                  int32_t use_vulkan) {
  g_model.emplace();
  g_error = g_model->Load(path, use_vulkan != 0, false,
                          overrides != nullptr ? overrides : "");
  return g_error.empty() ? 0 : 1;
}

ODANA_EXPORT(odana_model_error)
double odana_model_error(uint8_t* out, double capacity) {
  return Copy(g_error, out, capacity);
}

ODANA_EXPORT(odana_dequantize)
void odana_dequantize(uint32_t type, const uint8_t* src, double n, float* dst) {
  odana::quants::Dequantize(type, src, int64_t(n), dst);
}

ODANA_EXPORT(odana_tokenize)
double odana_tokenize(const char* text, double length, int32_t* out,
                      double capacity) {
  if (!g_model) return 0;
  const auto ids = g_model->tokenizer().Encode({text, size_t(length)});
  for (size_t i = 0; i < ids.size() && double(i) < capacity; ++i)
    out[i] = ids[i];
  return double(ids.size());
}

ODANA_EXPORT(odana_token_text)
double odana_token_text(int32_t id, uint8_t* out, double capacity) {
  return !g_model ? 0 : Copy(g_model->tokenizer().Decode(id), out, capacity);
}

ODANA_EXPORT(odana_model_step)
int32_t odana_model_step(int32_t token, int32_t position) {
  return !g_model ? -1 : g_model->Step(token, position);
}

ODANA_EXPORT(odana_model_forward)
int32_t odana_model_forward(const int32_t* ids, int32_t n,
                            int32_t first_position) {
  if (!g_model || n <= 0) return -1;
  return g_model->Forward({ids, size_t(n)}, first_position);
}

ODANA_EXPORT(odana_profile_enable) void odana_profile_enable(int32_t on) {
  if (g_model) g_model->EnableProfiling(on != 0);
}

/// The profile since odana_profile_enable as CSV (Engine::ProfileCsv); copies
/// it into out when capacity allows and returns its size in bytes.
ODANA_EXPORT(odana_profile_report)
double odana_profile_report(uint8_t* out, double capacity) {
  return !g_model ? 0 : Copy(g_model->ProfileCsv(), out, capacity);
}

/// The Vulkan device's measured ceilings as CSV (Engine::RooflineCsv,
/// ARCHITECTURE 5.3.3; computed once per load); copies it into out when
/// capacity allows and returns its size in bytes.
ODANA_EXPORT(odana_roofline_report)
double odana_roofline_report(uint8_t* out, double capacity) {
  return !g_model ? 0 : Copy(g_model->RooflineCsv(), out, capacity);
}

ODANA_EXPORT(odana_model_eos) int32_t odana_model_eos() {
  return !g_model ? -1 : g_model->tokenizer().eos();
}

/// Copies the last step's logits (vocab floats) into out when capacity allows;
/// returns the vocabulary size.
ODANA_EXPORT(odana_model_logits)
double odana_model_logits(float* out, double capacity) {
  if (!g_model) return 0;
  const int64_t n = g_model->vocab();
  if (double(n) <= capacity) std::ranges::copy(g_model->Logits(), out);
  return double(n);
}
