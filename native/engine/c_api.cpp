// C API of the minimal native engine (tests via ctypes, native/cli.cpp).
//
// One model at a time. Sizes as doubles, text through (out, capacity) ->
// bytes needed, as in core/gguf/gguf_c_api.cpp.
//   odana_model_load(path) -> 0 ok, 1 error (odana_model_error explains)
//   odana_model_load_override(path, overrides, use_vulkan)  same, with
//                                            --override-kv "K=T:V,..." lines
//   odana_dequantize(type, src, n, dst)      rows to float32 (tests)
//   odana_tokenize(text, len, out_ids, cap)  -> number of ids
//   odana_pretokenize(pre, text, len, out_ends, cap) -> piece end offsets
//   odana_token_text(id, out, cap)           -> bytes of the token
//   odana_model_step(token, position)        -> greedy next token
//   odana_model_forward(ids, n, first_pos)   -> greedy next token after n
//                                               tokens (prompt in one call)
//   odana_model_forward_embeddings(rows, n, positions, advance, first_pos)
//                                            -> greedy next token after n
//                                               image rows (3 n positions)
//   odana_model_state_bytes()                -> bytes of a state snapshot
//   odana_model_state_save(out, cap)         -> 0 ok, 1 error
//   odana_model_state_restore(src, n, pos)   -> 0 ok, 1 error (next pos)
//   odana_model_eos()                        -> end-of-sequence id
//   odana_tensor_bytes()                     -> device bytes of tensors
//   (Vulkan) odana_model_logits(out, cap)             -> vocab size; logits of
//   last step odana_profile_enable(on)                 Vulkan per-kernel GPU
//   profile on/off odana_profile_report(out, cap)           -> bytes of the
//   profile CSV odana_roofline_report(out, cap)          -> bytes of the device
//   ceilings CSV odana_lost_report(out, cap) -> bytes of the profile against
//   the ceilings CSV odana_profile_wall_us() -> GPU span of the profile, us
//   odana_chat_render(request_json, out, cap) -> bytes of the
//   Qwen3.5 prompt
//                                               (server/chat_template), -1 on
//                                               error (odana_chat_error)
//   odana_chat_error(out, cap)               -> bytes of the last chat error
//   odana_chat_parse(text, tools_json, thinking, out, cap)
//                                            -> bytes of the OpenAI message
//                                               (server/tool_parser)
//   odana_anthropic_to_chat(request_json, out, cap) -> bytes of the OpenAI
//                                               request (server/anthropic_api),
//                                               -1 on error
//   odana_anthropic_reply(message_json, finish, stop_sequence, out, cap)
//                                            -> bytes of the Anthropic message
//   odana_sample_many(logits, n, temperature, top_k, top_p, min_p, seed,
//                     count, out_ids)        count draws (server/sampler)
//   odana_sample_many_penalized(...)         count draws with penalty history
//   odana_detect_loop(tokens, n, period, repeats) -> 1 if repeating tail loop
//   odana_latency_summary(ms, n, out[5])     p50, p90, p99, max, mean
//                                            (server/metrics)
//   odana_vision_load(mmproj_path, use_vulkan) -> 0 ok, 1 error
//                                            (odana_vision_error explains)
//   odana_vision_encode(patches, gh, gw, out, cap) -> floats written, -1
//   odana_vision_encode_image(rgb, w, h, min_px, max_px, out, cap)
//                                            -> floats written, -1
//                                            (engine/vision, ARCHITECTURE 4.8)
//
// Extending: sampling options and chat templates come with the API module
// (ARCHITECTURE 4.1); this file stays a thin wrapper.

#include <algorithm>
#include <cstring>
#include <optional>
#include <span>
#include <string>

#include "base/export.h"
#include "cpu/cpu_fast_backend.h"
#include "engine/audio.h"
#include "engine/engine.h"
#include "engine/policy.h"
#include "engine/speculative.h"
#include "engine/vision.h"
#include "quants/dequant.h"
#include "quants/hadamard.h"
#include "server/anthropic_api.h"
#include "server/chat_template.h"
#include "server/json.h"
#include "server/metrics.h"
#include "server/sampler.h"
#include "server/tool_parser.h"
#include "vulkan/vk_plan.h"
#include "vulkan/vk_shader_jit.h"

namespace {
std::optional<odana::engine::Engine> g_model;
std::string g_error;
std::string g_chat_error;  // last odana_chat_render failure
std::optional<odana::engine::VisionEngine> g_vision;
std::string g_vision_error;
std::optional<odana::engine::AudioEngine> g_audio;
std::string g_audio_error;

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

/// Loads path on the multi-threaded fast CPU backend (--fast without
/// --vulkan, ARCHITECTURE 5.1.1). 0 ok, 1 error.
ODANA_EXPORT(odana_model_load_fast)
int32_t odana_model_load_fast(const char* path) {
  g_model.emplace();
  g_error = g_model->Load(path, false, true);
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

/// Splits text[0..length) with the named pre-tokenizer ("inkling2" / "gpt-4o"
/// / "o200k" -> GPT-4o, anything else -> Qwen2) and writes byte end offsets.
ODANA_EXPORT(odana_pretokenize)
double odana_pretokenize(const char* pre_name, const char* text, double length,
                         int32_t* out_ends, double capacity) {
  const std::string_view name = pre_name ? std::string_view(pre_name) : "";
  const auto pre = (name == "inkling2" || name == "gpt-4o" || name == "o200k")
                       ? odana::engine::PreTokenizer::kGpt4o
                       : odana::engine::PreTokenizer::kQwen2;
  const auto ends = odana::engine::Pretokenize(pre, {text, size_t(length)});
  for (size_t i = 0; i < ends.size() && double(i) < capacity; ++i)
    out_ends[i] = int32_t(ends[i]);
  return double(ends.size());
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

ODANA_EXPORT(odana_model_forward_embeddings)
int32_t odana_model_forward_embeddings(const float* rows, int32_t n,
                                       const int32_t* positions,
                                       int32_t advance,
                                       int32_t first_position) {
  if (!g_model || n <= 0) return -1;
  const uint64_t count = uint64_t(n);
  const odana::models::EmbeddingInput input{
      {rows, count * uint64_t(g_model->hidden())},
      n,
      {positions, 3 * count},
      advance,
      false};
  return g_model->ForwardEmbeddings(input, first_position);
}

ODANA_EXPORT(odana_model_forward_embeddings_ex)
int32_t odana_model_forward_embeddings_ex(const float* rows, int32_t n,
                                          const int32_t* positions,
                                          int32_t advance,
                                          int32_t first_position,
                                          int32_t bidirectional) {
  if (!g_model || n <= 0) return -1;
  const uint64_t count = uint64_t(n);
  const odana::models::EmbeddingInput input{
      {rows, count * uint64_t(g_model->hidden())},
      n,
      {positions, 3 * count},
      advance,
      bidirectional != 0};
  return g_model->ForwardEmbeddings(input, first_position);
}

ODANA_EXPORT(odana_model_state_bytes) double odana_model_state_bytes() {
  return g_model ? double(g_model->StateBytes()) : -1;
}

ODANA_EXPORT(odana_model_state_save)
int32_t odana_model_state_save(uint8_t* out, double capacity) {
  if (!g_model || double(g_model->StateBytes()) != capacity) return 1;
  return g_model->SaveState({out, size_t(capacity)}) ? 0 : 1;
}

ODANA_EXPORT(odana_model_state_restore)
int32_t odana_model_state_restore(const uint8_t* src, double bytes,
                                  int32_t position) {
  if (!g_model) return 1;
  return g_model->RestoreState({src, size_t(bytes)}, position) ? 0 : 1;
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

/// The profile against the device's size-aware ceilings as CSV
/// (Engine::LostCsv, ARCHITECTURE 16.4); copies it into out when capacity
/// allows and returns its size in bytes.
ODANA_EXPORT(odana_lost_report)
double odana_lost_report(uint8_t* out, double capacity) {
  return !g_model ? 0 : Copy(g_model->LostCsv(), out, capacity);
}

/// GPU span of the profiled work in microseconds (Engine::ProfileWallUs).
ODANA_EXPORT(odana_profile_wall_us) double odana_profile_wall_us() {
  return !g_model ? 0 : g_model->ProfileWallUs();
}

/// The Vulkan device's measured ceilings as CSV (Engine::RooflineCsv,
/// ARCHITECTURE 5.3.3; computed once per load); copies it into out when
/// capacity allows and returns its size in bytes.
ODANA_EXPORT(odana_roofline_report)
double odana_roofline_report(uint8_t* out, double capacity) {
  return !g_model ? 0 : Copy(g_model->RooflineCsv(), out, capacity);
}

/// Device bytes of the loaded model's tensors (Vulkan; 0 on the CPU).
ODANA_EXPORT(odana_tensor_bytes) double odana_tensor_bytes() {
  return !g_model ? 0 : double(g_model->tensor_bytes());
}

/// KV cache bytes spilled to host-visible coherent RAM (hybrid KV).
ODANA_EXPORT(odana_kv_host_bytes) double odana_kv_host_bytes() {
  return !g_model ? 0 : double(g_model->kv_host_bytes());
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

/// Renders an OpenAI chat request (JSON text) with the Qwen3.5 template into
/// out when capacity allows; returns the prompt's bytes, or -1 on error.
ODANA_EXPORT(odana_chat_render)
double odana_chat_render(const char* request, uint8_t* out, double capacity) {
  g_chat_error.clear();
  auto value = odana::server::json::Parse(request, &g_chat_error);
  if (!value) return -1;
  auto prompt = odana::server::RenderQwen35(*value, &g_chat_error);
  if (!prompt) return -1;
  return Copy(*prompt, out, capacity);
}

ODANA_EXPORT(odana_chat_render_inkling2)
double odana_chat_render_inkling2(const char* request, uint8_t* out,
                                  double capacity) {
  g_chat_error.clear();
  auto value = odana::server::json::Parse(request, &g_chat_error);
  if (!value) return -1;
  auto prompt = odana::server::RenderInkling2(*value, &g_chat_error);
  if (!prompt) return -1;
  return Copy(*prompt, out, capacity);
}

ODANA_EXPORT(odana_chat_render_inkling2_vision)
double odana_chat_render_inkling2_vision(const char* request, uint8_t* out,
                                         double capacity) {
  g_chat_error.clear();
  auto value = odana::server::json::Parse(request, &g_chat_error);
  if (!value) return -1;
  std::vector<std::string> image_urls;
  auto prompt = odana::server::RenderInkling2(*value, &g_chat_error, nullptr,
                                              nullptr, &image_urls);
  if (!prompt) return -1;
  return Copy(*prompt, out, capacity);
}

/// Parses a generated Qwen3.5 reply into an OpenAI assistant message (JSON
/// text in out when capacity allows); tools_json is the request's tools
/// array ("" or invalid = none), thinking != 0 when thinking was on.
/// Returns the message's bytes.
ODANA_EXPORT(odana_chat_parse)
double odana_chat_parse(const char* text, const char* tools_json,
                        int32_t thinking, uint8_t* out, double capacity) {
  std::string ignored;
  auto tools =
      odana::server::json::Parse(tools_json ? tools_json : "", &ignored);
  const auto message = odana::server::ParseQwen35Reply(
      text, tools ? *tools : odana::server::json::Value{}, thinking != 0);
  return Copy(odana::server::json::Dump(message), out, capacity);
}

/// Translates an Anthropic Messages request (JSON text) into the OpenAI chat
/// request the server generates from (server/anthropic_api); returns its
/// bytes in out when capacity allows, or -1 (odana_chat_error explains).
ODANA_EXPORT(odana_anthropic_to_chat)
double odana_anthropic_to_chat(const char* request, uint8_t* out,
                               double capacity) {
  g_chat_error.clear();
  auto value = odana::server::json::Parse(request, &g_chat_error);
  if (!value) return -1;
  auto chat = odana::server::AnthropicToChat(*value, &g_chat_error);
  if (!chat) return -1;
  return Copy(odana::server::json::Dump(*chat), out, capacity);
}

/// The non-streamed Anthropic message for a parsed OpenAI assistant message
/// (JSON text), the server's finish reason and the stop text that ended it
/// ("" for none); id "msg_test", zero usage. Returns its bytes.
ODANA_EXPORT(odana_anthropic_reply)
double odana_anthropic_reply(const char* message_json, const char* finish,
                             const char* stop_sequence, uint8_t* out,
                             double capacity) {
  std::string ignored;
  auto message = odana::server::json::Parse(message_json, &ignored);
  const auto reply = odana::server::AnthropicMessage(
      "msg_test", "", message ? *message : odana::server::json::Value{}, finish,
      stop_sequence, {});
  return Copy(odana::server::json::Dump(reply), out, capacity);
}

ODANA_EXPORT(odana_chat_parse_inkling2)
double odana_chat_parse_inkling2(const char* text, const char* tools_json,
                                 int32_t thinking, uint8_t* out,
                                 double capacity) {
  std::string ignored;
  auto tools =
      odana::server::json::Parse(tools_json ? tools_json : "", &ignored);
  const auto message = odana::server::ParseInkling2Reply(
      text, tools ? *tools : odana::server::json::Value{}, thinking != 0);
  return Copy(odana::server::json::Dump(message), out, capacity);
}

/// Draws count tokens from n logits with one sampler seeded by seed (the
/// same logits each time; tests compare frequencies with a reference).
ODANA_EXPORT(odana_sample_many)
void odana_sample_many(const float* logits, int32_t n, float temperature,
                       int32_t top_k, float top_p, float min_p, uint64_t seed,
                       int32_t count, int32_t* out) {
  odana::server::Sampler sampler(seed);
  const odana::server::SamplingParams params{temperature, top_k, top_p, min_p};
  for (int32_t i = 0; i < count; ++i)
    out[i] = sampler.Sample(std::span<const float>(logits, size_t(n)), params);
}

/// Draws count tokens with repetition/frequency/presence penalties applied
/// from history[0..history_len).
ODANA_EXPORT(odana_sample_many_penalized)
void odana_sample_many_penalized(const float* logits, int32_t n,
                                 float temperature, int32_t top_k, float top_p,
                                 float min_p, float repeat_penalty,
                                 float frequency_penalty,
                                 float presence_penalty, int32_t repeat_last_n,
                                 const int32_t* history, int32_t history_len,
                                 uint64_t seed, int32_t count, int32_t* out) {
  odana::server::Sampler sampler(seed);
  const odana::server::SamplingParams params{temperature,
                                             top_k,
                                             top_p,
                                             min_p,
                                             repeat_penalty,
                                             frequency_penalty,
                                             presence_penalty,
                                             repeat_last_n};
  const std::span<const int32_t> hist(
      history && history_len > 0 ? history : nullptr,
      history && history_len > 0 ? size_t(history_len) : 0);
  for (int32_t i = 0; i < count; ++i) {
    out[i] =
        sampler.Sample(std::span<const float>(logits, size_t(n)), params, hist);
  }
}

/// Writes p50, p90, p99, max and mean of ms[0..n) (per-token times) to
/// out[0..5) (server/metrics SummarizeLatencies; zeros for n <= 0).
ODANA_EXPORT(odana_latency_summary)
void odana_latency_summary(const float* ms, int32_t n, double* out) {
  const auto s = odana::server::SummarizeLatencies(std::span<const float>(
      ms && n > 0 ? ms : nullptr, ms && n > 0 ? size_t(n) : 0));
  out[0] = s.p50;
  out[1] = s.p90;
  out[2] = s.p99;
  out[3] = s.max;
  out[4] = s.mean;
}

/// Returns 1 if tokens[0..n) ends in a repeating cycle, writing period and
/// repeats when non-null.
ODANA_EXPORT(odana_detect_loop)
int32_t odana_detect_loop(const int32_t* tokens, int32_t n, int32_t* period_out,
                          int32_t* repeats_out) {
  const std::span<const int32_t> span(tokens && n > 0 ? tokens : nullptr,
                                      tokens && n > 0 ? size_t(n) : 0);
  const auto match = odana::server::DetectRepetitionLoop(span);
  if (period_out) *period_out = int32_t(match.period);
  if (repeats_out) *repeats_out = int32_t(match.repeats);
  return match.period > 0 ? 1 : 0;
}

/// Same as odana_detect_loop, with allow_ngram controlling the noisy 4-gram
/// check.
ODANA_EXPORT(odana_detect_loop_ex)
int32_t odana_detect_loop_ex(const int32_t* tokens, int32_t n,
                             int32_t allow_ngram, int32_t* period_out,
                             int32_t* repeats_out) {
  const std::span<const int32_t> span(tokens && n > 0 ? tokens : nullptr,
                                      tokens && n > 0 ? size_t(n) : 0);
  const auto match =
      odana::server::DetectRepetitionLoop(span, allow_ngram != 0);
  if (period_out) *period_out = int32_t(match.period);
  if (repeats_out) *repeats_out = int32_t(match.repeats);
  return match.period > 0 ? 1 : 0;
}

/// Returns 1 if new_calls repeats an earlier non-mutating tool call in
/// messages, 0 if not, or -1 on invalid JSON.
ODANA_EXPORT(odana_detect_tool_loop)
int32_t odana_detect_tool_loop(const char* messages_json,
                               const char* calls_json, int32_t* repeats_out,
                               int32_t* consecutive_out) {
  std::string err;
  auto messages =
      odana::server::json::Parse(messages_json ? messages_json : "[]", &err);
  auto calls = odana::server::json::Parse(calls_json ? calls_json : "[]", &err);
  if (!messages || !calls) return -1;
  const auto match = odana::server::DetectToolCallLoop(*messages, *calls);
  if (repeats_out) *repeats_out = int32_t(match.repeats);
  if (consecutive_out) *consecutive_out = match.consecutive ? 1 : 0;
  return match.repeats > 0 ? 1 : 0;
}

/// Masks old large tool outputs at message index < mask_up_to, writing the
/// resulting JSON into out; returns bytes written or -1 on error.
ODANA_EXPORT(odana_mask_tool_outputs)
double odana_mask_tool_outputs(const char* messages_json, int32_t mask_up_to,
                               int32_t min_chars, uint8_t* out,
                               double capacity) {
  std::string err;
  auto messages =
      odana::server::json::Parse(messages_json ? messages_json : "[]", &err);
  if (!messages) {
    g_chat_error = err;
    return -1.0;
  }
  const size_t wm = mask_up_to > 0 ? size_t(mask_up_to) : 0;
  const size_t min_len = min_chars > 0 ? size_t(min_chars) : 0;
  const auto masked =
      odana::server::MaskToolObservations(*messages, wm, min_len);
  return Copy(odana::server::json::Dump(masked.messages), out, capacity);
}

/// Stage-1 soft nudge: returns 1 (and writes updated JSON to out) when the
/// trailing tool result repeats an earlier non-mutating call, 0 if not, -1 on
/// invalid JSON or insufficient capacity.
ODANA_EXPORT(odana_nudge_repeated_tool)
int32_t odana_nudge_repeated_tool(const char* messages_json, uint8_t* out,
                                  double capacity) {
  std::string err;
  auto messages =
      odana::server::json::Parse(messages_json ? messages_json : "[]", &err);
  if (!messages) return -1;
  if (!odana::server::AnnotateRepeatedTailToolResult(*messages)) return 0;
  const std::string dumped = odana::server::json::Dump(*messages);
  if (Copy(dumped, out, capacity) < 0) return -1;
  if (out && size_t(capacity) > dumped.size()) out[dumped.size()] = 0;
  return 1;
}

/// The reason of the last failed odana_chat_render.
ODANA_EXPORT(odana_chat_error)
double odana_chat_error(uint8_t* out, double capacity) {
  return Copy(g_chat_error, out, capacity);
}

ODANA_EXPORT(odana_vision_load)
int32_t odana_vision_load(const char* path, int32_t use_vulkan) {
  g_vision.emplace();
  // 0 = CPU reference, 1 = Vulkan exact, 2 = Vulkan fast, 3 = CPU fast.
  const bool vk = use_vulkan == 1 || use_vulkan == 2;
  const bool fast = use_vulkan == 2 || use_vulkan == 3;
  g_vision_error = g_vision->Load(path, vk, fast);
  if (g_vision_error.empty()) return 0;
  g_vision.reset();
  return 1;
}

ODANA_EXPORT(odana_vision_error)
double odana_vision_error(uint8_t* out, double capacity) {
  return Copy(g_vision_error, out, capacity);
}

ODANA_EXPORT(odana_vision_encode)
double odana_vision_encode(const float* patches, int32_t gh, int32_t gw,
                           float* out, double capacity) {
  if (!g_vision || gh <= 0 || gw <= 0) return -1;
  const odana::models::Qwen35VisionConfig& c = g_vision->config();
  const uint64_t n = uint64_t(gh) * uint64_t(gw);
  const uint64_t floats =
      n / uint64_t(c.merge * c.merge) * uint64_t(c.projection);
  if (double(floats) > capacity) return -1;
  return double(g_vision->EncodePatches(
      {patches, n * uint64_t(c.patch_values())}, gh, gw, {out, floats}));
}

ODANA_EXPORT(odana_vision_encode_image)
double odana_vision_encode_image(const uint8_t* rgb, int32_t w, int32_t h,
                                 double min_pixels, double max_pixels,
                                 float* out, double capacity) {
  if (!g_vision || w <= 0 || h <= 0) return -1;
  return double(g_vision->EncodeImage(
      {rgb, uint64_t(w) * uint64_t(h) * 3}, {w, h}, int64_t(min_pixels),
      int64_t(max_pixels), {out, uint64_t(capacity)}));
}

ODANA_EXPORT(odana_audio_load)
int32_t odana_audio_load(const char* path, int32_t use_vulkan) {
  g_audio.emplace();
  // 0 = CPU reference, 1 = Vulkan exact, 2 = Vulkan fast, 3 = CPU fast.
  const bool vk = use_vulkan == 1 || use_vulkan == 2;
  const bool fast = use_vulkan == 2 || use_vulkan == 3;
  g_audio_error = g_audio->Load(path, vk, fast);
  if (g_audio_error.empty()) return 0;
  g_audio.reset();
  return 1;
}

ODANA_EXPORT(odana_audio_error)
double odana_audio_error(uint8_t* out, double capacity) {
  return Copy(g_audio_error, out, capacity);
}

ODANA_EXPORT(odana_audio_encode_mel)
double odana_audio_encode_mel(const float* mel, int32_t frames, float* out,
                              double capacity) {
  if (!g_audio || frames <= 0) return -1;
  const uint64_t mel_floats =
      uint64_t(frames) * uint64_t(g_audio->config().mel_bins);
  return double(g_audio->EncodeMel({mel, mel_floats}, frames,
                                   {out, uint64_t(capacity)}));
}

ODANA_EXPORT(odana_audio_encode_wav)
double odana_audio_encode_wav(const uint8_t* wav, double wav_bytes, float* out,
                              double capacity) {
  if (!g_audio || wav_bytes <= 0) return -1;
  return double(g_audio->EncodeWav({wav, uint64_t(wav_bytes)},
                                   {out, uint64_t(capacity)}));
}

/// Normalized FWHT (block 128 or 512) followed by optional sign multiply
/// (ARCHITECTURE 16.11, RESEARCH 38). Returns 0 on success, -1 on bad args.
ODANA_EXPORT(odana_hadamard_rows)
int32_t odana_hadamard_rows(const float* x, int32_t n, int32_t cols,
                            int32_t block_size, const float* signs,
                            float* out) {
  return odana::quants::HadamardTransformRows(x, n, cols, block_size, signs,
                                              out)
             ? 0
             : -1;
}

/// GPU-free dry-run plan from GGUF headers (ARCHITECTURE 16.3). Returns bytes
/// needed for the report text, or -1 on error (odana_model_error explains).
ODANA_EXPORT(odana_plan_report)
double odana_plan_report(const char* path, int32_t fast_math, int32_t context,
                         const char* profile_name, uint8_t* out,
                         double capacity) {
  if (path == nullptr || context <= 0) {
    g_error = "invalid plan arguments";
    return -1;
  }
  bool ok = false;
  const odana::vulkan::DeviceFacts facts = odana::vulkan::SyntheticProfile(
      profile_name != nullptr ? profile_name : "rdna2", &ok);
  if (!ok) {
    g_error = std::string("unknown device profile: ") +
              (profile_name != nullptr ? profile_name : "");
    return -1;
  }
  std::string header;
  odana::gguf::File file{};
  g_error = odana::vulkan::ReadGgufHeaderOnly(path, &header, &file);
  if (!g_error.empty()) return -1;
  const std::string report = odana::vulkan::RunPlan(
      file, facts, odana::vulkan::TuningFor(facts), fast_math != 0, context);
  return Copy(report, out, capacity);
}

/// Header-only model recipe report (ARCHITECTURE 18.1, 18.3). Returns bytes
/// needed for the JSON/text report, or -1 on error (odana_model_error explains).
ODANA_EXPORT(odana_recipe_report)
double odana_recipe_report(const char* path, int32_t as_json, uint8_t* out,
                           double capacity) {
  if (path == nullptr) {
    g_error = "invalid recipe arguments";
    return -1;
  }
  std::string header;
  odana::gguf::File file{};
  g_error = odana::vulkan::ReadGgufHeaderOnly(path, &header, &file);
  if (!g_error.empty()) return -1;
  const std::string report =
      odana::vulkan::FormatRecipeReport(file, as_json != 0, nullptr);
  return Copy(report, out, capacity);
}

/// Computes property-based engine policy from a GGUF header (ARCHITECTURE
/// 16.6). Returns bytes needed for "kv_q8=<0|1> moe_gpu_layers=<N> ctx=<C>
/// context_bytes=<B>", or -1 on error.
ODANA_EXPORT(odana_policy_summary)
double odana_policy_summary(const char* path, double free_vram_bytes,
                            int32_t fast_math, int32_t context, uint8_t* out,
                            double capacity) {
  if (path == nullptr || context <= 0) {
    g_error = "invalid policy arguments";
    return -1;
  }
  std::string header;
  odana::gguf::File file{};
  g_error = odana::vulkan::ReadGgufHeaderOnly(path, &header, &file);
  if (!g_error.empty()) return -1;
  const odana::engine::ModelProperties props =
      odana::engine::ExtractModelProperties(file, path);
  odana::engine::QualityTable quality;
  quality.LoadFromEnvOrDefaults();
  const odana::engine::EnginePolicy pol = odana::engine::ComputePolicy(
      props, int64_t(free_vram_bytes), fast_math != 0, context, quality,
      int64_t(odana::cpu::ReadAvailableRamBytes()));
  char buf[256]{};
  std::snprintf(buf, sizeof(buf),
                "kv_q8=%d moe_gpu_layers=%lld ctx=%d context_bytes=%lld "
                "has_moe=%d host_emb=%d hybrid_kv=%d",
                pol.kv_q8_default ? 1 : 0,
                static_cast<long long>(pol.moe_gpu_layers), pol.max_context,
                static_cast<long long>(pol.context_bytes),
                props.has_moe_experts ? 1 : 0,
                props.host_only_embedding ? 1 : 0, pol.hybrid_kv ? 1 : 0);
  return Copy(buf, out, capacity);
}

/// Loads path with explicit backend, fast_math, and enable_mtp flags.
/// Returns 0 ok, 1 error (odana_model_error explains).
ODANA_EXPORT(odana_model_load_ex)
int32_t odana_model_load_ex(const char* path, int32_t use_vulkan,
                            int32_t fast_math, int32_t enable_mtp) {
  g_model.emplace();
  g_error = g_model->Load(path, use_vulkan != 0, fast_math != 0, "",
                          enable_mtp != 0);
  return g_error.empty() ? 0 : 1;
}

/// Runs tokens[0..n) at first_pos.. and writes greedy argmax after EVERY row
/// into out_ids[0..n). Returns 0 ok, -1 error.
ODANA_EXPORT(odana_model_forward_greedy_all)
int32_t odana_model_forward_greedy_all(const int32_t* ids, int32_t n,
                                       int32_t first_pos, int32_t* out_ids) {
  if (!g_model || ids == nullptr || out_ids == nullptr || n <= 0) return -1;
  return g_model->ForwardGreedyAll({ids, size_t(n)}, first_pos,
                                   {out_ids, size_t(n)})
             ? 0
             : -1;
}

ODANA_EXPORT(odana_model_has_mtp) int32_t odana_model_has_mtp() {
  return (g_model && g_model->HasMtp()) ? 1 : 0;
}

ODANA_EXPORT(odana_model_mtp_draft)
int32_t odana_model_mtp_draft(int32_t next_token, int32_t position) {
  return g_model ? g_model->MtpDraft(next_token, position) : -1;
}

ODANA_EXPORT(odana_model_mtp_cache_pos)
int32_t odana_model_mtp_cache_pos() {
  return g_model ? g_model->MtpCachePos() : -1;
}

ODANA_EXPORT(odana_model_mtp_reset)
void odana_model_mtp_reset(int32_t position) {
  if (g_model) g_model->ResetMtpCache(position);
}

ODANA_EXPORT(odana_spec_propose_suffix)
int32_t odana_spec_propose_suffix(const int32_t* history, int32_t n_history,
                                  int32_t max_draft, int32_t min_ngram,
                                  int32_t max_ngram, int32_t* out_draft) {
  if (history == nullptr || out_draft == nullptr || n_history <= 0 ||
      max_draft <= 0) {
    return 0;
  }
  const auto draft = odana::engine::SuffixProposer::Propose(
      {history, size_t(n_history)}, size_t(max_draft), size_t(min_ngram),
      size_t(max_ngram));
  for (size_t i = 0; i < draft.size(); ++i) out_draft[i] = draft[i];
  return int32_t(draft.size());
}

namespace {
int32_t RunSpecDecode(odana::engine::SpecMode mode, const int32_t* prompt,
                      int32_t n_prompt, int32_t max_new, int32_t max_draft,
                      int32_t* out_ids, int64_t out_stats[4]) {
  if (!g_model || prompt == nullptr || n_prompt <= 0 || max_new <= 0 ||
      out_ids == nullptr) {
    return -1;
  }
  const int32_t first = g_model->Forward({prompt, size_t(n_prompt)}, 0);
  if (first < 0) return -1;
  std::vector<int32_t> history(prompt, prompt + n_prompt);
  odana::engine::SpecConfig cfg{};
  cfg.mode = mode;
  cfg.max_draft = max_draft > 0 ? max_draft : 4;
  odana::engine::SpecStats stats{};
  int32_t count = 0;
  const int32_t emitted = odana::engine::DecodeSpeculative(
      *g_model, history, first, n_prompt, max_new, g_model->tokenizer().eos(),
      cfg, &stats, [&](int32_t tok) {
        out_ids[count++] = tok;
        return true;
      });
  if (out_stats != nullptr) {
    out_stats[0] = stats.steps;
    out_stats[1] = stats.drafted;
    out_stats[2] = stats.accepted;
    out_stats[3] = stats.verify_calls;
  }
  return emitted;
}
}  // namespace

ODANA_EXPORT(odana_spec_decode_ngram)
int32_t odana_spec_decode_ngram(const int32_t* prompt, int32_t n_prompt,
                                int32_t max_new, int32_t max_draft,
                                int32_t* out_ids, int64_t* out_stats) {
  return RunSpecDecode(odana::engine::SpecMode::kNgram, prompt, n_prompt,
                       max_new, max_draft, out_ids, out_stats);
}

ODANA_EXPORT(odana_spec_decode_mtp)
int32_t odana_spec_decode_mtp(const int32_t* prompt, int32_t n_prompt,
                              int32_t max_new, int32_t max_draft,
                              int32_t* out_ids, int64_t* out_stats) {
  return RunSpecDecode(odana::engine::SpecMode::kMtp, prompt, n_prompt,
                       max_new, max_draft, out_ids, out_stats);
}

namespace {
std::optional<odana::vulkan::ShaderJit> g_mem_jit;
#ifdef ODANA_WITH_VULKAN
std::optional<odana::vulkan::VkBackend> g_jit_vk;
#endif
}  // namespace

/// Compiles fused_pointwise.comp via ShaderJit (ARCHITECTURE 18.2). When
/// `disk_cache_dir` is empty, reuses a persistent in-memory ShaderJit; when
/// non-empty, instantiates a fresh ShaderJit to test opt-in disk cache reload.
ODANA_EXPORT(odana_vk_jit_compile_test)
int32_t odana_vk_jit_compile_test(const char* defines_csv,
                                   const char* disk_cache_dir,
                                   uint64_t* out_hash, uint32_t* out_magic,
                                   uint32_t* out_words, uint64_t* out_compiles,
                                   uint64_t* out_mem_hits,
                                   uint64_t* out_disk_hits) {
  if (defines_csv == nullptr) return -1;
  odana::vulkan::ShaderJitKey key{};
  key.template_name = "fused_pointwise.comp";
  key.defines = odana::vulkan::ParseDefinesCsv(defines_csv);

  std::string err;
  uint64_t hash = 0;
  std::optional<std::vector<uint32_t>> words;
  odana::vulkan::ShaderJitStats stats{};
  if (disk_cache_dir != nullptr && disk_cache_dir[0] != '\0') {
    odana::vulkan::ShaderJit fresh({}, disk_cache_dir);
    words = fresh.CompileFile(key, &err, &hash);
    stats = fresh.stats();
  } else {
    if (!g_mem_jit) g_mem_jit.emplace();
    const auto before = g_mem_jit->stats();
    words = g_mem_jit->CompileFile(key, &err, &hash);
    const auto after = g_mem_jit->stats();
    stats.compiles = after.compiles - before.compiles;
    stats.mem_hits = after.mem_hits - before.mem_hits;
    stats.disk_hits = after.disk_hits - before.disk_hits;
  }
  if (!words || words->empty()) {
    g_error = err;
    return -1;
  }
  if (out_hash) *out_hash = hash;
  if (out_magic) *out_magic = (*words)[0];
  if (out_words) *out_words = uint32_t(words->size());
  if (out_compiles) *out_compiles = stats.compiles;
  if (out_mem_hits) *out_mem_hits = stats.mem_hits;
  if (out_disk_hits) *out_disk_hits = stats.disk_hits;
  return 0;
}

#ifdef ODANA_WITH_VULKAN
/// Compiles and executes fused_pointwise.comp on demand inside VkBackend.
ODANA_EXPORT(odana_vk_jit_run_pointwise)
int32_t odana_vk_jit_run_pointwise(uint32_t flags, float* inout,
                                   const float* bias, const float* residual,
                                   uint32_t count, float scale, float softcap,
                                   uint64_t* out_compiles) {
  if (inout == nullptr || count == 0) return -1;
  if (!g_jit_vk) {
    g_jit_vk.emplace();
    odana::gguf::File empty{};
    g_error = g_jit_vk->Init(empty, {}, false);
    if (!g_error.empty()) {
      g_jit_vk.reset();
      return -1;
    }
  }
  std::span<float> io_span{inout, count};
  std::span<const float> b_span =
      bias != nullptr ? std::span<const float>{bias, count}
                      : std::span<const float>{};
  std::span<const float> r_span =
      residual != nullptr ? std::span<const float>{residual, count}
                          : std::span<const float>{};
  return g_jit_vk->RunJitFusedPointwise(flags, io_span, b_span, r_span, scale,
                                         softcap, out_compiles)
             ? 0
             : -1;
}
#endif
