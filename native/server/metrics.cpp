// Request log line, latency summary and /metrics text (see metrics.h).

#include "server/metrics.h"

#include <algorithm>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <vector>

namespace odana::server {
namespace {

// Compile-time checks of LinearPercentile against numpy.percentile values.
constexpr double kFour[] = {1.0, 2.0, 3.0, 4.0};
static_assert(LinearPercentile(kFour, 0.5) == 2.5);  // np: 2.5
static_assert(LinearPercentile(kFour, 0.0) == 1.0);
static_assert(LinearPercentile(kFour, 1.0) == 4.0);
static_assert(LinearPercentile(std::span<const double>(kFour, 1), 0.9) == 1.0);
static_assert(LinearPercentile({}, 0.5) == 0.0);

constexpr double kP50 = 0.50, kP90 = 0.90, kP99 = 0.99;
constexpr double kMsPerSecond = 1000.0;

/// Appends printf-formatted text to out.
void Appendf(std::string* out, const char* format, ...)
    __attribute__((format(printf, 2, 3)));
void Appendf(std::string* out, const char* format, ...) {
  char buffer[512];
  va_list args;
  va_start(args, format);
  const int n = std::vsnprintf(buffer, sizeof(buffer), format, args);
  va_end(args);
  if (n > 0) out->append(buffer, size_t(std::min(n, int(sizeof(buffer) - 1))));
}

/// tokens per second over ms; 0 when no time passed.
double Rate(int64_t tokens, double ms) {
  return ms > 0.0 ? double(tokens) * kMsPerSecond / ms : 0.0;
}

/// One metric with its HELP and TYPE lines.
void Metric(std::string* out, const char* name, const char* type,
            const char* help, double value) {
  Appendf(out, "# HELP %s %s\n# TYPE %s %s\n", name, help, name, type);
  // Integers print without a fraction (counters of tokens and requests).
  if (value == double(int64_t(value))) {
    Appendf(out, "%s %" PRId64 "\n", name, int64_t(value));
  } else {
    Appendf(out, "%s %.6f\n", name, value);
  }
}

}  // namespace

LatencySummary SummarizeLatencies(std::span<const float> ms) {
  LatencySummary s;
  if (ms.empty()) return s;
  std::vector<double> sorted(ms.begin(), ms.end());
  std::sort(sorted.begin(), sorted.end());
  double sum = 0.0;
  for (const double v : sorted) sum += v;
  s.p50 = LinearPercentile(sorted, kP50);
  s.p90 = LinearPercentile(sorted, kP90);
  s.p99 = LinearPercentile(sorted, kP99);
  s.max = sorted.back();
  s.mean = sum / double(sorted.size());
  return s;
}

std::string FormatRequestLine(const RequestStats& s) {
  std::string line;
  // First-release fields: same order and format (log readers match them).
  Appendf(&line,
          "request id=%s route=%s prompt=%" PRId64 " cached=%" PRId64
          " gen=%" PRId64 " finish=%s prefill_ms=%" PRId64 " decode_tps=%.1f",
          s.id.c_str(), s.route, s.prompt, s.cached, s.generated,
          s.finish.c_str(), int64_t(s.prefill_ms),
          Rate(s.generated, s.decode_ms));
  Appendf(&line,
          " prefill_tps=%.1f ttft_ms=%.2f total_ms=%.2f prep_ms=%.2f"
          " image_ms=%.2f",
          Rate(s.prompt - s.cached, s.forward_ms), s.ttft_ms, s.total_ms,
          s.prep_ms, s.image_ms);
  Appendf(&line,
          " cache=%s resumed=%d restore_ms=%.2f park_ms=%.2f ckpt_ms=%.2f"
          " forward_ms=%.2f",
          s.cache, int(s.resumed), s.restore_ms, s.park_ms, s.ckpt_ms,
          s.forward_ms);
  Appendf(&line,
          " decode_ms=%.2f sample_ms=%.2f stream_ms=%.2f step_ms=%.2f"
          " tpot_p50_ms=%.2f tpot_p90_ms=%.2f tpot_max_ms=%.2f",
          s.decode_ms, s.sample_ms, s.stream_ms, s.step_ms, s.tpot.p50,
          s.tpot.p90, s.tpot.max);
  Appendf(&line, " stream=%d greedy=%d gone=%d", int(s.stream), int(s.greedy),
          int(s.gone));
  return line;
}

void ServerMetrics::RecordRequest(const RequestStats& s) {
  ++requests_;
  prompt_tokens_ += s.prompt;
  cached_tokens_ += s.cached;
  generated_tokens_ += s.generated;
  prefill_s_ += s.prefill_ms / kMsPerSecond;
  decode_s_ += s.decode_ms / kMsPerSecond;
}

std::string ServerMetrics::Prometheus(const ServerGauges& g) const {
  std::string out;
  Metric(&out, "odana_requests_total", "counter",
         "Chat and messages requests (failed ones included).",
         double(requests_));
  Metric(&out, "odana_requests_failed_total", "counter",
         "Requests refused or failed before a reply.", double(failed_));
  Metric(&out, "odana_prompt_tokens_total", "counter",
         "Prompt tokens, cached ones included.", double(prompt_tokens_));
  Metric(&out, "odana_cached_tokens_total", "counter",
         "Prompt tokens reused from the prefix cache.", double(cached_tokens_));
  Metric(&out, "odana_prefill_tokens_total", "counter",
         "Prompt tokens processed (prompt minus cached).",
         double(prompt_tokens_ - cached_tokens_));
  Metric(&out, "odana_prefill_seconds_total", "counter",
         "Time spent in prefill.", prefill_s_);
  Metric(&out, "odana_generated_tokens_total", "counter", "Completion tokens.",
         double(generated_tokens_));
  Metric(&out, "odana_decode_seconds_total", "counter",
         "Time spent generating tokens.", decode_s_);
  Metric(&out, "odana_loops_total", "counter",
         "Replies stopped by the repetition loop guard.", double(loops_));
  Metric(&out, "odana_parks_total", "counter",
         "Sequences parked for a side request.", double(parks_));
  Metric(&out, "odana_resumes_total", "counter", "Parked sequences restored.",
         double(resumes_));
  Metric(&out, "odana_context_tokens", "gauge", "Tokens the engine holds now.",
         double(g.context_tokens));
  Metric(&out, "odana_parked_sequences", "gauge",
         "Conversations parked in host memory.", double(g.parked_sequences));
  Metric(&out, "odana_parked_tokens", "gauge",
         "Tokens of the parked conversations.", double(g.parked_tokens));
  Metric(&out, "odana_disk_loads_total", "counter",
         "Conversations continued from disk.", double(disk_loads_));
  Metric(&out, "odana_disk_chats", "gauge", "Conversations stored on disk.",
         double(g.disk_chats));
  Metric(&out, "odana_disk_bytes", "gauge",
         "Size of the conversations stored on disk.", double(g.disk_bytes));
  Metric(&out, "odana_context_max", "gauge",
         "Positions the loaded model can hold.", double(g.context_max));
  Metric(&out, "odana_cache_host_bytes", "gauge",
         "Host memory of checkpoints, parked rows and cached images.",
         double(g.cache_host_bytes));
  Metric(&out, "odana_uptime_seconds", "gauge",
         "Seconds since the server started.", g.uptime_s);
  return out;
}

}  // namespace odana::server
