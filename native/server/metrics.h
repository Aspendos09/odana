// Performance figures of the local server (ARCHITECTURE 4.7.3): one
// request's phase times as a log line, and running totals as Prometheus text
// for GET /metrics.
//
// Input: RequestStats filled by ChatApi (token counts; times in milliseconds,
// steady clock), per-token times (ms) for SummarizeLatencies, ServerGauges
// (instant values the caller owns). Output: text (one log line without the
// newline; a Prometheus exposition body).
// Cost: nothing here runs per token. ChatApi takes a few steady_clock::now()
// readings per token (~20-50 ns each, against >= ~10 ms per token) and pushes
// one float; everything else runs once per request.
// Leaves to others: taking the times (chat_api), writing lines and serving
// HTTP (chat_api, http), GPU-side timestamps (odana_cli --profile).
//
// Extending: a new phase is a RequestStats field, a FormatRequestLine key
// appended at the end (log readers match the existing order), and, when it
// adds up over a run, a ServerMetrics counter; keep tests/test_server_http.py
// in step.

#pragma once

#include <chrono>
#include <cstdint>
#include <span>
#include <string>

namespace odana::server {

/// Order statistics of per-token times (ms): NumPy's default (linear)
/// percentile, the largest value and the mean. All zero for no samples.
struct LatencySummary {
  double p50 = 0.0;
  double p90 = 0.0;
  double p99 = 0.0;
  double max = 0.0;
  double mean = 0.0;
};

/// Percentile q in [0, 1] of sorted (ascending) values with linear
/// interpolation between the two nearest ranks, as numpy.percentile's
/// default; 0 for an empty span.
constexpr double LinearPercentile(std::span<const double> sorted, double q) {
  if (sorted.empty()) return 0.0;
  const double rank = q * double(sorted.size() - 1);
  const size_t lo = size_t(rank);
  if (lo + 1 >= sorted.size()) return sorted[sorted.size() - 1];
  const double frac = rank - double(lo);
  return sorted[lo] + (sorted[lo + 1] - sorted[lo]) * frac;
}

/// p50/p90/p99/max/mean of ms (one entry per token interval). Copies and
/// sorts once: called at the end of a request, never per token.
[[nodiscard]] LatencySummary SummarizeLatencies(std::span<const float> ms);

/// Everything one finished request's log line reports. Times in ms.
struct RequestStats {
  std::string id;              // reply id (chatcmpl-..., msg_...)
  const char* route = "";      // "chat" or "messages"
  int64_t prompt = 0;          // prompt tokens, cached ones included
  int64_t cached = 0;          // prompt tokens reused from the cache
  int64_t generated = 0;       // completion tokens
  std::string finish;          // stop, length, tool_calls, error
  double prefill_ms = 0.0;     // whole Prefill call
  double decode_ms = 0.0;      // after prefill to the end of the token loop
  double prep_ms = 0.0;        // options + template + tokenize + images
  double image_ms = 0.0;       // part of prep_ms: decoding and encoding images
  double restore_ms = 0.0;     // part of prefill: checkpoint and park restores
  double park_ms = 0.0;        // part of prefill: copying rows aside
  double ckpt_ms = 0.0;        // part of prefill: saving state checkpoints
  double forward_ms = 0.0;     // part of prefill: token and image forwards
  double ttft_ms = 0.0;        // request read -> first token sampled
  double total_ms = 0.0;       // request read -> reply written
  double sample_ms = 0.0;      // part of decode: logit read + sampler
  double stream_ms = 0.0;      // part of decode: parse + SSE write per token
  double step_ms = 0.0;        // part of decode: engine Step
  LatencySummary tpot;         // time between consecutive sampled tokens
  const char* cache = "none";  // prefill start: prefix, ckpt, disk, none
  bool resumed = false;        // the parked sequence was restored
  bool stream = false;
  bool greedy = false;  // argmax from the engine, no host sampling
  bool gone = false;    // the client left before the reply ended
};

/// The "request ..." log line (no newline): the fields of the first release
/// (prompt cached gen finish prefill_ms decode_tps) in their order and
/// format, then the 4.7.3 fields. Rates are 0 when their time is 0.
[[nodiscard]] std::string FormatRequestLine(const RequestStats& s);

/// Instant values for /metrics that ChatApi owns.
struct ServerGauges {
  int64_t context_tokens = 0;    // tokens the engine holds (consumed_)
  int64_t parked_sequences = 0;  // conversations parked in host memory
  int64_t parked_tokens = 0;     // their tokens, summed
  int64_t disk_chats = 0;        // conversations stored on disk
  int64_t disk_bytes = 0;        // their files
  int64_t context_max = 0;       // positions the model can hold
  int64_t cache_host_bytes = 0;  // checkpoints + parked rows + images
  double uptime_s = 0.0;
};

/// Running totals since the server started (single-threaded, like the
/// server: no atomics).
class ServerMetrics {
 public:
  /// A request that produced a reply (its tokens and times add up).
  void RecordRequest(const RequestStats& s);
  /// A refused or failed request (counted, nothing else).
  void RecordFailure() {
    ++requests_;
    ++failed_;
  }
  void RecordLoop() { ++loops_; }
  void RecordPark() { ++parks_; }
  void RecordResume() { ++resumes_; }
  void RecordDiskLoad() { ++disk_loads_; }

  /// Prometheus text exposition (version 0.0.4) of the totals and gauges.
  [[nodiscard]] std::string Prometheus(const ServerGauges& g) const;

 private:
  int64_t requests_ = 0, failed_ = 0;
  int64_t prompt_tokens_ = 0, cached_tokens_ = 0, generated_tokens_ = 0;
  double prefill_s_ = 0.0, decode_s_ = 0.0;
  int64_t loops_ = 0, parks_ = 0, resumes_ = 0, disk_loads_ = 0;
};

/// Milliseconds between two steady-clock readings, as double (sub-ms
/// precision for per-token parts).
inline double MsBetween(std::chrono::steady_clock::time_point from,
                        std::chrono::steady_clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

/// Adds the time from construction to destruction to *sink (ms). For phases
/// with several exits.
class ScopedMs {
 public:
  explicit ScopedMs(double* sink)
      : sink_(sink), start_(std::chrono::steady_clock::now()) {}
  ~ScopedMs() { *sink_ += MsBetween(start_, std::chrono::steady_clock::now()); }
  ScopedMs(const ScopedMs&) = delete;
  ScopedMs& operator=(const ScopedMs&) = delete;

 private:
  double* sink_;
  std::chrono::steady_clock::time_point start_;
};

}  // namespace odana::server
