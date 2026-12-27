// GPU-free, pure C++20 decode controller shared by odana_server and
// odana_eval --session (ARCHITECTURE 17.2).
//
// Input: a step's logit row (std::span<const float>), optional precomputed
// greedy argmax, generated token history, and optional ban/penalty lists.
// Output: the next token id plus accumulated entropy/temperature/repulsion
// stats. Has zero Vulkan, HTTP, or file I/O dependencies so a cluster
// coordinator or edge node can run the exact same controller.
//
// When thermostat, repulsion, and DRY are all off (default), Step() takes a
// zero-overhead bit-identical pass-through directly to Sampler::Sample() (or
// precomputed_greedy when greedy without penalties).
//
// Extending: add a new decode-time shaping stage as an opt-in field in
// DecodeConfig and a helper in decode_controller.cpp keeping the dormant path
// untouched.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "server/sampler.h"

namespace odana::server {

struct DecodeConfig {
  SamplingParams sampling{};
  // Stall-gated PID entropy thermostat (target_ent <= 0 disables).
  float target_ent = 0.0f;
  float ent_kp = 0.6f;
  float ent_ki = 0.0f;
  float ent_hysteresis = 0.0f;
  float temp_min = 0.3f;
  float temp_max = 1.35f;
  // Sorted-vector repetition repulsion on low-entropy streaks (<= 0 disables).
  float repel_low = 0.0f;
  int64_t repel_after = 32;
  int64_t repel_window = 64;
  int64_t repel_min_count = 3;
  float repel_pen = 1.5f;
  // Optional stall gate for thermostat & repulsion (gate_ent <= 0 disables,
  // preserving always-on behavior when target_ent/repel_low are set).
  float gate_ent = 0.0f;
  int64_t gate_streak = 24;
  float cool_ent = 0.75f;
  int64_t cool_after = 16;
  // Optional DRY n-gram suffix penalty (<= 0 disables).
  float dry_multiplier = 0.0f;
  float dry_base = 1.75f;
  int32_t dry_allowed_length = 2;
  int32_t dry_penalty_last_n = 256;
};

struct DecodeStats {
  double ent_sum = 0.0;
  double temp_sum = 0.0;
  int64_t ent_count = 0;
  int64_t repel_steps = 0;
  int64_t gate_trips = 0;
  int64_t gated_steps = 0;

  [[nodiscard]] double ent_mean() const {
    return ent_count > 0 ? ent_sum / double(ent_count) : 0.0;
  }
  [[nodiscard]] double temp_mean() const {
    return ent_count > 0 ? temp_sum / double(ent_count) : 0.0;
  }
};

/// Shannon entropy (nats) of the softmax distribution over logits.
/// Uses 16-lane partial reductions so Clang vectorizes without -ffast-math.
[[nodiscard]] double EntropyOf(std::span<const float> logits);

class DecodeController {
 public:
  explicit DecodeController(const DecodeConfig& config);

  /// True when thermostat, repulsion, DRY, or stall-gate tracking is enabled.
  [[nodiscard]] bool active() const {
    return use_thermostat_ || use_repel_ || use_dry_ || use_gate_;
  }
  [[nodiscard]] bool tracks_entropy() const {
    return use_thermostat_ || use_repel_ || use_gate_;
  }
  [[nodiscard]] bool uses_gate() const { return use_gate_; }
  [[nodiscard]] const DecodeStats& stats() const { return stats_; }

  /// Resets EMA entropy, stall streak, integral term, and stats.
  void Reset();

  /// Chooses the next token from logits using the configured shaping pipeline.
  /// precomputed_greedy >= 0 avoids scanning logits when greedy and unmodified.
  [[nodiscard]] int32_t Step(Sampler& sampler, std::span<const float> logits,
                             int32_t precomputed_greedy,
                             std::span<const int32_t> history,
                             std::span<const int32_t> ban_ids = {},
                             std::span<const int32_t> penalty_ids = {},
                             float penalty = 0.0f);

 private:
  void ApplyDryPenalty(std::span<float> row, std::span<const int32_t> history);
  void CollectRepelIds(std::span<const int32_t> history, size_t vocab);

  DecodeConfig config_;
  bool use_thermostat_ = false;
  bool use_repel_ = false;
  bool use_dry_ = false;
  bool use_gate_ = false;
  bool gate_open_ = false;
  double ema_ent_ = 0.0;
  double ent_integral_ = 0.0;
  float last_temp_ = 0.0f;
  int64_t low_streak_ = 0;
  int64_t gate_low_streak_ = 0;
  int64_t gate_cool_streak_ = 0;
  DecodeStats stats_{};
  std::vector<float> adjusted_;
  std::vector<int32_t> window_sorted_;
  std::vector<int32_t> repel_ids_;
};

}  // namespace odana::server
