// Pure C++20 decode controller implementation (see decode_controller.h).
//
// Extending: keep the dormant path zero-allocation and bit-identical to
// Sampler::Sample().

#include "server/decode_controller.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

namespace odana::server {
namespace {

constexpr size_t kLanes = 16;
constexpr double kEmaAlpha = 0.1;
constexpr double kMaxIntegral = 5.0;
constexpr double kMaxDryExponent = 20.0;

int32_t ArgmaxSpan(std::span<const float> row) {
  if (row.empty()) return 0;
  size_t best = 0;
  float best_val = row[0];
  for (size_t i = 1; i < row.size(); ++i) {
    if (row[i] > best_val) {
      best_val = row[i];
      best = i;
    }
  }
  return int32_t(best);
}

}  // namespace

double EntropyOf(std::span<const float> logits) {
  if (logits.empty()) return 0.0;
  std::array<float, kLanes> max_lanes;
  max_lanes.fill(-std::numeric_limits<float>::infinity());
  size_t i = 0;
  for (; i + kLanes <= logits.size(); i += kLanes) {
    for (size_t j = 0; j < kLanes; ++j) {
      const float v = logits[i + j];
      if (v > max_lanes[j]) max_lanes[j] = v;
    }
  }
  float mx = *std::max_element(max_lanes.begin(), max_lanes.end());
  for (; i < logits.size(); ++i) {
    if (logits[i] > mx) mx = logits[i];
  }
  if (!std::isfinite(mx)) return 0.0;

  std::array<double, kLanes> sum_lanes{};
  std::array<double, kLanes> weighted_lanes{};
  i = 0;
  for (; i + kLanes <= logits.size(); i += kLanes) {
    for (size_t j = 0; j < kLanes; ++j) {
      const double d = double(logits[i + j] - mx);
      const double e = std::exp(d);
      sum_lanes[j] += e;
      weighted_lanes[j] += e * d;
    }
  }
  double sum = std::accumulate(sum_lanes.begin(), sum_lanes.end(), 0.0);
  double weighted =
      std::accumulate(weighted_lanes.begin(), weighted_lanes.end(), 0.0);
  for (; i < logits.size(); ++i) {
    const double d = double(logits[i] - mx);
    const double e = std::exp(d);
    sum += e;
    weighted += e * d;
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) return 0.0;
  // H = log(sum) - E[d], mathematically equal to -sum(p * log p) in 1 pass.
  const double h = std::log(sum) - (weighted / sum);
  return h > 0.0 && std::isfinite(h) ? h : 0.0;
}

DecodeController::DecodeController(const DecodeConfig& config)
    : config_(config),
      use_thermostat_(config.target_ent > 0.0f &&
                      std::isfinite(config.target_ent)),
      use_repel_(config.repel_low > 0.0f && std::isfinite(config.repel_low)),
      use_dry_(config.dry_multiplier > 0.0f &&
               std::isfinite(config.dry_multiplier) &&
               config.dry_base > 1.0f && std::isfinite(config.dry_base)),
      use_gate_(config.gate_ent > 0.0f && std::isfinite(config.gate_ent)),
      last_temp_(config.sampling.temperature) {}

void DecodeController::Reset() {
  ema_ent_ = 0.0;
  ent_integral_ = 0.0;
  last_temp_ = config_.sampling.temperature;
  low_streak_ = 0;
  gate_open_ = false;
  gate_low_streak_ = 0;
  gate_cool_streak_ = 0;
  stats_ = DecodeStats{};
}

void DecodeController::CollectRepelIds(std::span<const int32_t> history,
                                       size_t vocab) {
  repel_ids_.clear();
  window_sorted_.clear();
  if (history.empty() || config_.repel_window <= 0) return;
  const size_t take = std::min(history.size(), size_t(config_.repel_window));
  const auto win = history.subspan(history.size() - take);
  for (const int32_t id : win) {
    if (id >= 0 && size_t(id) < vocab) window_sorted_.push_back(id);
  }
  if (window_sorted_.empty()) return;
  std::sort(window_sorted_.begin(), window_sorted_.end());
  for (size_t i = 0; i < window_sorted_.size();) {
    size_t j = i + 1;
    while (j < window_sorted_.size() && window_sorted_[j] == window_sorted_[i]) {
      ++j;
    }
    if (int64_t(j - i) >= config_.repel_min_count) {
      repel_ids_.push_back(window_sorted_[i]);
    }
    i = j;
  }
}

void DecodeController::ApplyDryPenalty(std::span<float> row,
                                       std::span<const int32_t> history) {
  if (!use_dry_ || history.size() < 2 || config_.dry_penalty_last_n <= 0) {
    return;
  }
  const size_t take =
      std::min(history.size(), size_t(config_.dry_penalty_last_n));
  const auto win = history.subspan(history.size() - take);
  const int32_t tail = win.back();
  const int32_t allowed = std::max<int32_t>(1, config_.dry_allowed_length);
  for (size_t i = 0; i + 1 < win.size(); ++i) {
    if (win[i] != tail) continue;
    const int32_t next_tok = win[i + 1];
    if (next_tok < 0 || size_t(next_tok) >= row.size()) continue;
    int32_t match = 1;
    while (match < int32_t(i + 1) && match < int32_t(win.size())) {
      const size_t prev_idx = i - size_t(match);
      const size_t tail_idx = win.size() - 1 - size_t(match);
      if (win[prev_idx] != win[tail_idx]) break;
      ++match;
    }
    if (match >= allowed) {
      const double exp_len =
          std::min(kMaxDryExponent, double(match - allowed));
      const float pen =
          config_.dry_multiplier * float(std::pow(double(config_.dry_base), exp_len));
      row[size_t(next_tok)] -= pen;
    }
  }
}

int32_t DecodeController::Step(Sampler& sampler, std::span<const float> logits,
                               int32_t precomputed_greedy,
                               std::span<const int32_t> history,
                               std::span<const int32_t> ban_ids,
                               std::span<const int32_t> penalty_ids,
                               float penalty) {
  SamplingParams params = config_.sampling;
  const bool dormant = !active() && ban_ids.empty() && penalty_ids.empty();
  if (dormant) {
    const bool greedy =
        !HasPenalties(params) &&
        (params.temperature <= 0.0f || params.top_k == 1);
    if (greedy && precomputed_greedy >= 0) return precomputed_greedy;
    return sampler.Sample(logits, params, history);
  }

  repel_ids_.clear();
  bool repel_active = false;
  if (tracks_entropy() && !logits.empty()) {
    const double h = EntropyOf(logits);
    ema_ent_ = stats_.ent_count == 0
                   ? h
                   : ((1.0 - kEmaAlpha) * ema_ent_ + kEmaAlpha * h);
    ++stats_.ent_count;
    stats_.ent_sum += h;
    if (use_gate_ && !gate_open_) {
      gate_low_streak_ =
          ema_ent_ < double(config_.gate_ent) ? gate_low_streak_ + 1 : 0;
      if (gate_low_streak_ >= std::max<int64_t>(1, config_.gate_streak)) {
        gate_open_ = true;
        gate_cool_streak_ = 0;
        ent_integral_ = 0.0;
        last_temp_ = config_.sampling.temperature;
        ++stats_.gate_trips;
      }
    }
    const bool gate_allows = !use_gate_ || gate_open_;
    if (gate_allows) {
      if (use_gate_) ++stats_.gated_steps;
      if (use_thermostat_) {
        const double err = double(config_.target_ent) - ema_ent_;
        if (std::fabs(err) >= double(config_.ent_hysteresis)) {
          ent_integral_ =
              std::clamp(ent_integral_ + err, -kMaxIntegral, kMaxIntegral);
          const float t = config_.sampling.temperature +
                          config_.ent_kp * float(err) +
                          config_.ent_ki * float(ent_integral_);
          last_temp_ = std::clamp(t, config_.temp_min, config_.temp_max);
        }
        params.temperature = last_temp_;
      }
      if (use_repel_) {
        low_streak_ = ema_ent_ < double(config_.repel_low) ? low_streak_ + 1 : 0;
        if (low_streak_ >= config_.repel_after) {
          repel_active = true;
          ++stats_.repel_steps;
          CollectRepelIds(history, logits.size());
        }
      }
      if (use_gate_) {
        gate_cool_streak_ =
            ema_ent_ >= double(config_.cool_ent) ? gate_cool_streak_ + 1 : 0;
        if (gate_cool_streak_ >= std::max<int64_t>(1, config_.cool_after)) {
          gate_open_ = false;
          gate_low_streak_ = 0;
          gate_cool_streak_ = 0;
          ent_integral_ = 0.0;
          low_streak_ = 0;
          last_temp_ = config_.sampling.temperature;
        }
      }
    }
    stats_.temp_sum += double(params.temperature);
  }

  const bool modifies_logits =
      !ban_ids.empty() || !penalty_ids.empty() || repel_active || use_dry_;
  if (!modifies_logits) {
    const bool greedy =
        !HasPenalties(params) &&
        (params.temperature <= 0.0f || params.top_k == 1);
    if (greedy && precomputed_greedy >= 0) return precomputed_greedy;
    return sampler.Sample(logits, params, history);
  }

  adjusted_.assign(logits.begin(), logits.end());
  for (const int32_t id : penalty_ids) {
    if (id >= 0 && size_t(id) < adjusted_.size()) {
      adjusted_[size_t(id)] -= penalty;
    }
  }
  if (repel_active) {
    const float rpen = std::max(penalty, config_.repel_pen);
    for (const int32_t id : repel_ids_) {
      if (id >= 0 && size_t(id) < adjusted_.size()) {
        adjusted_[size_t(id)] -= rpen;
      }
    }
  }
  if (use_dry_) ApplyDryPenalty(adjusted_, history);
  for (const int32_t id : ban_ids) {
    if (id >= 0 && size_t(id) < adjusted_.size()) {
      adjusted_[size_t(id)] = -std::numeric_limits<float>::infinity();
    }
  }
  if (!HasPenalties(params) &&
      (params.temperature <= 0.0f || params.top_k == 1)) {
    return ArgmaxSpan(adjusted_);
  }
  return sampler.Sample(adjusted_, params, history);
}

}  // namespace odana::server
