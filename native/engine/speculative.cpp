// Speculative decoding implementation (see speculative.h).

#include "engine/speculative.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace odana::engine {
namespace {

constexpr size_t kMaxSearchWindow = 32768;

}  // namespace

std::vector<int32_t> SuffixProposer::Propose(std::span<const int32_t> history,
                                             size_t max_draft,
                                             size_t min_ngram,
                                             size_t max_ngram) {
  std::vector<int32_t> draft;
  if (max_draft == 0 || min_ngram == 0 || history.size() <= min_ngram) {
    return draft;
  }
  const size_t n = history.size();
  const size_t max_len = std::min(max_ngram, n - 1);
  const size_t window_start = n > kMaxSearchWindow ? n - kMaxSearchWindow : 0;

  for (size_t len = max_len; len >= min_ngram; --len) {
    const size_t suffix_start = n - len;
    // Search backwards so the most recent match wins on ties.
    for (size_t i = suffix_start; i-- > window_start;) {
      bool match = true;
      for (size_t j = 0; j < len; ++j) {
        if (history[i + j] != history[suffix_start + j]) {
          match = false;
          break;
        }
      }
      if (!match) continue;
      const size_t follow = i + len;
      const size_t avail = n - follow;
      const size_t take = std::min(max_draft, avail);
      draft.reserve(take);
      for (size_t k = 0; k < take; ++k) draft.push_back(history[follow + k]);
      return draft;
    }
    if (len == min_ngram) break;
  }
  return draft;
}

int32_t DecodeSpeculative(Engine& engine, std::vector<int32_t>& history,
                          int32_t first_token, int32_t position,
                          int32_t max_new_tokens, int32_t eos_id,
                          const SpecConfig& cfg, SpecStats* stats,
                          const std::function<bool(int32_t)>& on_token) {
  if (max_new_tokens <= 0 || first_token < 0) return 0;
  int32_t emitted = 0;
  int32_t cur = first_token;
  int32_t pos = position;
  const int64_t state_bytes = engine.StateBytes();
  std::vector<uint8_t> saved_state;
  std::vector<int32_t> verify;
  std::vector<int32_t> verified;

  if (cfg.mode == SpecMode::kMtp && engine.HasMtp()) {
    engine.ResetMtpCache(0);
  }

  while (emitted < max_new_tokens) {
    history.push_back(cur);
    ++emitted;
    if (!on_token(cur)) break;
    if (cur == eos_id || emitted >= max_new_tokens ||
        pos >= engine.max_context()) {
      break;
    }

    const int32_t rem_tokens = max_new_tokens - emitted - 1;
    const int32_t rem_ctx = int32_t(engine.max_context()) - pos - 1;
    const int32_t k_cap =
        std::max(0, std::min({cfg.max_draft, rem_tokens, rem_ctx}));

    const bool use_mtp = cfg.mode == SpecMode::kMtp && engine.HasMtp();
    const int32_t mtp_mark = use_mtp ? engine.MtpCachePos() : 0;
    std::vector<int32_t> draft;
    if (k_cap > 0 && cfg.mode == SpecMode::kNgram) {
      draft = SuffixProposer::Propose(history, size_t(k_cap), cfg.min_ngram,
                                      cfg.max_ngram);
    } else if (k_cap > 0 && use_mtp) {
      draft.reserve(size_t(k_cap));
      for (int32_t i = 0; i < k_cap; ++i) {
        const int32_t tin = i == 0 ? cur : draft[size_t(i - 1)];
        const int32_t d = engine.MtpDraft(tin, pos + i);
        if (d < 0) break;
        draft.push_back(d);
        if (d == eos_id) break;
      }
    }

    if (draft.empty()) {
      if (use_mtp) engine.ResetMtpCache(mtp_mark);
      const int32_t nxt = engine.Step(cur, pos);
      if (stats != nullptr) {
        ++stats->steps;
        ++stats->verify_calls;
      }
      if (nxt < 0) break;
      pos += 1;
      cur = nxt;
      continue;
    }

    if (state_bytes > 0) {
      saved_state.resize(size_t(state_bytes));
      if (!engine.SaveState(saved_state)) {
        if (use_mtp) engine.ResetMtpCache(mtp_mark);
        const int32_t nxt = engine.Step(cur, pos);
        if (stats != nullptr) {
          ++stats->steps;
          ++stats->verify_calls;
        }
        if (nxt < 0) break;
        pos += 1;
        cur = nxt;
        continue;
      }
    }

    const size_t d = draft.size();
    verify.clear();
    verify.reserve(d + 1);
    verify.push_back(cur);
    for (int32_t tok : draft) verify.push_back(tok);
    verified.assign(d + 1, -1);

    if (!engine.ForwardGreedyAll(verify, pos, verified)) {
      if (use_mtp) engine.ResetMtpCache(mtp_mark);
      if (state_bytes > 0) (void)engine.RestoreState(saved_state, pos);
      const int32_t nxt = engine.Step(cur, pos);
      if (stats != nullptr) {
        ++stats->steps;
        ++stats->verify_calls;
      }
      if (nxt < 0) break;
      pos += 1;
      cur = nxt;
      continue;
    }

    size_t accepted = 0;
    bool stopped = false;
    while (accepted < d && verified[accepted] == draft[accepted]) {
      const int32_t tok = draft[accepted];
      history.push_back(tok);
      ++emitted;
      ++accepted;
      if (!on_token(tok) || tok == eos_id || emitted >= max_new_tokens) {
        stopped = true;
        break;
      }
    }

    if (stats != nullptr) {
      ++stats->steps;
      stats->drafted += int64_t(d);
      stats->accepted += int64_t(accepted);
      ++stats->verify_calls;
    }

    if (use_mtp) {
      // Row 0 used committed `cur`; rows 1..accepted used accepted drafts.
      engine.ResetMtpCache(mtp_mark + int32_t(std::min(d, accepted + 1)));
    }

    if (accepted < d && state_bytes > 0) {
      if (!engine.RestoreState(saved_state, pos) ||
          !engine.ForwardNoHead(
              std::span<const int32_t>(verify).first(accepted + 1), pos)) {
        break;
      }
    }
    pos += int32_t(accepted + 1);
    if (stopped) break;
    cur = verified[accepted];
  }
  return emitted;
}

}  // namespace odana::engine
