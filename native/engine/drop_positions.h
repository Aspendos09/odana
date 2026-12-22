// Forgets a range of positions of the running sequence (ARCHITECTURE 4.12):
// later positions move back, their keys and values stay as computed.
//
// Inputs: an engine whose sequence ends at `end` (tokens fed so far) and the
// range [first, first + count). Output: the engine continues at position
// end - count. Full-attention rows move through host memory; sliding rings
// and convolution states go through Model::ShiftState.
//
// Leaves to others: deciding what to forget, and the caller's own record of
// which token sits at which position.
//
// Extending: moving rows on the device instead of through the host needs an
// overlapping row copy in the backend; do it when the copy time is measured
// to matter.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "engine/engine.h"

namespace odana::engine {

/// Drops positions [first, first + count) of a sequence of `end` tokens.
/// earlier: empty = sliding layers keep their last window as it is, dropped
/// tokens included until they age out; else a SaveState snapshot taken at
/// `first` tokens, whose window then precedes the kept tail (nothing of the
/// dropped range stays visible).
/// False when the range is empty or outside [0, end), or the model cannot
/// shift its state: nothing changed then. A failed device copy also returns
/// false, but leaves the sequence unusable (restart or restore it).
[[nodiscard]] inline bool DropPositions(Engine& engine, int32_t first,
                                        int32_t count, int32_t end,
                                        std::span<const uint8_t> earlier = {}) {
  if (first < 0 || count <= 0 || count > end || first > end - count) {
    return false;
  }
  std::vector<uint8_t> state(size_t(engine.StateBytes()));
  if (!engine.SaveState(state) || !engine.ShiftState(state, count)) {
    return false;
  }
  if (!earlier.empty() &&
      !engine.SpliceState(state, earlier, first, end - count)) {
    return false;
  }
  const int64_t tail = end - first - count;
  std::vector<uint8_t> rows(size_t(tail * engine.KvRowBytes()));
  return engine.SaveKvRows(first + count, tail, rows) &&
         engine.RestoreKvRows(first, tail, rows) &&
         engine.RestoreState(state, end - count);
}

}  // namespace odana::engine
