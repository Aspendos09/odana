// Per-problem Vulkan tuning database (ARCHITECTURE 16.5): two-layer lookup
// (user DB on disk overrides embedded system DB defaults). Records are
// plain text ("# odana-perfdb v1", optional "# build=... driver=..."), parsed
// strictly with once-only warnings on malformed lines. No Vulkan headers.
//
// Inputs: OpKey, GpuFamily, optional build/driver strings, optional user file.
// Outputs: PerfDbRecord (variant + per-key tuning overrides), LoadUser /
// SaveUser.
// Leaves to others: searching candidates on the GPU (vk_tune.cpp), applying
// records inside Select() (vk_select.h).
//
// Extending: add a tuning field to PerfDbRecord, parse/format it in
// vk_perfdb.cpp, and apply it in Select()/dispatch.

#ifndef ODANA_NATIVE_VULKAN_VK_PERFDB_H_
#define ODANA_NATIVE_VULKAN_VK_PERFDB_H_

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "vulkan/vk_device_profile.h"
#include "vulkan/vk_select.h"

namespace odana::vulkan {

/// ODANA_TUNE mode (ARCHITECTURE 16.5).
enum class TuneMode : uint8_t {
  kUse,      // use DB record if present, else default heuristic (default)
  kSearch,   // search missing keys on first sight (in --tune / vk_tune)
  kRefresh,  // re-search existing keys as well
  kOff,      // ignore DB, use default heuristic only
};

/// Parses ODANA_TUNE env text; unknown text defaults to kUse with a warning.
TuneMode ParseTuneMode(const char* env);

/// One Perf DB entry keyed by (family, OpKeyBucketed).
struct PerfDbRecord {
  GpuFamily family = GpuFamily::kUnknown;
  OpKeyBucketed key{};
  Variant variant = Variant::kUnsupported;
  uint32_t matvec_rows = 0;  // 0 = keep device Tuning default
  uint32_t gemm_tile = 0;
  uint32_t mmq_threads = 0;
  uint32_t mmq_tm = 0;
  uint32_t mmq_tn = 0;
  uint32_t mulmm_tile = 0;
  uint32_t fa_rows = 0;
  uint32_t dec_slice = 0;
};

struct PerfDb {
  std::vector<PerfDbRecord> system_records;
  std::vector<PerfDbRecord> user_records;
  bool enabled = true;

  /// Loads embedded system defaults (e.g. RDNA2 RX 6700 XT baseline).
  void LoadSystemDefaults();

  /// Parses records from plain text into `out` (appending). Validates header
  /// build/driver when `expect_build` / `expect_driver` are non-empty; returns
  /// false if header mismatches (ignoring all user records).
  static bool ParseText(std::string_view text,
                        std::string_view expect_build,
                        std::string_view expect_driver,
                        std::vector<PerfDbRecord>* out,
                        int* skipped_lines = nullptr);

  /// Formats a list of records as versioned plain text.
  static std::string FormatText(const std::vector<PerfDbRecord>& records,
                                std::string_view build_id = {},
                                std::string_view driver_ver = {});

  /// Default user Perf DB path for `device_key` (Linux ~/.cache/odana/perfdb,
  /// Windows %LOCALAPPDATA%\odana\perfdb).
  static std::string UserDbPath(std::string_view device_key);

  /// Loads user DB from `path` (replaces user_records). Returns true if loaded
  /// with matching build/driver.
  bool LoadUserFile(const std::string& path, std::string_view build_id = {},
                    std::string_view driver_ver = {});

  /// Inserts or replaces a user record matching (family, key).
  void SetUserRecord(const PerfDbRecord& rec);

  /// Persists user_records to `path` (creating parent dirs).
  bool SaveUserFile(const std::string& path, std::string_view build_id = {},
                    std::string_view driver_ver = {}) const;

  /// Lookup: user DB overrides system DB. Returns nullptr if disabled or absent.
  [[nodiscard]] const PerfDbRecord* Find(GpuFamily family,
                                         const OpKeyBucketed& key) const;
};

/// Returns a Tuning copy with non-zero fields from `rec` applied.
[[nodiscard]] inline Tuning ApplyRecordTuning(const Tuning& base,
                                              const PerfDbRecord& rec) {
  Tuning t = base;
  if (rec.matvec_rows != 0) t.matvec_rows = rec.matvec_rows;
  if (rec.gemm_tile != 0) t.gemm_tile = rec.gemm_tile;
  if (rec.mmq_threads != 0) t.mmq_threads = rec.mmq_threads;
  if (rec.mmq_tm != 0) t.mmq_tm = rec.mmq_tm;
  if (rec.mmq_tn != 0) t.mmq_tn = rec.mmq_tn;
  if (rec.mulmm_tile != 0) t.mulmm_tile = rec.mulmm_tile;
  if (rec.fa_rows != 0) t.fa_rows = rec.fa_rows;
  if (rec.dec_slice != 0) t.dec_slice = rec.dec_slice;
  return t;
}

/// Checks `db` first (if non-null and enabled); if a valid, eligible record
/// matches `(ClassifyFamily(facts), BucketKey(key))`, returns it and writes
/// the per-key Tuning into `out_tuning`. Otherwise falls back to pure Select().
[[nodiscard]] Choice SelectWithDb(const OpKey& key, const DeviceFacts& facts,
                                  const Tuning& tuning, const PerfDb* db,
                                  Tuning* out_tuning = nullptr);

}  // namespace odana::vulkan

#endif  // ODANA_NATIVE_VULKAN_VK_PERFDB_H_
