// Per-problem Vulkan tuning database (see vk_perfdb.h).

#include "vulkan/vk_perfdb.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace odana::vulkan {
namespace {

constexpr std::string_view kHeaderMagic = "# odana-perfdb v1";

// Embedded system DB baseline (mirrors native/vulkan/perfdb/rdna2.txt).
constexpr std::string_view kSystemRdna2Db =
    "# odana-perfdb v1\n"
    "family=amd-rdna op=linear type=12 layout=default r=12 c=12 n=4 grp=0 "
    "exp=0 hd=0 fast=1 -> variant=mul_mmq mmq_threads=128 mmq_tm=4 mmq_tn=8\n"
    "family=amd-rdna op=linear type=14 layout=default r=12 c=12 n=4 grp=0 "
    "exp=0 hd=0 fast=1 -> variant=mul_mmq mmq_threads=128 mmq_tm=4 mmq_tn=8\n"
    "family=amd-rdna op=linear type=13 layout=default r=12 c=12 n=4 grp=0 "
    "exp=0 hd=0 fast=1 -> variant=mul_mmq mmq_threads=128 mmq_tm=4 mmq_tn=8\n"
    "family=amd-rdna op=linear type=8 layout=default r=12 c=12 n=4 grp=0 "
    "exp=0 hd=0 fast=1 -> variant=mul_mmq mmq_threads=128 mmq_tm=4 mmq_tn=8\n"
    "family=amd-rdna op=attention type=0 layout=kv_f16 r=4 c=10 n=4 grp=4 "
    "exp=0 hd=128 fast=1 -> variant=attention_fa fa_rows=32\n"
    "family=amd-rdna op=attention type=0 layout=kv_q8 r=5 c=10 n=4 grp=8 "
    "exp=0 hd=128 fast=1 -> variant=attention_fa fa_rows=32\n"
    "family=amd-rdna op=attention type=0 layout=kv_f16 r=4 c=10 n=0 grp=4 "
    "exp=0 hd=128 fast=1 -> variant=attention_dec\n"
    "family=amd-rdna op=attention type=0 layout=kv_q8 r=5 c=10 n=0 grp=8 "
    "exp=0 hd=128 fast=1 -> variant=attention_dec\n";

std::string_view Trim(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' ||
                        s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' ||
                        s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return s;
}

bool ParseUint64(std::string_view s, uint64_t* out) {
  if (s.empty()) return false;
  uint64_t v = 0;
  for (char ch : s) {
    if (ch < '0' || ch > '9') return false;
    v = v * 10 + uint64_t(ch - '0');
  }
  *out = v;
  return true;
}

bool ParseFamily(std::string_view s, GpuFamily* out) {
  for (uint8_t i = 0; i <= uint8_t(GpuFamily::kImagination); ++i) {
    const auto fam = GpuFamily(i);
    if (s == FamilyName(fam)) {
      *out = fam;
      return true;
    }
  }
  return false;
}

bool ParseOp(std::string_view s, Op* out) {
  for (uint8_t i = 0; i <= uint8_t(Op::kFullAttention); ++i) {
    const auto op = Op(i);
    if (s == OpName(op)) {
      *out = op;
      return true;
    }
  }
  return false;
}

bool ParseLayout(std::string_view s, Layout* out) {
  for (uint8_t i = 0; i <= uint8_t(Layout::kKvTurbo4); ++i) {
    const auto lay = Layout(i);
    if (s == LayoutName(lay)) {
      *out = lay;
      return true;
    }
  }
  return false;
}

bool ParseVariant(std::string_view s, Variant* out) {
  for (uint8_t i = 0; i <= uint8_t(Variant::kUnsupported); ++i) {
    const auto v = Variant(i);
    if (s == VariantName(v)) {
      *out = v;
      return true;
    }
  }
  return false;
}

bool ParseRecordLine(std::string_view line, PerfDbRecord* rec) {
  const size_t arrow = line.find("->");
  if (arrow == std::string_view::npos) return false;
  const std::string_view lhs = Trim(line.substr(0, arrow));
  const std::string_view rhs = Trim(line.substr(arrow + 2));

  PerfDbRecord out{};
  bool has_fam = false, has_op = false, has_var = false;
  const auto parse_tokens = [](std::string_view part, auto&& fn) {
    size_t pos = 0;
    while (pos < part.size()) {
      while (pos < part.size() && (part[pos] == ' ' || part[pos] == '\t')) {
        ++pos;
      }
      if (pos >= part.size()) break;
      size_t end = part.find_first_of(" \t", pos);
      if (end == std::string_view::npos) end = part.size();
      const std::string_view tok = part.substr(pos, end - pos);
      const size_t eq = tok.find('=');
      if (eq == std::string_view::npos) return false;
      if (!fn(tok.substr(0, eq), tok.substr(eq + 1))) return false;
      pos = end;
    }
    return true;
  };

  const bool lhs_ok =
      parse_tokens(lhs, [&](std::string_view k, std::string_view v) {
        uint64_t num = 0;
        if (k == "family") {
          has_fam = ParseFamily(v, &out.family);
          return has_fam;
        }
        if (k == "op") {
          has_op = ParseOp(v, &out.key.op);
          return has_op;
        }
        if (k == "layout") return ParseLayout(v, &out.key.layout);
        if (!ParseUint64(v, &num)) return false;
        if (k == "type") {
          out.key.ggml_type = uint32_t(num);
        } else if (k == "r") {
          out.key.rows_b = uint8_t(num);
        } else if (k == "c") {
          out.key.cols_b = uint8_t(num);
        } else if (k == "n") {
          out.key.n_b = uint8_t(num);
        } else if (k == "grp") {
          out.key.group = int32_t(num);
        } else if (k == "exp") {
          out.key.experts = int32_t(num);
        } else if (k == "hd") {
          out.key.head_dim = int32_t(num);
        } else if (k == "fast") {
          out.key.fast_math = num != 0;
        } else {
          return false;
        }
        return true;
      });
  if (!lhs_ok || !has_fam || !has_op) return false;

  const bool rhs_ok =
      parse_tokens(rhs, [&](std::string_view k, std::string_view v) {
        if (k == "variant") {
          has_var = ParseVariant(v, &out.variant);
          return has_var;
        }
        uint64_t num = 0;
        if (!ParseUint64(v, &num)) return false;
        if (k == "matvec_rows") {
          out.matvec_rows = uint32_t(num);
        } else if (k == "gemm_tile") {
          out.gemm_tile = uint32_t(num);
        } else if (k == "mmq_threads") {
          out.mmq_threads = uint32_t(num);
        } else if (k == "mmq_tm") {
          out.mmq_tm = uint32_t(num);
        } else if (k == "mmq_tn") {
          out.mmq_tn = uint32_t(num);
        } else if (k == "mulmm_tile") {
          out.mulmm_tile = uint32_t(num);
        } else if (k == "fa_rows") {
          out.fa_rows = uint32_t(num);
        } else if (k == "dec_slice") {
          out.dec_slice = uint32_t(num);
        } else {
          return false;
        }
        return true;
      });
  if (!rhs_ok || !has_var) return false;
  *rec = out;
  return true;
}

std::string SanitizeFilename(std::string_view name) {
  std::string out;
  out.reserve(name.size());
  for (char ch : name) {
    const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                    (ch >= '0' && ch <= '9') || ch == '-' || ch == '_';
    out.push_back(ok ? ch : '_');
  }
  return out.empty() ? "default" : out;
}

void WarnOnce(const char* msg) {
  static bool warned = false;
  if (!warned) {
    warned = true;
    std::fprintf(stderr, "perfdb: %s\n", msg);
  }
}

}  // namespace

TuneMode ParseTuneMode(const char* env) {
  if (env == nullptr || env[0] == '\0' || std::strcmp(env, "use") == 0) {
    return TuneMode::kUse;
  }
  if (std::strcmp(env, "search") == 0) return TuneMode::kSearch;
  if (std::strcmp(env, "refresh") == 0) return TuneMode::kRefresh;
  if (std::strcmp(env, "off") == 0) return TuneMode::kOff;
  std::fprintf(stderr, "perfdb: unknown ODANA_TUNE='%s', defaulting to 'use'\n",
               env);
  return TuneMode::kUse;
}

void PerfDb::LoadSystemDefaults() {
  system_records.clear();
  (void)ParseText(kSystemRdna2Db, {}, {}, &system_records, nullptr);
}

bool PerfDb::ParseText(std::string_view text, std::string_view expect_build,
                       std::string_view expect_driver,
                       std::vector<PerfDbRecord>* out, int* skipped_lines) {
  int skipped = 0;
  bool saw_header = false;
  std::string_view file_build, file_driver;
  std::vector<PerfDbRecord> parsed;

  size_t pos = 0;
  while (pos < text.size()) {
    size_t end = text.find('\n', pos);
    if (end == std::string_view::npos) end = text.size();
    const std::string_view line = Trim(text.substr(pos, end - pos));
    pos = end + 1;
    if (line.empty()) continue;
    if (line.front() == '#') {
      if (line == kHeaderMagic) {
        saw_header = true;
      } else {
        const size_t b = line.find("build=");
        if (b != std::string_view::npos) {
          std::string_view rest = line.substr(b + 6);
          const size_t sp = rest.find_first_of(" \t");
          file_build = sp == std::string_view::npos ? rest : rest.substr(0, sp);
        }
        const size_t d = line.find("driver=");
        if (d != std::string_view::npos) {
          std::string_view rest = line.substr(d + 7);
          const size_t sp = rest.find_first_of(" \t");
          file_driver =
              sp == std::string_view::npos ? rest : rest.substr(0, sp);
        }
      }
      continue;
    }
    PerfDbRecord rec{};
    if (ParseRecordLine(line, &rec)) {
      parsed.push_back(rec);
    } else {
      ++skipped;
      WarnOnce("skipping malformed record line(s)");
    }
  }
  if (skipped_lines != nullptr) *skipped_lines = skipped;
  if (!saw_header) return false;
  if (!expect_build.empty() && file_build != expect_build) return false;
  if (!expect_driver.empty() && file_driver != expect_driver) return false;
  if (out != nullptr) {
    out->insert(out->end(), parsed.begin(), parsed.end());
  }
  return true;
}

std::string PerfDb::FormatText(const std::vector<PerfDbRecord>& records,
                               std::string_view build_id,
                               std::string_view driver_ver) {
  std::string s = "# odana-perfdb v1\n";
  if (!build_id.empty() || !driver_ver.empty()) {
    s += "#";
    if (!build_id.empty()) {
      s += " build=";
      s += build_id;
    }
    if (!driver_ver.empty()) {
      s += " driver=";
      s += driver_ver;
    }
    s += "\n";
  }
  char buf[256]{};
  for (const PerfDbRecord& r : records) {
    std::snprintf(buf, sizeof(buf),
                  "family=%s op=%s type=%u layout=%s r=%u c=%u n=%u grp=%d "
                  "exp=%d hd=%d fast=%d -> variant=%s",
                  FamilyName(r.family), OpName(r.key.op), r.key.ggml_type,
                  LayoutName(r.key.layout), unsigned(r.key.rows_b),
                  unsigned(r.key.cols_b), unsigned(r.key.n_b), r.key.group,
                  r.key.experts, r.key.head_dim, r.key.fast_math ? 1 : 0,
                  VariantName(r.variant));
    s += buf;
    const auto add_u = [&](const char* k, uint32_t v) {
      if (v != 0) {
        s += " ";
        s += k;
        s += "=";
        s += std::to_string(v);
      }
    };
    add_u("matvec_rows", r.matvec_rows);
    add_u("gemm_tile", r.gemm_tile);
    add_u("mmq_threads", r.mmq_threads);
    add_u("mmq_tm", r.mmq_tm);
    add_u("mmq_tn", r.mmq_tn);
    add_u("mulmm_tile", r.mulmm_tile);
    add_u("fa_rows", r.fa_rows);
    add_u("dec_slice", r.dec_slice);
    s += "\n";
  }
  return s;
}

std::string PerfDb::UserDbPath(std::string_view device_key) {
  const std::string file = SanitizeFilename(device_key) + ".txt";
#ifdef _WIN32
  if (const char* base = std::getenv("LOCALAPPDATA"); base && base[0]) {
    return std::string(base) + "\\odana\\perfdb\\" + file;
  }
  return file;
#else
  if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0]) {
    return std::string(xdg) + "/odana/perfdb/" + file;
  }
  if (const char* home = std::getenv("HOME"); home && home[0]) {
    return std::string(home) + "/.cache/odana/perfdb/" + file;
  }
  return file;
#endif
}

bool PerfDb::LoadUserFile(const std::string& path, std::string_view build_id,
                          std::string_view driver_ver) {
  user_records.clear();
  std::ifstream in(path);
  if (!in) return false;
  std::ostringstream ss;
  ss << in.rdbuf();
  return ParseText(ss.str(), build_id, driver_ver, &user_records, nullptr);
}

void PerfDb::SetUserRecord(const PerfDbRecord& rec) {
  for (PerfDbRecord& existing : user_records) {
    if (existing.family == rec.family && existing.key == rec.key) {
      existing = rec;
      return;
    }
  }
  user_records.push_back(rec);
}

bool PerfDb::SaveUserFile(const std::string& path, std::string_view build_id,
                          std::string_view driver_ver) const {
  std::error_code ec;
  const std::filesystem::path p(path);
  if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
  std::ofstream out(path, std::ios::trunc);
  if (!out) return false;
  out << FormatText(user_records, build_id, driver_ver);
  return bool(out);
}

const PerfDbRecord* PerfDb::Find(GpuFamily family,
                                 const OpKeyBucketed& key) const {
  if (!enabled) return nullptr;
  for (const PerfDbRecord& r : user_records) {
    if (r.family == family && r.key == key) return &r;
  }
  for (const PerfDbRecord& r : system_records) {
    if (r.family == family && r.key == key) return &r;
  }
  return nullptr;
}

Choice SelectWithDb(const OpKey& key, const DeviceFacts& facts,
                    const Tuning& tuning, const PerfDb* db,
                    Tuning* out_tuning) {
  if (out_tuning != nullptr) *out_tuning = tuning;
  if (db != nullptr && db->enabled) {
    const PerfDbRecord* rec = db->Find(ClassifyFamily(facts), BucketKey(key));
    if (rec != nullptr) {
      const Tuning tuned = ApplyRecordTuning(tuning, *rec);
      if (TuningValid(tuned, facts) &&
          Eligible(rec->variant, key, facts, tuned).ok) {
        if (out_tuning != nullptr) *out_tuning = tuned;
        return {rec->variant, Tier::kFast, "perfdb", ""};
      }
    }
  }
  return Select(key, facts, tuning, db);
}

}  // namespace odana::vulkan
