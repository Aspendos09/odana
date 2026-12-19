"""Wires NormalizeQwen35Layout (ARCHITECTURE 4.6.1): TensorInfo::alias,
alias-aware FindWeight, nextn_predict_layers in Qwen35Config, the engine
call after gguf::Parse, and the build list."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch(rel: str, pairs: list[tuple[str, str]]) -> None:
    p = ROOT / rel
    s = p.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, (rel, old[:70], s.count(old))
        s = s.replace(old, new)
    p.write_text(s)


patch("core/gguf/gguf.h", [
    ("""  uint64_t info_offset;  // where this tensor info starts in the file
};""",
     """  uint64_t info_offset;  // where this tensor info starts in the file
  // Null for tensors read from the file. A model's layout rewrite (e.g.
  // models/qwen35_layout) sets it for tensors it synthesizes: their name is
  // then alias[0 .. name_size), not file bytes at name_offset.
  const uint8_t* alias;
};"""),
    ("""    TensorInfo& t = tensors[i];
    t.info_offset = start;""",
     """    TensorInfo& t = tensors[i];
    t.info_offset = start;
    t.alias = nullptr;"""),
])

patch("core/models/gguf_lookup.h", [
    ("""    const gguf::TensorInfo& t = file.tensors[i];
    if (BytesEqual(file.bytes.data + t.name_offset, t.name_size, name)) {""",
     """    const gguf::TensorInfo& t = file.tensors[i];
    const uint8_t* text =
        t.alias != nullptr ? t.alias : file.bytes.data + t.name_offset;
    if (BytesEqual(text, t.name_size, name)) {"""),
])

patch("core/models/qwen35.h", [
    ("""  int64_t full_attention_interval = 0;
  double rope_base = 0, eps = 0;""",
     """  int64_t full_attention_interval = 0;
  // MTP (NextN) blocks stored after the main body (nextn_predict_layers);
  // `layers` excludes them (ARCHITECTURE 4.6.1).
  int64_t nextn_layers = 0;
  double rope_base = 0, eps = 0;"""),
])

patch("core/models/qwen35.cpp", [
    ("""    {"qwen35.full_attention_interval"_str,
     &Qwen35Config::full_attention_interval, false},
};""",
     """    {"qwen35.full_attention_interval"_str,
     &Qwen35Config::full_attention_interval, false},
    {"qwen35.nextn_predict_layers"_str, &Qwen35Config::nextn_layers, false},
};"""),
    ("""  if (config->full_attention_interval == 0)
    config->full_attention_interval = kDefaultFullAttentionInterval;""",
     """  if (config->full_attention_interval == 0)
    config->full_attention_interval = kDefaultFullAttentionInterval;
  // block_count counts the MTP blocks too; the main body is the rest
  // (llama.cpp skips them unless MTP drafting is on).
  if (config->nextn_layers < 0 || config->nextn_layers >= config->layers)
    return InitStatus::kMissingKey;
  config->layers -= config->nextn_layers;"""),
])

patch("native/engine/engine.cpp", [
    ('#include "models/gguf_lookup.h"\n',
     '#include "models/gguf_lookup.h"\n#include "models/qwen35_layout.h"\n'),
    ("""  const auto status = gguf::Parse(bytes, bytes.size, Heap(), &file_);
  if (status != gguf::Status::kOk) {
    return std::string("GGUF: ") + gguf::StatusName(status);
  }
  const Bytes tensor_data{bytes.data + file_.data_offset,""",
     """  const auto status = gguf::Parse(bytes, bytes.size, Heap(), &file_);
  if (status != gguf::Status::kOk) {
    return std::string("GGUF: ") + gguf::StatusName(status);
  }
  // Converter variants (fused tensors, MTP blocks) become the layout the
  // model reads, before any backend uploads the table (ARCHITECTURE 4.6.1).
  if (models::SameText(Architecture(file_), "qwen35"_str)) {
    const models::InitStatus layout =
        models::NormalizeQwen35Layout(&file_, Heap(), overrides_.view());
    if (layout != models::InitStatus::kOk) {
      return "qwen35 tensor layout failed (" + std::to_string(int(layout)) +
             ")";
    }
  }
  const Bytes tensor_data{bytes.data + file_.data_offset,"""),
])

b = ROOT / "build.zig"
s = b.read_text()
old = '    "core/models/qwen35.cpp",\n'
assert s.count(old) >= 1, s.count(old)
s = s.replace(old, old + '    "core/models/qwen35_layout.cpp",\n')
b.write_text(s)
print("ok")
