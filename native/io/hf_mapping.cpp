// Declarative HF / Pack of Pups mapping table (see hf_mapping.h).

#include "io/hf_mapping.h"

#include <string>
#include <string_view>

#include "server/json.h"

namespace odana::io {
namespace {

struct NamePair {
  std::string_view hf;
  std::string_view gguf;
};

constexpr NamePair kGlobalMap[] = {
    {"model.embed_tokens.weight", "token_embd.weight"},
    {"model.norm.weight", "output_norm.weight"},
    {"lm_head.weight", "output.weight"},
};

constexpr NamePair kLayerMap[] = {
    {"input_layernorm.weight", "attn_norm.weight"},
    {"post_attention_layernorm.weight", "ffn_norm.weight"},
    {"self_attn.q_proj.weight", "attn_q.weight"},
    {"self_attn.k_proj.weight", "attn_k.weight"},
    {"self_attn.v_proj.weight", "attn_v.weight"},
    {"self_attn.o_proj.weight", "attn_output.weight"},
    {"self_attn.q_norm.weight", "attn_q_norm.weight"},
    {"self_attn.k_norm.weight", "attn_k_norm.weight"},
    {"mlp.gate_proj.weight", "ffn_gate.weight"},
    {"mlp.up_proj.weight", "ffn_up.weight"},
    {"mlp.down_proj.weight", "ffn_down.weight"},
};

struct ConfigKeyPair {
  std::string_view hf;
  std::string_view gguf_suffix;
};

constexpr ConfigKeyPair kConfigNumbers[] = {
    {"num_hidden_layers", "block_count"},
    {"hidden_size", "embedding_length"},
    {"intermediate_size", "feed_forward_length"},
    {"max_position_embeddings", "context_length"},
    {"num_attention_heads", "attention.head_count"},
    {"num_key_value_heads", "attention.head_count_kv"},
    {"head_dim", "attention.key_length"},
    {"rms_norm_eps", "attention.layer_norm_rms_epsilon"},
    {"rope_theta", "rope.freq_base"},
};

}  // namespace

std::string MapHfTensorName(std::string_view hf_name, std::string_view arch) {
  for (const NamePair& p : kGlobalMap) {
    if (hf_name == p.hf) return std::string(p.gguf);
  }
  constexpr std::string_view kPrefix = "model.layers.";
  if (hf_name.starts_with(kPrefix)) {
    const std::string_view rest = hf_name.substr(kPrefix.size());
    const size_t dot = rest.find('.');
    if (dot != std::string_view::npos && dot > 0) {
      const std::string_view idx = rest.substr(0, dot);
      const std::string_view suffix = rest.substr(dot + 1);
      if (suffix == "post_attention_layernorm.weight" && arch == "qwen35") {
        return "blk." + std::string(idx) + ".post_attention_norm.weight";
      }
      for (const NamePair& p : kLayerMap) {
        if (suffix == p.hf) {
          return "blk." + std::string(idx) + "." + std::string(p.gguf);
        }
      }
    }
  }
  return std::string(hf_name);
}

void ApplyHfConfigMapping(SafetensorsSource* src) {
  if (src == nullptr) return;
  const auto cfg = src->config_json();
  if (!cfg || !cfg->IsObject()) return;
  std::string arch = "qwen3";
  if (const auto* mt = cfg->Find("model_type"); mt && mt->IsString()) {
    arch = mt->text;
  }
  src->SetString("general.architecture", arch);
  for (const ConfigKeyPair& p : kConfigNumbers) {
    if (const auto* v = cfg->Find(p.hf); v && v->kind == server::json::Kind::kNumber) {
      src->SetNumber(arch + "." + std::string(p.gguf_suffix), v->number);
    }
  }
}

std::vector<std::string> PackJsonShards(std::string_view pack_json_text) {
  std::vector<std::string> out;
  std::string err;
  const auto root = server::json::Parse(pack_json_text, &err);
  if (!root || !root->IsObject()) return out;
  if (const auto* files = root->Find("shards"); files && files->IsArray()) {
    for (const auto& item : files->items) {
      if (item.IsString()) out.push_back(item.text);
    }
  }
  if (const auto* files = root->Find("files"); files && files->IsArray()) {
    for (const auto& item : files->items) {
      if (item.IsString()) out.push_back(item.text);
    }
  }
  return out;
}

}  // namespace odana::io
