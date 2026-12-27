// Shared internals of the Vulkan backend (ARCHITECTURE 5.3): ggml type ids,
// push-constant structs (byte layouts that must match the .comp shaders),
// tile sizes and limits used by more than one of vk_backend.cpp,
// vk_pipelines.cpp, vk_ops.cpp, vk_vision_ops.cpp and vk_roofline.cpp.
//
// Input/output: none at run time; constants and plain structs only (plus the
// IQ grid table builder). Included only by the vk_*.cpp files, never by
// users of vk_backend.h. Leaves to others: everything with state (VkBackend).
//
// Extending: a new kernel's push constants are one struct here, next to its
// siblings, with a static_assert on its size when the shader packs it.

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>

#include "quants/dequant.h"
#include "quants/iq_grids.h"

namespace odana::vulkan::internal {

constexpr uint32_t kGgmlF32 = 0;
constexpr uint32_t kGgmlF16 = 1;  // widened to F32 on upload
constexpr uint32_t kGgmlQ4_0 = 2;
constexpr uint32_t kGgmlQ4_1 = 3;
constexpr uint32_t kGgmlQ5_0 = 6;
constexpr uint32_t kGgmlQ5_1 = 7;
constexpr uint32_t kGgmlQ8_0 = 8;
constexpr uint32_t kGgmlIq3Xxs = 18;
constexpr uint32_t kGgmlIq3S = 21;
constexpr uint32_t kGgmlIq1M = 29;
constexpr uint32_t kGgmlQ4K = 12;
constexpr uint32_t kGgmlQ5K = 13;
constexpr uint32_t kGgmlQ6K = 14;
// moe_dec.comp weight types (ggml.h ids).
constexpr uint32_t kGgmlIq2Xxs = 16;
constexpr uint32_t kGgmlIq2Xs = 17;
constexpr uint32_t kGgmlIq1S = 19;
constexpr uint32_t kGgmlQ2K = 10;
constexpr uint32_t kGgmlQ3K = 11;
constexpr uint32_t kGgmlIq4Nl = 20;
constexpr uint32_t kGgmlIq2S = 22;
constexpr uint32_t kGgmlIq4Xs = 23;
constexpr uint32_t kGgmlMxfp4 = 39;
constexpr uint32_t kGgmlNvfp4 = 40;
constexpr uint32_t kGgmlQ2_0 = 42;

// Inkling 2 Mini weight types with a linear_iq.comp pipeline (ARCHITECTURE
// 5.3.8), in p_linear_iq_ slot order (ggml.h ids).
constexpr std::array<uint32_t, 13> kIqGgmlTypes = {
    16,  // IQ2_XXS
    17,  // IQ2_XS
    19,  // IQ1_S
    18,  // IQ3_XXS
    21,  // IQ3_S
    40,  // NVFP4
    42,  // Q2_0
    30,  // BF16
    22,  // IQ2_S
    23,  // IQ4_XS
    0,   // F32 (router, loop controllers; cols a multiple of 8)
    39,  // MXFP4 (unsloth UD-Q2_K_XL: one ffn_down_exps)
    20,  // IQ4_NL (unsloth UD-IQ3_XXS: four ffn_down_exps)
};
// Slots with a SPLIT_K build (few-row one-token products, linear_iq.comp).
constexpr size_t kIqSlotBf16 = 7, kIqSlotF32 = 10;
static_assert(kIqGgmlTypes[kIqSlotBf16] == 30 && kIqGgmlTypes[kIqSlotF32] == 0);
constexpr std::array<const char*, 13> kIqNames = {
    "linear_iq2_xxs", "linear_iq2_xs", "linear_iq1_s", "linear_iq3_xxs",
    "linear_iq3_s",   "linear_nvfp4",  "linear_q2_0",  "linear_bf16",
    "linear_iq2_s",   "linear_iq4_xs", "linear_f32",   "linear_mxfp4",
    "linear_iq4_nl"};

/// Expert weight types of the softmax-gated MoE with separate gate / up
/// tensors (Qwen4, ARCHITECTURE 4.10.1): moe_iq.comp MOE_PROJ and MOE_DOWN
/// builds (p_moe_proj_ / p_moe_split_down_), in this order. IQ1_M is
/// accepted on upload only for these (no linear_iq pipeline).
constexpr std::array<uint32_t, 14> kMoeSplitGgmlTypes = {
    16,  // IQ2_XXS
    17,  // IQ2_XS
    22,  // IQ2_S
    19,  // IQ1_S
    29,  // IQ1_M
    18,  // IQ3_XXS
    21,  // IQ3_S
    20,  // IQ4_NL
    23,  // IQ4_XS
    12,  // Q4_K
    13,  // Q5_K
    14,  // Q6_K
    8,   // Q8_0
    39,  // MXFP4
};

/// Ternary / 1-bit / INT8 extended codec types (core/quants/codec.h).
constexpr std::array<uint32_t, 4> kTernaryTypes = {
    1001,  // PTQ1_0
    1002,  // Q1_0_G128
    1003,  // PUP_TERNARY
    1004,  // PUP_INT8
};
constexpr std::array<const char*, 4> kTernaryNames = {
    "linear_ptq1_0", "linear_q1_0_g128", "linear_pup_ternary",
    "linear_pup_int8"};
constexpr int TernarySlot(uint32_t type) {
  for (size_t i = 0; i < kTernaryTypes.size(); ++i) {
    if (kTernaryTypes[i] == type) return int(i);
  }
  return -1;
}

/// Extra linear_iq.comp weight types kept outside kIqGgmlTypes so MoE
/// expert shader matrices stay unchanged (Q2_K, Q3_K, Q4_0, Q4_1, Q5_0, Q5_1).
constexpr std::array<uint32_t, 6> kExtraLinearTypes = {
    kGgmlQ2K, kGgmlQ3K, kGgmlQ4_0, kGgmlQ4_1, kGgmlQ5_0, kGgmlQ5_1};
constexpr std::array<const char*, 6> kExtraLinearNames = {
    "linear_q2_k",  "linear_q3_k",  "linear_q4_0",
    "linear_q4_1",  "linear_q5_0",  "linear_q5_1"};
constexpr int ExtraLinearSlot(uint32_t type) {
  for (size_t i = 0; i < kExtraLinearTypes.size(); ++i) {
    if (kExtraLinearTypes[i] == type) return int(i);
  }
  return -1;
}

/// K-quant / Q8_0 expert types for fused Inkling MoE (moe_iq.comp).
constexpr std::array<uint32_t, 4> kMoeKQuantTypes = {12, 13, 14, 8};
constexpr int MoeKQuantSlot(uint32_t type) {
  for (size_t i = 0; i < kMoeKQuantTypes.size(); ++i) {
    if (kMoeKQuantTypes[i] == type) return int(i);
  }
  return -1;
}

/// Slot of a type in kMoeSplitGgmlTypes, or -1.
constexpr int MoeSlot(uint32_t type) {
  for (size_t i = 0; i < kMoeSplitGgmlTypes.size(); ++i) {
    if (kMoeSplitGgmlTypes[i] == type) return int(i);
  }
  return -1;
}
static_assert(MoeSlot(16) == 0 && MoeSlot(12) == 9 && MoeSlot(0) == -1);

/// Slot of a type in kIqGgmlTypes, or -1 when it has no linear_iq pipeline.
constexpr int IqSlot(uint32_t type) {
  for (size_t i = 0; i < kIqGgmlTypes.size(); ++i) {
    if (kIqGgmlTypes[i] == type) return int(i);
  }
  return -1;
}
static_assert(IqSlot(16) == 0 && IqSlot(30) == 7 && IqSlot(12) == -1);

/// The grid tables in linear_iq.comp's word order (kIq2xxsGrid = 0, ...).
inline std::vector<uint32_t> IqGridWords() {
  std::vector<uint32_t> words;
  for (std::span<const uint32_t> table :
       {std::span<const uint32_t>(quants::kIq2xxsGrid),
        std::span<const uint32_t>(quants::kIq2xsGrid),
        std::span<const uint32_t>(quants::kIq1sGrid),
        std::span<const uint32_t>(quants::kIq3xxsGrid),
        std::span<const uint32_t>(quants::kIq3sGrid),
        std::span<const uint32_t>(quants::kKsignsIq2xs),
        std::span<const uint32_t>(quants::kIq2sGrid)}) {
    words.insert(words.end(), table.begin(), table.end());
  }
  return words;
}
// linear_iq.comp's offsets: kKsigns must sit after the five grids.
static_assert(sizeof(quants::kIq2xxsGrid) / 4 + sizeof(quants::kIq2xsGrid) / 4 +
                  sizeof(quants::kIq1sGrid) / 4 +
                  sizeof(quants::kIq3xxsGrid) / 4 +
                  sizeof(quants::kIq3sGrid) / 4 ==
              6400);
static_assert(sizeof(quants::kKsignsIq2xs) / 4 == 32);  // kIq2sGrid at 6432
constexpr VkDeviceSize kRebarThresholdBytes = 256ULL << 20;  // 256 MiB BAR
constexpr uint32_t kMaxDescSets = 8192;
constexpr uint32_t kMaxStorageBufDescs = 32768;
constexpr uint32_t kMaxDevices = 16;
constexpr uint32_t kMaxQueueFamilies = 16;
constexpr uint32_t kMaxWorkgroupsX = 65535;
// Q8_0 matvecs with fewer rows than this (one token) use linear_q8_0's
// SPLIT_K form: one row per workgroup. 4x the waves of the row-per-wave
// form; above ~1K rows that form already fills the RX 6700 XT's 40 CUs.
constexpr int64_t kSplitKMaxRows = 1024;

/// Name of a ProfileKind (by its integer value) for profile reports.
constexpr const char* KindName(int kind) {
  constexpr std::array<const char*, 4> kNames = {"matmul", "attention", "norm",
                                                 "other"};
  return kNames[size_t(kind)];
}

struct RmsNormPC {
  uint32_t x_first;
  uint32_t cols;
  float eps;
  uint32_t has_weight;
};

struct QuantQ8PC {
  uint32_t cols;
  uint32_t x_first;
};

struct LinearPC {
  uint32_t rows;
  uint32_t cols;
  uint32_t x_first;
  uint32_t y_first;
  uint32_t add;
};

/// moe_iq.comp push constants (both stages; see the shader).
struct MoePC {
  uint32_t rows;
  uint32_t cols;
  uint32_t used;
  uint32_t has_scale;
  uint32_t x_first;
  uint32_t y_first;
  uint32_t add;
  float beta;
  float linear_beta;
};

/// moe_route.comp push constants.
struct MoeRoutePC {
  uint32_t experts;
  uint32_t used;
  uint32_t has_bias;
  float weights_scale;
  uint32_t softmax = 0;  // 1: softmax gating (Qwen4)
  uint32_t mask[8] = {};
};

// Push constants of the other Inkling 2 Mini shaders (field meanings: the
// shaders' PC blocks).
struct RelAttentionPC {
  uint32_t heads;
  uint32_t group;
  uint32_t kv_cols;
  uint32_t first_pos;
  float scale;
  uint32_t ring_rows;
  uint32_t window;
  uint32_t extent;
  uint32_t n_rel;
};

// rel_attention_fa.comp push constants.
struct RelAttentionFaPC {
  uint32_t heads;
  uint32_t group;
  uint32_t kv_cols;
  uint32_t first_pos;
  uint32_t n;
  float scale;
  uint32_t ring_rows;
  uint32_t window;
  uint32_t extent;
};

// rel_attention_dec.comp push constants.
struct RelAttentionDecPC {
  uint32_t heads;
  uint32_t group;
  uint32_t kv_cols;
  uint32_t first_pos;
  uint32_t num_splits;
  float scale;
  uint32_t ring_rows;
  uint32_t window;
  uint32_t extent;
};
// rel_attention_dec: relative-bias dims per head (4 per key lane).
constexpr int64_t kRelDecNRel = 16;

// moe_mm.comp push constants.
struct MoeMmPC {
  uint32_t rows;
  uint32_t cols;
  uint32_t used;
  uint32_t has_scale;
  uint32_t x_first;
  uint32_t experts;
  float beta;
  float linear_beta;
  uint32_t add = 0;  // MOE_MM_PROJ: 0 gate pass, 1 up pass
};
// moe_sort.comp push constants.
struct MoeSortPC {
  uint32_t entries;
  uint32_t experts;
};
// moe_combine.comp push constants.
struct MoeCombinePC {
  uint32_t rows;
  uint32_t used;
  uint32_t has_scale;
  uint32_t y_first;
  uint32_t add;
};
// MoE prompt path from this many tokens on: below it the per-token
// matvecs (moe_iq) read fewer weight bytes than one 64-entry tile per
// touched expert. Tuned on the RX 6700 XT (RESEARCH 13.2).
constexpr int64_t kMoeGemmMinTokens = 8;
// moe_sort.comp's shared table size (kMaxExperts): more experts take the
// per-token path.
constexpr int64_t kMoeSortMaxExperts = 256;
// moe_mm tile: weight rows x entries (moe_sort kTile).
constexpr int64_t kMoeTileRows = 64;
constexpr int64_t kMoeTileEntries = 64;
// moe_combine workgroup width.
constexpr int64_t kMoeCombineThreads = 64;

struct ClipQkvPC {
  uint32_t heads;
  uint32_t kv_heads;
  uint32_t n_rel;
  uint32_t first_pos;
  uint32_t ring_rows;
  uint32_t log_scale;
  float qk_clip;
  float r_clip;
  float eps;
  float scale_alpha;
  float scale_floor;
};

struct DepthMixPC {
  uint32_t dim;
  uint32_t blocks;
  uint32_t stack_stride;
  uint32_t queries;
  uint32_t out_stride;
  float eps;
};

struct ShortConvPC {
  uint32_t channels;
  uint32_t n;
  uint32_t has_dyn;
  uint32_t head_size;
  uint32_t dyn_cols;
  uint32_t out_first;
  uint32_t has_residual;
  float out_scale;
};

// loop_ctrl.comp push constants (both passes).
struct LoopCtrlPC {
  uint32_t dim;
  uint32_t rank;
  float eps;
  uint32_t pad;
  std::array<uint32_t, 4> x_first;  // per job (uvec4 in the shader)
  std::array<uint32_t, 4> m_first;
  std::array<uint32_t, 4> out_first;
};
static_assert(sizeof(LoopCtrlPC) == 64, "matches loop_ctrl.comp's PC");

struct SoftcapPC {
  uint32_t first;
  uint32_t count;
  float cap;
};

struct ClampPC {
  uint32_t count;
  float lo;
  float hi;
};

struct ElemBinaryPC {
  uint32_t a_off;
  uint32_t b_off;
  uint32_t count;
  uint32_t op;
  float scale_a;
  float scale_b;
  uint32_t b_wrap;
};

struct Copy2DPC {
  uint32_t src_stride;
  uint32_t src_offset;
  uint32_t dst_stride;
  uint32_t dst_offset;
  uint32_t rows;
  uint32_t cols;
};

struct WriteKvPC {
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t first_pos;
};

// Vision encoder kernels' push constants (field meanings in the shaders).
struct LayerNormPC {
  uint32_t cols;
  uint32_t out_first;
  float eps;
};
struct BiasGeluPC {
  uint32_t first;
  uint32_t count;
  uint32_t cols;  // add_bias: row width; gelu: 0 tanh, 1 erf
};
// mul_mm_bf16.comp: LinearPC plus the token count, and its output tile.
struct MulMmBf16PC {
  uint32_t rows, cols, x_first, y_first, add, n;
};
constexpr int64_t kBf16GemmTile = 64;    // rows and tokens per workgroup
constexpr int64_t kBf16GemmMinRows = 8;  // smaller batches stay on the matvec

struct FullAttentionPC {
  uint32_t n, group, head_dim;
  uint32_t q_cols, q_offset, q_stride;
  uint32_t k_cols, k_offset, k_stride;
  uint32_t v_cols, v_offset, v_stride;
  uint32_t out_cols;
  float scale;
};
// full_attention.comp: 128 threads x 32 query rows per workgroup.
constexpr int64_t kFullAttentionMaxDim = 128;
constexpr int64_t kFullAttentionBq = 32;
// bias_gelu.comp: workgroups per grid row (threads per workgroup are
// Tuning::element_threads, a specialization constant).
constexpr int64_t kMaxGroupsX = 65535;

// Inkling shader limits (their shared arrays and register windows).
constexpr int64_t kDepthMixMaxStates = 8;   // depth_mix.comp kMaxStates
constexpr int64_t kDepthMixMaxQueries = 4;  // depth_mix.comp kMaxQueries
constexpr int64_t kDepthMixSlice = 256;     // depth_mix.comp kSlice
constexpr int64_t kDepthMixValues =         // depth_mix.comp kValues
    kDepthMixMaxStates * (1 + kDepthMixMaxQueries);
constexpr int64_t kShortConvTaps = 4;       // short_conv.comp kTaps
constexpr int64_t kInklingHeadDim = 128;    // rel_attention / clip_qkv
constexpr uint32_t kShortConvThreads = 64;  // short_conv.comp local size
constexpr uint32_t kRowThreads = 256;       // softcap
// loop_ctrl.comp -DCTRL_APPLY: output columns per workgroup (256 threads,
// 16 lanes per column).
constexpr int64_t kLoopCtrlColumns = 16;
// loop_ctrl.comp: controllers per dispatch (one weight binding each per
// weight kind), and the bindings: X, M, kMaxCtrlJobs downs, Gate; X, M,
// Gate, kMaxCtrlJobs gains, kMaxCtrlJobs forgets, Out.
constexpr size_t kMaxCtrlJobs = 3;
constexpr uint32_t kLoopCtrlDownBindings = 3 + kMaxCtrlJobs;
constexpr uint32_t kLoopCtrlApplyBindings = 4 + 2 * kMaxCtrlJobs;

/// moe_route.comp's workgroup size: the most experts it can rank.
constexpr int64_t kMaxMoeExperts = 256;

struct MulMmPC {
  uint32_t rows;
  uint32_t cols;
  uint32_t n;
  uint32_t x_first;
  uint32_t y_first;
  uint32_t add;
};

struct SiluMulPC {
  uint32_t count4;
};

struct HadamardPC {
  uint32_t cols;
  uint32_t has_signs;
};

// Output tile edge (rows and tokens per workgroup) of the prompt GEMMs:
// mul_mm_* (FP32/FP16) and mul_mmq_* (int8 MMQ, ARCHITECTURE 5.3.2).
constexpr uint32_t kMulMmTile = 64;
// mul_mmq_* default kBM / kBN; the dispatch uses Tuning::mmq_* (5.3.11).
constexpr uint32_t kMmqRowTile = 128;
constexpr uint32_t kMmqTokenTile = 32;
// MMQ reads whole Q4_K/Q6_K super-blocks of this many values.
constexpr int64_t kSuperBlockValues = 256;
// Batches of at least this many tokens use a GEMM instead of a matvec.
constexpr int64_t kGemmMinTokens = 4;
// mul_mmq_q8_0 reads 4 blocks of 32 values per barrier.
constexpr int64_t kMmqQ8_0ColStep = 128;
// The subgroup size kernels ask for is tuned per device (Tuning::wave,
// vk_device_profile.h; 32 on RDNA as before).
// Smallest subgroup (lanes) the kernels with subgroupClustered*(x, 8)
// reductions are correct with (ARCHITECTURE 5.3.11).
constexpr uint32_t kClusterSubgroup = 8;
// Most specialization constants one pipeline takes.
constexpr uint32_t kMaxSpecConstants = 8;

struct GateUpPC {
  uint32_t rows;
  uint32_t cols;
};

struct QkvPC {
  uint32_t q_rows;
  uint32_t k_rows;
  uint32_t v_rows;
  uint32_t cols;
  uint32_t v_first;
};

struct NormRopePC {
  uint32_t cols;
  uint32_t head_dim;
  uint32_t first_pos;
  uint32_t out_first;
  float eps;
};

struct QkNormRopeKv16PC {
  uint32_t q_heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t first_pos;
  float q_eps;
  float k_eps;
};

struct AttentionPC {
  uint32_t heads;
  uint32_t group;
  uint32_t head_dim;
  uint32_t kv_cols;
  uint32_t first_pos;
  float scale;
  uint32_t window;
  float logit_softcap;
  int32_t bidir_start;
  int32_t bidir_end;
};

// attention_fa_f16.comp push constants (ARCHITECTURE 5.3.4).
struct AttentionFaPC {
  uint32_t heads;
  uint32_t group;
  uint32_t kv_cols;
  uint32_t first_pos;
  uint32_t n;
  float scale;
};
// attention_fa_f16: query rows per workgroup (tokens x heads of one KV head)
// and the head_dims it is built for (attention_fa_f16_d256: Qwen3.5).
constexpr uint32_t kFaRows = 32;
constexpr int64_t kFaHeadDim = 128;
constexpr int64_t kFaHeadDimWide = 256;
// attention_dec_f16 (ARCHITECTURE 5.3.5): enough workgroups to fill the GPU
// (RX 6700 XT: 40 CUs x 8), slices of at least kDecMinSlice keys and at most
// kDecMaxSlice (its LDS score buffer); at most kDecMaxGroup query heads per KV
// head (its Q registers).
constexpr uint32_t kDecTargetWorkgroups = 320;
constexpr int64_t kDecMinSlice = 64;
// rel_attention_dec (Inkling): a workgroup's fixed cost outweighs its keys at
// 64 (RESEARCH 21: 1024-key sliding layer 19.4 us per call at 64, 15.2 at
// 128, worse at 256).
constexpr int64_t kRelDecMinSlice = 128;
constexpr int64_t kDecMaxSlice = 1024;
constexpr int64_t kDecMaxGroup = 4;

// attention_dec_f16.comp push constants.
struct AttentionDecPC {
  uint32_t heads;
  uint32_t group;
  uint32_t kv_cols;
  uint32_t first_pos;
  uint32_t num_splits;
  float scale;
  // Workgroups per KV head: a group above kDecMaxGroup runs as slices of
  // kDecMaxGroup query heads sharing the KV head (Qwen4: 8 = 2 x 4).
  uint32_t kv_split = 1;
};

// Key slices for attention_dec_f16 over total_kv positions:
// max(ceil(total / max slice), min(ceil(total / min_slice), target /
// kv_heads)).
inline uint32_t DecodeSplits(int64_t total_kv, int64_t kv_heads,
                             int64_t min_slice = kDecMinSlice,
                             int64_t max_slice = kDecMaxSlice) {
  const int64_t by_lds = (total_kv + max_slice - 1) / max_slice;
  const int64_t by_min = (total_kv + min_slice - 1) / min_slice;
  const int64_t by_gpu = (kDecTargetWorkgroups + kv_heads - 1) / kv_heads;
  return uint32_t(std::max(by_lds, std::min(by_min, by_gpu)));
}

struct AttentionSplitPC {
  uint32_t heads;
  uint32_t group;
  uint32_t head_dim;
  uint32_t kv_cols;
  uint32_t first_pos;
  uint32_t num_splits;
  float scale;
};

struct AttentionReducePC {
  uint32_t heads;
  uint32_t head_dim;
  uint32_t num_splits;
};

struct TurboUnrotatePC {
  uint32_t cols4;
};

struct ArgmaxPC {
  uint32_t base;
  uint32_t size;
};

// argmax_final.comp push constants (ARCHITECTURE 5.3.10).
struct ArgmaxFinalPC {
  uint32_t groups;
  uint32_t slot;
};

// embed_iq.comp push constants.
struct EmbedPC {
  uint32_t cols;
  uint32_t slot;
  uint32_t row_bytes;
};

// Push constants of the Qwen3.5 operations (ARCHITECTURE 5.3.6); field order
// matches each shader's PC block.
struct HeadNormRopePC {
  uint32_t x_cols;
  uint32_t x_offset;
  uint32_t x_stride;
  uint32_t head_dim;
  uint32_t rope_dims;
  uint32_t first_pos;
  uint32_t out_cols;
  uint32_t out_first;
  float eps;
  uint32_t has_weight;
};

// head_norm_rope_kv.comp's push constants (field meanings there).
struct HeadNormRopeKvPC {
  uint32_t q_cols;
  uint32_t q_offset;
  uint32_t q_stride;
  uint32_t k_cols;
  uint32_t k_offset;
  uint32_t k_stride;
  uint32_t q_heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t rope_dims;
  uint32_t first_pos;
  uint32_t q_out_first;
  float q_eps;
  float k_eps;
  uint32_t table_first;  // RoPE table row of token 0 (ARCHITECTURE 4.8)
};

struct SigmoidGatePC {
  uint32_t n;
  uint32_t y_cols;
  uint32_t head_dim;
  uint32_t gate_cols;
  uint32_t gate_offset;
  uint32_t gate_stride;
};

struct CausalConvPC {
  uint32_t channels;
  uint32_t n;
  uint32_t taps;
};

struct GatedDeltaNetPC {
  uint32_t k_heads;
  uint32_t v_heads;
  uint32_t k_dim;
  uint32_t v_dim;
  uint32_t n;
  uint32_t qkv_cols;
  float eps;
  float scale;
  uint32_t contiguous_heads;
  uint32_t decay_stride;
};

struct GatedRmsNormPC {
  uint32_t cols;
  uint32_t head_dim;
  float eps;
};

// Qwen4 kernels (ARCHITECTURE 4.10.1; field meanings: the shaders' PC blocks).
struct Qwen4RowsPC {  // qwen4_rows.comp: {n, a, b, c, d}
  uint32_t values[5];
};
struct HcNormPC {  // hc_norm.comp (HC_NORM, PLE_GATE)
  uint32_t dim;
  uint32_t hc;
  float eps;
};
struct DilatedConvPC {  // dilated_conv_silu_add.comp
  uint32_t channels;
  uint32_t n;
  uint32_t taps;
  uint32_t dilation;
};
struct IndexerPoolPC {  // indexer_pool.comp
  uint32_t first_block;
  uint32_t ratio;
  uint32_t dim;
  uint32_t rope_dims;
  float eps;
};
struct QsaScorePC {  // qsa_score.comp
  uint32_t first_position;
  uint32_t ratio;
  uint32_t index_heads;
  uint32_t index_dim;
  uint32_t top_blocks;
  uint32_t max_blocks;
};
struct QsaSelectPC {  // qsa_select.comp
  uint32_t first_position;
  uint32_t ratio;
  uint32_t top_blocks;
  uint32_t max_blocks;
  uint32_t max_positions;
};
struct QsaGatherPC {  // qsa_gather.comp
  uint32_t count;
  uint32_t row_words;
};
constexpr uint32_t kQsaScoreBlocks = 32;     // qsa_score: kBlocks per group
constexpr uint32_t kQsaMaxIndexHeads = 8;    // qsa_score: kMaxIndexHeads
constexpr uint32_t kQsaHeadsPerGroup = 8;    // qsa_attention: kHeads
constexpr uint32_t kQsaGatherThreads = 256;  // qsa_gather local size
struct QsaAttentionPC {  // qsa_attention.comp
  uint32_t heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t max_positions;
  float scale;
};

struct EmbedBlendPC {  // embed_blend.comp
  uint32_t rows;
  uint32_t cols;
  uint32_t taps;
};
constexpr uint32_t kDilatedConvMaxWindow = 32;  // dilated_conv: kMaxWindow
constexpr uint32_t kIndexerMaxDim = 128;        // indexer_pool: kMaxDim
constexpr uint32_t kQsaMaxHeadDim = 256;        // qsa_attention: kMaxHeadDim

constexpr uint32_t kElementwiseThreads = 256;  // sigmoid_gate, causal_conv_silu
constexpr uint32_t kConvMaxTaps = 8;           // causal_conv_silu window size
constexpr int64_t kDeltaNetMaxKeyDim = 128;  // gated_delta_net register column
constexpr int64_t kDeltaNetColumns = 32;  // gated_delta_net columns per group

}  // namespace odana::vulkan::internal
