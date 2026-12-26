// Od Ana build system (Zig 0.17.1).
//
// Targets (install flat into --prefix, default zig-out; pass --prefix dist):
//   zig build kernels      -> q4_simd.wasm, q4_relaxed.wasm
//   zig build core         -> odana_core.wasm, libodana_core.so
//   zig build native       -> libodana.so, odana (Linux CPU; x86_64 unless
//                             -Dlinux-arch=aarch64, e.g. Raspberry Pi 5)
//   zig build web          -> odana_engine.wasm
//   zig build vulkan       -> libodana_vk.so, odana_vk (Linux + Vulkan; same
//                             -Dlinux-arch)
//   zig build vulkan-win   -> odana_vk.exe (Windows x86_64 + Vulkan cross-build)
//   zig build              -> kernels + core + native + web
//
// Options:
//   -Dglslang=/path/to/glslangValidator   (default: ~/.local/opt/glslang-16.7.0/bin/glslangValidator)
//   -Dvk-inc=/path/to/vulkan/headers      (default: /usr/include)
//   -Dlinux-arch=x86_64|aarch64           (default: x86_64; Linux targets only)
//
// Incremental, cached, and parallel out of the box; no CMake or Python needed
// for compiling C++, WASM, or SPIR-V shaders.

const std = @import("std");

const wasm_max_memory: u64 = 4294901760; // 4 GiB - 64 KiB page

const common_cpp_flags: []const []const u8 = &.{
    "-std=c++20",
    "-fno-exceptions",
    "-fno-rtti",
    "-Wall",
    "-Wextra",
    "-Werror",
};

const wasm_cpp_flags: []const []const u8 = &.{
    "-std=c++20",
    "-fno-exceptions",
    "-fno-rtti",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-O3",
    "-msimd128",
};

const wasm_relaxed_cpp_flags: []const []const u8 = &.{
    "-std=c++20",
    "-fno-exceptions",
    "-fno-rtti",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-O3",
    "-msimd128",
    "-mrelaxed-simd",
    "-DODANA_RELAXED_SIMD",
};

const native_shared_flags: []const []const u8 = &.{
    "-std=c++20",
    "-fno-exceptions",
    "-fno-rtti",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-O3",
    "-fvisibility=hidden",
};

const native_vk_flags: []const []const u8 = &.{
    "-std=c++20",
    "-fno-exceptions",
    "-fno-rtti",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-O3",
    "-DODANA_WITH_VULKAN",
    "-fvisibility=hidden",
};

const win_vk_flags: []const []const u8 = &.{
    "-std=c++20",
    "-fno-exceptions",
    "-fno-rtti",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-O3",
    "-DODANA_WITH_VULKAN",
};

const core_sources: []const []const u8 = &.{
    "core/audio/audio_c_api.cpp",
    "core/audio/audio_input.cpp",
    "core/backend/cpu_backend.cpp",
    "core/base/heap.cpp",
    "core/gguf/gguf.cpp",
    "core/gguf/gguf_c_api.cpp",
    "core/gguf/gguf_static_tests.cpp",
    "core/models/gemma4.cpp",
    "core/models/gemma4_audio.cpp",
    "core/models/gemma4_vision.cpp",
    "core/models/qwen3.cpp",
    "core/models/qwen35.cpp",
    "core/models/inkling2.cpp",
    "core/models/inkling2_vision.cpp",
    "core/models/qwen4exp.cpp",
    "core/models/qwen35_layout.cpp",
    "core/models/qwen35_vision.cpp",
    "core/quants/dequant.cpp",
    "core/quants/hadamard.cpp",
    "core/quants/ternary.cpp",
    "core/vision/image_decode.cpp",
    "core/vision/image_prep.cpp",
    "core/vision/vision_c_api.cpp",
};

// The server executable's own files (the shared server pieces are in
// engine_sources for the C API).
const kernel_flags: []const []const u8 = &.{
    "-std=c++20",
    "-fno-exceptions",
    "-fno-rtti",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fvisibility=hidden",
};

fn buildArm64KernelLib(b: *std.Build, arch: std.Target.Cpu.Arch) ?*std.Build.Step.Compile {
    if (arch != .aarch64) return null;
    const arm64_target = b.resolveTargetQuery(.{
        .cpu_arch = .aarch64,
        .os_tag = .linux,
        .abi = .gnu,
        .cpu_model = .{ .explicit = &std.Target.aarch64.cpu.cortex_a76 },
        .cpu_features_add = std.Target.aarch64.featureSet(&.{ .dotprod, .fullfp16 }),
    });
    const mod = b.createModule(.{
        .target = arm64_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
        .pic = true,
    });
    mod.addIncludePath(b.path("core"));
    mod.addIncludePath(b.path("native"));
    mod.addCSourceFiles(.{
        .files = &.{ "native/cpu/cpu_kernels_arm64.cpp", "native/cpu/cpu_gemm_arm64.cpp" },
        .flags = kernel_flags,
    });
    return b.addLibrary(.{
        .name = "odana_arm64_kernels",
        .linkage = .static,
        .root_module = mod,
    });
}

fn buildX86KernelLib(
    b: *std.Build,
    arch: std.Target.Cpu.Arch,
    os_tag: std.Target.Os.Tag,
) ?*std.Build.Step.Compile {
    if (arch != .x86_64) return null;
    const x86_target = b.resolveTargetQuery(.{
        .cpu_arch = .x86_64,
        .os_tag = os_tag,
        .abi = .gnu,
        .cpu_features_add = std.Target.x86.featureSet(&.{ .avx2, .fma, .f16c }),
    });
    const mod = b.createModule(.{
        .target = x86_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
        .pic = true,
    });
    mod.addIncludePath(b.path("core"));
    mod.addIncludePath(b.path("native"));
    mod.addCSourceFiles(.{
        .files = &.{"native/cpu/cpu_kernels_x86.cpp"},
        .flags = kernel_flags,
    });
    return b.addLibrary(.{
        .name = if (os_tag == .windows) "odana_x86_kernels_win" else "odana_x86_kernels",
        .linkage = .static,
        .root_module = mod,
    });
}

const server_sources: []const []const u8 = &.{
    "native/server/http.cpp",
    "native/server/chat_api.cpp",
    "native/server/chat_store.cpp",
    "native/server/main.cpp",
};

const engine_sources: []const []const u8 = &.{
    "native/cpu/cpu_attention.cpp",
    "native/cpu/cpu_fast_backend.cpp",
    "native/cpu/cpu_pmu.cpp",
    "native/cpu/cpu_pool.cpp",
    "native/cpu/cpu_roofline.cpp",
    "native/cpu/cpu_select.cpp",
    "native/engine/c_api.cpp",
    "native/engine/audio.cpp",
    "native/engine/engine.cpp",
    "native/engine/image_file.cpp",
    "native/engine/policy.cpp",
    "native/engine/speculative.cpp",
    "native/engine/tokenizer.cpp",
    "native/engine/vision.cpp",
    "native/io/hf_mapping.cpp",
    "native/io/safetensors.cpp",
    "native/server/anthropic_api.cpp",
    "native/server/chat_template.cpp",
    "native/server/decode_controller.cpp",
    "native/server/json.cpp",
    "native/server/metrics.cpp",
    "native/server/sampler.cpp",
    "native/server/text.cpp",
    "native/server/tool_parser.cpp",
    "native/vulkan/vk_device_profile.cpp",
    "native/vulkan/vk_perfdb.cpp",
    "native/vulkan/vk_plan.cpp",
    "native/vulkan/vk_select.cpp",
    "native/vulkan/vk_tune.cpp",
};

const ShaderSpec = struct {
    file: []const u8,
    header: []const u8,
    symbol: []const u8,
    /// Optional glslang -D option: one source built as two kernels.
    define: ?[]const u8 = null,
    /// A second -D option (moe_iq.comp, moe_dec.comp: weight type and stage).
    define2: ?[]const u8 = null,
    /// A third -D option (moe_mm.comp: -DMOE_MM_F16).
    define3: ?[]const u8 = null,
};

const vk_shaders: []const ShaderSpec = &.{
    .{ .file = "native/vulkan/shaders/rms_norm.comp", .header = "spv_rms_norm.h", .symbol = "kSpvRmsNorm" },
    .{ .file = "native/vulkan/shaders/hadamard.comp", .header = "spv_hadamard.h", .symbol = "kSpvHadamard" },
    .{ .file = "native/vulkan/shaders/rms_norm_q8_1.comp", .header = "spv_rms_norm_q8_1.h", .symbol = "kSpvRmsNormQ8_1" },
    .{ .file = "native/vulkan/shaders/quantize_q8_1.comp", .header = "spv_quantize_q8_1.h", .symbol = "kSpvQuantizeQ8_1" },
    .{ .file = "native/vulkan/shaders/linear_q4k.comp", .header = "spv_linear_q4k.h", .symbol = "kSpvLinearQ4k" },
    .{ .file = "native/vulkan/shaders/linear_q6k.comp", .header = "spv_linear_q6k.h", .symbol = "kSpvLinearQ6k" },
    .{ .file = "native/vulkan/shaders/linear_q4k_dp4a.comp", .header = "spv_linear_q4k_dp4a.h", .symbol = "kSpvLinearQ4kDp4a" },
    .{ .file = "native/vulkan/shaders/linear_q6k_dp4a.comp", .header = "spv_linear_q6k_dp4a.h", .symbol = "kSpvLinearQ6kDp4a" },
    .{ .file = "native/vulkan/shaders/linear_iq4_xs_dp4a.comp", .header = "spv_linear_iq4_xs_dp4a.h", .symbol = "kSpvLinearIq4XsDp4a" },
    .{ .file = "native/vulkan/shaders/mul_mm_q4k.comp", .header = "spv_mul_mm_q4k.h", .symbol = "kSpvMulMmQ4k" },
    .{ .file = "native/vulkan/shaders/mul_mm_q4k_f16.comp", .header = "spv_mul_mm_q4k_f16.h", .symbol = "kSpvMulMmQ4kF16" },
    .{ .file = "native/vulkan/shaders/mul_mmq_q4k.comp", .header = "spv_mul_mmq_q4k.h", .symbol = "kSpvMulMmqQ4k" },
    .{ .file = "native/vulkan/shaders/mul_mmq_q6k.comp", .header = "spv_mul_mmq_q6k.h", .symbol = "kSpvMulMmqQ6k" },
    .{ .file = "native/vulkan/shaders/mul_mmq_q8_0.comp", .header = "spv_mul_mmq_q8_0.h", .symbol = "kSpvMulMmqQ8_0" },
    // Roofline micro-benchmarks (ARCHITECTURE 5.3.3).
    .{ .file = "native/vulkan/shaders/roof_read.comp", .header = "spv_roof_read.h", .symbol = "kSpvRoofRead" },
    .{ .file = "native/vulkan/shaders/roof_fp32.comp", .header = "spv_roof_fp32.h", .symbol = "kSpvRoofFp32" },
    .{ .file = "native/vulkan/shaders/roof_fp16.comp", .header = "spv_roof_fp16.h", .symbol = "kSpvRoofFp16" },
    .{ .file = "native/vulkan/shaders/roof_int8.comp", .header = "spv_roof_int8.h", .symbol = "kSpvRoofInt8" },
    .{ .file = "native/vulkan/shaders/roof_mix.comp", .header = "spv_roof_mix.h", .symbol = "kSpvRoofMix" },
    .{ .file = "native/vulkan/shaders/mul_mm_q6k.comp", .header = "spv_mul_mm_q6k.h", .symbol = "kSpvMulMmQ6k" },
    .{ .file = "native/vulkan/shaders/mul_mm_q6k_f16.comp", .header = "spv_mul_mm_q6k_f16.h", .symbol = "kSpvMulMmQ6kF16" },
    .{ .file = "native/vulkan/shaders/attention_fa_f16.comp", .header = "spv_attention_fa_f16.h", .symbol = "kSpvAttentionFaF16" },
    .{ .file = "native/vulkan/shaders/attention_fa_f16.comp", .header = "spv_attention_fa_f16_d256.h", .symbol = "kSpvAttentionFaF16D256", .define = "-DHEAD_DIM=256" },
    .{ .file = "native/vulkan/shaders/attention_fa_f16.comp", .header = "spv_attention_fa_kv8.h", .symbol = "kSpvAttentionFaKv8", .define = "-DKV8" },
    .{ .file = "native/vulkan/shaders/attention_fa_f16.comp", .header = "spv_attention_fa_kv8_d256.h", .symbol = "kSpvAttentionFaKv8D256", .define = "-DKV8", .define2 = "-DHEAD_DIM=256" },
    .{ .file = "native/vulkan/shaders/attention_fa_f16.comp", .header = "spv_attention_fa_turbo.h", .symbol = "kSpvAttentionFaTurbo", .define = "-DKV_TURBO" },
    .{ .file = "native/vulkan/shaders/attention_fa_f16.comp", .header = "spv_attention_fa_turbo_d256.h", .symbol = "kSpvAttentionFaTurboD256", .define = "-DKV_TURBO", .define2 = "-DHEAD_DIM=256" },
    .{ .file = "native/vulkan/shaders/attention_dec_f16.comp", .header = "spv_attention_dec_f16.h", .symbol = "kSpvAttentionDecF16" },
    .{ .file = "native/vulkan/shaders/attention_dec_f16.comp", .header = "spv_attention_dec_f16_d256.h", .symbol = "kSpvAttentionDecF16D256", .define = "-DHEAD_DIM=256" },
    .{ .file = "native/vulkan/shaders/attention_dec_f16.comp", .header = "spv_attention_dec_kv8.h", .symbol = "kSpvAttentionDecKv8", .define = "-DKV8" },
    .{ .file = "native/vulkan/shaders/attention_dec_f16.comp", .header = "spv_attention_dec_kv8_d256.h", .symbol = "kSpvAttentionDecKv8D256", .define = "-DKV8", .define2 = "-DHEAD_DIM=256" },
    .{ .file = "native/vulkan/shaders/attention_dec_f16.comp", .header = "spv_attention_dec_turbo.h", .symbol = "kSpvAttentionDecTurbo", .define = "-DKV_TURBO" },
    .{ .file = "native/vulkan/shaders/attention_dec_f16.comp", .header = "spv_attention_dec_turbo_d256.h", .symbol = "kSpvAttentionDecTurboD256", .define = "-DKV_TURBO", .define2 = "-DHEAD_DIM=256" },
    .{ .file = "native/vulkan/shaders/turbo_unrotate.comp", .header = "spv_turbo_unrotate.h", .symbol = "kSpvTurboUnrotate" },
    .{ .file = "native/vulkan/shaders/silu_mul.comp", .header = "spv_silu_mul.h", .symbol = "kSpvSiluMul" },
    .{ .file = "native/vulkan/shaders/gate_up_q4k.comp", .header = "spv_gate_up_q4k.h", .symbol = "kSpvGateUpQ4k" },
    .{ .file = "native/vulkan/shaders/gate_up_q4k_dp4a.comp", .header = "spv_gate_up_q4k_dp4a.h", .symbol = "kSpvGateUpQ4kDp4a" },
    .{ .file = "native/vulkan/shaders/qkv_q4k.comp", .header = "spv_qkv_q4k.h", .symbol = "kSpvQkvQ4k" },
    .{ .file = "native/vulkan/shaders/qkv_q4k_dp4a.comp", .header = "spv_qkv_q4k_dp4a.h", .symbol = "kSpvQkvQ4kDp4a" },
    .{ .file = "native/vulkan/shaders/norm_rope.comp", .header = "spv_norm_rope.h", .symbol = "kSpvNormRope" },
    .{ .file = "native/vulkan/shaders/qk_norm_rope_kv16.comp", .header = "spv_qk_norm_rope_kv16.h", .symbol = "kSpvQkNormRopeKv16" },
    .{ .file = "native/vulkan/shaders/attention.comp", .header = "spv_attention.h", .symbol = "kSpvAttention" },
    .{ .file = "native/vulkan/shaders/attention_split.comp", .header = "spv_attention_split.h", .symbol = "kSpvAttentionSplit" },
    .{ .file = "native/vulkan/shaders/attention_f16.comp", .header = "spv_attention_f16.h", .symbol = "kSpvAttentionF16" },
    .{ .file = "native/vulkan/shaders/attention_f16.comp", .header = "spv_attention_kv8.h", .symbol = "kSpvAttentionKv8", .define = "-DKV8" },
    .{ .file = "native/vulkan/shaders/attention_f16.comp", .header = "spv_attention_turbo.h", .symbol = "kSpvAttentionTurbo", .define = "-DKV_TURBO" },
    .{ .file = "native/vulkan/shaders/attention_split_f16.comp", .header = "spv_attention_split_f16.h", .symbol = "kSpvAttentionSplitF16" },
    .{ .file = "native/vulkan/shaders/attention_reduce.comp", .header = "spv_attention_reduce.h", .symbol = "kSpvAttentionReduce" },
    .{ .file = "native/vulkan/shaders/attention_reduce.comp", .header = "spv_attention_reduce_sink.h", .symbol = "kSpvAttentionReduceSink", .define = "-DWITH_SINK" },
    .{ .file = "native/vulkan/shaders/argmax.comp", .header = "spv_argmax.h", .symbol = "kSpvArgmax" },
    .{ .file = "native/vulkan/shaders/argmax_final.comp", .header = "spv_argmax_final.h", .symbol = "kSpvArgmaxFinal" },
    .{ .file = "native/vulkan/shaders/embed_iq.comp", .header = "spv_embed_iq4_xs.h", .symbol = "kSpvEmbedIq4Xs", .define = "-DQTYPE_IQ4_XS" },
    .{ .file = "native/vulkan/shaders/linear_q5k.comp", .header = "spv_linear_q5k.h", .symbol = "kSpvLinearQ5k" },
    .{ .file = "native/vulkan/shaders/mul_mm_q5k.comp", .header = "spv_mul_mm_q5k.h", .symbol = "kSpvMulMmQ5k" },
    .{ .file = "native/vulkan/shaders/linear_q5k_dp4a.comp", .header = "spv_linear_q5k_dp4a.h", .symbol = "kSpvLinearQ5kDp4a" },
    .{ .file = "native/vulkan/shaders/mul_mmq_q5k.comp", .header = "spv_mul_mmq_q5k.h", .symbol = "kSpvMulMmqQ5k" },
    .{ .file = "native/vulkan/shaders/linear_q8_0.comp", .header = "spv_linear_q8_0.h", .symbol = "kSpvLinearQ8_0" },
    .{ .file = "native/vulkan/shaders/linear_q8_0.comp", .header = "spv_linear_q8_0_split_k.h", .symbol = "kSpvLinearQ8_0SplitK", .define = "-DSPLIT_K" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_iq2_xxs.h", .symbol = "kSpvLinearIq2Xxs", .define = "-DQTYPE_IQ2_XXS" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_iq2_xs.h", .symbol = "kSpvLinearIq2Xs", .define = "-DQTYPE_IQ2_XS" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_iq1_s.h", .symbol = "kSpvLinearIq1S", .define = "-DQTYPE_IQ1_S" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_iq3_xxs.h", .symbol = "kSpvLinearIq3Xxs", .define = "-DQTYPE_IQ3_XXS" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_iq3_s.h", .symbol = "kSpvLinearIq3S", .define = "-DQTYPE_IQ3_S" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_nvfp4.h", .symbol = "kSpvLinearNvfp4", .define = "-DQTYPE_NVFP4" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_mxfp4.h", .symbol = "kSpvLinearMxfp4", .define = "-DQTYPE_MXFP4" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_iq4_nl.h", .symbol = "kSpvLinearIq4Nl", .define = "-DQTYPE_IQ4_NL" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_q2_0.h", .symbol = "kSpvLinearQ2_0", .define = "-DQTYPE_Q2_0" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_pup_ternary.h", .symbol = "kSpvLinearPupTernary", .define = "-DQTYPE_PUP_TERNARY" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_pup_int8.h", .symbol = "kSpvLinearPupInt8", .define = "-DQTYPE_PUP_INT8" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_ptq1_0.h", .symbol = "kSpvLinearPtq1_0", .define = "-DQTYPE_PTQ1_0" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_q1_0_g128.h", .symbol = "kSpvLinearQ1_0G128", .define = "-DQTYPE_Q1_0_G128" },
    .{ .file = "native/vulkan/shaders/embed_blend.comp", .header = "spv_embed_blend.h", .symbol = "kSpvEmbedBlend" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_bf16.h", .symbol = "kSpvLinearBf16", .define = "-DQTYPE_BF16" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_iq2_s.h", .symbol = "kSpvLinearIq2S", .define = "-DQTYPE_IQ2_S" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_iq4_xs.h", .symbol = "kSpvLinearIq4Xs", .define = "-DQTYPE_IQ4_XS" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_f32.h", .symbol = "kSpvLinearF32", .define = "-DQTYPE_F32" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_f32_split_k.h", .symbol = "kSpvLinearF32SplitK", .define = "-DQTYPE_F32", .define2 = "-DSPLIT_K" },
    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_bf16_split_k.h", .symbol = "kSpvLinearBf16SplitK", .define = "-DQTYPE_BF16", .define2 = "-DSPLIT_K" },
    .{ .file = "native/vulkan/shaders/moe_route.comp", .header = "spv_moe_route.h", .symbol = "kSpvMoeRoute" },
    .{ .file = "native/vulkan/shaders/moe_sort.comp", .header = "spv_moe_sort.h", .symbol = "kSpvMoeSort" },
    .{ .file = "native/vulkan/shaders/moe_combine.comp", .header = "spv_moe_combine.h", .symbol = "kSpvMoeCombine" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq2_xxs.h", .symbol = "kSpvMoeMmGateUpIq2Xxs", .define = "-DQTYPE_IQ2_XXS", .define2 = "-DMOE_MM_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq2_xxs.h", .symbol = "kSpvMoeMmDownIq2Xxs", .define = "-DQTYPE_IQ2_XXS", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq2_xs.h", .symbol = "kSpvMoeMmGateUpIq2Xs", .define = "-DQTYPE_IQ2_XS", .define2 = "-DMOE_MM_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq2_xs.h", .symbol = "kSpvMoeMmDownIq2Xs", .define = "-DQTYPE_IQ2_XS", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq1_s.h", .symbol = "kSpvMoeMmGateUpIq1S", .define = "-DQTYPE_IQ1_S", .define2 = "-DMOE_MM_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq1_s.h", .symbol = "kSpvMoeMmDownIq1S", .define = "-DQTYPE_IQ1_S", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq3_xxs.h", .symbol = "kSpvMoeMmGateUpIq3Xxs", .define = "-DQTYPE_IQ3_XXS", .define2 = "-DMOE_MM_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq3_xxs.h", .symbol = "kSpvMoeMmDownIq3Xxs", .define = "-DQTYPE_IQ3_XXS", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq3_s.h", .symbol = "kSpvMoeMmGateUpIq3S", .define = "-DQTYPE_IQ3_S", .define2 = "-DMOE_MM_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq3_s.h", .symbol = "kSpvMoeMmDownIq3S", .define = "-DQTYPE_IQ3_S", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_nvfp4.h", .symbol = "kSpvMoeMmGateUpNvfp4", .define = "-DQTYPE_NVFP4", .define2 = "-DMOE_MM_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_mxfp4.h", .symbol = "kSpvMoeMmGateUpMxfp4", .define = "-DQTYPE_MXFP4", .define2 = "-DMOE_MM_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq4_nl.h", .symbol = "kSpvMoeMmGateUpIq4Nl", .define = "-DQTYPE_IQ4_NL", .define2 = "-DMOE_MM_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_nvfp4.h", .symbol = "kSpvMoeMmDownNvfp4", .define = "-DQTYPE_NVFP4", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_mxfp4.h", .symbol = "kSpvMoeMmDownMxfp4", .define = "-DQTYPE_MXFP4", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq4_nl.h", .symbol = "kSpvMoeMmDownIq4Nl", .define = "-DQTYPE_IQ4_NL", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_q2_0.h", .symbol = "kSpvMoeMmGateUpQ2_0", .define = "-DQTYPE_Q2_0", .define2 = "-DMOE_MM_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_q2_0.h", .symbol = "kSpvMoeMmDownQ2_0", .define = "-DQTYPE_Q2_0", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_bf16.h", .symbol = "kSpvMoeMmGateUpBf16", .define = "-DQTYPE_BF16", .define2 = "-DMOE_MM_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_bf16.h", .symbol = "kSpvMoeMmDownBf16", .define = "-DQTYPE_BF16", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq2_s.h", .symbol = "kSpvMoeMmGateUpIq2S", .define = "-DQTYPE_IQ2_S", .define2 = "-DMOE_MM_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq2_s.h", .symbol = "kSpvMoeMmDownIq2S", .define = "-DQTYPE_IQ2_S", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq4_xs.h", .symbol = "kSpvMoeMmGateUpIq4Xs", .define = "-DQTYPE_IQ4_XS", .define2 = "-DMOE_MM_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq4_xs.h", .symbol = "kSpvMoeMmDownIq4Xs", .define = "-DQTYPE_IQ4_XS", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_f32.h", .symbol = "kSpvMoeMmGateUpF32", .define = "-DQTYPE_F32", .define2 = "-DMOE_MM_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_f32.h", .symbol = "kSpvMoeMmDownF32", .define = "-DQTYPE_F32", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq2_xxs_f16.h", .symbol = "kSpvMoeMmGateUpIq2XxsF16", .define = "-DQTYPE_IQ2_XXS", .define2 = "-DMOE_MM_GATE_UP", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq2_xxs_f16.h", .symbol = "kSpvMoeMmDownIq2XxsF16", .define = "-DQTYPE_IQ2_XXS", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq2_xs_f16.h", .symbol = "kSpvMoeMmGateUpIq2XsF16", .define = "-DQTYPE_IQ2_XS", .define2 = "-DMOE_MM_GATE_UP", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq2_xs_f16.h", .symbol = "kSpvMoeMmDownIq2XsF16", .define = "-DQTYPE_IQ2_XS", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq1_s_f16.h", .symbol = "kSpvMoeMmGateUpIq1SF16", .define = "-DQTYPE_IQ1_S", .define2 = "-DMOE_MM_GATE_UP", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq1_s_f16.h", .symbol = "kSpvMoeMmDownIq1SF16", .define = "-DQTYPE_IQ1_S", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq3_xxs_f16.h", .symbol = "kSpvMoeMmGateUpIq3XxsF16", .define = "-DQTYPE_IQ3_XXS", .define2 = "-DMOE_MM_GATE_UP", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq3_xxs_f16.h", .symbol = "kSpvMoeMmDownIq3XxsF16", .define = "-DQTYPE_IQ3_XXS", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq3_s_f16.h", .symbol = "kSpvMoeMmGateUpIq3SF16", .define = "-DQTYPE_IQ3_S", .define2 = "-DMOE_MM_GATE_UP", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq3_s_f16.h", .symbol = "kSpvMoeMmDownIq3SF16", .define = "-DQTYPE_IQ3_S", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_nvfp4_f16.h", .symbol = "kSpvMoeMmGateUpNvfp4F16", .define = "-DQTYPE_NVFP4", .define2 = "-DMOE_MM_GATE_UP", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_mxfp4_f16.h", .symbol = "kSpvMoeMmGateUpMxfp4F16", .define = "-DQTYPE_MXFP4", .define2 = "-DMOE_MM_GATE_UP", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq4_nl_f16.h", .symbol = "kSpvMoeMmGateUpIq4NlF16", .define = "-DQTYPE_IQ4_NL", .define2 = "-DMOE_MM_GATE_UP", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_nvfp4_f16.h", .symbol = "kSpvMoeMmDownNvfp4F16", .define = "-DQTYPE_NVFP4", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_mxfp4_f16.h", .symbol = "kSpvMoeMmDownMxfp4F16", .define = "-DQTYPE_MXFP4", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq4_nl_f16.h", .symbol = "kSpvMoeMmDownIq4NlF16", .define = "-DQTYPE_IQ4_NL", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_q2_0_f16.h", .symbol = "kSpvMoeMmGateUpQ2_0F16", .define = "-DQTYPE_Q2_0", .define2 = "-DMOE_MM_GATE_UP", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_q2_0_f16.h", .symbol = "kSpvMoeMmDownQ2_0F16", .define = "-DQTYPE_Q2_0", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_bf16_f16.h", .symbol = "kSpvMoeMmGateUpBf16F16", .define = "-DQTYPE_BF16", .define2 = "-DMOE_MM_GATE_UP", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_bf16_f16.h", .symbol = "kSpvMoeMmDownBf16F16", .define = "-DQTYPE_BF16", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq2_s_f16.h", .symbol = "kSpvMoeMmGateUpIq2SF16", .define = "-DQTYPE_IQ2_S", .define2 = "-DMOE_MM_GATE_UP", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq2_s_f16.h", .symbol = "kSpvMoeMmDownIq2SF16", .define = "-DQTYPE_IQ2_S", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_iq4_xs_f16.h", .symbol = "kSpvMoeMmGateUpIq4XsF16", .define = "-DQTYPE_IQ4_XS", .define2 = "-DMOE_MM_GATE_UP", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_iq4_xs_f16.h", .symbol = "kSpvMoeMmDownIq4XsF16", .define = "-DQTYPE_IQ4_XS", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_gate_up_f32_f16.h", .symbol = "kSpvMoeMmGateUpF32F16", .define = "-DQTYPE_F32", .define2 = "-DMOE_MM_GATE_UP", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_down_f32_f16.h", .symbol = "kSpvMoeMmDownF32F16", .define = "-DQTYPE_F32", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/rel_attention.comp", .header = "spv_rel_attention.h", .symbol = "kSpvRelAttention" },
    .{ .file = "native/vulkan/shaders/rel_attention.comp", .header = "spv_rel_attention_kv16.h", .symbol = "kSpvRelAttentionKv16", .define = "-DKV16" },
    .{ .file = "native/vulkan/shaders/rel_attention.comp", .header = "spv_rel_attention_kv8.h", .symbol = "kSpvRelAttentionKv8", .define = "-DKV8" },
    .{ .file = "native/vulkan/shaders/rel_attention.comp", .header = "spv_rel_attention_turbo.h", .symbol = "kSpvRelAttentionTurbo", .define = "-DKV_TURBO" },
    .{ .file = "native/vulkan/shaders/rel_attention_fa.comp", .header = "spv_rel_attention_fa_f16.h", .symbol = "kSpvRelAttentionFaF16", .define = "-DKV16" },
    .{ .file = "native/vulkan/shaders/rel_attention_fa.comp", .header = "spv_rel_attention_fa_kv8.h", .symbol = "kSpvRelAttentionFaKv8", .define = "-DKV8" },
    .{ .file = "native/vulkan/shaders/rel_attention_fa.comp", .header = "spv_rel_attention_fa_turbo.h", .symbol = "kSpvRelAttentionFaTurbo", .define = "-DKV_TURBO" },
    .{ .file = "native/vulkan/shaders/rel_attention_dec.comp", .header = "spv_rel_attention_dec.h", .symbol = "kSpvRelAttentionDec" },
    .{ .file = "native/vulkan/shaders/rel_attention_dec.comp", .header = "spv_rel_attention_dec_kv8.h", .symbol = "kSpvRelAttentionDecKv8", .define = "-DKV8" },
    .{ .file = "native/vulkan/shaders/rel_attention_dec.comp", .header = "spv_rel_attention_dec_turbo.h", .symbol = "kSpvRelAttentionDecTurbo", .define = "-DKV_TURBO" },
    .{ .file = "native/vulkan/shaders/clip_qkv.comp", .header = "spv_clip_qkv.h", .symbol = "kSpvClipQkv" },
    .{ .file = "native/vulkan/shaders/clip_qkv.comp", .header = "spv_clip_qkv_kv16.h", .symbol = "kSpvClipQkvKv16", .define = "-DKV16" },
    .{ .file = "native/vulkan/shaders/clip_qkv.comp", .header = "spv_clip_qkv_kv8.h", .symbol = "kSpvClipQkvKv8", .define = "-DKV8" },
    .{ .file = "native/vulkan/shaders/clip_qkv.comp", .header = "spv_clip_qkv_turbo.h", .symbol = "kSpvClipQkvTurbo", .define = "-DKV_TURBO" },
    .{ .file = "native/vulkan/shaders/depth_mix.comp", .header = "spv_depth_mix_partial.h", .symbol = "kSpvDepthMixPartial", .define = "-DDEPTH_PARTIAL" },
    .{ .file = "native/vulkan/shaders/depth_mix.comp", .header = "spv_depth_mix_apply.h", .symbol = "kSpvDepthMixApply", .define = "-DDEPTH_APPLY" },
    .{ .file = "native/vulkan/shaders/short_conv.comp", .header = "spv_short_conv.h", .symbol = "kSpvShortConv" },
    .{ .file = "native/vulkan/shaders/loop_ctrl.comp", .header = "spv_loop_ctrl_down.h", .symbol = "kSpvLoopCtrlDown", .define = "-DCTRL_DOWN" },
    .{ .file = "native/vulkan/shaders/loop_ctrl.comp", .header = "spv_loop_ctrl_apply.h", .symbol = "kSpvLoopCtrlApply", .define = "-DCTRL_APPLY" },
    .{ .file = "native/vulkan/shaders/loop_ctrl.comp", .header = "spv_loop_ctrl_down_bf16.h", .symbol = "kSpvLoopCtrlDownBf16", .define = "-DCTRL_DOWN", .define2 = "-DCTRL_BF16" },
    .{ .file = "native/vulkan/shaders/loop_ctrl.comp", .header = "spv_loop_ctrl_apply_bf16.h", .symbol = "kSpvLoopCtrlApplyBf16", .define = "-DCTRL_APPLY", .define2 = "-DCTRL_BF16" },
    .{ .file = "native/vulkan/shaders/f32_to_bf16.comp", .header = "spv_f32_to_bf16.h", .symbol = "kSpvF32ToBf16" },
    .{ .file = "native/vulkan/shaders/softcap.comp", .header = "spv_softcap.h", .symbol = "kSpvSoftcap" },
    .{ .file = "native/vulkan/shaders/clamp.comp", .header = "spv_clamp.h", .symbol = "kSpvClamp" },
    .{ .file = "native/vulkan/shaders/elem_binary.comp", .header = "spv_elem_binary.h", .symbol = "kSpvElemBinary" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_gate_up_iq2_xxs.h", .symbol = "kSpvMoeDecGateUpIq2Xxs", .define = "-DQTYPE_IQ2_XXS", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_down_iq2_xxs.h", .symbol = "kSpvMoeDecDownIq2Xxs", .define = "-DQTYPE_IQ2_XXS", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_gate_up_iq2_xs.h", .symbol = "kSpvMoeDecGateUpIq2Xs", .define = "-DQTYPE_IQ2_XS", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_down_iq2_xs.h", .symbol = "kSpvMoeDecDownIq2Xs", .define = "-DQTYPE_IQ2_XS", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_gate_up_iq1_s.h", .symbol = "kSpvMoeDecGateUpIq1S", .define = "-DQTYPE_IQ1_S", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_down_iq1_s.h", .symbol = "kSpvMoeDecDownIq1S", .define = "-DQTYPE_IQ1_S", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_gate_up_nvfp4.h", .symbol = "kSpvMoeDecGateUpNvfp4", .define = "-DQTYPE_NVFP4", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_gate_up_mxfp4.h", .symbol = "kSpvMoeDecGateUpMxfp4", .define = "-DQTYPE_MXFP4", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_gate_up_iq4_nl.h", .symbol = "kSpvMoeDecGateUpIq4Nl", .define = "-DQTYPE_IQ4_NL", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_down_nvfp4.h", .symbol = "kSpvMoeDecDownNvfp4", .define = "-DQTYPE_NVFP4", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_down_mxfp4.h", .symbol = "kSpvMoeDecDownMxfp4", .define = "-DQTYPE_MXFP4", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_down_iq4_nl.h", .symbol = "kSpvMoeDecDownIq4Nl", .define = "-DQTYPE_IQ4_NL", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_gate_up_q2_0.h", .symbol = "kSpvMoeDecGateUpQ2_0", .define = "-DQTYPE_Q2_0", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_down_q2_0.h", .symbol = "kSpvMoeDecDownQ2_0", .define = "-DQTYPE_Q2_0", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_gate_up_iq2_s.h", .symbol = "kSpvMoeDecGateUpIq2S", .define = "-DQTYPE_IQ2_S", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_dec.comp", .header = "spv_moe_dec_down_iq2_s.h", .symbol = "kSpvMoeDecDownIq2S", .define = "-DQTYPE_IQ2_S", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_iq2_xxs.h", .symbol = "kSpvMoeGateUpIq2Xxs", .define = "-DQTYPE_IQ2_XXS", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_iq2_xxs.h", .symbol = "kSpvMoeDownIq2Xxs", .define = "-DQTYPE_IQ2_XXS", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_iq2_xs.h", .symbol = "kSpvMoeGateUpIq2Xs", .define = "-DQTYPE_IQ2_XS", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_iq2_xs.h", .symbol = "kSpvMoeDownIq2Xs", .define = "-DQTYPE_IQ2_XS", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_iq1_s.h", .symbol = "kSpvMoeGateUpIq1S", .define = "-DQTYPE_IQ1_S", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_iq1_s.h", .symbol = "kSpvMoeDownIq1S", .define = "-DQTYPE_IQ1_S", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_iq3_xxs.h", .symbol = "kSpvMoeGateUpIq3Xxs", .define = "-DQTYPE_IQ3_XXS", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_iq3_xxs.h", .symbol = "kSpvMoeDownIq3Xxs", .define = "-DQTYPE_IQ3_XXS", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_iq3_s.h", .symbol = "kSpvMoeGateUpIq3S", .define = "-DQTYPE_IQ3_S", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_iq3_s.h", .symbol = "kSpvMoeDownIq3S", .define = "-DQTYPE_IQ3_S", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_nvfp4.h", .symbol = "kSpvMoeGateUpNvfp4", .define = "-DQTYPE_NVFP4", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_mxfp4.h", .symbol = "kSpvMoeGateUpMxfp4", .define = "-DQTYPE_MXFP4", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_iq4_nl.h", .symbol = "kSpvMoeGateUpIq4Nl", .define = "-DQTYPE_IQ4_NL", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_nvfp4.h", .symbol = "kSpvMoeDownNvfp4", .define = "-DQTYPE_NVFP4", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_mxfp4.h", .symbol = "kSpvMoeDownMxfp4", .define = "-DQTYPE_MXFP4", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_iq4_nl.h", .symbol = "kSpvMoeDownIq4Nl", .define = "-DQTYPE_IQ4_NL", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_q2_0.h", .symbol = "kSpvMoeGateUpQ2_0", .define = "-DQTYPE_Q2_0", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_q2_0.h", .symbol = "kSpvMoeDownQ2_0", .define = "-DQTYPE_Q2_0", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_bf16.h", .symbol = "kSpvMoeGateUpBf16", .define = "-DQTYPE_BF16", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_bf16.h", .symbol = "kSpvMoeDownBf16", .define = "-DQTYPE_BF16", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_iq2_s.h", .symbol = "kSpvMoeGateUpIq2S", .define = "-DQTYPE_IQ2_S", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_iq2_s.h", .symbol = "kSpvMoeDownIq2S", .define = "-DQTYPE_IQ2_S", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_iq4_xs.h", .symbol = "kSpvMoeGateUpIq4Xs", .define = "-DQTYPE_IQ4_XS", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_iq4_xs.h", .symbol = "kSpvMoeDownIq4Xs", .define = "-DQTYPE_IQ4_XS", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_f32.h", .symbol = "kSpvMoeGateUpF32", .define = "-DQTYPE_F32", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_f32.h", .symbol = "kSpvMoeDownF32", .define = "-DQTYPE_F32", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/head_norm_rope.comp", .header = "spv_head_norm_rope.h", .symbol = "kSpvHeadNormRope" },
    .{ .file = "native/vulkan/shaders/head_norm_rope.comp", .header = "spv_rope_only.h", .symbol = "kSpvRopeOnly", .define = "-DNO_NORM" },
    .{ .file = "native/vulkan/shaders/head_norm_rope.comp", .header = "spv_rope_only_normal.h", .symbol = "kSpvRopeOnlyNormal", .define = "-DNO_NORM", .define2 = "-DROPE_NORMAL" },
    .{ .file = "native/vulkan/shaders/layer_norm.comp", .header = "spv_layer_norm.h", .symbol = "kSpvLayerNorm" },
    .{ .file = "native/vulkan/shaders/bias_gelu.comp", .header = "spv_add_bias.h", .symbol = "kSpvAddBias", .define = "-DADD_BIAS" },
    .{ .file = "native/vulkan/shaders/bias_gelu.comp", .header = "spv_add_scaled.h", .symbol = "kSpvAddScaled", .define = "-DADD_SCALED" },
    .{ .file = "native/vulkan/shaders/bias_gelu.comp", .header = "spv_gelu.h", .symbol = "kSpvGelu", .define = "-DGELU" },
    // Tunable workgroup size (Tuning::element_threads != 256, ARCHITECTURE 5.3.11).
    .{ .file = "native/vulkan/shaders/full_attention.comp", .header = "spv_full_attention.h", .symbol = "kSpvFullAttention" },
    .{ .file = "native/vulkan/shaders/full_attention_f16.comp", .header = "spv_full_attention_f16.h", .symbol = "kSpvFullAttentionF16" },
    .{ .file = "native/vulkan/shaders/full_attention_f16.comp", .header = "spv_full_attention_f16_d64.h", .symbol = "kSpvFullAttentionF16D64", .define = "-DHEAD_DIM=64" },
    .{ .file = "native/vulkan/shaders/mul_mm_bf16.comp", .header = "spv_mul_mm_bf16.h", .symbol = "kSpvMulMmBf16" },
    .{ .file = "native/vulkan/shaders/mul_mm_bf16_f16.comp", .header = "spv_mul_mm_bf16_f16.h", .symbol = "kSpvMulMmBf16F16" },
    .{ .file = "native/vulkan/shaders/mul_mm_bf16_f16.comp", .header = "spv_mul_mm_f32_f16.h", .symbol = "kSpvMulMmF32F16", .define = "-DW_F32" },
    // Opt-in tiles (Tuning::gemm_tile, ARCHITECTURE 5.3.11): 32 (64 threads)
    // and 128 (256 threads); the two lines above stay the default 64.
    .{ .file = "native/vulkan/shaders/head_norm_rope_kv.comp", .header = "spv_head_norm_rope_kv.h", .symbol = "kSpvHeadNormRopeKv" },
    .{ .file = "native/vulkan/shaders/head_norm_rope_kv.comp", .header = "spv_head_norm_rope_kv16.h", .symbol = "kSpvHeadNormRopeKv16", .define = "-DKV16" },
    .{ .file = "native/vulkan/shaders/head_norm_rope_kv.comp", .header = "spv_head_norm_rope_kv8.h", .symbol = "kSpvHeadNormRopeKv8", .define = "-DKV8" },
    .{ .file = "native/vulkan/shaders/head_norm_rope_kv.comp", .header = "spv_head_norm_rope_turbo.h", .symbol = "kSpvHeadNormRopeTurbo", .define = "-DKV_TURBO" },
    .{ .file = "native/vulkan/shaders/sigmoid_gate.comp", .header = "spv_sigmoid_gate.h", .symbol = "kSpvSigmoidGate" },
    .{ .file = "native/vulkan/shaders/causal_conv_silu.comp", .header = "spv_causal_conv_silu.h", .symbol = "kSpvCausalConvSilu" },
    .{ .file = "native/vulkan/shaders/gated_delta_net.comp", .header = "spv_gated_delta_net.h", .symbol = "kSpvGatedDeltaNet" },
    .{ .file = "native/vulkan/shaders/gated_rms_norm.comp", .header = "spv_gated_rms_norm.h", .symbol = "kSpvGatedRmsNorm" },
    // Qwen4 (qwen4exp, ARCHITECTURE 4.10.1).
    .{ .file = "native/vulkan/shaders/gated_rms_norm.comp", .header = "spv_sigmoid_gated_rms_norm.h", .symbol = "kSpvSigmoidGatedRmsNorm", .define = "-DSIGMOID_GATE" },
    .{ .file = "native/vulkan/shaders/qwen4_rows.comp", .header = "spv_copy_columns.h", .symbol = "kSpvCopyColumns", .define = "-DCOPY_COLUMNS" },
    .{ .file = "native/vulkan/shaders/qwen4_rows.comp", .header = "spv_hc_low_rank.h", .symbol = "kSpvHcLowRank", .define = "-DHC_LOW_RANK" },
    .{ .file = "native/vulkan/shaders/qwen4_rows.comp", .header = "spv_hc_mix_mean.h", .symbol = "kSpvHcMixMean", .define = "-DHC_MIX_MEAN" },
    .{ .file = "native/vulkan/shaders/qwen4_rows.comp", .header = "spv_hc_combine.h", .symbol = "kSpvHcCombine", .define = "-DHC_COMBINE" },
    .{ .file = "native/vulkan/shaders/qwen4_rows.comp", .header = "spv_scale_rows_sigmoid.h", .symbol = "kSpvScaleRowsSigmoid", .define = "-DSCALE_ROWS_SIGMOID" },
    .{ .file = "native/vulkan/shaders/hc_norm.comp", .header = "spv_hc_norm.h", .symbol = "kSpvHcNorm", .define = "-DHC_NORM" },
    .{ .file = "native/vulkan/shaders/hc_norm.comp", .header = "spv_ple_gate.h", .symbol = "kSpvPleGate", .define = "-DPLE_GATE" },
    .{ .file = "native/vulkan/shaders/dilated_conv_silu_add.comp", .header = "spv_dilated_conv_silu_add.h", .symbol = "kSpvDilatedConvSiluAdd" },
    .{ .file = "native/vulkan/shaders/indexer_pool.comp", .header = "spv_indexer_pool.h", .symbol = "kSpvIndexerPool" },
    .{ .file = "native/vulkan/shaders/qsa_score.comp", .header = "spv_qsa_score.h", .symbol = "kSpvQsaScore" },
    .{ .file = "native/vulkan/shaders/qsa_select.comp", .header = "spv_qsa_select.h", .symbol = "kSpvQsaSelect" },
    .{ .file = "native/vulkan/shaders/qsa_gather.comp", .header = "spv_qsa_gather.h", .symbol = "kSpvQsaGather" },
    .{ .file = "native/vulkan/shaders/qsa_attention.comp", .header = "spv_qsa_attention.h", .symbol = "kSpvQsaAttention" },
    .{ .file = "native/vulkan/shaders/qsa_attention.comp", .header = "spv_qsa_attention_kv16.h", .symbol = "kSpvQsaAttentionKv16", .define = "-DKV16" },
    .{ .file = "native/vulkan/shaders/qsa_attention.comp", .header = "spv_qsa_attention_kv8.h", .symbol = "kSpvQsaAttentionKv8", .define = "-DKV8" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_proj_iq2_xxs.h", .symbol = "kSpvMoeProjIq2Xxs", .define = "-DQTYPE_IQ2_XXS", .define2 = "-DMOE_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_proj_iq2_xs.h", .symbol = "kSpvMoeProjIq2Xs", .define = "-DQTYPE_IQ2_XS", .define2 = "-DMOE_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_proj_iq2_s.h", .symbol = "kSpvMoeProjIq2S", .define = "-DQTYPE_IQ2_S", .define2 = "-DMOE_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_proj_iq1_s.h", .symbol = "kSpvMoeProjIq1S", .define = "-DQTYPE_IQ1_S", .define2 = "-DMOE_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_proj_iq1_m.h", .symbol = "kSpvMoeProjIq1M", .define = "-DQTYPE_IQ1_M", .define2 = "-DMOE_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_proj_iq3_xxs.h", .symbol = "kSpvMoeProjIq3Xxs", .define = "-DQTYPE_IQ3_XXS", .define2 = "-DMOE_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_proj_iq3_s.h", .symbol = "kSpvMoeProjIq3S", .define = "-DQTYPE_IQ3_S", .define2 = "-DMOE_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_proj_iq4_nl.h", .symbol = "kSpvMoeProjIq4Nl", .define = "-DQTYPE_IQ4_NL", .define2 = "-DMOE_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_proj_iq4_xs.h", .symbol = "kSpvMoeProjIq4Xs", .define = "-DQTYPE_IQ4_XS", .define2 = "-DMOE_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_proj_q4_k.h", .symbol = "kSpvMoeProjQ4K", .define = "-DQTYPE_Q4_K", .define2 = "-DMOE_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_proj_q5_k.h", .symbol = "kSpvMoeProjQ5K", .define = "-DQTYPE_Q5_K", .define2 = "-DMOE_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_proj_q6_k.h", .symbol = "kSpvMoeProjQ6K", .define = "-DQTYPE_Q6_K", .define2 = "-DMOE_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_proj_q8_0.h", .symbol = "kSpvMoeProjQ8_0", .define = "-DQTYPE_Q8_0", .define2 = "-DMOE_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_proj_mxfp4.h", .symbol = "kSpvMoeProjMxfp4", .define = "-DQTYPE_MXFP4", .define2 = "-DMOE_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_iq1_m.h", .symbol = "kSpvMoeDownIq1M", .define = "-DQTYPE_IQ1_M", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_q4_k.h", .symbol = "kSpvMoeDownQ4K", .define = "-DQTYPE_Q4_K", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_q5_k.h", .symbol = "kSpvMoeDownQ5K", .define = "-DQTYPE_Q5_K", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_q6_k.h", .symbol = "kSpvMoeDownQ6K", .define = "-DQTYPE_Q6_K", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_down_q8_0.h", .symbol = "kSpvMoeDownQ8_0", .define = "-DQTYPE_Q8_0", .define2 = "-DMOE_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_q4_k.h", .symbol = "kSpvMoeGateUpQ4K", .define = "-DQTYPE_Q4_K", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_q5_k.h", .symbol = "kSpvMoeGateUpQ5K", .define = "-DQTYPE_Q5_K", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_q6_k.h", .symbol = "kSpvMoeGateUpQ6K", .define = "-DQTYPE_Q6_K", .define2 = "-DMOE_GATE_UP" },
    .{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_gate_up_q8_0.h", .symbol = "kSpvMoeGateUpQ8_0", .define = "-DQTYPE_Q8_0", .define2 = "-DMOE_GATE_UP" },
    // Qwen4 split-expert prompt GEMMs (moe_mm.comp), kMoeSplitGgmlTypes order.
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq2_xxs.h", .symbol = "kSpvMoeMmProjIq2Xxs", .define = "-DQTYPE_IQ2_XXS", .define2 = "-DMOE_MM_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq2_xs.h", .symbol = "kSpvMoeMmProjIq2Xs", .define = "-DQTYPE_IQ2_XS", .define2 = "-DMOE_MM_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq2_s.h", .symbol = "kSpvMoeMmProjIq2S", .define = "-DQTYPE_IQ2_S", .define2 = "-DMOE_MM_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq1_s.h", .symbol = "kSpvMoeMmProjIq1S", .define = "-DQTYPE_IQ1_S", .define2 = "-DMOE_MM_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq1_m.h", .symbol = "kSpvMoeMmProjIq1M", .define = "-DQTYPE_IQ1_M", .define2 = "-DMOE_MM_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq3_xxs.h", .symbol = "kSpvMoeMmProjIq3Xxs", .define = "-DQTYPE_IQ3_XXS", .define2 = "-DMOE_MM_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq3_s.h", .symbol = "kSpvMoeMmProjIq3S", .define = "-DQTYPE_IQ3_S", .define2 = "-DMOE_MM_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq4_nl.h", .symbol = "kSpvMoeMmProjIq4Nl", .define = "-DQTYPE_IQ4_NL", .define2 = "-DMOE_MM_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq4_xs.h", .symbol = "kSpvMoeMmProjIq4Xs", .define = "-DQTYPE_IQ4_XS", .define2 = "-DMOE_MM_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_q4_k.h", .symbol = "kSpvMoeMmProjQ4K", .define = "-DQTYPE_Q4_K", .define2 = "-DMOE_MM_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_q5_k.h", .symbol = "kSpvMoeMmProjQ5K", .define = "-DQTYPE_Q5_K", .define2 = "-DMOE_MM_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_q6_k.h", .symbol = "kSpvMoeMmProjQ6K", .define = "-DQTYPE_Q6_K", .define2 = "-DMOE_MM_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_q8_0.h", .symbol = "kSpvMoeMmProjQ8_0", .define = "-DQTYPE_Q8_0", .define2 = "-DMOE_MM_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_mxfp4.h", .symbol = "kSpvMoeMmProjMxfp4", .define = "-DQTYPE_MXFP4", .define2 = "-DMOE_MM_PROJ" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq2_xxs.h", .symbol = "kSpvMoeMmSdownIq2Xxs", .define = "-DQTYPE_IQ2_XXS", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq2_xs.h", .symbol = "kSpvMoeMmSdownIq2Xs", .define = "-DQTYPE_IQ2_XS", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq2_s.h", .symbol = "kSpvMoeMmSdownIq2S", .define = "-DQTYPE_IQ2_S", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq1_s.h", .symbol = "kSpvMoeMmSdownIq1S", .define = "-DQTYPE_IQ1_S", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq1_m.h", .symbol = "kSpvMoeMmSdownIq1M", .define = "-DQTYPE_IQ1_M", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq3_xxs.h", .symbol = "kSpvMoeMmSdownIq3Xxs", .define = "-DQTYPE_IQ3_XXS", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq3_s.h", .symbol = "kSpvMoeMmSdownIq3S", .define = "-DQTYPE_IQ3_S", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq4_nl.h", .symbol = "kSpvMoeMmSdownIq4Nl", .define = "-DQTYPE_IQ4_NL", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq4_xs.h", .symbol = "kSpvMoeMmSdownIq4Xs", .define = "-DQTYPE_IQ4_XS", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_q4_k.h", .symbol = "kSpvMoeMmSdownQ4K", .define = "-DQTYPE_Q4_K", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_q5_k.h", .symbol = "kSpvMoeMmSdownQ5K", .define = "-DQTYPE_Q5_K", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_q6_k.h", .symbol = "kSpvMoeMmSdownQ6K", .define = "-DQTYPE_Q6_K", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_q8_0.h", .symbol = "kSpvMoeMmSdownQ8_0", .define = "-DQTYPE_Q8_0", .define2 = "-DMOE_MM_DOWN" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_mxfp4.h", .symbol = "kSpvMoeMmSdownMxfp4", .define = "-DQTYPE_MXFP4", .define2 = "-DMOE_MM_DOWN" },
    // ... and their --fast forms (FP16 tiles in shared memory).
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq2_xxs_f16.h", .symbol = "kSpvMoeMmProjIq2XxsF16", .define = "-DQTYPE_IQ2_XXS", .define2 = "-DMOE_MM_PROJ", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq2_xs_f16.h", .symbol = "kSpvMoeMmProjIq2XsF16", .define = "-DQTYPE_IQ2_XS", .define2 = "-DMOE_MM_PROJ", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq2_s_f16.h", .symbol = "kSpvMoeMmProjIq2SF16", .define = "-DQTYPE_IQ2_S", .define2 = "-DMOE_MM_PROJ", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq1_s_f16.h", .symbol = "kSpvMoeMmProjIq1SF16", .define = "-DQTYPE_IQ1_S", .define2 = "-DMOE_MM_PROJ", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq1_m_f16.h", .symbol = "kSpvMoeMmProjIq1MF16", .define = "-DQTYPE_IQ1_M", .define2 = "-DMOE_MM_PROJ", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq3_xxs_f16.h", .symbol = "kSpvMoeMmProjIq3XxsF16", .define = "-DQTYPE_IQ3_XXS", .define2 = "-DMOE_MM_PROJ", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq3_s_f16.h", .symbol = "kSpvMoeMmProjIq3SF16", .define = "-DQTYPE_IQ3_S", .define2 = "-DMOE_MM_PROJ", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq4_nl_f16.h", .symbol = "kSpvMoeMmProjIq4NlF16", .define = "-DQTYPE_IQ4_NL", .define2 = "-DMOE_MM_PROJ", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_iq4_xs_f16.h", .symbol = "kSpvMoeMmProjIq4XsF16", .define = "-DQTYPE_IQ4_XS", .define2 = "-DMOE_MM_PROJ", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_q4_k_f16.h", .symbol = "kSpvMoeMmProjQ4KF16", .define = "-DQTYPE_Q4_K", .define2 = "-DMOE_MM_PROJ", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_q5_k_f16.h", .symbol = "kSpvMoeMmProjQ5KF16", .define = "-DQTYPE_Q5_K", .define2 = "-DMOE_MM_PROJ", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_q6_k_f16.h", .symbol = "kSpvMoeMmProjQ6KF16", .define = "-DQTYPE_Q6_K", .define2 = "-DMOE_MM_PROJ", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_q8_0_f16.h", .symbol = "kSpvMoeMmProjQ8_0F16", .define = "-DQTYPE_Q8_0", .define2 = "-DMOE_MM_PROJ", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_proj_mxfp4_f16.h", .symbol = "kSpvMoeMmProjMxfp4F16", .define = "-DQTYPE_MXFP4", .define2 = "-DMOE_MM_PROJ", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq2_xxs_f16.h", .symbol = "kSpvMoeMmSdownIq2XxsF16", .define = "-DQTYPE_IQ2_XXS", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq2_xs_f16.h", .symbol = "kSpvMoeMmSdownIq2XsF16", .define = "-DQTYPE_IQ2_XS", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq2_s_f16.h", .symbol = "kSpvMoeMmSdownIq2SF16", .define = "-DQTYPE_IQ2_S", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq1_s_f16.h", .symbol = "kSpvMoeMmSdownIq1SF16", .define = "-DQTYPE_IQ1_S", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq1_m_f16.h", .symbol = "kSpvMoeMmSdownIq1MF16", .define = "-DQTYPE_IQ1_M", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq3_xxs_f16.h", .symbol = "kSpvMoeMmSdownIq3XxsF16", .define = "-DQTYPE_IQ3_XXS", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq3_s_f16.h", .symbol = "kSpvMoeMmSdownIq3SF16", .define = "-DQTYPE_IQ3_S", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq4_nl_f16.h", .symbol = "kSpvMoeMmSdownIq4NlF16", .define = "-DQTYPE_IQ4_NL", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_iq4_xs_f16.h", .symbol = "kSpvMoeMmSdownIq4XsF16", .define = "-DQTYPE_IQ4_XS", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_q4_k_f16.h", .symbol = "kSpvMoeMmSdownQ4KF16", .define = "-DQTYPE_Q4_K", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_q5_k_f16.h", .symbol = "kSpvMoeMmSdownQ5KF16", .define = "-DQTYPE_Q5_K", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_q6_k_f16.h", .symbol = "kSpvMoeMmSdownQ6KF16", .define = "-DQTYPE_Q6_K", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_q8_0_f16.h", .symbol = "kSpvMoeMmSdownQ8_0F16", .define = "-DQTYPE_Q8_0", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
    .{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_sdown_mxfp4_f16.h", .symbol = "kSpvMoeMmSdownMxfp4F16", .define = "-DQTYPE_MXFP4", .define2 = "-DMOE_MM_DOWN", .define3 = "-DMOE_MM_F16" },
};

fn addWasmModule(
    b: *std.Build,
    name: []const u8,
    sources: []const []const u8,
    flags: []const []const u8,
    relaxed: bool,
) *std.Build.Step.Compile {
    var features = std.Target.wasm.featureSet(&.{.simd128});
    if (relaxed) features.addFeature(@intFromEnum(std.Target.wasm.Feature.relaxed_simd));
    const target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
        .cpu_features_add = features,
    });
    const mod = b.createModule(.{
        .target = target,
        .optimize = .ReleaseFast,
    });
    mod.addIncludePath(b.path("core"));
    mod.addCSourceFiles(.{ .files = sources, .flags = flags });

    const exe = b.addExecutable(.{
        .name = name,
        .root_module = mod,
    });
    exe.entry = .disabled;
    exe.rdynamic = true;
    exe.max_memory = wasm_max_memory;
    return exe;
}

fn installFlat(b: *std.Build, step: *std.Build.Step, artifact: *std.Build.Step.Compile, dest_name: []const u8) void {
    const inst = b.addInstallFileWithDir(artifact.getEmittedBin(), .prefix, dest_name);
    step.dependOn(&inst.step);
}

fn addShaderIncludes(b: *std.Build, run: *std.Build.Step.Run, file: []const u8) void {
    const uses_quant_decode = std.mem.endsWith(u8, file, "/linear_iq.comp") or
        std.mem.endsWith(u8, file, "/moe_mm.comp") or
        std.mem.endsWith(u8, file, "/moe_iq.comp") or
        std.mem.endsWith(u8, file, "/embed_iq.comp") or
        std.mem.endsWith(u8, file, "/moe_dec.comp");
    const uses_kv_turbo = std.mem.endsWith(u8, file, "/rel_attention.comp") or
        std.mem.endsWith(u8, file, "/attention_f16.comp") or
        std.mem.endsWith(u8, file, "/rel_attention_fa.comp") or
        std.mem.endsWith(u8, file, "/rel_attention_dec.comp") or
        std.mem.endsWith(u8, file, "/attention_dec_f16.comp") or
        std.mem.endsWith(u8, file, "/turbo_unrotate.comp") or
        std.mem.endsWith(u8, file, "/attention_fa_f16.comp") or
        std.mem.endsWith(u8, file, "/clip_qkv.comp") or
        std.mem.endsWith(u8, file, "/head_norm_rope_kv.comp");
    if (uses_quant_decode) {
        run.addFileInput(b.path("native/vulkan/shaders/quant_decode.glsl"));
    }
    if (uses_kv_turbo) {
        run.addFileInput(b.path("native/vulkan/shaders/kv_turbo.glsl"));
    }
}

fn buildShaderHeaders(b: *std.Build, glslang: []const u8) *std.Build.Step.WriteFile {
    const wf = b.addWriteFiles();
    var umbrella = std.ArrayList(u8).empty;
    umbrella.appendSlice(b.allocator, "#pragma once\n#include <cstdint>\nnamespace odana::vulkan {\n") catch @panic("OOM");
    for (vk_shaders) |s| {
        const run = b.addSystemCommand(&.{
            glslang,
            "-s",
            "-V",
            "--target-env",
            "vulkan1.1",
            "--vn",
            s.symbol,
        });
        if (s.define) |d| run.addArg(d);
        if (s.define2) |d| run.addArg(d);
        if (s.define3) |d| run.addArg(d);
        // Track every shared GLSL include so edits always rebuild affected SPIR-V.
        addShaderIncludes(b, run, s.file);
        run.addArg("-o");
        const out_h = run.addOutputFileArg(s.header);
        run.addFileArg(b.path(s.file));
        _ = wf.addCopyFile(out_h, s.header);
        umbrella.appendSlice(b.allocator, "#include \"") catch @panic("OOM");
        umbrella.appendSlice(b.allocator, s.header) catch @panic("OOM");
        umbrella.appendSlice(b.allocator, "\"\n") catch @panic("OOM");
    }
    umbrella.appendSlice(b.allocator, "}  // namespace odana::vulkan\n") catch @panic("OOM");
    _ = wf.add("vk_shaders.h", umbrella.items);
    return wf;
}

// Vulkan backend translation units, shared by every Vulkan target
// (ARCHITECTURE 5.3, 5.3.11).
const vk_backend_sources: []const []const u8 = &.{
    "native/vulkan/vk_backend.cpp",
    "native/vulkan/vk_pipelines.cpp",
    "native/vulkan/vk_ops.cpp",
    "native/vulkan/vk_qwen4.cpp",
    "native/vulkan/vk_vision_ops.cpp",
    "native/vulkan/vk_roofline.cpp",
};

const vk_pure_sources: []const []const u8 = &.{
    "native/vulkan/vk_device_profile.cpp",
    "native/vulkan/vk_perfdb.cpp",
    "native/vulkan/vk_select.cpp",
};

pub fn build(b: *std.Build) void {
    // CPU architecture of the Linux builds (the C++ has no ISA intrinsics, so
    // any Zig target works; aarch64 is the Raspberry Pi 5, ARCHITECTURE 1.4).
    const linux_arch = b.option(
        std.Target.Cpu.Arch,
        "linux-arch",
        "CPU architecture of the Linux native/vulkan builds (default x86_64)",
    ) orelse .x86_64;
    const linux_target = b.resolveTargetQuery(if (linux_arch == .aarch64) .{
        .cpu_arch = linux_arch,
        .os_tag = .linux,
        .abi = .gnu,
        .cpu_model = .{ .explicit = &std.Target.aarch64.cpu.cortex_a76 },
    } else .{
        .cpu_arch = linux_arch,
        .os_tag = .linux,
        .abi = .gnu,
    });
    const win_target = b.resolveTargetQuery(.{
        .cpu_arch = .x86_64,
        .os_tag = .windows,
        .abi = .gnu,
    });

    const glslang_opt = b.option(
        []const u8,
        "glslang",
        "Path to glslangValidator for SPIR-V shaders",
    ) orelse "glslangValidator";

    const vk_inc_opt = b.option(
        []const u8,
        "vk-inc",
        "Directory containing vulkan/ and vk_video/ headers",
    );

    const prune_cache = b.option(
        bool,
        "prune-cache",
        "Auto-prune stale .zig-cache entries during build (default true)",
    ) orelse true;

    const prune_cmd = b.addSystemCommand(&.{"python3"});
    prune_cmd.addFileArg(b.path("tools/prune_zig_cache.py"));
    prune_cmd.addArgs(&.{ "--cache-dir", ".zig-cache" });
    prune_cmd.has_side_effects = true;

    const prune_force_cmd = b.addSystemCommand(&.{"python3"});
    prune_force_cmd.addFileArg(b.path("tools/prune_zig_cache.py"));
    prune_force_cmd.addArgs(&.{ "--cache-dir", ".zig-cache", "--force" });
    prune_force_cmd.has_side_effects = true;
    const prune_step = b.step("prune-cache", "Prune stale .zig-cache entries immediately");
    prune_step.dependOn(&prune_force_cmd.step);

    // ---- kernels -----------------------------------------------------------
    const kernels_step = b.step("kernels", "Build Q4 WASM SIMD128 and relaxed-SIMD kernels");
    const q4_simd = addWasmModule(b, "q4_simd", &.{"kernels/q4.cpp"}, wasm_cpp_flags, false);
    const q4_relaxed = addWasmModule(b, "q4_relaxed", &.{"kernels/q4.cpp"}, wasm_relaxed_cpp_flags, true);
    installFlat(b, kernels_step, q4_simd, "q4_simd.wasm");
    installFlat(b, kernels_step, q4_relaxed, "q4_relaxed.wasm");

    // ---- core --------------------------------------------------------------
    const core_step = b.step("core", "Build core/ for WASM and Linux shared library");
    const core_wasm = addWasmModule(b, "odana_core", core_sources, wasm_cpp_flags, false);
    installFlat(b, core_step, core_wasm, "odana_core.wasm");

    const core_so_mod = b.createModule(.{
        .target = linux_target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .link_libcpp = true,
    });
    core_so_mod.addIncludePath(b.path("core"));
    core_so_mod.addCSourceFiles(.{ .files = core_sources, .flags = native_shared_flags });
    const core_so = b.addLibrary(.{
        .name = "odana_core",
        .linkage = .dynamic,
        .root_module = core_so_mod,
    });
    installFlat(b, core_step, core_so, "libodana_core.so");

    const arm64_kernels_lib = buildArm64KernelLib(b, linux_arch);
    const x86_kernels_lib = buildX86KernelLib(b, linux_arch, .linux);
    const x86_win_kernels_lib = buildX86KernelLib(b, .x86_64, .windows);

    // ---- native (CPU) ------------------------------------------------------
    const native_step = b.step("native", "Build native CPU engine (libodana.so + odana)");
    const native_lib_mod = b.createModule(.{
        .target = linux_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
    });
    native_lib_mod.addIncludePath(b.path("core"));
    native_lib_mod.addIncludePath(b.path("native"));
    native_lib_mod.addCSourceFiles(.{ .files = core_sources, .flags = native_shared_flags });
    native_lib_mod.addCSourceFiles(.{ .files = engine_sources, .flags = native_shared_flags });
    if (arm64_kernels_lib) |klib| native_lib_mod.linkLibrary(klib);
    if (x86_kernels_lib) |klib| native_lib_mod.linkLibrary(klib);
    const native_so = b.addLibrary(.{
        .name = "odana",
        .linkage = .dynamic,
        .root_module = native_lib_mod,
    });
    installFlat(b, native_step, native_so, "libodana.so");

    const native_cli_mod = b.createModule(.{
        .target = linux_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
    });
    native_cli_mod.addIncludePath(b.path("core"));
    native_cli_mod.addIncludePath(b.path("native"));
    native_cli_mod.addCSourceFiles(.{ .files = core_sources, .flags = native_shared_flags });
    native_cli_mod.addCSourceFiles(.{ .files = engine_sources, .flags = native_shared_flags });
    if (arm64_kernels_lib) |klib| native_cli_mod.linkLibrary(klib);
    if (x86_kernels_lib) |klib| native_cli_mod.linkLibrary(klib);
    native_cli_mod.addCSourceFiles(.{ .files = &.{"native/cli.cpp"}, .flags = native_shared_flags });
    const native_cli = b.addExecutable(.{
        .name = "odana",
        .root_module = native_cli_mod,
    });
    installFlat(b, native_step, native_cli, "odana");

    // Local OpenAI-compatible server, CPU backend (tests; ARCHITECTURE 4.7).
    const native_server_mod = b.createModule(.{
        .target = linux_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
    });
    native_server_mod.addIncludePath(b.path("core"));
    native_server_mod.addIncludePath(b.path("native"));
    native_server_mod.addCSourceFiles(.{ .files = core_sources, .flags = native_shared_flags });
    native_server_mod.addCSourceFiles(.{ .files = engine_sources, .flags = native_shared_flags });
    if (arm64_kernels_lib) |klib| native_server_mod.linkLibrary(klib);
    if (x86_kernels_lib) |klib| native_server_mod.linkLibrary(klib);
    native_server_mod.addCSourceFiles(.{ .files = server_sources, .flags = native_shared_flags });
    const native_server = b.addExecutable(.{
        .name = "odana_server",
        .root_module = native_server_mod,
    });
    installFlat(b, native_step, native_server, "odana_server");

    // ---- web (WASM engine) -------------------------------------------------
    const web_step = b.step("web", "Build browser WASM engine (odana_engine.wasm)");
    const web_sources = b.allocator.alloc([]const u8, core_sources.len + 1) catch @panic("OOM");
    @memcpy(web_sources[0..core_sources.len], core_sources);
    web_sources[core_sources.len] = "web/wasm/engine_api.cpp";
    const web_wasm = addWasmModule(b, "odana_engine", web_sources, wasm_cpp_flags, false);
    installFlat(b, web_step, web_wasm, "odana_engine.wasm");

    // ---- vulkan (Linux) & vulkan-win (Windows cross-compile) ---------------
    const vulkan_step = b.step("vulkan", "Build Linux Vulkan Compute engine (libodana_vk.so + odana_vk)");
    const vulkan_win_step = b.step("vulkan-win", "Cross-compile Windows Vulkan Compute CLI (odana_vk.exe)");

    const shader_wf = buildShaderHeaders(b, glslang_opt);
    const shader_dir = shader_wf.getDirectory();

    const vk_lib_mod = b.createModule(.{
        .target = linux_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
    });
    vk_lib_mod.addIncludePath(b.path("core"));
    vk_lib_mod.addIncludePath(b.path("native"));
    vk_lib_mod.addIncludePath(shader_dir);
    if (vk_inc_opt) |inc| vk_lib_mod.addIncludePath(.{ .cwd_relative = inc });
    vk_lib_mod.addCSourceFiles(.{ .files = core_sources, .flags = native_vk_flags });
    vk_lib_mod.addCSourceFiles(.{ .files = engine_sources, .flags = native_vk_flags });
    if (arm64_kernels_lib) |klib| vk_lib_mod.linkLibrary(klib);
    if (x86_kernels_lib) |klib| vk_lib_mod.linkLibrary(klib);
    vk_lib_mod.addCSourceFiles(.{ .files = vk_backend_sources, .flags = native_vk_flags });
    vk_lib_mod.linkSystemLibrary("dl", .{});
    const vk_so = b.addLibrary(.{
        .name = "odana_vk",
        .linkage = .dynamic,
        .root_module = vk_lib_mod,
    });
    installFlat(b, vulkan_step, vk_so, "libodana_vk.so");

    const vk_cli_mod = b.createModule(.{
        .target = linux_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
    });
    vk_cli_mod.addIncludePath(b.path("core"));
    vk_cli_mod.addIncludePath(b.path("native"));
    vk_cli_mod.addIncludePath(shader_dir);
    if (vk_inc_opt) |inc| vk_cli_mod.addIncludePath(.{ .cwd_relative = inc });
    vk_cli_mod.addCSourceFiles(.{ .files = core_sources, .flags = native_vk_flags });
    vk_cli_mod.addCSourceFiles(.{ .files = engine_sources, .flags = native_vk_flags });
    if (arm64_kernels_lib) |klib| vk_cli_mod.linkLibrary(klib);
    if (x86_kernels_lib) |klib| vk_cli_mod.linkLibrary(klib);
    vk_cli_mod.addCSourceFiles(.{ .files = vk_backend_sources, .flags = native_vk_flags });
    vk_cli_mod.addCSourceFiles(.{ .files = &.{"native/cli.cpp"}, .flags = native_vk_flags });
    vk_cli_mod.linkSystemLibrary("dl", .{});
    const vk_cli = b.addExecutable(.{
        .name = "odana_vk",
        .root_module = vk_cli_mod,
    });
    installFlat(b, vulkan_step, vk_cli, "odana_vk");

    // One-kernel check tool for tests (ARCHITECTURE 5.3.8), Linux + Windows.
    const vk_check_mod = b.createModule(.{
        .target = linux_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
    });
    vk_check_mod.addIncludePath(b.path("core"));
    vk_check_mod.addIncludePath(b.path("native"));
    vk_check_mod.addIncludePath(shader_dir);
    if (vk_inc_opt) |inc| vk_check_mod.addIncludePath(.{ .cwd_relative = inc });
    vk_check_mod.addCSourceFiles(.{ .files = core_sources, .flags = native_vk_flags });
    vk_check_mod.addCSourceFiles(.{ .files = vk_pure_sources, .flags = native_vk_flags });
    vk_check_mod.addCSourceFiles(.{ .files = vk_backend_sources, .flags = native_vk_flags });
    vk_check_mod.addCSourceFiles(.{ .files = &.{"native/kernel_check.cpp"}, .flags = native_vk_flags });
    vk_check_mod.linkSystemLibrary("dl", .{});
    const vk_check = b.addExecutable(.{
        .name = "odana_kernel_check",
        .root_module = vk_check_mod,
    });
    installFlat(b, vulkan_step, vk_check, "odana_kernel_check");

    // Whole-model logits for tests (ARCHITECTURE 5.3.8 step 4).
    const vk_eval_mod = b.createModule(.{
        .target = linux_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
    });
    vk_eval_mod.addIncludePath(b.path("core"));
    vk_eval_mod.addIncludePath(b.path("native"));
    vk_eval_mod.addIncludePath(shader_dir);
    if (vk_inc_opt) |inc| vk_eval_mod.addIncludePath(.{ .cwd_relative = inc });
    vk_eval_mod.addCSourceFiles(.{ .files = core_sources, .flags = native_vk_flags });
    vk_eval_mod.addCSourceFiles(.{ .files = engine_sources, .flags = native_vk_flags });
    if (arm64_kernels_lib) |klib| vk_eval_mod.linkLibrary(klib);
    if (x86_kernels_lib) |klib| vk_eval_mod.linkLibrary(klib);
    vk_eval_mod.addCSourceFiles(.{ .files = vk_backend_sources, .flags = native_vk_flags });
    vk_eval_mod.addCSourceFiles(.{ .files = &.{"native/eval.cpp"}, .flags = native_vk_flags });
    vk_eval_mod.linkSystemLibrary("dl", .{});
    const vk_eval = b.addExecutable(.{
        .name = "odana_eval",
        .root_module = vk_eval_mod,
    });
    installFlat(b, vulkan_step, vk_eval, "odana_eval");

    const win_cli_mod = b.createModule(.{
        .target = win_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
    });
    win_cli_mod.addIncludePath(b.path("core"));
    win_cli_mod.addIncludePath(b.path("native"));
    win_cli_mod.addIncludePath(shader_dir);
    if (vk_inc_opt) |inc| win_cli_mod.addIncludePath(.{ .cwd_relative = inc });
    win_cli_mod.addCSourceFiles(.{ .files = core_sources, .flags = win_vk_flags });
    win_cli_mod.addCSourceFiles(.{ .files = engine_sources, .flags = win_vk_flags });
    if (x86_win_kernels_lib) |klib| win_cli_mod.linkLibrary(klib);
    win_cli_mod.addCSourceFiles(.{ .files = vk_backend_sources, .flags = win_vk_flags });
    win_cli_mod.addCSourceFiles(.{ .files = &.{"native/cli.cpp"}, .flags = win_vk_flags });
    const win_cli = b.addExecutable(.{
        .name = "odana_vk",
        .root_module = win_cli_mod,
    });
    // UTF-8 argv and paths on Windows (native/windows/odana.manifest).
    win_cli.win32_manifest = b.path("native/windows/odana.manifest");
    installFlat(b, vulkan_win_step, win_cli, "odana_vk.exe");

    const win_check_mod = b.createModule(.{
        .target = win_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
    });
    win_check_mod.addIncludePath(b.path("core"));
    win_check_mod.addIncludePath(b.path("native"));
    win_check_mod.addIncludePath(shader_dir);
    if (vk_inc_opt) |inc| win_check_mod.addIncludePath(.{ .cwd_relative = inc });
    win_check_mod.addCSourceFiles(.{ .files = core_sources, .flags = win_vk_flags });
    win_check_mod.addCSourceFiles(.{ .files = vk_pure_sources, .flags = win_vk_flags });
    win_check_mod.addCSourceFiles(.{ .files = vk_backend_sources, .flags = win_vk_flags });
    win_check_mod.addCSourceFiles(.{ .files = &.{"native/kernel_check.cpp"}, .flags = win_vk_flags });
    const win_check = b.addExecutable(.{
        .name = "odana_kernel_check",
        .root_module = win_check_mod,
    });
    win_check.win32_manifest = b.path("native/windows/odana.manifest");
    installFlat(b, vulkan_win_step, win_check, "odana_kernel_check.exe");

    const win_eval_mod = b.createModule(.{
        .target = win_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
    });
    win_eval_mod.addIncludePath(b.path("core"));
    win_eval_mod.addIncludePath(b.path("native"));
    win_eval_mod.addIncludePath(shader_dir);
    if (vk_inc_opt) |inc| win_eval_mod.addIncludePath(.{ .cwd_relative = inc });
    win_eval_mod.addCSourceFiles(.{ .files = core_sources, .flags = win_vk_flags });
    win_eval_mod.addCSourceFiles(.{ .files = engine_sources, .flags = win_vk_flags });
    if (x86_win_kernels_lib) |klib| win_eval_mod.linkLibrary(klib);
    win_eval_mod.addCSourceFiles(.{ .files = vk_backend_sources, .flags = win_vk_flags });
    win_eval_mod.addCSourceFiles(.{ .files = &.{"native/eval.cpp"}, .flags = win_vk_flags });
    const win_eval = b.addExecutable(.{
        .name = "odana_eval",
        .root_module = win_eval_mod,
    });
    win_eval.win32_manifest = b.path("native/windows/odana.manifest");
    installFlat(b, vulkan_win_step, win_eval, "odana_eval.exe");

    const win_server_mod = b.createModule(.{
        .target = win_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
    });
    win_server_mod.addIncludePath(b.path("core"));
    win_server_mod.addIncludePath(b.path("native"));
    win_server_mod.addIncludePath(shader_dir);
    if (vk_inc_opt) |inc| win_server_mod.addIncludePath(.{ .cwd_relative = inc });
    win_server_mod.addCSourceFiles(.{ .files = core_sources, .flags = win_vk_flags });
    win_server_mod.addCSourceFiles(.{ .files = engine_sources, .flags = win_vk_flags });
    if (x86_win_kernels_lib) |klib| win_server_mod.linkLibrary(klib);
    win_server_mod.addCSourceFiles(.{ .files = server_sources, .flags = win_vk_flags });
    win_server_mod.addCSourceFiles(.{ .files = vk_backend_sources, .flags = win_vk_flags });
    win_server_mod.linkSystemLibrary("ws2_32", .{});
    const win_server = b.addExecutable(.{
        .name = "odana_server",
        .root_module = win_server_mod,
    });
    win_server.win32_manifest = b.path("native/windows/odana.manifest");
    installFlat(b, vulkan_win_step, win_server, "odana_server.exe");

    // Automatic cache pruning is kept explicit via `zig build prune-cache` so
    // it never races against parallel compile steps.
    _ = prune_cache;

    // Default `zig build`: kernels + core + native + web
    const all = b.getInstallStep();
    all.dependOn(kernels_step);
    all.dependOn(core_step);
    all.dependOn(native_step);
    all.dependOn(web_step);
}
