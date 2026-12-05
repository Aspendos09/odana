/*
 * Od Ana browser engine: runs the qwen3 graph (WASM, core/models) with every
 * tensor and operation on the GPU through WebGL2 (docs/ARCHITECTURE.md 4.4,
 * 4.5). One forward pass reads back a single value: the next token id.
 *
 * OdanaEngine.load({wasm, source, maxContext, maxBatch, onProgress}) -> engine
 *   wasm    Uint8Array of dist/odana_engine.wasm
 *   source  {size, read(start, end) -> Promise<Uint8Array>} over a GGUF file
 *           (a File through file.slice, or bytes in tests)
 *   maxBatch    prompt tokens per GPU pass (default 64)
 *   targetFragments  fragments a matrix product aims for (split-K; default
 *           16384; tests force splitting with a huge value)
 *   onProgress  optional; called with {stage: 'weights', done, total, tensor}
 *           after each tensor is read and uploaded (done/total in bytes of
 *           tensor data, tensor = its GGUF name), so a page can show progress
 * engine.forward(tokens, firstPosition) -> greedy next token after them
 * engine.step(token, position) -> greedy next token
 * engine.logits() -> Float32Array (vocab) of the last token (reads the GPU)
 * engine.tokenText(id) -> the token's text (GPT-2 byte-level vocabulary)
 * engine.backendName, engine.renderer
 *
 * GPU layout: every tensor (activations, KV cache, RoPE table, norm weights)
 * is an R32F texture 4096 texels wide, element i at (i & 4095, i >> 12).
 * Quantized weights (section 5.2): Q4_K -> quants texture (RGBA32UI, 16 bytes
 * per texel) + scales (RG32F, (d*sc, dmin*m) per 32 values); Q6_K -> ql and qh
 * textures + scales (R32F, d*sc per 16 values). Each operation draws one
 * fragment per output element. An operation that reads its own output
 * (residual add, in-place RoPE) renders into a spare texture and swaps it in.
 * A matrix product first packs its input (RMS-normalized if asked) into an
 * RGBA32F texture, once per distinct input (q, k and v share it); its dot
 * products then read 16 quant bytes and 4 input values per fetch.
 *
 * Leaves to others: the graph (WASM), tokenization (not in the browser yet).
 *
 * Extending: a new weight type is a repack function plus a dot-product
 * generator in DOT_GENERATORS; a new operation is a shader plus a method.
 */
(function(root) {
'use strict';

const GGML_F32 = 0;
const GGML_Q4_K = 12;
const GGML_Q6_K = 14;
const SUPER = 256;         // values per K-quant super-block
const Q4K_BYTES = 144;     // half d, half dmin, 12 scale bytes, 128 quants
const Q6K_BYTES = 210;     // 128 ql, 64 qh, 16 int8 scales, half d
const TEXTURE_SHIFT = 12;  // every texture is 2^12 = 4096 texels wide
const TEXTURE_WIDTH = 1 << TEXTURE_SHIFT;
const HEADER_FIRST_READ = 1 << 20;  // bytes; grown to what the parser needs
const STATUS_OK = 0;
const STATUS_NEED_MORE = 1;
const NAME_BUFFER = 64;
const NO_NORM = -1;           // norm weight index meaning "no input norm"
const ARGMAX_CHUNK = 256;     // values per first-pass argmax fragment
const DEFAULT_MAX_BATCH = 64; // prompt tokens per pass
// Fragments a matrix product aims for: rows are split into segments (split-K)
// until n * rows * segments reaches this, so short products fill the GPU.
const DEFAULT_TARGET_FRAGMENTS = 8192;
const NORM_PARTS = 16;  // partial sums of squares per row for the input norm
const NEGATIVE_HUGE = -3.4e38;  // masked attention score (below any real one)

/** IEEE fp16 bits to a number. */
function halfToFloat(h) {
  const sign = h & 0x8000 ? -1 : 1;
  const exponent = (h >> 10) & 0x1f;
  const mantissa = h & 0x3ff;
  if (exponent === 0) return sign * mantissa * 2 ** -24;
  if (exponent === 31) return mantissa ? NaN : sign * Infinity;
  return sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
}

/**
 * Scale and min of sub-block j from Q4_K's 12 packed bytes (get_scale_min_k4).
 */
function scaleMinK4(j, q) {
  if (j < 4) return [q[j] & 63, q[j + 4] & 63];
  return [
    (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
    (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
  ];
}

const VERTEX_SHADER = `#version 300 es
void main() {
  vec2 corner = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}`;

// Shared by every operation. u_begin/u_count: the output elements this pass
// writes; others are copied from u_old (swap mode) or left alone (discard).
const SHADER_COMMON = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
precision highp sampler2D;
uniform int u_begin;
uniform int u_count;
uniform int u_swap;
uniform sampler2D u_old;
out vec4 out_value;
const int kShift = ${TEXTURE_SHIFT};
const int kMask = ${TEXTURE_WIDTH - 1};
ivec2 Texel(int i) { return ivec2(i & kMask, i >> kShift); }
float At(sampler2D t, int i) { return texelFetch(t, Texel(i), 0).r; }
vec4 V4(sampler2D t, int i) { return texelFetch(t, Texel(i), 0); }
uint ByteAt(highp usampler2D tex, int i) {
  uvec4 v = texelFetch(tex, Texel(i >> 4), 0);
  return (v[(i >> 2) & 3] >> uint((i & 3) * 8)) & 255u;
}
int Element() { return int(gl_FragCoord.y) * ${TEXTURE_WIDTH} + int(gl_FragCoord.x); }
// The output element's index relative to u_begin, or -1 when this fragment
// only keeps the old value (it has then already written or discarded).
int Relative() {
  int e = Element();
  int r = e - u_begin;
  if (r >= 0 && r < u_count) return r;
  if (u_swap == 1) out_value = V4(u_old, e);
  return -1;
}
float Silu(float g) { return g / (1.0 + exp(-g)); }
vec4 Silu4(vec4 g) { return g / (1.0 + exp(-g)); }
`;

// Input of a matrix product: token row t of an RGBA32F tensor (either the
// activation itself when no norm is needed, or the RMS-normalized copy from
// NORM_PACK_SHADER), u_x_texels RGBA32F texels per row starting at u_x_first.
const INPUT_ROW = `
uniform sampler2D u_xp;
uniform int u_x_texels;
uniform int u_x_first;
int g_xrow;
void BeginRow(int t) { g_xrow = (u_x_first + t) * u_x_texels; }
vec4 X4(int k) { return texelFetch(u_xp, Texel(g_xrow + k), 0); }
float Sum4(vec4 v) { return v.x + v.y + v.z + v.w; }
`;

// Partial sums of squares over RGBA32F activations: NORM_PARTS per row.
const NORM_PARTS_SHADER = SHADER_COMMON + `
uniform sampler2D u_x;
uniform int u_x_first;
uniform int u_x_texels;
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  int t = r / ${NORM_PARTS};
  int chunk = u_x_texels / ${NORM_PARTS};
  int base = (u_x_first + t) * u_x_texels + (r - t * ${NORM_PARTS}) * chunk;
  float sum = 0.0;
  for (int i = 0; i < chunk; ++i) { vec4 a = V4(u_x, base + i); sum += dot(a, a); }
  out_value = vec4(sum, 0.0, 0.0, 0.0);
}`;

// Two-stage RMSNorm over RGBA32F activations: sums the NORM_PARTS partials
// and scales each RGBA32F texel by inv * weight.
const NORM_PACK_SHADER = SHADER_COMMON + `
uniform sampler2D u_x;
uniform int u_x_first;
uniform int u_x_texels;
uniform sampler2D u_g;
uniform sampler2D u_parts;
uniform float u_eps;
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  int t = r / u_x_texels;
  int k = r - t * u_x_texels;
  int base = (u_x_first + t) * u_x_texels;
  float sum = 0.0;
  for (int i = 0; i < ${NORM_PARTS}; ++i) sum += At(u_parts, t * ${NORM_PARTS} + i);
  float inv = 1.0 / sqrt(sum / float(u_x_texels * 4) + u_eps);
  out_value = V4(u_x, base + k) * inv * V4(u_g, k);
}`;

/** The 4 bytes of a uint as a uvec4 (little-endian order). */
const BYTES_OF = `
uvec4 Bytes4(uint w) { return uvec4(w, w >> 8, w >> 16, w >> 24) & 255u; }
`;

// Dot product of weight row `row` with the packed input, per ggml type; p
// prefixes the weight's samplers and its super-blocks-per-row uniform. Each
// 16-byte quant texel is fetched once and its 4 words are used with vec4
// dot products against 4 input values at a time.
const DOT_GENERATORS = {
  // Q4_K: values 64c + l use low nibbles of quant bytes 32c + l with scale
  // pair 2c; values 64c + 32 + l use the high nibbles with pair 2c + 1.
  // sum((d q - m) x) = d dot(q, x) - m sum(x).
  [GGML_Q4_K]: (p) => `
uniform usampler2D ${p}q;
uniform sampler2D ${p}s;
uniform int ${p}sb;
uniform int ${p}rows4;
// Texel j of row (g * 4 + l) in the group-lane coalesced layout: adjacent
// fragments (adjacent g) read adjacent texels in both 1-row and 4-row paths.
ivec2 ${p}At(int j, int g, int l) { return Texel((j * 4 + l) * ${p}rows4 + g); }
float Dot${p}(int g, int l, int s0, int s1) {
  float acc = 0.0;
  for (int s = s0; s < s1; ++s) {
    for (int c = 0; c < 4; ++c) {
      vec2 lo = texelFetch(${p}s, ${p}At(s * 8 + 2 * c, g, l), 0).rg;
      vec2 hi = texelFetch(${p}s, ${p}At(s * 8 + 2 * c + 1, g, l), 0).rg;
      int xb = (s * 256 + 64 * c) >> 2;      // first input texel
      float dlo = 0.0;
      float dhi = 0.0;
      vec4 slo = vec4(0.0);
      vec4 shi = vec4(0.0);
      for (int h = 0; h < 2; ++h) {
        uvec4 q = texelFetch(${p}q, ${p}At(s * 8 + 2 * c + h, g, l), 0);
        for (int w = 0; w < 4; ++w) {
          uvec4 b = Bytes4(q[w]);
          vec4 xl = X4(xb + 4 * h + w);
          vec4 xh = X4(xb + 8 + 4 * h + w);
          dlo += dot(vec4(b & 15u), xl);
          dhi += dot(vec4(b >> 4), xh);
          slo += xl;
          shi += xh;
        }
      }
      acc += lo.x * dlo - lo.y * Sum4(slo) + hi.x * dhi - hi.y * Sum4(shi);
    }
  }
  return acc;
}`,
  // Q6_K: dequantize_row_q6_K's four quarter-blocks per 128 values. Each
  // 16-byte ql/qh texel and its 4 scales are fetched once per 16-value half
  // and reused across its 4 uint words.
  [GGML_Q6_K]: (p) => `
uniform usampler2D ${p}ql;
uniform usampler2D ${p}qh;
uniform sampler2D ${p}s;
uniform int ${p}sb;
uniform int ${p}rows4;
ivec2 ${p}At(int j, int g, int l) { return Texel((j * 4 + l) * ${p}rows4 + g); }
float Dot${p}(int g, int l, int s0, int s1) {
  float acc = 0.0;
  for (int s = s0; s < s1; ++s) {
    for (int n = 0; n < 2; ++n) {
      int xb = (s * 256 + 128 * n) >> 2;
      int at = s * 8 + 4 * n;   // ql texels in the row: a at, b at + 2
      int ht = s * 4 + 2 * n;   // qh texels in the row
      int is0 = s * 16 + 8 * n; // scale index in the row
      for (int hi = 0; hi < 2; ++hi) {
        uvec4 qlA = texelFetch(${p}ql, ${p}At(at + hi, g, l), 0);
        uvec4 qlB = texelFetch(${p}ql, ${p}At(at + 2 + hi, g, l), 0);
        uvec4 qhV = texelFetch(${p}qh, ${p}At(ht + hi, g, l), 0);
        float s0v = texelFetch(${p}s, ${p}At(is0 + hi, g, l), 0).r;
        float s2v = texelFetch(${p}s, ${p}At(is0 + 2 + hi, g, l), 0).r;
        float s4v = texelFetch(${p}s, ${p}At(is0 + 4 + hi, g, l), 0).r;
        float s6v = texelFetch(${p}s, ${p}At(is0 + 6 + hi, g, l), 0).r;
        float d1 = 0.0, d2 = 0.0, d3 = 0.0, d4 = 0.0;
        int xh = xb + hi * 4;
        for (int w = 0; w < 4; ++w) {
          uvec4 a = Bytes4(qlA[w]);
          uvec4 b = Bytes4(qlB[w]);
          uvec4 h = Bytes4(qhV[w]);
          d1 += dot(vec4((a & 15u) | ((h & 3u) << 4)) - 32.0, X4(xh + w));
          d2 += dot(vec4((b & 15u) | (((h >> 2) & 3u) << 4)) - 32.0, X4(xh + 8 + w));
          d3 += dot(vec4((a >> 4) | (((h >> 4) & 3u) << 4)) - 32.0, X4(xh + 16 + w));
          d4 += dot(vec4((b >> 4) | (((h >> 6) & 3u) << 4)) - 32.0, X4(xh + 24 + w));
        }
        acc += s0v * d1 + s2v * d2 + s4v * d3 + s6v * d4;
      }
    }
  }
  return acc;
}`,
};

/** Sampler names of one weight type for prefix p, in texture order. */
const WEIGHT_SAMPLERS = {
  [GGML_Q4_K]: (p) => [`${p}q`, `${p}s`],
  [GGML_Q6_K]: (p) => [`${p}ql`, `${p}qh`, `${p}s`],
};

// Fragment r of a split-K product: (seg, t, lane, group) with group fastest so
// adjacent fragments read adjacent texels in the group-lane weight layout.
const SEGMENT = `
uniform int u_rows4;
uniform int u_splits;
int g_t, g_g, g_l, g_s0, g_s1;
void Segment(int r, int superblocks) {
  int rows_total = u_count / u_splits;  // n * rows4 * 4
  int seg = r / rows_total;
  int rem = r - seg * rows_total;
  int rows = u_rows4 * 4;
  g_t = rem / rows;
  int row = rem - g_t * rows;
  g_l = row / u_rows4;
  g_g = row - g_l * u_rows4;
  g_s0 = seg * superblocks / u_splits;
  g_s1 = (seg + 1) * superblocks / u_splits;
}
`;

/** y rows (+)= W norm(x rows) for splits > 1: one fragment per
 *  (segment, token, lane, group), writing scalar partials for REDUCE_SHADER. */
function linearShader(type) {
  return SHADER_COMMON + BYTES_OF + INPUT_ROW + DOT_GENERATORS[type]('w_') +
      SEGMENT + `
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  Segment(r, w_sb);
  BeginRow(g_t);
  out_value = vec4(Dotw_(g_g, g_l, g_s0, g_s1), 0.0, 0.0, 0.0);
}`;
}

/** Direct RGBA32F linear product (splits === 1): computes 4 lanes of group g
 *  one lane at a time (coalesced stride-1 reads, zero register spill). */
function linear4Shader(type) {
  return SHADER_COMMON + BYTES_OF + INPUT_ROW + DOT_GENERATORS[type]('w_') + `
uniform int u_rows4;
uniform int u_add;
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  int t = r / u_rows4;
  int g = r - t * u_rows4;
  BeginRow(t);
  vec4 acc = vec4(Dotw_(g, 0, 0, w_sb), Dotw_(g, 1, 0, w_sb),
                  Dotw_(g, 2, 0, w_sb), Dotw_(g, 3, 0, w_sb));
  if (u_add == 1) acc += V4(u_old, Element());
  out_value = acc;
}`;
}

// Sums u_splits lane-major scalar partials for group g into one RGBA32F texel.
const REDUCE_SHADER = SHADER_COMMON + `
uniform sampler2D u_parts;
uniform int u_rows4;
uniform int u_splits;
uniform int u_add;
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  int t = r / u_rows4;
  int g = r - t * u_rows4;
  int seg_stride = u_count * 4;
  int base = t * (u_rows4 * 4) + g;
  vec4 acc = vec4(0.0);
  for (int k = 0; k < u_splits; ++k) {
    int p = k * seg_stride + base;
    acc += vec4(At(u_parts, p), At(u_parts, p + u_rows4),
                At(u_parts, p + 2 * u_rows4), At(u_parts, p + 3 * u_rows4));
  }
  if (u_add == 1) acc += V4(u_old, Element());
  out_value = acc;
}`;

/** Direct RGBA32F gate+up (splits === 1): 4 lanes of group g, coalesced. */
function gateUp4Shader(gateType, upType) {
  return SHADER_COMMON + BYTES_OF + INPUT_ROW + DOT_GENERATORS[gateType]('g_') +
      DOT_GENERATORS[upType]('up_') + `
uniform int u_rows4;
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  int t = r / u_rows4;
  int g = r - t * u_rows4;
  BeginRow(t);
  vec4 gv = vec4(Dotg_(g, 0, 0, g_sb), Dotg_(g, 1, 0, g_sb),
                 Dotg_(g, 2, 0, g_sb), Dotg_(g, 3, 0, g_sb));
  vec4 uv = vec4(Dotup_(g, 0, 0, up_sb), Dotup_(g, 1, 0, up_sb),
                 Dotup_(g, 2, 0, up_sb), Dotup_(g, 3, 0, up_sb));
  out_value = Silu4(gv) * uv;
}`;
}

/** out = silu(Wg h) * (Wu h) for splits > 1: writes (gate, up) partials for
 *  GATE_UP_REDUCE_SHADER. When both weights are Q4_K, one fused loop shares
 *  every input fetch and sum. */
function gateUpShader(gateType, upType) {
  if (gateType === GGML_Q4_K && upType === GGML_Q4_K) {
    return SHADER_COMMON + BYTES_OF + INPUT_ROW + `
uniform usampler2D g_q;
uniform sampler2D g_s;
uniform int g_sb;
uniform int g_rows4;
uniform usampler2D up_q;
uniform sampler2D up_s;
uniform int up_sb;
uniform int up_rows4;
ivec2 g_At(int j, int g, int l) { return Texel((j * 4 + l) * g_rows4 + g); }
ivec2 up_At(int j, int g, int l) { return Texel((j * 4 + l) * up_rows4 + g); }
` + SEGMENT + `
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  Segment(r, g_sb);
  BeginRow(g_t);
  float g = 0.0;
  float u = 0.0;
  for (int s = g_s0; s < g_s1; ++s) {
    for (int c = 0; c < 4; ++c) {
      int si = s * 8 + 2 * c;
      vec2 glo = texelFetch(g_s, g_At(si, g_g, g_l), 0).rg;
      vec2 ghi = texelFetch(g_s, g_At(si + 1, g_g, g_l), 0).rg;
      vec2 ulo = texelFetch(up_s, up_At(si, g_g, g_l), 0).rg;
      vec2 uhi = texelFetch(up_s, up_At(si + 1, g_g, g_l), 0).rg;
      int xb = (s * 256 + 64 * c) >> 2;
      float gdlo = 0.0, gdhi = 0.0, udlo = 0.0, udhi = 0.0;
      vec4 slo = vec4(0.0), shi = vec4(0.0);
      for (int h = 0; h < 2; ++h) {
        uvec4 gq = texelFetch(g_q, g_At(si + h, g_g, g_l), 0);
        uvec4 uq = texelFetch(up_q, up_At(si + h, g_g, g_l), 0);
        for (int w = 0; w < 4; ++w) {
          uvec4 gb = Bytes4(gq[w]);
          uvec4 ub = Bytes4(uq[w]);
          vec4 xl = X4(xb + 4 * h + w);
          vec4 xh = X4(xb + 8 + 4 * h + w);
          gdlo += dot(vec4(gb & 15u), xl);
          gdhi += dot(vec4(gb >> 4), xh);
          udlo += dot(vec4(ub & 15u), xl);
          udhi += dot(vec4(ub >> 4), xh);
          slo += xl;
          shi += xh;
        }
      }
      float sl = Sum4(slo);
      float sh = Sum4(shi);
      g += glo.x * gdlo - glo.y * sl + ghi.x * gdhi - ghi.y * sh;
      u += ulo.x * udlo - ulo.y * sl + uhi.x * udhi - uhi.y * sh;
    }
  }
  out_value = vec4(g, u, 0.0, 0.0);
}`;
  }
  return SHADER_COMMON + BYTES_OF + INPUT_ROW + DOT_GENERATORS[gateType]('g_') +
      DOT_GENERATORS[upType]('up_') + SEGMENT + `
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  Segment(r, g_sb);
  BeginRow(g_t);
  out_value = vec4(Dotg_(g_g, g_l, g_s0, g_s1), Dotup_(g_g, g_l, g_s0, g_s1), 0.0, 0.0);
}`;
}

// Sums lane-major (gate, up) partials for group g into one RGBA32F texel.
const GATE_UP_REDUCE_SHADER = SHADER_COMMON + `
uniform sampler2D u_parts;
uniform int u_rows4;
uniform int u_splits;
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  int t = r / u_rows4;
  int g = r - t * u_rows4;
  int seg_stride = u_count * 4;
  int base = t * (u_rows4 * 4) + g;
  vec4 gv = vec4(0.0), uv = vec4(0.0);
  for (int k = 0; k < u_splits; ++k) {
    int p = k * seg_stride + base;
    vec2 p0 = V4(u_parts, p).xy;
    vec2 p1 = V4(u_parts, p + u_rows4).xy;
    vec2 p2 = V4(u_parts, p + 2 * u_rows4).xy;
    vec2 p3 = V4(u_parts, p + 3 * u_rows4).xy;
    gv += vec4(p0.x, p1.x, p2.x, p3.x);
    uv += vec4(p0.y, p1.y, p2.y, p3.y);
  }
  out_value = Silu4(gv) * uv;
}`;

/** Fused Q+K+V split-K product: one draw computes all Q, K, V partials into
 *  a single segment/token/lane/group buffer. Branch boundaries (q_rows4,
 *  k_rows4) are multiples of 64, so wave64 threads stay uniform. */
function qkvShader(qType, kType, vType) {
  return SHADER_COMMON + BYTES_OF + INPUT_ROW +
      DOT_GENERATORS[qType]('q_') + DOT_GENERATORS[kType]('k_') +
      DOT_GENERATORS[vType]('v_') + SEGMENT + `
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  Segment(r, q_sb);
  BeginRow(g_t);
  float acc;
  if (g_g < q_rows4) {
    acc = Dotq_(g_g, g_l, g_s0, g_s1);
  } else if (g_g < q_rows4 + k_rows4) {
    acc = Dotk_(g_g - q_rows4, g_l, g_s0, g_s1);
  } else {
    acc = Dotv_(g_g - q_rows4 - k_rows4, g_l, g_s0, g_s1);
  }
  out_value = vec4(acc, 0.0, 0.0, 0.0);
}`;
}

// Helper for reading a reduced vec4 (4 lanes) from a fused QKV partial buffer.
const QKV_READ_PART = `
uniform sampler2D u_parts;
uniform int u_total_rows4;
uniform int u_g_offset;
uniform int u_seg_stride;
uniform int u_splits;
vec4 ReadPart(int t, int c) {
  int base = t * (u_total_rows4 * 4) + u_g_offset + c;
  vec4 acc = vec4(0.0);
  for (int s = 0; s < u_splits; ++s) {
    int p = s * u_seg_stride + base;
    acc += vec4(At(u_parts, p), At(u_parts, p + u_total_rows4),
                At(u_parts, p + 2 * u_total_rows4),
                At(u_parts, p + 3 * u_total_rows4));
  }
  return acc;
}
`;

// Fused Q/K split-K reduction + per-head RMSNorm + NEOX RoPE directly from
// qkv_parts (eliminates both the separate Q/K reduce passes and Q's swap).
const REDUCE_NORM_ROPE_SHADER = SHADER_COMMON + QKV_READ_PART + `
uniform sampler2D u_g;
uniform sampler2D u_table;
uniform int u_cols4;
uniform int u_head4;
uniform int u_first_position;
uniform float u_eps;
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  int t = r / u_cols4;
  int c = r - t * u_cols4;
  int head = c / u_head4;
  int i = c - head * u_head4;
  int half4 = u_head4 / 2;
  int hbase = head * u_head4;
  float sum = 0.0;
  for (int k = 0; k < u_head4; ++k) {
    vec4 v = ReadPart(t, hbase + k);
    sum += dot(v, v);
  }
  float inv = 1.0 / sqrt(sum / float(u_head4 * 4) + u_eps);
  int j = i < half4 ? i : i - half4;
  vec4 a = ReadPart(t, hbase + j) * inv * V4(u_g, j);
  vec4 b = ReadPart(t, hbase + j + half4) * inv * V4(u_g, j + half4);
  int angle = (u_first_position + t) * u_head4 + j;
  vec4 co = V4(u_table, angle);
  vec4 si = V4(u_table, angle + half4);
  out_value = i < half4 ? a * co - b * si : a * si + b * co;
}`;

// Reduces the V slice from qkv_parts straight into the V cache (RGBA32F).
const REDUCE_SLICE_SHADER = SHADER_COMMON + QKV_READ_PART + `
uniform int u_cols4;
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  int t = r / u_cols4;
  int c = r - t * u_cols4;
  out_value = ReadPart(t, c);
}`;

// Per-head RMSNorm then NEOX RoPE on RGBA32F tensors (4 dims per fragment).
// Table row p holds half_dim/4 cos vec4s, then half_dim/4 sin vec4s.
const NORM_ROPE_SHADER = SHADER_COMMON + `
uniform sampler2D u_x;
uniform sampler2D u_g;
uniform sampler2D u_table;
uniform int u_cols4;
uniform int u_head4;
uniform int u_first_position;
uniform float u_eps;
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  int t = r / u_cols4;
  int c = r - t * u_cols4;
  int head = c / u_head4;
  int i = c - head * u_head4;
  int half4 = u_head4 / 2;
  int base = t * u_cols4 + head * u_head4;
  float sum = 0.0;
  for (int k = 0; k < u_head4; ++k) { vec4 v = V4(u_x, base + k); sum += dot(v, v); }
  float inv = 1.0 / sqrt(sum / float(u_head4 * 4) + u_eps);
  int j = i < half4 ? i : i - half4;
  vec4 a = V4(u_x, base + j) * inv * V4(u_g, j);
  vec4 b = V4(u_x, base + j + half4) * inv * V4(u_g, j + half4);
  int angle = (u_first_position + t) * u_head4 + j;
  vec4 co = V4(u_table, angle);
  vec4 si = V4(u_table, angle + half4);
  out_value = i < half4 ? a * co - b * si : a * si + b * co;
}`;

// Attention pass 1: scores[t][h][j] = q_t,h . k_j,kv * scale, masked after
// the token's own position. Q and K are RGBA32F (4 dims per fetch).
const SCORES_SHADER = SHADER_COMMON + `
uniform sampler2D u_q;
uniform sampler2D u_k;
uniform int u_heads;
uniform int u_group;
uniform int u_head4;
uniform int u_kv_cols4;
uniform int u_length;
uniform int u_first_position;
uniform float u_scale;
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  int j = r % u_length;
  int h = (r / u_length) % u_heads;
  int t = r / (u_length * u_heads);
  if (j > u_first_position + t) { out_value = vec4(${NEGATIVE_HUGE}, 0.0, 0.0, 0.0); return; }
  int qbase = t * u_heads * u_head4 + h * u_head4;
  int kbase = j * u_kv_cols4 + (h / u_group) * u_head4;
  float sum = 0.0;
  for (int i = 0; i < u_head4; ++i) sum += dot(V4(u_q, qbase + i), V4(u_k, kbase + i));
  out_value = vec4(sum * u_scale, 0.0, 0.0, 0.0);
}`;

// Attention pass 2: softmax over the token's scores, then weighted sum of V.
// Computes 4 dims (one RGBA32F texel) per fragment, sharing softmax across 4 dims.
const ATTEND_SHADER = SHADER_COMMON + `
uniform sampler2D u_scores;
uniform sampler2D u_v;
uniform int u_heads;
uniform int u_group;
uniform int u_head4;
uniform int u_kv_cols4;
uniform int u_length;
uniform int u_first_position;
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  int i = r % u_head4;
  int h = (r / u_head4) % u_heads;
  int t = r / (u_head4 * u_heads);
  int last = u_first_position + t;
  int sbase = (t * u_heads + h) * u_length;
  float m = ${NEGATIVE_HUGE};
  for (int j = 0; j <= last; ++j) m = max(m, At(u_scores, sbase + j));
  float total = 0.0;
  for (int j = 0; j <= last; ++j) total += exp(At(u_scores, sbase + j) - m);
  int vbase = (h / u_group) * u_head4 + i;
  vec4 acc = vec4(0.0);
  for (int j = 0; j <= last; ++j) {
    float p = exp(At(u_scores, sbase + j) - m) / total;
    acc += p * V4(u_v, j * u_kv_cols4 + vbase);
  }
  out_value = acc;
}`;

// Argmax pass 1: index of the first largest value in each chunk of 256 floats
// (64 RGBA32F texels) of the row.
const ARGMAX_CHUNKS_SHADER = SHADER_COMMON + `
uniform sampler2D u_x;
uniform int u_base4;
uniform int u_size;
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  int begin = r * ${ARGMAX_CHUNK};
  int end = min(begin + ${ARGMAX_CHUNK}, u_size);
  int best = begin;
  float value = ${NEGATIVE_HUGE};
  for (int i = begin; i < end; i += 4) {
    vec4 v = V4(u_x, u_base4 + (i >> 2));
    if (v.x > value) { value = v.x; best = i; }
    if (i + 1 < end && v.y > value) { value = v.y; best = i + 1; }
    if (i + 2 < end && v.z > value) { value = v.z; best = i + 2; }
    if (i + 3 < end && v.w > value) { value = v.w; best = i + 3; }
  }
  out_value = vec4(float(best), 0.0, 0.0, 0.0);
}`;

// Argmax pass 2: the first largest among the chunk winners (in order).
const ARGMAX_FINAL_SHADER = SHADER_COMMON + `
uniform sampler2D u_x;
uniform sampler2D u_chunks;
uniform int u_base4;
uniform int u_chunk_count;
float At4(int idx) {
  vec4 v = V4(u_x, u_base4 + (idx >> 2));
  int lane = idx & 3;
  return lane == 0 ? v.x : (lane == 1 ? v.y : (lane == 2 ? v.z : v.w));
}
void main() {
  int r = Relative();
  if (r < 0) { if (u_swap == 0) discard; return; }
  int best = int(At(u_chunks, 0));
  float value = At4(best);
  for (int c = 1; c < u_chunk_count; ++c) {
    int i = int(At(u_chunks, c));
    float v = At4(i);
    if (v > value) { value = v; best = i; }
  }
  out_value = vec4(float(best), 0.0, 0.0, 0.0);
}`;

/** Every tensor operation of backend.h on WebGL2 (see the file comment). */
class WebGl2Backend {
  constructor(targetFragments = DEFAULT_TARGET_FRAGMENTS) {
    this.targetFragments = targetFragments;
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2', {
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
    });
    if (!gl) throw new Error('WebGL2 unavailable');
    if (!gl.getExtension('EXT_color_buffer_float')) {
      throw new Error('EXT_color_buffer_float missing');
    }
    this.gl = gl;
    const debug = gl.getExtension('WEBGL_debug_renderer_info');
    this.renderer = String(
        gl.getParameter(debug ? debug.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    this.currentProgram = null;
    this.currentFbo = null;
    this.boundTex = new Array(16).fill(null);
    this.vpX = -1;
    this.vpY = -1;
    this.vpW = -1;
    this.vpH = -1;
    this.programs = new Map();  // key -> {program, samplers, uniforms}
    this.weights = new Map();   // GGUF index -> {type, cols, rows, textures}
    this.tensors = [null];      // id -> tensor record; id 0 is "none"
    this.spares = new Map();    // height -> spare record for swaps
    this.scratch = new Map();   // name -> internal tensor (scores, argmax)
    this.dummyFloat = this.floatTexture(new Float32Array(1));
    this.dummyUint = this.byteTexture(new Uint8Array(16));
    this.pixel = new Float32Array(4);
  }

  // ---- textures ------------------------------------------------------------

  /** A 4096-wide NEAREST texture with `height` rows, optionally filled. */
  texture(internalFormat, format, type, channels, height, data) {
    const gl = this.gl;
    const texture = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    this.boundTex[0] = texture;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texStorage2D(gl.TEXTURE_2D, 1, internalFormat, TEXTURE_WIDTH, height);
    if (data) {
      const padded = new data.constructor(TEXTURE_WIDTH * height * channels);
      padded.set(data);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TEXTURE_WIDTH, height, format,
                       type, padded);
    }
    return texture;
  }

  /** Rows of 4096 texels needed for `texels`. */
  static height(texels) {
    return Math.max(1, Math.ceil(texels / TEXTURE_WIDTH));
  }

  /** Float32 values as an R32F texture. */
  floatTexture(values) {
    const gl = this.gl;
    return this.texture(gl.R32F, gl.RED, gl.FLOAT, 1,
                        WebGl2Backend.height(values.length), values);
  }

  /** Uint8 bytes as a texture of 16-byte RGBA32UI texels. */
  byteTexture(bytes) {
    const gl = this.gl;
    const words = new Uint32Array(Math.ceil(bytes.length / 16) * 4);
    new Uint8Array(words.buffer).set(bytes);
    return this.texture(gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, 4,
                        WebGl2Backend.height(words.length / 4), words);
  }

  /** A zero-filled render target of `height` rows: R32F, or RGBA32F (4
   *  values per texel, for packed inputs) when rgba is true. */
  renderTarget(height, rgba = false) {
    const gl = this.gl;
    const channels = rgba ? 4 : 1;
    const texture = this.texture(
        rgba ? gl.RGBA32F : gl.R32F, rgba ? gl.RGBA : gl.RED, gl.FLOAT,
        channels, height, new Float32Array(TEXTURE_WIDTH * height * channels));
    const framebuffer = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    this.currentFbo = framebuffer;
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0,
                            gl.TEXTURE_2D, texture, 0);
    return {texture, framebuffer, height};
  }

  // ---- weights -------------------------------------------------------------

  /**
   * Group-lane coalesced layout: row r = (g * 4 + l), unit j goes to slot
   * (j * 4 + l) * (rows / 4) + g. Adjacent fragments (adjacent g) read
   * adjacent texels in BOTH 1-row split-K and 4-row direct RGBA32F paths.
   */
  static interleave(rowMajor, rows, unit) {
    const rows4 = rows >> 2;
    const perRow = rowMajor.length / rows / unit;
    const out = new rowMajor.constructor(rowMajor.length);
    for (let r = 0; r < rows; ++r) {
      const g = r >> 2;
      const l = r & 3;
      for (let j = 0; j < perRow; ++j) {
        const from = (r * perRow + j) * unit;
        out.set(rowMajor.subarray(from, from + unit),
                ((j * 4 + l) * rows4 + g) * unit);
      }
    }
    return out;
  }

  /** Repacks a Q4_K matrix into quants + (d*sc, dmin*m) textures. */
  uploadQ4K(bytes, blocks, rows) {
    const gl = this.gl;
    const quants = new Uint8Array(blocks * 128);
    const scales = new Float32Array(blocks * 16);
    for (let b = 0; b < blocks; ++b) {
      const block = bytes.subarray(b * Q4K_BYTES, (b + 1) * Q4K_BYTES);
      const d = halfToFloat(block[0] | (block[1] << 8));
      const dmin = halfToFloat(block[2] | (block[3] << 8));
      const packed = block.subarray(4, 16);
      for (let j = 0; j < 8; ++j) {
        const [sc, m] = scaleMinK4(j, packed);
        scales[b * 16 + 2 * j] = Math.fround(d * sc);
        scales[b * 16 + 2 * j + 1] = Math.fround(dmin * m);
      }
      quants.set(block.subarray(16, 144), b * 128);
    }
    return [
      this.byteTexture(WebGl2Backend.interleave(quants, rows, 16)),
      this.texture(gl.RG32F, gl.RG, gl.FLOAT, 2, WebGl2Backend.height(blocks * 8),
                   WebGl2Backend.interleave(scales, rows, 2)),
    ];
  }

  /** Repacks a Q6_K matrix into ql, qh and d*sc textures. */
  uploadQ6K(bytes, blocks, rows) {
    const ql = new Uint8Array(blocks * 128);
    const qh = new Uint8Array(blocks * 64);
    const scales = new Float32Array(blocks * 16);
    for (let b = 0; b < blocks; ++b) {
      const block = bytes.subarray(b * Q6K_BYTES, (b + 1) * Q6K_BYTES);
      ql.set(block.subarray(0, 128), b * 128);
      qh.set(block.subarray(128, 192), b * 64);
      const d = halfToFloat(block[208] | (block[209] << 8));
      for (let i = 0; i < 16; ++i) {
        const sc = (block[192 + i] << 24) >> 24;  // int8
        scales[b * 16 + i] = Math.fround(d * sc);
      }
    }
    return [this.byteTexture(WebGl2Backend.interleave(ql, rows, 16)),
            this.byteTexture(WebGl2Backend.interleave(qh, rows, 16)),
            this.floatTexture(WebGl2Backend.interleave(scales, rows, 1))];
  }

  /** Float32 values as an RGBA32F texture (4 values per texel). */
  vec4Texture(values) {
    const gl = this.gl;
    return this.texture(gl.RGBA32F, gl.RGBA, gl.FLOAT, 4,
                        WebGl2Backend.height(values.length / 4), values);
  }

  /** Uploads GGUF tensor `index`: F32 (norms, RGBA32F) or a Q4_K/Q6_K matrix. */
  upload(index, type, cols, rows, bytes) {
    let textures;
    if (type === GGML_F32) {
      textures = [this.vec4Texture(new Float32Array(bytes.slice().buffer))];
    } else if (type === GGML_Q4_K) {
      textures = this.uploadQ4K(bytes, rows * cols / SUPER, rows);
    } else if (type === GGML_Q6_K) {
      textures = this.uploadQ6K(bytes, rows * cols / SUPER, rows);
    } else {
      throw new Error(`ggml type ${type} not supported on WebGL2 yet`);
    }
    this.weights.set(index, {type, cols, rows, textures});
  }

  // ---- tensors -------------------------------------------------------------

  /** Allocates a zero-filled rows x cols RGBA32F tensor (4 floats/texel). */
  allocate(rows, cols) {
    const size = rows * cols;
    const cols4 = cols >> 2;
    const record = {rows, cols, cols4, size,
                    ...this.renderTarget(WebGl2Backend.height(rows * cols4), true)};
    this.tensors.push(record);
    return this.tensors.length - 1;
  }

  /** An internal tensor of at least `size` elements (RGBA texels when rgba),
   *  kept by name. */
  internal(name, size, rgba = false) {
    const have = this.scratch.get(name);
    if (have && have.size >= size) return have;
    const record = {rows: 1, cols: size, size,
                    ...this.renderTarget(WebGl2Backend.height(size), rgba)};
    this.scratch.set(name, record);
    return record;
  }

  /** Writes host floats into elements [0, values.length) of an RGBA32F tensor. */
  write(tensor, values) {
    const gl = this.gl;
    const texels = values.length >> 2;
    const height = WebGl2Backend.height(texels);
    const padded = new Float32Array(TEXTURE_WIDTH * height * 4);
    padded.set(values);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tensor.texture);
    this.boundTex[0] = tensor.texture;
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TEXTURE_WIDTH, height, gl.RGBA,
                     gl.FLOAT, padded);
    tensor.version = (tensor.version || 0) + 1;
  }

  /** Elements [begin, begin + count) of an RGBA32F tensor (4-aligned). */
  read(tensor, begin, count) {
    const gl = this.gl;
    const tBegin = begin >> 2;
    const tCount = count >> 2;
    const y0 = tBegin >> TEXTURE_SHIFT;
    const rows = ((tBegin + tCount - 1) >> TEXTURE_SHIFT) - y0 + 1;
    const pixels = new Float32Array(TEXTURE_WIDTH * rows * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, tensor.framebuffer);
    this.currentFbo = tensor.framebuffer;
    gl.readPixels(0, y0, TEXTURE_WIDTH, rows, gl.RGBA, gl.FLOAT, pixels);
    const offset = (tBegin - y0 * TEXTURE_WIDTH) * 4;
    return pixels.slice(offset, offset + count);
  }

  // ---- passes --------------------------------------------------------------

  /** Compiles (once) and returns the program for `key`. */
  program(key, source) {
    if (this.programs.has(key)) return this.programs.get(key);
    const gl = this.gl;
    const compile = (type, text) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, text);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        throw new Error(`shader ${key}: ${gl.getShaderInfoLog(shader)}`);
      }
      return shader;
    };
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, VERTEX_SHADER));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, source));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(`link ${key}: ${gl.getProgramInfoLog(program)}`);
    }
    // Every sampler gets its own fixed texture unit once at link time, so no
    // unit is ever shared by a float and an integer sampler and pass() never
    // needs to re-upload sampler unit uniforms.
    gl.useProgram(program);
    this.currentProgram = program;
    const samplers = [...source.matchAll(/uniform (?:highp )?(u?)sampler2D (\w+);/g)]
                         .map((m, unit) => {
                           const location = gl.getUniformLocation(program, m[2]);
                           gl.uniform1i(location, unit);
                           return {name: m[2], uint: m[1] === 'u', unit};
                         });
    const uniforms = Object.create(null);
    for (const m of source.matchAll(/uniform (?:highp )?(?:int|float) (\w+);/g)) {
      uniforms[m[1]] = gl.getUniformLocation(program, m[1]);
    }
    const entry = {program, samplers, uniforms};
    this.programs.set(key, entry);
    return entry;
  }

  /**
   * One pass: writes elements [begin, begin + count) of `target` with
   * program `p`. textures: sampler name -> texture; ints/floats: uniforms.
   * When the pass reads the target itself, it renders into a spare texture
   * (copying the other elements) and swaps it in.
   */
  pass(p, target, begin, count, {textures = {}, ints = null, floats = null}, readsTarget) {
    const gl = this.gl;
    if (this.currentProgram !== p.program) {
      gl.useProgram(p.program);
      this.currentProgram = p.program;
    }
    let into = target;
    let oldTex = null;
    if (readsTarget) {
      into = this.spares.get(target.height) || this.renderTarget(target.height, true);
      oldTex = target.texture;
    }
    const samplers = p.samplers;
    const bound = this.boundTex;
    for (let i = 0; i < samplers.length; ++i) {
      const s = samplers[i];
      const tex = (s.name === 'u_old' && oldTex) ? oldTex
          : (textures[s.name] || (s.uint ? this.dummyUint : this.dummyFloat));
      if (bound[s.unit] !== tex) {
        gl.activeTexture(gl.TEXTURE0 + s.unit);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        bound[s.unit] = tex;
      }
    }
    const u = p.uniforms;
    gl.uniform1i(u.u_begin, begin);
    gl.uniform1i(u.u_count, count);
    gl.uniform1i(u.u_swap, readsTarget ? 1 : 0);
    if (ints) {
      for (const name in ints) gl.uniform1i(u[name], ints[name]);
    }
    if (floats) {
      for (const name in floats) gl.uniform1f(u[name], floats[name]);
    }
    if (this.currentFbo !== into.framebuffer) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, into.framebuffer);
      this.currentFbo = into.framebuffer;
    }
    let vx = 0, vy = 0, vw = TEXTURE_WIDTH, vh = target.height;
    if (!readsTarget) {
      const y0 = begin >> TEXTURE_SHIFT;
      const y1 = (begin + count - 1) >> TEXTURE_SHIFT;
      vy = y0;
      vh = y1 - y0 + 1;
      if (vh === 1) {
        vx = begin & (TEXTURE_WIDTH - 1);
        vw = count;
      }
    }
    if (vx !== this.vpX || vy !== this.vpY || vw !== this.vpW || vh !== this.vpH) {
      gl.viewport(vx, vy, vw, vh);
      this.vpX = vx;
      this.vpY = vy;
      this.vpW = vw;
      this.vpH = vh;
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    target.version = (target.version || 0) + 1;  // invalidates packed copies
    if (readsTarget) {  // the spare now holds the result: swap it in
      const old = {texture: target.texture, framebuffer: target.framebuffer, height: target.height};
      target.texture = into.texture;
      target.framebuffer = into.framebuffer;
      this.spares.set(target.height, old);
    }
  }

  /** Sampler textures of weight w under prefix p. */
  weightTextures(w, p) {
    const names = WEIGHT_SAMPLERS[w.type](p);
    return Object.fromEntries(names.map((name, i) => [name, w.textures[i]]));
  }

  /**
   * The input of a matrix product: when no norm is asked, returns the native
   * RGBA32F activation directly (zero draws); otherwise runs one-pass vec4
   * RMSNorm and caches it while x is unchanged so q, k and v share it.
   */
  packedInput(x, xFirst, n, norm, eps) {
    if (norm === NO_NORM) {
      return {textures: {u_xp: x.texture},
              ints: {u_x_texels: x.cols4, u_x_first: xFirst}};
    }
    const last = this.lastPack;
    if (last && last.x === x && last.version === (x.version || 0) &&
        last.xFirst === xFirst && last.n === n && last.norm === norm &&
        last.eps === eps) {
      return last.uniforms;
    }
    const texels = n * x.cols4;
    const parts = this.internal('norm_parts', n * NORM_PARTS);
    this.pass(this.program('normparts', NORM_PARTS_SHADER), parts, 0,
              n * NORM_PARTS, {
      textures: {u_x: x.texture},
      ints: {u_x_first: xFirst, u_x_texels: x.cols4},
    }, false);
    const packed = this.internal('packed', texels, true);
    this.pass(this.program('normpack', NORM_PACK_SHADER), packed, 0, texels, {
      textures: {u_x: x.texture, u_parts: parts.texture,
                 u_g: this.weights.get(norm).textures[0]},
      ints: {u_x_first: xFirst, u_x_texels: x.cols4},
      floats: {u_eps: eps},
    }, false);
    const uniforms = {textures: {u_xp: packed.texture},
                      ints: {u_x_texels: x.cols4, u_x_first: 0}};
    this.lastPack = {x, version: x.version || 0, xFirst, n, norm, eps, uniforms};
    return uniforms;
  }

  // ---- operations (backend.h) ----------------------------------------------

  /** Segments per output row so that n * rows * segments reaches
   *  targetFragments (at most one per super-block). */
  splits(n, rows, superblocks) {
    const wanted = Math.ceil(this.targetFragments / (n * rows));
    return Math.max(1, Math.min(superblocks, wanted));
  }

  linear(weight, x, xFirst, n, norm, eps, add, y, yFirst) {
    const w = this.weights.get(weight);
    const X = this.tensors[x], Y = this.tensors[y];
    const input = this.packedInput(X, xFirst, n, norm, eps);
    const superblocks = w.cols / SUPER;
    const splits = this.splits(n, w.rows, superblocks);
    const rows4 = w.rows >> 2;
    const wTex = this.weightTextures(w, 'w_');
    const begin = yFirst * Y.cols4;
    const count = n * rows4;
    if (splits === 1) {
      const p4 = this.program(`linear4_${w.type}`, linear4Shader(w.type));
      this.pass(p4, Y, begin, count, {
        textures: {...input.textures, ...wTex},
        ints: {...input.ints, u_rows4: rows4, u_add: add,
               w_sb: superblocks, w_rows4: rows4},
      }, add === 1);
      return;
    }
    const p = this.program(`linear${w.type}`, linearShader(w.type));
    const parts = this.internal('linear_parts', n * w.rows * splits);
    this.pass(p, parts, 0, n * w.rows * splits, {
      textures: {...input.textures, ...wTex},
      ints: {...input.ints, u_rows4: rows4, u_splits: splits,
             w_sb: superblocks, w_rows4: rows4},
    }, false);
    this.pass(this.program('reduce', REDUCE_SHADER), Y, begin, count, {
      textures: {u_parts: parts.texture},
      ints: {u_rows4: rows4, u_splits: splits, u_add: add},
    }, add === 1);
  }

  gateUp(gate, up, x, n, norm, eps, out) {
    const g = this.weights.get(gate), u = this.weights.get(up);
    const O = this.tensors[out];
    const input = this.packedInput(this.tensors[x], 0, n, norm, eps);
    const superblocks = g.cols / SUPER;
    const splits = this.splits(n, g.rows, superblocks);
    const rows4 = g.rows >> 2;
    const gTex = this.weightTextures(g, 'g_');
    const uTex = this.weightTextures(u, 'up_');
    if (splits === 1) {
      const p4 = this.program(`gateup4_${g.type}_${u.type}`, gateUp4Shader(g.type, u.type));
      this.pass(p4, O, 0, n * rows4, {
        textures: {...input.textures, ...gTex, ...uTex},
        ints: {...input.ints, u_rows4: rows4, g_sb: superblocks,
               up_sb: u.cols / SUPER, g_rows4: rows4, up_rows4: u.rows >> 2},
      }, false);
      return;
    }
    const p = this.program(`gateup${g.type}_${u.type}`, gateUpShader(g.type, u.type));
    const parts = this.internal('gate_up_parts', n * g.rows * splits, true);
    this.pass(p, parts, 0, n * g.rows * splits, {
      textures: {...input.textures, ...gTex, ...uTex},
      ints: {...input.ints, u_rows4: rows4, u_splits: splits, g_sb: superblocks,
             up_sb: u.cols / SUPER, g_rows4: rows4, up_rows4: u.rows >> 2},
    }, false);
    this.pass(this.program('gateupreduce', GATE_UP_REDUCE_SHADER), O,
              0, n * rows4,
              {textures: {u_parts: parts.texture},
               ints: {u_rows4: rows4, u_splits: splits}},
              false);
  }

  normRope(x, n, norm, eps, headDim, table, firstPosition, out, outFirst) {
    const X = this.tensors[x], O = this.tensors[out];
    const p = this.program('normrope', NORM_ROPE_SHADER);
    this.pass(p, O, outFirst * O.cols4, n * X.cols4, {
      textures: {u_x: X.texture, u_g: this.weights.get(norm).textures[0],
                 u_table: this.tensors[table].texture},
      ints: {u_cols4: X.cols4, u_head4: headDim >> 2,
             u_first_position: firstPosition},
      floats: {u_eps: eps},
    }, x === out);
  }

  /** Fused Q+K+V projection + Q/K NormRope + V cache write: 4 draws instead of 8. */
  qkvNormRope(wq, wk, wv, x, n, inNorm, inEps, qNorm, qEps, kNorm, kEps,
              headDim, table, firstPosition, q, kScratch, keys, values) {
    const Wq = this.weights.get(wq);
    const Wk = this.weights.get(wk);
    const Wv = this.weights.get(wv);
    const input = this.packedInput(this.tensors[x], 0, n, inNorm, inEps);
    const superblocks = Wq.cols / SUPER;
    const totalRows = Wq.rows + Wk.rows + Wv.rows;
    const totalRows4 = totalRows >> 2;
    const qRows4 = Wq.rows >> 2;
    const kRows4 = Wk.rows >> 2;
    const vRows4 = Wv.rows >> 2;
    const splits = this.splits(n, totalRows, superblocks);
    const parts = this.internal('qkv_parts', n * totalRows * splits);
    const pqkv = this.program(`qkv_${Wq.type}_${Wk.type}_${Wv.type}`,
                              qkvShader(Wq.type, Wk.type, Wv.type));
    this.pass(pqkv, parts, 0, n * totalRows * splits, {
      textures: {...input.textures, ...this.weightTextures(Wq, 'q_'),
                 ...this.weightTextures(Wk, 'k_'),
                 ...this.weightTextures(Wv, 'v_')},
      ints: {...input.ints, u_rows4: totalRows4, u_splits: splits,
             q_sb: superblocks, k_sb: superblocks, v_sb: superblocks,
             q_rows4: qRows4, k_rows4: kRows4, v_rows4: vRows4},
    }, false);
    const segStride = n * totalRows;
    const head4 = headDim >> 2;
    const tableTex = this.tensors[table].texture;
    const pRedNR = this.program('rednormrope', REDUCE_NORM_ROPE_SHADER);
    const Q = this.tensors[q];
    this.pass(pRedNR, Q, 0, n * qRows4, {
      textures: {u_parts: parts.texture,
                 u_g: this.weights.get(qNorm).textures[0], u_table: tableTex},
      ints: {u_total_rows4: totalRows4, u_g_offset: 0, u_seg_stride: segStride,
             u_splits: splits, u_cols4: qRows4, u_head4: head4,
             u_first_position: firstPosition},
      floats: {u_eps: qEps},
    }, false);
    const K = this.tensors[keys];
    this.pass(pRedNR, K, firstPosition * K.cols4, n * kRows4, {
      textures: {u_parts: parts.texture,
                 u_g: this.weights.get(kNorm).textures[0], u_table: tableTex},
      ints: {u_total_rows4: totalRows4, u_g_offset: qRows4,
             u_seg_stride: segStride, u_splits: splits, u_cols4: kRows4,
             u_head4: head4, u_first_position: firstPosition},
      floats: {u_eps: kEps},
    }, false);
    const V = this.tensors[values];
    this.pass(this.program('redslice', REDUCE_SLICE_SHADER), V,
              firstPosition * V.cols4, n * vRows4, {
      textures: {u_parts: parts.texture},
      ints: {u_total_rows4: totalRows4, u_g_offset: qRows4 + kRows4,
             u_seg_stride: segStride, u_splits: splits, u_cols4: vRows4},
    }, false);
  }

  attention(q, n, keys, values, heads, kvHeads, headDim, scale, firstPosition, out) {
    const Q = this.tensors[q], K = this.tensors[keys], V = this.tensors[values];
    const length = firstPosition + n;
    const head4 = headDim >> 2;
    const scores = this.internal('scores', n * heads * length);
    const shape = {u_heads: heads, u_group: heads / kvHeads, u_head4: head4,
                   u_kv_cols4: K.cols4, u_length: length,
                   u_first_position: firstPosition};
    this.pass(this.program('scores', SCORES_SHADER), scores, 0, n * heads * length, {
      textures: {u_q: Q.texture, u_k: K.texture}, ints: shape, floats: {u_scale: scale},
    }, false);
    this.pass(this.program('attend', ATTEND_SHADER), this.tensors[out], 0,
              n * heads * head4, {
      textures: {u_scores: scores.texture, u_v: V.texture}, ints: shape,
    }, false);
  }

  /** Index of the first largest value of row `row`: two passes on the GPU,
   *  then one 1-pixel readback. */
  argmax(id, row) {
    const X = this.tensors[id];
    const chunks = Math.ceil(X.cols / ARGMAX_CHUNK);
    const partial = this.internal('argmax_chunks', chunks);
    const result = this.internal('argmax_result', 1);
    const base4 = row * X.cols4;
    this.pass(this.program('argmax1', ARGMAX_CHUNKS_SHADER), partial, 0, chunks, {
      textures: {u_x: X.texture}, ints: {u_base4: base4, u_size: X.cols},
    }, false);
    this.pass(this.program('argmax2', ARGMAX_FINAL_SHADER), result, 0, 1, {
      textures: {u_x: X.texture, u_chunks: partial.texture},
      ints: {u_base4: base4, u_chunk_count: chunks},
    }, false);
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, result.framebuffer);
    this.currentFbo = result.framebuffer;
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, this.pixel);
    return this.pixel[0];
  }
}

/** Reads a status name from the GGUF C API. */
function statusName(api, memory, code) {
  const out = api.odana_alloc(NAME_BUFFER) >>> 0;
  const n = api.odana_gguf_status_name(code, out, NAME_BUFFER);
  return new TextDecoder().decode(new Uint8Array(memory.buffer, out, n));
}

/** Parses the GGUF header into WASM memory, reading a doubled prefix while
 *  the parser needs more. */
async function readHeader(api, memory, source) {
  let want = Math.min(source.size, HEADER_FIRST_READ);
  for (;;) {
    const bytes = await source.read(0, want);
    api.odana_reset();
    const ptr = api.odana_alloc(bytes.length) >>> 0;
    new Uint8Array(memory.buffer, ptr, bytes.length).set(bytes);
    const status = api.odana_gguf_parse(ptr, bytes.length, source.size);
    if (status === STATUS_OK) return ptr;
    if (status !== STATUS_NEED_MORE) {
      throw new Error(`GGUF: ${statusName(api, memory, status)}`);
    }
    // The parser asks only for the next item's bytes; doubling keeps a
    // multi-MB header (a large vocabulary) to a few reads instead of one
    // re-read of the whole prefix per item.
    want = Math.min(source.size, Math.max(api.odana_gguf_need(), 2 * want));
  }
}

/** GPT-2 byte-level symbol (code point) -> byte. */
function symbolToByte() {
  const map = new Map();
  let next = 256;
  for (let b = 0; b < 256; ++b) {
    const printable =
        (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    map.set(printable ? b : next++, b);
  }
  return map;
}

/** Token strings from the canonical dump of tokenizer.ggml.tokens. */
function readVocabulary(api, memory) {
  const count = api.odana_gguf_kv_count();
  for (let i = 0; i < count; ++i) {
    const keyAt = api.odana_gguf_kv_key_offset(i);
    const keySize = api.odana_gguf_kv_key_size(i);
    const key = new TextDecoder().decode(
        new Uint8Array(memory.buffer, headerPtr + keyAt, keySize));
    if (key !== 'tokenizer.ggml.tokens') continue;
    const need = api.odana_gguf_dump_kv(i, 0, 0);
    const out = api.odana_alloc(need) >>> 0;
    api.odana_gguf_dump_kv(i, out, need);
    const dump = new Uint8Array(memory.buffer, out, need).slice();
    const tokens = [];
    let at = dump.indexOf(0x5b) + 1;  // after '['
    const decoder = new TextDecoder();
    while (dump[at] === 0x38) {  // '8:<len>:<bytes>;'
      const colon = dump.indexOf(0x3a, at + 2);
      const len = Number(decoder.decode(dump.subarray(at + 2, colon)));
      tokens.push(decoder.decode(dump.subarray(colon + 1, colon + 1 + len)));
      at = colon + 1 + len + 1;
    }
    return tokens;
  }
  return [];
}
let headerPtr = 0;

/** Byte address rounded up to a whole float (Float32Array views need it). */
function alignFloat(address) {
  const size = Float32Array.BYTES_PER_ELEMENT;
  return Math.ceil(address / size) * size;
}

/** Loads the engine (see the file comment). */
async function load({wasm, source, maxContext, maxBatch = DEFAULT_MAX_BATCH,
                     targetFragments = DEFAULT_TARGET_FRAGMENTS,
                     onProgress = () => {}}) {
  const gpu = new WebGl2Backend(targetFragments);
  const embedRows = new Map();  // index -> {type, cols, bytes, perRow}
  let api = null;
  let memory = null;
  let rowScratch = 0;
  const floats = (ptr, count) => new Float32Array(memory.buffer, ptr >>> 0, count);
  const imports = {
    env: {
      odana_gpu_allocate: (rows, cols) => gpu.allocate(rows, cols),
      odana_gpu_upload(id, values) {
        const t = gpu.tensors[id];
        gpu.write(t, floats(values, t.size));
      },
      odana_gpu_read(id, row, out) {
        const t = gpu.tensors[id];
        floats(out, t.cols).set(gpu.read(t, row * t.cols, t.cols));
      },
      odana_gpu_argmax: (id, row) => gpu.argmax(id, row),
      odana_gpu_embed(weight, tokens, n, out) {
        // Embedding rows are dequantized on the CPU (one row per token) and
        // uploaded: n * cols floats, far less than one matrix product.
        const {type, cols, bytes, perRow} = embedRows.get(weight);
        const valuesAt = alignFloat(rowScratch + perRow);
        const ids = new Int32Array(memory.buffer, tokens >>> 0, n).slice();
        const values = new Float32Array(n * cols);
        ids.forEach((token, r) => {
          new Uint8Array(memory.buffer, rowScratch, perRow)
              .set(bytes.subarray(token * perRow, (token + 1) * perRow));
          api.odana_engine_dequantize(type, rowScratch, cols, valuesAt);
          values.set(floats(valuesAt, cols), r * cols);
        });
        gpu.write(gpu.tensors[out], values);
      },
      odana_gpu_linear: (...args) => gpu.linear(...args),
      odana_gpu_gate_up: (...args) => gpu.gateUp(...args),
      odana_gpu_norm_rope: (...args) => gpu.normRope(...args),
      odana_gpu_attention: (...args) => gpu.attention(...args),
      odana_gpu_qkv_norm_rope: (...args) => gpu.qkvNormRope(...args),
    },
  };
  const {instance} = await WebAssembly.instantiate(wasm, imports);
  api = instance.exports;
  memory = api.memory;
  headerPtr = await readHeader(api, memory, source);

  const dataOffset = api.odana_gguf_data_offset();
  const count = api.odana_gguf_tensor_count();
  let total = 0;
  for (let i = 0; i < count; ++i) total += api.odana_gguf_tensor_size(i);
  let done = 0;
  for (let i = 0; i < count; ++i) {
    const type = api.odana_gguf_tensor_type(i);
    const nameAt = api.odana_gguf_tensor_name_offset(i);
    const name = new TextDecoder().decode(new Uint8Array(
        memory.buffer, headerPtr + nameAt, api.odana_gguf_tensor_name_size(i)));
    const cols = api.odana_gguf_tensor_dim(i, 0);
    let rows = 1;
    for (let d = 1; d < api.odana_gguf_tensor_n_dims(i); ++d) {
      rows *= api.odana_gguf_tensor_dim(i, d);
    }
    const start = dataOffset + api.odana_gguf_tensor_offset(i);
    const bytes =
        await source.read(start, start + api.odana_gguf_tensor_size(i));
    gpu.upload(i, type, cols, rows, bytes);
    if (name === 'token_embd.weight') {
      embedRows.set(i, {type, cols, bytes, perRow: bytes.length / rows});
    }
    done += bytes.length;
    onProgress({stage: 'weights', done, total, tensor: name});
  }
  // Scratch for one quantized row followed by its float32 values (aligned).
  const largest = Math.max(0, ...[...embedRows.values()].map(
      (r) => alignFloat(r.perRow) + r.cols * Float32Array.BYTES_PER_ELEMENT));
  rowScratch = api.odana_alloc(largest) >>> 0;
  const status = api.odana_engine_init(maxContext, maxBatch);
  if (status !== 0) throw new Error(`engine init failed (${status})`);

  const vocabulary = readVocabulary(api, memory);
  const bytesOf = symbolToByte();
  const tokenBuffer =
      api.odana_alloc(maxContext * Int32Array.BYTES_PER_ELEMENT) >>> 0;
  /** Greedy next token after tokens at positions firstPosition, ... */
  const forward = (tokens, firstPosition) => {
    new Int32Array(memory.buffer, tokenBuffer, tokens.length).set(tokens);
    return api.odana_engine_forward(tokenBuffer, tokens.length, firstPosition);
  };
  // Warm-up: the first single-token pass pays a one-time driver cost (~190 ms
  // on an RX 6700 XT); pay it here, not on the user's first token. It writes
  // KV position 0, which any real forward from position 0 rewrites before
  // attention reads it.
  forward([0], 0);
  return {
    backendName: 'webgl2',
    renderer: gpu.renderer,
    forward,
    step: (token, position) => forward([token], position),
    logits: () =>
        floats(api.odana_engine_logits(), api.odana_engine_vocab()).slice(),
    tokenText(id) {
      const symbols = [...(vocabulary[id] || '')];
      const special = /^<\|.*\|>$|^<\/?think>$/.test(vocabulary[id] || '');
      if (special) return vocabulary[id];
      const bytes = symbols.map((s) => bytesOf.get(s.codePointAt(0)) ?? 63);
      return new TextDecoder().decode(new Uint8Array(bytes));
    },
  };
}

root.OdanaEngine = {load};
})(globalThis);
