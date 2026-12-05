/*
 * WebGL2 section of the probe: Q4 matrix-vector and 4-token matrix-matrix
 * products as fragment shaders (docs/ARCHITECTURE.md section 5.2).
 *
 * Layout on the GPU:
 *   weights  RGBA32UI texture, one texel = one 16-byte block (32 weights),
 *            blocks of row r at texel indices r*blocks .. r*blocks+blocks-1,
 *            index i at (i % width, i / width);
 *   scales   R32F texture, same indices;
 *   x        RGBA32F texture, row t = token t, texel j = x[4j .. 4j+3]
 *            (the Q8 activations dequantized to float32);
 *   output   RGBA32F texture, pixel (px, py) = output row py*width + px,
 *            channel t = token t.
 * Input: runWebgl2(config, cpuKernel, report). Output: the `webgl2` object of
 * the result JSON. Never throws: failures land in `error`.
 *
 * Leaves to others: the CPU kernel used as the self-test reference
 * (wasm_kernel.js) and the scalar error scale (q4_reference.js).
 *
 * Extending: a new quant format is a new unpack function in the shader plus
 * an upload that repacks its blocks into texels without changing values.
 */
(function(root) {
'use strict';

const P = root.OdanaProbe;
const ref = P.reference;
const {BLOCK, BLOCK_BYTES, SCALE_BYTES} = P.kernelLayout;

const MAX_TEXTURE_WIDTH = 4096;  // texel rows stay short; any GPU allows it
const MATMUL_TOKENS = 4;         // one RGBA output = 4 tokens
const RGBA = 4;
const SELF_TEST = {
  seed: 20261205,
  rows: 37,
  blocks: 5
};
const GPU_TOLERANCE = 1e-4;  // float order + dequantized x vs CPU kernel
const MAX_DRAWS = 4096;      // cap on draws per timing batch
const FLOPS_PER_MAC = 2;
const GB = 1e9;
const GFLOP = 1e9;
const US_PER_S = 1e6;
const MS_PER_S = 1000;

const VERTEX_SHADER = `#version 300 es
// Full-screen triangle from gl_VertexID; no vertex buffers.
void main() {
  vec2 corner = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}`;

const TRIVIAL_SHADER = `#version 300 es
precision highp float;
out vec4 out_value;
void main() { out_value = vec4(1.0); }`;

/** Q4 product shader for 1 or 4 tokens (see the file comment for layout). */
function q4Shader(tokens) {
  return `#version 300 es
#define TOKENS ${tokens}
precision highp float;
precision highp int;
precision highp usampler2D;
precision highp sampler2D;
uniform usampler2D u_weights;
uniform sampler2D u_scales;
uniform sampler2D u_x;
uniform int u_rows;
uniform int u_blocks;
uniform int u_tex_shift;  // log2(weight texture width): addresses by shift and mask
uniform int u_out_width;
out vec4 out_value;

// Byte k of word w holds value k (low nibble) and value k + 16 (high
// nibble), stored as q + 8.
vec4 low_nibbles(uint w) {
  return vec4(uvec4(w, w >> 8u, w >> 16u, w >> 24u) & 15u) - 8.0;
}
vec4 high_nibbles(uint w) {
  return vec4(uvec4(w >> 4u, w >> 12u, w >> 20u, w >> 28u) & 15u) - 8.0;
}

// Dot product of one unpacked block with token t's 32 activations, which
// start at x texel x0: word c covers values 4c..4c+3 (texel x0 + c) and
// 16+4c..16+4c+3 (texel x0 + 4 + c).
float token_dot(vec4 l0, vec4 l1, vec4 l2, vec4 l3,
                vec4 h0, vec4 h1, vec4 h2, vec4 h3, int x0, int t) {
  return dot(l0, texelFetch(u_x, ivec2(x0, t), 0)) +
         dot(l1, texelFetch(u_x, ivec2(x0 + 1, t), 0)) +
         dot(l2, texelFetch(u_x, ivec2(x0 + 2, t), 0)) +
         dot(l3, texelFetch(u_x, ivec2(x0 + 3, t), 0)) +
         dot(h0, texelFetch(u_x, ivec2(x0 + 4, t), 0)) +
         dot(h1, texelFetch(u_x, ivec2(x0 + 5, t), 0)) +
         dot(h2, texelFetch(u_x, ivec2(x0 + 6, t), 0)) +
         dot(h3, texelFetch(u_x, ivec2(x0 + 7, t), 0));
}

void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  int row = pixel.y * u_out_width + pixel.x;
  vec4 acc = vec4(0.0);
  if (row < u_rows) {
    for (int b = 0; b < u_blocks; ++b) {
      int index = row * u_blocks + b;
      ivec2 texel = ivec2(index & ((1 << u_tex_shift) - 1), index >> u_tex_shift);
      uvec4 w = texelFetch(u_weights, texel, 0);
      float scale = texelFetch(u_scales, texel, 0).r;
      vec4 l0 = low_nibbles(w.x), l1 = low_nibbles(w.y);
      vec4 l2 = low_nibbles(w.z), l3 = low_nibbles(w.w);
      vec4 h0 = high_nibbles(w.x), h1 = high_nibbles(w.y);
      vec4 h2 = high_nibbles(w.z), h3 = high_nibbles(w.w);
      int x0 = b * 8;
      acc.x += scale * token_dot(l0, l1, l2, l3, h0, h1, h2, h3, x0, 0);
#if TOKENS == 4
      acc.y += scale * token_dot(l0, l1, l2, l3, h0, h1, h2, h3, x0, 1);
      acc.z += scale * token_dot(l0, l1, l2, l3, h0, h1, h2, h3, x0, 2);
      acc.w += scale * token_dot(l0, l1, l2, l3, h0, h1, h2, h3, x0, 3);
#endif
    }
  }
  out_value = acc;
}`;
}

/** A WebGL2 context with the Q4 programs compiled. */
class GlQ4 {
  constructor() {
    const canvas = document.createElement('canvas');
    canvas.width = 1;
    canvas.height = 1;
    const gl = canvas.getContext('webgl2', {
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
    });
    if (!gl) throw new Error('WebGL2 context unavailable');
    if (!gl.getExtension('EXT_color_buffer_float')) {
      throw new Error('EXT_color_buffer_float missing: cannot render floats');
    }
    this.gl = gl;
    this.textureWidth =
        Math.min(MAX_TEXTURE_WIDTH, gl.getParameter(gl.MAX_TEXTURE_SIZE));
    this.vao = gl.createVertexArray();
    this.programs = {
      1: this.program(q4Shader(1)),
      4: this.program(q4Shader(MATMUL_TOKENS)),
      trivial: this.program(TRIVIAL_SHADER),
    };
  }

  /** Compiles one shader; throws with the driver's log on failure. */
  shader(type, source) {
    const gl = this.gl;
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(`shader compile failed: ${gl.getShaderInfoLog(shader)}`);
    }
    return shader;
  }

  /** Links the shared vertex shader with a fragment shader. */
  program(fragmentSource) {
    const gl = this.gl;
    const program = gl.createProgram();
    gl.attachShader(program, this.shader(gl.VERTEX_SHADER, VERTEX_SHADER));
    gl.attachShader(program, this.shader(gl.FRAGMENT_SHADER, fragmentSource));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(`program link failed: ${gl.getProgramInfoLog(program)}`);
    }
    const uniforms = {};
    for (const name
             of ['u_weights', 'u_scales', 'u_x', 'u_rows', 'u_blocks',
                 'u_tex_shift', 'u_out_width']) {
      uniforms[name] = gl.getUniformLocation(program, name);
    }
    return {program, uniforms};
  }

  /** A NEAREST-sampled 2D texture with the given data (or none). */
  texture(internalFormat, format, type, width, height, data) {
    const gl = this.gl;
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(
        gl.TEXTURE_2D, 0, internalFormat, width, height, 0, format, type, data);
    return texture;
  }

  /**
   * Uploads a Q4 matrix: wq (Uint8Array rows*blocks*16, offset multiple of
   * 4) and wd (Float32Array rows*blocks). Bytes are reinterpreted as 4
   * little-endian uint32 per block: the layout changes, the values do not.
   */
  uploadMatrix(wq, wd, rows, blocks) {
    const gl = this.gl;
    const texels = rows * blocks;
    const width = this.textureWidth;  // a power of two (shift addressing)
    const height = Math.ceil(texels / width);
    const words = new Uint32Array(width * height * RGBA);
    words.set(new Uint32Array(wq.buffer, wq.byteOffset, wq.byteLength / 4));
    const scales = new Float32Array(width * height);
    scales.set(wd);
    return {
      weights: this.texture(
          gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, width, height, words),
      scales: this.texture(gl.R32F, gl.RED, gl.FLOAT, width, height, scales),
      rows,
      blocks,
      width,
    };
  }

  /** Uploads float32 activations for `tokens` tokens of blocks*32 values. */
  uploadActivations(xFloat, tokens, blocks) {
    const gl = this.gl;
    return this.texture(
        gl.RGBA32F, gl.RGBA, gl.FLOAT, (blocks * BLOCK) / RGBA, tokens, xFloat);
  }

  /** A float render target with one pixel per output row. */
  target(rows) {
    const gl = this.gl;
    const width = Math.min(rows, this.textureWidth);
    const height = Math.ceil(rows / width);
    const texture =
        this.texture(gl.RGBA32F, gl.RGBA, gl.FLOAT, width, height, null);
    const framebuffer = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    gl.framebufferTexture2D(
        gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      throw new Error(
          `float framebuffer incomplete (0x${status.toString(16)})`);
    }
    return {framebuffer, texture, width, height};
  }

  /** Binds a texture to a unit and points a sampler uniform at it. */
  bindTexture(unit, texture, location) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.uniform1i(location, unit);
  }

  /** Queues one product: matrix x activations (1 or 4 tokens) -> target. */
  draw(tokens, matrix, x, target) {
    const gl = this.gl;
    const {program, uniforms} = this.programs[tokens];
    gl.useProgram(program);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
    gl.viewport(0, 0, target.width, target.height);
    this.bindTexture(0, matrix.weights, uniforms.u_weights);
    this.bindTexture(1, matrix.scales, uniforms.u_scales);
    this.bindTexture(2, x, uniforms.u_x);
    gl.uniform1i(uniforms.u_rows, matrix.rows);
    gl.uniform1i(uniforms.u_blocks, matrix.blocks);
    gl.uniform1i(uniforms.u_tex_shift, Math.log2(matrix.width));
    gl.uniform1i(uniforms.u_out_width, target.width);
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  /** Queues one 1x1 draw of the trivial shader (fixed cost per draw). */
  drawTrivial(target) {
    const gl = this.gl;
    gl.useProgram(this.programs.trivial.program);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
    gl.viewport(0, 0, 1, 1);
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  /** Reads the target back: Float32Array tokens*rows, [token * rows + row]. */
  read(target, rows, tokens) {
    const gl = this.gl;
    const pixels = new Float32Array(target.width * target.height * RGBA);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
    gl.readPixels(0, 0, target.width, target.height, gl.RGBA, gl.FLOAT, pixels);
    const out = new Float32Array(tokens * rows);
    for (let r = 0; r < rows; ++r) {
      for (let t = 0; t < tokens; ++t) out[t * rows + r] = pixels[r * RGBA + t];
    }
    return out;
  }

  /** Waits for queued draws by reading one pixel. */
  finish(target) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, new Float32Array(RGBA));
  }

  /** Frees the context's GPU memory. */
  release() {
    const lose = this.gl.getExtension('WEBGL_lose_context');
    if (lose) lose.loseContext();
  }
}

/**
 * Seconds per call of queueOne, measured in doubling batches until a batch
 * lasts `seconds` (or MAX_DRAWS calls), each batch ending in finish().
 */
function secondsPerDraw(glq, target, seconds, queueOne) {
  queueOne();
  glq.finish(target);
  for (let draws = 1;; draws *= 2) {
    const start = performance.now();
    for (let i = 0; i < draws; ++i) queueOne();
    glq.finish(target);
    const elapsed = (performance.now() - start) / MS_PER_S;
    if (elapsed >= seconds || draws >= MAX_DRAWS) return elapsed / draws;
  }
}

/**
 * Compares the shaders with the CPU kernel (simd build) on a small random
 * problem, 1 and 4 tokens. Returns {ok, max_rel_error, error}.
 */
function selfTest(glq, cpuKernel) {
  const {rows, blocks} = SELF_TEST;
  const cols = blocks * BLOCK;
  const p = ref.randomProblem(
      ref.makeRng(SELF_TEST.seed), rows, blocks, MATMUL_TOKENS);

  cpuKernel.reset();
  const wq = cpuKernel.put(p.wq);
  const wd = cpuKernel.put(p.wd);
  const xq = cpuKernel.put(p.xq);
  const xd = cpuKernel.put(p.xd);
  const one = cpuKernel.alloc(rows * 4);
  const many = cpuKernel.alloc(MATMUL_TOKENS * rows * 4);
  cpuKernel.matvec(wq, wd, xq, xd, one, rows, blocks);
  cpuKernel.matmul(wq, wd, xq, xd, many, rows, blocks, MATMUL_TOKENS);
  const wantOne = ref.matvecQ4(
      p.wq, p.wd, p.xq.subarray(0, cols), p.xd.subarray(0, blocks), rows,
      blocks);
  const wantMany =
      ref.matmulQ4(p.wq, p.wd, p.xq, p.xd, rows, blocks, MATMUL_TOKENS);

  const matrix = glq.uploadMatrix(p.wq, p.wd, rows, blocks);
  const target = glq.target(rows);
  glq.draw(
      1, matrix, glq.uploadActivations(p.xFloat.subarray(0, cols), 1, blocks),
      target);
  const gotOne = glq.read(target, rows, 1);
  glq.draw(
      MATMUL_TOKENS, matrix,
      glq.uploadActivations(p.xFloat, MATMUL_TOKENS, blocks), target);
  const gotMany = glq.read(target, rows, MATMUL_TOKENS);

  const maxRel = Math.max(
      ref.maxRelError(gotOne, cpuKernel.readF32(one, rows), wantOne.magnitude),
      ref.maxRelError(
          gotMany, cpuKernel.readF32(many, MATMUL_TOKENS * rows),
          wantMany.magnitude));
  const ok = maxRel <= GPU_TOLERANCE;
  return {
    ok,
    max_rel_error: maxRel,
    error: ok ? null : `shader error ${maxRel} > ${GPU_TOLERANCE}`,
  };
}

/** Speed of one product shape: seconds per draw. */
function timeProduct(glq, tokens, rows, blocks, seconds, seed) {
  const p = ref.randomProblem(ref.makeRng(seed), rows, blocks, tokens);
  const matrix = glq.uploadMatrix(p.wq, p.wd, rows, blocks);
  const x = glq.uploadActivations(p.xFloat, tokens, blocks);
  const target = glq.target(rows);
  return secondsPerDraw(
      glq, target, seconds, () => glq.draw(tokens, matrix, x, target));
}

/** The webgl2 section (see the file comment). */
function runWebgl2(config, cpuKernel, report) {
  const result = {
    available: false,
    self_test: null,
    matvec_gbps: null,
    matmul4_gflops: null,
    draw_us: null,
    error: null,
  };
  let glq = null;
  try {
    glq = new GlQ4();
    result.available = true;
    report('öz test');
    result.self_test = selfTest(glq, cpuKernel);
    if (!result.self_test.ok) {
      result.error = 'self-test failed; nothing measured';
      return result;
    }
    report('matvec');
    const {matvecRows, matvecBlocks, matmulRows, matmulBlocks} = config;
    const matvecS = timeProduct(
        glq, 1, matvecRows, matvecBlocks, config.seconds, SELF_TEST.seed + 1);
    result.matvec_gbps =
        (matvecRows * matvecBlocks * (BLOCK_BYTES + SCALE_BYTES)) / matvecS /
        GB;
    report('matmul (4 token)');
    const matmulS = timeProduct(
        glq, MATMUL_TOKENS, matmulRows, matmulBlocks, config.seconds,
        SELF_TEST.seed + 2);
    result.matmul4_gflops =
        (FLOPS_PER_MAC * matmulRows * matmulBlocks * BLOCK * MATMUL_TOKENS) /
        matmulS / GFLOP;
    report('çizim maliyeti');
    const tiny = glq.target(1);
    result.draw_us =
        secondsPerDraw(
            glq, tiny, config.drawSeconds, () => glq.drawTrivial(tiny)) *
        US_PER_S;
  } catch (error) {
    result.error = String((error && error.message) || error);
  } finally {
    if (glq) glq.release();
  }
  return result;
}

P.runWebgl2 = runWebgl2;
})(globalThis);
