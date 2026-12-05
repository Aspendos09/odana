/*
 * Od Ana browser engine: runs the qwen3 graph (WASM, core/models) with every
 * matrix-vector product on the GPU through WebGL2 (docs/ARCHITECTURE.md 4.4).
 *
 * OdanaEngine.load({wasm, source, maxContext, onProgress}) -> engine
 *   wasm    Uint8Array of dist/odana_engine.wasm
 *   source  {size, read(start, end) -> Promise<Uint8Array>} over a GGUF file
 *           (a File through file.slice, or bytes in tests)
 *   onProgress  optional; called with {stage: 'weights', done, total, tensor}
 *           after each tensor is read and uploaded (done/total in bytes of
 *           tensor data, tensor = its GGUF name), so a page can show progress
 * engine.step(token, position) -> greedy next token id
 * engine.logits() -> Float32Array (vocab) of the last step
 * engine.tokenText(id) -> the token's text (GPT-2 byte-level vocabulary)
 * engine.backendName, engine.renderer
 *
 * GPU layout (section 5.2): per weight, Q4_K -> quants texture (RGBA32UI,
 * 16 bytes per texel, 128 bytes per super-block) + scales texture (RG32F,
 * (d*sc, dmin*m) per 32 values); Q6_K -> ql and qh textures + scales (R32F,
 * d*sc per 16 values). Scales are the same float32 products the CPU code forms.
 * Textures are 4096 wide; addresses use shift and mask. x goes up as an RGBA32F
 * row, results come back with readPixels (one per matvec in this first
 * version). Weights never enter WASM memory; F32 norms and embedding rows do.
 *
 * Leaves to others: the graph (WASM), tokenization (not in the browser yet).
 *
 * Extending: a new weight type is a repack function + a shader; keeping whole
 * layers on the GPU replaces the per-matvec read-back.
 */
(function(root) {
'use strict';

const GGML_F32 = 0;
const GGML_Q4_K = 12;
const GGML_Q6_K = 14;
const SUPER = 256;         // values per K-quant super-block
const Q4K_BYTES = 144;     // half d, half dmin, 12 scale bytes, 128 quants
const Q6K_BYTES = 210;     // 128 ql, 64 qh, 16 int8 scales, half d
const TEXTURE_SHIFT = 12;  // weight textures are 2^12 = 4096 texels wide
const TEXTURE_WIDTH = 1 << TEXTURE_SHIFT;
const HEADER_FIRST_READ = 1 << 20;  // bytes; grown to what the parser needs
const STATUS_OK = 0;
const STATUS_NEED_MORE = 1;
const NAME_BUFFER = 64;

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

const SHADER_COMMON = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
precision highp sampler2D;
uniform sampler2D u_x;     // RGBA32F, x[4i .. 4i+3] in texel i
uniform sampler2D u_s;     // scales
uniform int u_rows;
uniform int u_superblocks;  // per row
uniform int u_out_width;
out vec4 out_value;
const int kShift = ${TEXTURE_SHIFT};
const int kMask = ${TEXTURE_WIDTH - 1};
ivec2 Texel(int i) { return ivec2(i & kMask, i >> kShift); }
uint ByteAt(highp usampler2D tex, int i) {
  uvec4 v = texelFetch(tex, Texel(i >> 4), 0);
  return (v[(i >> 2) & 3] >> uint((i & 3) * 8)) & 255u;
}
float X(int i) { return texelFetch(u_x, ivec2(i >> 2, 0), 0)[i & 3]; }
int Row() { return int(gl_FragCoord.y) * u_out_width + int(gl_FragCoord.x); }
`;

// Q4_K: values 64c + l use low nibbles of quant bytes 32c + l with scale pair
// 2c; values 64c + 32 + l use the high nibbles with pair 2c + 1.
const Q4K_SHADER = SHADER_COMMON + `
uniform usampler2D u_q;
void main() {
  int row = Row();
  float acc = 0.0;
  if (row < u_rows) {
    for (int s = 0; s < u_superblocks; ++s) {
      int block = row * u_superblocks + s;
      for (int c = 0; c < 4; ++c) {
        vec2 lo = texelFetch(u_s, Texel(block * 8 + 2 * c), 0).rg;
        vec2 hi = texelFetch(u_s, Texel(block * 8 + 2 * c + 1), 0).rg;
        int x0 = s * 256 + 64 * c;
        for (int l = 0; l < 32; ++l) {
          uint q = ByteAt(u_q, block * 128 + 32 * c + l);
          acc += (lo.x * float(q & 15u) - lo.y) * X(x0 + l);
          acc += (hi.x * float(q >> 4) - hi.y) * X(x0 + 32 + l);
        }
      }
    }
  }
  out_value = vec4(acc, 0.0, 0.0, 0.0);
}`;

// Q6_K: dequantize_row_q6_K's four quarter-blocks per 128 values.
const Q6K_SHADER = SHADER_COMMON + `
uniform usampler2D u_ql;
uniform usampler2D u_qh;
float S(int i) { return texelFetch(u_s, Texel(i), 0).r; }
void main() {
  int row = Row();
  float acc = 0.0;
  if (row < u_rows) {
    for (int s = 0; s < u_superblocks; ++s) {
      int block = row * u_superblocks + s;
      for (int n = 0; n < 2; ++n) {
        int x0 = s * 256 + 128 * n;
        int sc = block * 16 + 8 * n;
        for (int l = 0; l < 32; ++l) {
          uint a = ByteAt(u_ql, block * 128 + 64 * n + l);
          uint b = ByteAt(u_ql, block * 128 + 64 * n + l + 32);
          uint h = ByteAt(u_qh, block * 64 + 32 * n + l);
          int is = l / 16;
          float q1 = float(int((a & 15u) | ((h & 3u) << 4)) - 32);
          float q2 = float(int((b & 15u) | (((h >> 2) & 3u) << 4)) - 32);
          float q3 = float(int((a >> 4) | (((h >> 4) & 3u) << 4)) - 32);
          float q4 = float(int((b >> 4) | (((h >> 6) & 3u) << 4)) - 32);
          acc += S(sc + is) * q1 * X(x0 + l);
          acc += S(sc + is + 2) * q2 * X(x0 + l + 32);
          acc += S(sc + is + 4) * q3 * X(x0 + l + 64);
          acc += S(sc + is + 6) * q4 * X(x0 + l + 96);
        }
      }
    }
  }
  out_value = vec4(acc, 0.0, 0.0, 0.0);
}`;

/** Matrix-vector products on WebGL2 for Q4_K and Q6_K weights. */
class WebGl2Backend {
  constructor() {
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
    this.programs = {
      [GGML_Q4_K]: this.program(Q4K_SHADER, ['u_q', 'u_s', 'u_x']),
      [GGML_Q6_K]: this.program(Q6K_SHADER, ['u_ql', 'u_qh', 'u_s', 'u_x']),
    };
    this.weights = new Map();  // index -> {type, cols, rows, textures}
    this.targets = new Map();  // rows -> {framebuffer, width, height, pixels}
    this.inputs = new Map();   // cols -> RGBA32F texture
  }

  /** Compiles and links a program; samplers get units in the given order. */
  program(fragment, samplers) {
    const gl = this.gl;
    const compile = (type, source) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        throw new Error(`shader: ${gl.getShaderInfoLog(shader)}`);
      }
      return shader;
    };
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, VERTEX_SHADER));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragment));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(`link: ${gl.getProgramInfoLog(program)}`);
    }
    const location = (name) => gl.getUniformLocation(program, name);
    return {
      program,
      samplers: samplers.map(location),
      rows: location('u_rows'),
      superblocks: location('u_superblocks'),
      outWidth: location('u_out_width'),
    };
  }

  /** A 4096-wide NEAREST texture holding `data` (padded to whole rows). */
  texture(internalFormat, format, type, channels, data) {
    const gl = this.gl;
    const texels = Math.max(1, Math.ceil(data.length / channels));
    const height = Math.ceil(texels / TEXTURE_WIDTH);
    const padded = new data.constructor(TEXTURE_WIDTH * height * channels);
    padded.set(data);
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texStorage2D(gl.TEXTURE_2D, 1, internalFormat, TEXTURE_WIDTH, height);
    gl.texSubImage2D(
        gl.TEXTURE_2D, 0, 0, 0, TEXTURE_WIDTH, height, format, type, padded);
    return texture;
  }

  /** Uint8 bytes as a texture of 16-byte RGBA32UI texels. */
  byteTexture(bytes) {
    const gl = this.gl;
    const words = new Uint32Array(Math.ceil(bytes.length / 16) * 4);
    new Uint8Array(words.buffer).set(bytes);
    return this.texture(
        gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, 4, words);
  }

  /** Repacks a Q4_K matrix into quants + (d*sc, dmin*m) textures. */
  uploadQ4K(bytes, blocks) {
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
      this.byteTexture(quants),
      this.texture(gl.RG32F, gl.RG, gl.FLOAT, 2, scales)
    ];
  }

  /** Repacks a Q6_K matrix into ql, qh and d*sc textures. */
  uploadQ6K(bytes, blocks) {
    const gl = this.gl;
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
    return [
      this.byteTexture(ql), this.byteTexture(qh),
      this.texture(gl.R32F, gl.RED, gl.FLOAT, 1, scales)
    ];
  }

  /** Uploads weight `index` (bytes of a Q4_K or Q6_K matrix). */
  upload(index, type, cols, rows, bytes) {
    const blocks = rows * cols / SUPER;
    let textures;
    if (type === GGML_Q4_K)
      textures = this.uploadQ4K(bytes, blocks);
    else if (type === GGML_Q6_K)
      textures = this.uploadQ6K(bytes, blocks);
    else
      throw new Error(`ggml type ${type} not supported on WebGL2 yet`);
    this.weights.set(index, {type, cols, rows, textures});
  }

  /** A float render target with one pixel per output row. */
  target(rows) {
    if (this.targets.has(rows)) return this.targets.get(rows);
    const gl = this.gl;
    const width = Math.min(rows, TEXTURE_WIDTH);
    const height = Math.ceil(rows / width);
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, width, height);
    const framebuffer = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    gl.framebufferTexture2D(
        gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
    const result = {
      framebuffer,
      width,
      height,
      pixels: new Float32Array(width * height * 4)
    };
    this.targets.set(rows, result);
    return result;
  }

  /** The RGBA32F input texture for vectors of `cols` values, filled with x. */
  input(cols, x) {
    const gl = this.gl;
    let texture = this.inputs.get(cols);
    if (!texture) {
      texture = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, cols / 4, 1);
      this.inputs.set(cols, texture);
    }
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, cols / 4, 1, gl.RGBA, gl.FLOAT, x);
    return texture;
  }

  /**
   * y = W x for weight `index`; x is a Float32Array of cols; returns rows
   * floats.
   */
  matvec(index, x, y) {
    const gl = this.gl;
    const w = this.weights.get(index);
    const p = this.programs[w.type];
    const target = this.target(w.rows);
    const textures = [...w.textures, this.input(w.cols, x)];
    gl.useProgram(p.program);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
    gl.viewport(0, 0, target.width, target.height);
    textures.forEach((texture, unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.uniform1i(p.samplers[unit], unit);
    });
    gl.uniform1i(p.rows, w.rows);
    gl.uniform1i(p.superblocks, w.cols / SUPER);
    gl.uniform1i(p.outWidth, target.width);
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.readPixels(
        0, 0, target.width, target.height, gl.RGBA, gl.FLOAT, target.pixels);
    for (let r = 0; r < w.rows; ++r) y[r] = target.pixels[r * 4];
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

/** Loads the engine (see the file comment). */
async function load({wasm, source, maxContext, onProgress = () => {}}) {
  const gpu = new WebGl2Backend();
  const f32 = new Map();          // index -> Float32Array (host copy)
  const f32Pointers = new Map();  // index -> pointer in WASM memory
  const rowBytes = new Map();     // index -> {type, cols, bytes} for Row()
  let api = null;
  let memory = null;
  let rowScratch = 0;
  const imports = {
    env: {
      odana_backend_matvec(index, x, y) {
        const w = gpu.weights.get(index);
        gpu.matvec(
            index, new Float32Array(memory.buffer, x >>> 0, w.cols),
            new Float32Array(memory.buffer, y >>> 0, w.rows));
      },
      odana_backend_row(index, row, out) {
        const {type, cols, bytes, perRow} = rowBytes.get(index);
        new Uint8Array(memory.buffer, rowScratch, perRow)
            .set(bytes.subarray(row * perRow, (row + 1) * perRow));
        api.odana_engine_dequantize(type, rowScratch, cols, out);
      },
      odana_backend_f32(index) {
        if (!f32Pointers.has(index)) {
          const values = f32.get(index);
          const ptr = api.odana_alloc(values.byteLength) >>> 0;
          new Float32Array(memory.buffer, ptr, values.length).set(values);
          f32Pointers.set(index, ptr);
        }
        return f32Pointers.get(index);
      },
    },
  };
  /** Stores one tensor: F32 on the host, others as GPU textures (plus the
   *  raw bytes of token_embd for Row()). */
  function keepTensor(i, name, type, cols, rows, bytes) {
    if (type === GGML_F32) {
      f32.set(i, new Float32Array(bytes.slice().buffer));
      return;
    }
    gpu.upload(i, type, cols, rows, bytes);
    if (name === 'token_embd.weight') {
      rowBytes.set(i, {type, cols, bytes, perRow: bytes.length / rows});
    }
  }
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
    keepTensor(i, name, type, cols, rows, bytes);
    done += bytes.length;
    onProgress({stage: 'weights', done, total, tensor: name});
  }
  const largestRow =
      Math.max(0, ...[...rowBytes.values()].map((r) => r.perRow));
  rowScratch = api.odana_alloc(largestRow) >>> 0;
  const status = api.odana_engine_init(maxContext);
  if (status !== 0) throw new Error(`engine init failed (${status})`);

  const vocabulary = readVocabulary(api, memory);
  const bytesOf = symbolToByte();
  return {
    backendName: 'webgl2',
    renderer: gpu.renderer,
    step: (token, position) => api.odana_engine_step(token, position),
    logits: () => new Float32Array(
                      memory.buffer, api.odana_engine_logits() >>> 0,
                      api.odana_engine_vocab())
                      .slice(),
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
