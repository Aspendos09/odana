/*
 * Scalar JS reference for the Q4 probe kernels (kernels/q4.cpp), used by the
 * page's self-tests before anything is measured.
 *
 * Computes, the obvious way:
 *   quantizeQ8(x: Float32Array n) -> {q: Int8Array n, d: Float32Array n/32},
 *     bit-exact with the kernel: every step rounded to float32 (Math.fround),
 *     ties rounded away from zero (v + 0.5 / v - 0.5, then truncation).
 *   matvecQ4(wq, wd, xq, xd, rows, blocks) -> {out, magnitude} (Float64Array
 *     rows): out[r] = sum_b wd[r,b] * xd[b] * dot(w, x); magnitude = sum
 * |term|, the scale float32 rounding errors are measured against. matmulQ4(...,
 * tokens) -> same, laid out [token * rows + row]. maxRelError(got, expected,
 * magnitude) -> worst |got - expected| / magnitude. makeRng(seed) and
 * randomProblem(...): reproducible test data. Weight layout: 16 bytes per 32
 * values; byte i holds value i (low nibble) and value i + 16 (high nibble),
 * both stored as q + 8.
 *
 * Leaves to others: running the WASM (wasm_kernel.js) and the GPU shaders.
 * The numpy twin of this file is tests/q4_reference.py; tests check the two
 * agree.
 *
 * Extending: a new quant format gets its own matvec<Format> next to matvecQ4
 * with the same {out, magnitude} result.
 */
(function(root) {
'use strict';

const BLOCK = 32;         // values per quant block
const BLOCK_BYTES = 16;   // packed bytes per 4-bit block
const NIBBLE_OFFSET = 8;  // stored nibble = signed weight + 8
const INT8_MAX = 127;     // largest quantized activation magnitude
const NIBBLE_MASK = 0x0f;
const XORSHIFT_DEFAULT = 1;  // xorshift32 must not start at 0
const UINT32_RANGE = 4294967296;
const f32 = Math.fround;

/**
 * Quantizes float32 activations to int8 blocks with one scale per block.
 * x: Float32Array, length a multiple of 32. Returns {q, d}.
 */
function quantizeQ8(x) {
  const blocks = x.length / BLOCK;
  const q = new Int8Array(x.length);
  const d = new Float32Array(blocks);
  for (let b = 0; b < blocks; ++b) {
    let amax = 0;
    for (let i = 0; i < BLOCK; ++i) {
      const v = x[b * BLOCK + i];
      amax = v > amax ? v : (-v > amax ? -v : amax);
    }
    const scale = f32(amax / INT8_MAX);
    const inverse = scale > 0 ? f32(1 / scale) : 0;
    d[b] = scale;
    for (let i = 0; i < BLOCK; ++i) {
      const v = f32(x[b * BLOCK + i] * inverse);
      q[b * BLOCK + i] = Math.trunc(v >= 0 ? f32(v + 0.5) : f32(v - 0.5));
    }
  }
  return {q, d};
}

/**
 * Integer dot product of one packed weight block with 32 int8 activations.
 * packed: Uint8Array; offset: first byte of the block; x: Int8Array; xOffset:
 * first activation. Returns an integer.
 */
function blockDot(packed, offset, x, xOffset) {
  let dot = 0;
  for (let i = 0; i < BLOCK_BYTES; ++i) {
    const byte = packed[offset + i];
    dot += ((byte & NIBBLE_MASK) - NIBBLE_OFFSET) * x[xOffset + i];
    dot += ((byte >> 4) - NIBBLE_OFFSET) * x[xOffset + i + BLOCK_BYTES];
  }
  return dot;
}

/**
 * One token through a Q4 matrix, in float64.
 * wq: Uint8Array rows*blocks*16; wd: Float32Array rows*blocks; xq: Int8Array
 * blocks*32; xd: Float32Array blocks. Returns {out, magnitude} (Float64Array).
 */
function matvecQ4(wq, wd, xq, xd, rows, blocks) {
  const out = new Float64Array(rows);
  const magnitude = new Float64Array(rows);
  for (let r = 0; r < rows; ++r) {
    for (let b = 0; b < blocks; ++b) {
      const block = r * blocks + b;
      const dot = blockDot(wq, block * BLOCK_BYTES, xq, b * BLOCK);
      const term = wd[block] * xd[b] * dot;
      out[r] += term;
      magnitude[r] += Math.abs(term);
    }
  }
  return {out, magnitude};
}

/**
 * Several tokens (xq/xd hold the tokens one after another). Returns {out,
 * magnitude}, each Float64Array tokens*rows laid out [token * rows + row].
 */
function matmulQ4(wq, wd, xq, xd, rows, blocks, tokens) {
  const out = new Float64Array(tokens * rows);
  const magnitude = new Float64Array(tokens * rows);
  const cols = blocks * BLOCK;
  for (let t = 0; t < tokens; ++t) {
    const one = matvecQ4(
        wq, wd, xq.subarray(t * cols, (t + 1) * cols),
        xd.subarray(t * blocks, (t + 1) * blocks), rows, blocks);
    out.set(one.out, t * rows);
    magnitude.set(one.magnitude, t * rows);
  }
  return {out, magnitude};
}

/**
 * Worst error of got against expected, relative to magnitude (sum |term|).
 * Exact zeros count as 0; a nonzero error against magnitude 0 is Infinity.
 */
function maxRelError(got, expected, magnitude) {
  let worst = 0;
  for (let i = 0; i < expected.length; ++i) {
    const error = Math.abs(got[i] - expected[i]);
    if (error === 0) continue;
    worst = Math.max(worst, magnitude[i] > 0 ? error / magnitude[i] : Infinity);
  }
  return worst;
}

/** xorshift32 generator: returns a function giving the next uint32. */
function makeRng(seed) {
  let s = (seed >>> 0) || XORSHIFT_DEFAULT;
  return () => {
    s ^= s << 13;
    s >>>= 0;
    s ^= s >>> 17;
    s ^= s << 5;
    s >>>= 0;
    return s;
  };
}

/** Uniform float in [lo, hi) from rng. */
function uniform(rng, lo, hi) {
  return lo + (hi - lo) * (rng() / UINT32_RANGE);
}

/**
 * A random Q4 problem for self-tests: packed weights, scales and quantized
 * activations for `tokens` tokens, plus the activations dequantized to float32
 * (xFloat, what the GPU shaders read). Scales are typical trained magnitudes.
 */
function randomProblem(rng, rows, blocks, tokens) {
  const cols = blocks * BLOCK;
  const wq =
      new Uint8Array(rows * blocks * BLOCK_BYTES).map(() => rng() & 0xff);
  const wd =
      new Float32Array(rows * blocks).map(() => uniform(rng, 1e-3, 1e-1));
  const xq = new Int8Array(tokens * cols)
                 .map(() => (rng() % (2 * INT8_MAX + 1)) - INT8_MAX);
  const xd = new Float32Array(tokens * blocks).map(() => uniform(rng, 1e-3, 1));
  const xFloat = new Float32Array(tokens * cols);
  for (let i = 0; i < xFloat.length; ++i) {
    xFloat[i] = xq[i] * xd[Math.floor(i / BLOCK)];
  }
  return {wq, wd, xq, xd, xFloat, rows, blocks, tokens};
}

root.OdanaProbe = root.OdanaProbe || {};
root.OdanaProbe.reference = {
  BLOCK,
  BLOCK_BYTES,
  INT8_MAX,
  quantizeQ8,
  matvecQ4,
  matmulQ4,
  maxRelError,
  makeRng,
  uniform,
  randomProblem,
};
})(globalThis);
