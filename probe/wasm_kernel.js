/*
 * Q4Kernel: a thin wrapper around one instance of the q4 WASM build
 * (kernels/q4.cpp), shared by the page and its workers (the worker source is
 * this file followed by worker.js).
 *
 * Inputs/outputs: addresses are byte offsets into the instance's own memory
 * (uint32). Matrices use the kernel's block layout: wq = rows*blocks*16 bytes,
 * wd = rows*blocks float32; activations xq = int8 per value, xd = float32 per
 * block. put() copies typed arrays in; readF32() copies results out.
 *
 * Leaves to others: what to compute (cpu.js, worker.js) and checking results
 * (q4_reference.js).
 *
 * Extending: a new kernel export gets a method here with the same argument
 * order as its C++ signature.
 */
(function(root) {
'use strict';

const BLOCK = 32;          // values per quant block
const BLOCK_BYTES = 16;    // packed bytes per 4-bit block
const SCALE_BYTES = 4;     // one float32 scale per block
const BENCH_SCALE = 0.01;  // scales for timing data: normal floats, no NaN
                           // or denormals that would change the speed

class Q4Kernel {
  /** Compiles and instantiates WASM bytes; resolves to a Q4Kernel. */
  static async create(bytes) {
    const {instance} = await WebAssembly.instantiate(bytes, {});
    return new Q4Kernel(instance.exports);
  }

  /** exports: the instance's exports (memory plus the kernel functions). */
  constructor(exports) {
    this.exports = exports;
  }

  /** Reserves nbytes (16-byte aligned); throws when memory cannot grow. */
  alloc(nbytes) {
    const addr = this.exports.alloc(nbytes) >>> 0;
    if (addr === 0) throw new Error(`WASM alloc(${nbytes}) failed`);
    return addr;
  }

  /** Frees every allocation at once. */
  reset() {
    this.exports.reset_heap();
  }

  /** Copies a typed array into fresh memory; returns its address. */
  put(array) {
    const bytes =
        new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
    const addr = this.alloc(bytes.length);
    new Uint8Array(this.exports.memory.buffer, addr, bytes.length).set(bytes);
    return addr;
  }

  /** Copies count float32 values starting at addr out of memory. */
  readF32(addr, count) {
    return new Float32Array(this.exports.memory.buffer, addr, count).slice();
  }

  /** Copies count int8 values starting at addr out of memory. */
  readI8(addr, count) {
    return new Int8Array(this.exports.memory.buffer, addr, count).slice();
  }

  /** Overwrites float32 values at addr with a Float32Array's contents. */
  writeF32(addr, values) {
    new Float32Array(this.exports.memory.buffer, addr, values.length)
        .set(values);
  }

  /** Fills count float32 values at addr with value. */
  fillF32(addr, count, value) {
    new Float32Array(this.exports.memory.buffer, addr, count).fill(value);
  }

  /**
   * A rows x blocks Q4 matrix with random weights and BENCH_SCALE scales, for
   * timing. Returns {wq, wd, bytes} (addresses; bytes read per matvec).
   */
  randomMatrix(rows, blocks, seed) {
    const weightBytes = rows * blocks * BLOCK_BYTES;
    const wq = this.alloc(weightBytes);
    const wd = this.alloc(rows * blocks * SCALE_BYTES);
    this.exports.fill_random(wq, weightBytes, seed);
    this.fillF32(wd, rows * blocks, BENCH_SCALE);
    return {wq, wd, bytes: weightBytes + rows * blocks * SCALE_BYTES};
  }

  /** Random quantized activations for `tokens` tokens: {xq, xd} addresses. */
  randomActivations(blocks, tokens, seed) {
    const values = tokens * blocks * BLOCK;
    const xq = this.alloc(values);
    const xd = this.alloc(tokens * blocks * SCALE_BYTES);
    this.exports.fill_random(xq, values, seed);
    this.fillF32(xd, tokens * blocks, BENCH_SCALE);
    return {xq, xd};
  }

  /** quantize_q8: n floats at x -> int8 at xq, n/32 scales at xd. */
  quantize(x, xq, xd, n) {
    this.exports.quantize_q8(x, xq, xd, n);
  }

  /** matvec_q4: rows float32 results at out. */
  matvec(wq, wd, xq, xd, out, rows, blocks) {
    this.exports.matvec_q4(wq, wd, xq, xd, out, rows, blocks);
  }

  /** matmul_q4: tokens*rows results at out, [token * rows + row]. */
  matmul(wq, wd, xq, xd, out, rows, blocks, tokens) {
    this.exports.matmul_q4(wq, wd, xq, xd, out, rows, blocks, tokens);
  }
}

root.OdanaProbe = root.OdanaProbe || {};
root.OdanaProbe.Q4Kernel = Q4Kernel;
root.OdanaProbe.kernelLayout = {
  BLOCK,
  BLOCK_BYTES,
  SCALE_BYTES
};
})(globalThis);
