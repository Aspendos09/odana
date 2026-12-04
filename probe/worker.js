/*
 * Web Worker body for the CPU measurements. The page builds the worker from a
 * Blob holding wasm_kernel.js followed by this file (no fetch on file://).
 *
 * Protocol: the page posts {id, op, args}; the worker answers {id, result} or
 * {id, error}. Float32Array results are transferred, not copied.
 *   init {wasm: Uint8Array}                       -> true (own WASM instance)
 *   bench_matvec {rows, blocks, seconds, seed}    -> {reps, elapsed_s,
 * bytes_per_rep} bench_matmul {rows, blocks, tokens, seconds, seed}
 *                                                 -> {reps, elapsed_s,
 * flops_per_rep} matvec {wq, wd, xq, xd, rows, blocks}         -> Float32Array
 * rows sync_setup {hidden, layers, phases, seed}     -> true; phases =
 *       [{columnRows, rowBlocks}, ...]: this worker's slice of each phase's
 *       column-split matrix (rows of hidden inputs) and row-split matrix
 *       (hidden outputs, rowBlocks input blocks), ARCHITECTURE.md section 5.1
 *   sync_phase {layer, phase, x: Float32Array hidden} -> partial sum (hidden)
 *   sync_local {layers}                           -> {elapsed_s}: the same work
 *       for one token without any messages (pure compute time)
 *   echo {x}                                      -> x (message round trip)
 *
 * Leaves to others: splitting work and adding up results (cpu.js).
 *
 * Extending: a new op is one more entry in `handlers`; keep results plain data
 * or typed arrays.
 */
(function(root) {
'use strict';

const {Q4Kernel, kernelLayout} = root.OdanaProbe;
const {BLOCK, SCALE_BYTES} = kernelLayout;
const MS_PER_S = 1000;
const FLOPS_PER_MAC = 2;
const FLOAT_BYTES = 4;
const LOCAL_X_VALUE = 0.5;  // input for sync_local; any normal float works

let kernel = null;
let sync = null;  // buffers and per-layer matrices from sync_setup

/**
 * Runs step once to warm up, then repeatedly until `seconds` have passed.
 * Returns {reps, elapsed_s}.
 */
function timeLoop(seconds, step) {
  step();
  const start = performance.now();
  let reps = 0;
  let elapsedMs = 0;
  do {
    step();
    ++reps;
    elapsedMs = performance.now() - start;
  } while (elapsedMs < seconds * MS_PER_S);
  return {reps, elapsed_s: elapsedMs / MS_PER_S};
}

/**
 * One sync phase of one layer: quantize x, this worker's column-split matvec
 * (its output stays local, as attention/DeltaNet input would), then its
 * row-split matvec into the partial-sum buffer.
 */
function runPhase(layer, phase) {
  const p = sync.layers[layer % sync.layers.length][phase];
  kernel.quantize(sync.x, sync.xq, sync.xd, sync.hidden);
  kernel.matvec(
      p.column.wq, p.column.wd, sync.xq, sync.xd, p.columnOut, p.columnRows,
      sync.hiddenBlocks);
  kernel.matvec(
      p.row.wq, p.row.wd, p.local.xq, p.local.xd, sync.partial, sync.hidden,
      p.rowBlocks);
}

/** Allocates one layer's matrices for this worker (see sync_setup). */
function allocLayer(hidden, phases, seed) {
  const hiddenBlocks = hidden / BLOCK;
  return phases.map(
      (phase, i) => ({
        columnRows: phase.columnRows,
        rowBlocks: phase.rowBlocks,
        column:
            kernel.randomMatrix(phase.columnRows, hiddenBlocks, seed + 3 * i),
        columnOut: kernel.alloc(phase.columnRows * FLOAT_BYTES),
        row: kernel.randomMatrix(hidden, phase.rowBlocks, seed + 3 * i + 1),
        local: kernel.randomActivations(phase.rowBlocks, 1, seed + 3 * i + 2),
      }));
}

const handlers = {
  async init({wasm}) {
    kernel = await Q4Kernel.create(wasm);
    return true;
  },

  bench_matvec({rows, blocks, seconds, seed}) {
    kernel.reset();
    const matrix = kernel.randomMatrix(rows, blocks, seed);
    const x = kernel.randomActivations(blocks, 1, seed + 1);
    const out = kernel.alloc(rows * FLOAT_BYTES);
    const timing = timeLoop(
        seconds,
        () =>
            kernel.matvec(matrix.wq, matrix.wd, x.xq, x.xd, out, rows, blocks));
    return {...timing, bytes_per_rep: matrix.bytes};
  },

  bench_matmul({rows, blocks, tokens, seconds, seed}) {
    kernel.reset();
    const matrix = kernel.randomMatrix(rows, blocks, seed);
    const x = kernel.randomActivations(blocks, tokens, seed + 1);
    const out = kernel.alloc(tokens * rows * FLOAT_BYTES);
    const timing = timeLoop(
        seconds,
        () => kernel.matmul(
            matrix.wq, matrix.wd, x.xq, x.xd, out, rows, blocks, tokens));
    return {
      ...timing,
      flops_per_rep: FLOPS_PER_MAC * rows * blocks * BLOCK * tokens,
    };
  },

  matvec({wq, wd, xq, xd, rows, blocks}) {
    kernel.reset();
    const out = kernel.alloc(rows * FLOAT_BYTES);
    kernel.matvec(
        kernel.put(wq), kernel.put(wd), kernel.put(xq), kernel.put(xd), out,
        rows, blocks);
    return kernel.readF32(out, rows);
  },

  sync_setup({hidden, layers, phases, seed}) {
    kernel.reset();
    const hiddenBlocks = hidden / BLOCK;
    sync = {
      hidden,
      hiddenBlocks,
      x: kernel.alloc(hidden * FLOAT_BYTES),
      xq: kernel.alloc(hidden),
      xd: kernel.alloc(hiddenBlocks * SCALE_BYTES),
      partial: kernel.alloc(hidden * FLOAT_BYTES),
      layers: [],
    };
    for (let layer = 0; layer < layers; ++layer) {
      sync.layers.push(allocLayer(hidden, phases, seed + 10 * layer));
    }
    return true;
  },

  sync_phase({layer, phase, x}) {
    kernel.writeF32(sync.x, x);
    runPhase(layer, phase);
    return kernel.readF32(sync.partial, sync.hidden);
  },

  sync_local({layers}) {
    kernel.fillF32(sync.x, sync.hidden, LOCAL_X_VALUE);
    const start = performance.now();
    for (let layer = 0; layer < layers; ++layer) {
      for (let phase = 0; phase < sync.layers[0].length; ++phase) {
        runPhase(layer, phase);
      }
    }
    return {elapsed_s: (performance.now() - start) / MS_PER_S};
  },

  echo({x}) {
    return x;
  },
};

root.onmessage = async (event) => {
  const {id, op, args} = event.data;
  try {
    if (!handlers[op]) throw new Error(`unknown op ${op}`);
    const result = await handlers[op](args);
    const transfer = result instanceof Float32Array ? [result.buffer] : [];
    root.postMessage({id, result}, transfer);
  } catch (error) {
    root.postMessage({id, error: String((error && error.stack) || error)});
  }
};
})(globalThis);
