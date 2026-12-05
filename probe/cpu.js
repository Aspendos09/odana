/*
 * CPU section of the probe: self-tests both WASM builds, then measures Q4
 * matvec/matmul speed with 1 and N Web Workers, checks that splitting work
 * across workers gives the right answer, and simulates one decoding token of
 * Qwen3.5-4B with two syncs per layer (docs/ARCHITECTURE.md sections 5.1, 10).
 *
 * Input: runCpu(config, wasm {simd: Uint8Array, relaxed: Uint8Array|null},
 * cores, report(text)). Output: the `cpu` object of the result JSON
 * (probe/result.schema.json). Never throws: failures land in `error`.
 * Units: GB = 1e9 bytes, GFLOP = 1e9 FLOP, ms, us.
 *
 * Leaves to others: the kernels (wasm_kernel.js, worker.js) and the scalar
 * reference (q4_reference.js).
 *
 * Extending: a new CPU measurement is a worker op (worker.js) plus a function
 * here that splits the work with splitRange and adds a field to the result.
 */
(function(root) {
'use strict';

const P = root.OdanaProbe;
const ref = P.reference;
const {BLOCK, BLOCK_BYTES} = P.kernelLayout;

const SEED = 20261204;
const SELF_TEST = {
  rows: 37,
  blocks: 5,
  tokens: 4,
  quantizeBlocks: 6
};
const SELF_TEST_X_RANGE = 4;  // activations in [-4, 4): a few blocks' worth
const CPU_TOLERANCE = 1e-5;   // float32 summation error / sum |terms|
const SYNC_PHASES = 2;        // after the mixer and after the FFN
const GB = 1e9;
const GFLOP = 1e9;
const MS_PER_S = 1000;
const US_PER_MS = 1000;

/** Half-open range [start, end) of part k when total items go to `parts`. */
function splitRange(total, parts, k) {
  return [
    Math.floor((total * k) / parts),
    Math.floor((total * (k + 1)) / parts),
  ];
}

/** Length of part k (see splitRange). */
function splitLength(total, parts, k) {
  const [start, end] = splitRange(total, parts, k);
  return end - start;
}

/** True when two typed arrays hold the same values. */
function arraysEqual(a, b) {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

/** Sum of an array of numbers. */
function sum(values) {
  return values.reduce((total, v) => total + v, 0);
}

/**
 * Columns [b0, b1) of every row of a row-major (rows x blocks*per) array:
 * a worker's share when the reduction is split across workers.
 */
function sliceBlocks(array, rows, blocks, b0, b1, per) {
  const width = (b1 - b0) * per;
  const out = new array.constructor(rows * width);
  for (let r = 0; r < rows; ++r) {
    out.set(
        array.subarray((r * blocks + b0) * per, (r * blocks + b1) * per),
        r * width);
  }
  return out;
}

/** Web Workers with their own WASM instance, addressed by index. */
class WorkerPool {
  /**
   * Starts `count` workers from the page's inline sources and instantiates
   * wasmBytes in each. Resolves to the pool.
   */
  static async create(count, wasmBytes) {
    const source = ['src-wasm-kernel', 'src-worker']
                       .map((id) => document.getElementById(id).textContent)
                       .join('\n');
    const url =
        URL.createObjectURL(new Blob([source], {type: 'text/javascript'}));
    const workers = Array.from({length: count}, () => new Worker(url));
    const pool = new WorkerPool(workers, url);
    try {
      await pool.all(() => ['init', {wasm: wasmBytes}]);
    } catch (error) {
      pool.terminate();
      throw error;
    }
    return pool;
  }

  constructor(workers, url) {
    this.workers = workers;
    this.url = url;
    this.nextId = 1;
    this.pending = new Map();
    for (const worker of workers) {
      worker.onmessage = (event) => this.settle(event.data);
      worker.onerror = (event) =>
          this.failAll(new Error(`worker error: ${event.message}`));
    }
  }

  get size() {
    return this.workers.length;
  }

  /** Resolves or rejects the call a worker answered. */
  settle({id, result, error}) {
    const call = this.pending.get(id);
    if (!call) return;
    this.pending.delete(id);
    if (error) {
      call.reject(new Error(error));
    } else {
      call.resolve(result);
    }
  }

  /** Sends op to worker k; resolves to its result. */
  call(k, op, args) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, {resolve, reject});
      this.workers[k].postMessage({id, op, args});
    });
  }

  /** Calls every worker; make(k) returns [op, args]. Resolves to results. */
  all(make) {
    return Promise.all(this.workers.map((_, k) => {
      const [op, args] = make(k);
      return this.call(k, op, args);
    }));
  }

  /** Rejects every call still waiting. */
  failAll(error) {
    for (const call of this.pending.values()) call.reject(error);
    this.pending.clear();
  }

  terminate() {
    for (const worker of this.workers) worker.terminate();
    URL.revokeObjectURL(this.url);
    this.failAll(new Error('worker pool terminated'));
  }
}

/**
 * Self-test of one WASM build on the main thread against the JS reference:
 * quantize_q8 bit-exact, matvec and matmul within CPU_TOLERANCE.
 * Returns {ok, max_rel_error, error}.
 */
async function selfTestBuild(bytes) {
  try {
    const kernel = await P.Q4Kernel.create(bytes);
    const rng = ref.makeRng(SEED);
    const quantizeExact = selfTestQuantize(kernel, rng);
    const maxRel = selfTestMatrix(kernel, rng);
    const ok = quantizeExact && maxRel <= CPU_TOLERANCE;
    let error = null;
    if (!quantizeExact)
      error = 'quantize_q8 differs from the JS reference';
    else if (!ok)
      error = `matvec/matmul error ${maxRel} > ${CPU_TOLERANCE}`;
    return {ok, max_rel_error: maxRel, error};
  } catch (error) {
    return {ok: false, max_rel_error: null, error: String(error)};
  }
}

/** quantize_q8 on random blocks plus an all-zero block; true if bit-exact. */
function selfTestQuantize(kernel, rng) {
  const n = SELF_TEST.quantizeBlocks * BLOCK;
  const x = new Float32Array(n).map(
      (_, i) => i < BLOCK ?
          0 :
          ref.uniform(rng, -SELF_TEST_X_RANGE, SELF_TEST_X_RANGE));
  kernel.reset();
  const xq = kernel.alloc(n);
  const xd = kernel.alloc(SELF_TEST.quantizeBlocks * 4);
  kernel.quantize(kernel.put(x), xq, xd, n);
  const want = ref.quantizeQ8(x);
  return arraysEqual(kernel.readI8(xq, n), want.q) &&
      arraysEqual(kernel.readF32(xd, SELF_TEST.quantizeBlocks), want.d);
}

/** matvec and matmul on a random problem; returns the worst relative error. */
function selfTestMatrix(kernel, rng) {
  const {rows, blocks, tokens} = SELF_TEST;
  const cols = blocks * BLOCK;
  const p = ref.randomProblem(rng, rows, blocks, tokens);
  kernel.reset();
  const wq = kernel.put(p.wq);
  const wd = kernel.put(p.wd);
  const xq = kernel.put(p.xq);
  const xd = kernel.put(p.xd);
  const one = kernel.alloc(rows * 4);
  const many = kernel.alloc(tokens * rows * 4);
  kernel.matvec(wq, wd, xq, xd, one, rows, blocks);
  kernel.matmul(wq, wd, xq, xd, many, rows, blocks, tokens);
  const wantOne = ref.matvecQ4(
      p.wq, p.wd, p.xq.subarray(0, cols), p.xd.subarray(0, blocks), rows,
      blocks);
  const wantMany = ref.matmulQ4(p.wq, p.wd, p.xq, p.xd, rows, blocks, tokens);
  return Math.max(
      ref.maxRelError(
          kernel.readF32(one, rows), wantOne.out, wantOne.magnitude),
      ref.maxRelError(
          kernel.readF32(many, tokens * rows), wantMany.out,
          wantMany.magnitude));
}

/**
 * matvec and matmul speed with the pool's workers sharing one matrix by
 * output rows. Returns {build, workers, matvec_gbps, matmul_gflops}.
 */
async function benchRun(pool, build, bench) {
  const n = pool.size;
  const matvec = await pool.all((k) => ['bench_matvec', {
                                  rows: splitLength(bench.matvecRows, n, k),
                                  blocks: bench.matvecBlocks,
                                  seconds: bench.seconds,
                                  seed: SEED + k,
                                }]);
  const matmul = await pool.all((k) => ['bench_matmul', {
                                  rows: splitLength(bench.matmulRows, n, k),
                                  blocks: bench.matmulBlocks,
                                  tokens: bench.matmulTokens,
                                  seconds: bench.seconds,
                                  seed: SEED + k,
                                }]);
  return {
    build,
    workers: n,
    matvec_gbps:
        sum(matvec.map((r) => (r.bytes_per_rep * r.reps) / r.elapsed_s)) / GB,
    matmul_gflops:
        sum(matmul.map((r) => (r.flops_per_rep * r.reps) / r.elapsed_s)) /
        GFLOP,
  };
}

/**
 * Splits one random matrix across the pool two ways and compares with one
 * worker: by output rows (must be bit-identical) and by input blocks with the
 * partial sums added on the main thread (within CPU_TOLERANCE).
 */
async function splitCheck(pool, {rows, blocks}) {
  const n = pool.size;
  const p = ref.randomProblem(ref.makeRng(SEED + 1), rows, blocks, 1);
  const single = await pool.call(0, 'matvec', {
    wq: p.wq,
    wd: p.wd,
    xq: p.xq,
    xd: p.xd,
    rows,
    blocks,
  });

  const byRows = await pool.all((k) => {
    const [r0, r1] = splitRange(rows, n, k);
    return [
      'matvec', {
        wq: p.wq.slice(r0 * blocks * BLOCK_BYTES, r1 * blocks * BLOCK_BYTES),
        wd: p.wd.slice(r0 * blocks, r1 * blocks),
        xq: p.xq,
        xd: p.xd,
        rows: r1 - r0,
        blocks,
      }
    ];
  });
  const joined = new Float32Array(rows);
  byRows.forEach((part, k) => joined.set(part, splitRange(rows, n, k)[0]));

  const byBlocks = await pool.all((k) => {
    const [b0, b1] = splitRange(blocks, n, k);
    return [
      'matvec', {
        wq: sliceBlocks(p.wq, rows, blocks, b0, b1, BLOCK_BYTES),
        wd: sliceBlocks(p.wd, rows, blocks, b0, b1, 1),
        xq: p.xq.slice(b0 * BLOCK, b1 * BLOCK),
        xd: p.xd.slice(b0, b1),
        rows,
        blocks: b1 - b0,
      }
    ];
  });
  const reduced = new Float64Array(rows);
  for (const part of byBlocks) part.forEach((v, r) => (reduced[r] += v));
  const want = ref.matvecQ4(p.wq, p.wd, p.xq, p.xd, rows, blocks);
  const rowSplitError = ref.maxRelError(reduced, want.out, want.magnitude);

  const columnEqual = arraysEqual(joined, single);
  return {
    workers: n,
    column_split_equal: columnEqual,
    row_split_max_rel_error: rowSplitError,
    ok: columnEqual && rowSplitError <= CPU_TOLERANCE,
  };
}

/**
 * Adds the workers' partial sums to the residual x in place and rescales it
 * to unit RMS (stands in for RMSNorm, keeps values bounded over 64 syncs).
 * Plain indexed loops on one preallocated buffer: no per-element closures,
 * no new arrays, so the measured sync time is not inflated by JS overhead.
 */
function addPartials(x, partials) {
  const n = x.length;
  for (let k = 0; k < partials.length; ++k) {
    const part = partials[k];
    for (let i = 0; i < n; ++i) x[i] += part[i];
  }
  let squares = 0;
  for (let i = 0; i < n; ++i) squares += x[i] * x[i];
  const rms = Math.sqrt(squares / n);
  if (rms > 0) {
    const inverse = 1 / rms;
    for (let i = 0; i < n; ++i) x[i] *= inverse;
  }
}

/**
 * One decoding token of `shape` split across the pool, with 2 syncs per
 * layer. Returns the sync_sim object of the result JSON.
 */
async function syncSim(pool, build, {shape, residentLayers, tokens}) {
  const n = pool.size;
  const syncs = shape.layers * SYNC_PHASES;
  await pool.all((k) => ['sync_setup', {
                   hidden: shape.hidden,
                   layers: residentLayers,
                   seed: SEED + 100 * k,
                   phases: [
                     {
                       columnRows: splitLength(shape.mixerRows, n, k),
                       rowBlocks: splitLength(shape.mixerOutCols / BLOCK, n, k),
                     },
                     {
                       columnRows: splitLength(2 * shape.ffn, n, k),
                       rowBlocks: splitLength(shape.ffn / BLOCK, n, k),
                     },
                   ],
                 }]);
  const rng = ref.makeRng(SEED + 2);
  const x0 = new Float32Array(shape.hidden).map(() => ref.uniform(rng, -1, 1));

  await pool.all(() => ['echo', {x: x0}]);
  let start = performance.now();
  for (let i = 0; i < syncs; ++i) await pool.all(() => ['echo', {x: x0}]);
  const roundtripMs = (performance.now() - start) / syncs;

  // postMessage copies x, so updating it in place after sending is safe.
  const x = new Float32Array(shape.hidden);
  let reduceMs = 0;
  const token = async () => {
    x.set(x0);
    for (let layer = 0; layer < shape.layers; ++layer) {
      for (let phase = 0; phase < SYNC_PHASES; ++phase) {
        const partials =
            await pool.all(() => ['sync_phase', {layer, phase, x}]);
        const reduceStart = performance.now();
        addPartials(x, partials);
        reduceMs += performance.now() - reduceStart;
      }
    }
  };
  await token();  // warm-up
  reduceMs = 0;
  start = performance.now();
  for (let t = 0; t < tokens; ++t) await token();
  const tokenMs = (performance.now() - start) / tokens;

  const local = await pool.all(() => ['sync_local', {layers: shape.layers}]);
  return {
    build,
    workers: n,
    shape: shape.name,
    layers: shape.layers,
    syncs_per_token: syncs,
    token_ms: tokenMs,
    compute_ms: Math.max(...local.map((r) => r.elapsed_s)) * MS_PER_S,
    sync_roundtrip_us: roundtripMs * US_PER_MS,
    reduce_ms: reduceMs / tokens,
  };
}

/** Runs benchRun in a fresh pool of `count` workers. */
async function benchWithPool(count, bytes, build, bench) {
  const pool = await WorkerPool.create(count, bytes);
  try {
    return await benchRun(pool, build, bench);
  } finally {
    pool.terminate();
  }
}

/** The CPU section (see the file comment). */
async function runCpu(config, wasm, cores, report) {
  const result = {
    self_test: {simd: null, relaxed: null},
    runs: [],
    split_check: null,
    sync_sim: null,
    error: null,
  };
  try {
    report('öz test');
    result.self_test.simd = await selfTestBuild(wasm.simd);
    if (wasm.relaxed)
      result.self_test.relaxed = await selfTestBuild(wasm.relaxed);
    const builds = ['simd', 'relaxed'].filter(
        (b) => result.self_test[b] && result.self_test[b].ok);
    if (builds.length === 0) {
      result.error = 'no WASM build passed its self-test; nothing measured';
      return result;
    }
    for (const build of builds) {
      report(`${build}, 1 çalışan`);
      result.runs.push(
          await benchWithPool(1, wasm[build], build, config.bench));
    }
    const best =
        result.runs.reduce((a, b) => b.matvec_gbps > a.matvec_gbps ? b : a)
            .build;
    const counts = config.workerCounts(cores);
    for (const count of counts.slice(0, -1)) {
      report(`${best}, ${count} çalışan`);
      result.runs.push(
          await benchWithPool(count, wasm[best], best, config.bench));
    }
    const largest = counts[counts.length - 1];
    report(`${best}, ${largest} çalışan, bölme ve senkron`);
    const pool = await WorkerPool.create(largest, wasm[best]);
    try {
      result.runs.push(await benchRun(pool, best, config.bench));
      result.split_check = await splitCheck(pool, config.split);
      result.sync_sim = await syncSim(pool, best, config.sync);
    } finally {
      pool.terminate();
    }
  } catch (error) {
    result.error = String((error && error.message) || error);
  }
  return result;
}

P.WorkerPool = WorkerPool;
P.runCpu = runCpu;
})(globalThis);
