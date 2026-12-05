/*
 * WebGPU section of the probe: the Q4 matrix-vector product as a WGSL compute
 * shader computing in f32 (no shader-f16 needed; docs/ARCHITECTURE.md 5.4).
 *
 * Layout (storage buffers): weights = one vec4<u32> per 16-byte block (the
 * GGUF-like bytes as little-endian words), scales = one f32 per block, x = the
 * Q8 activations dequantized to f32 (vec4 per 4 values), out = one f32 per
 * row. One invocation per output row, workgroups of 64.
 * Input: runWebgpu(config, cpuKernel, report). Output: the `webgpu` object of
 * the result JSON. Never throws: failures land in `error`.
 *
 * Leaves to others: detecting the adapter for the env section (env.js), the
 * CPU kernel used as the self-test reference (wasm_kernel.js).
 *
 * Extending: a 4-token matmul would add a second entry point writing vec4
 * results; a new quant format a new unpack function.
 */
(function(root) {
'use strict';

const P = root.OdanaProbe;
const ref = P.reference;
const {BLOCK, BLOCK_BYTES, SCALE_BYTES} = P.kernelLayout;

const WORKGROUP_SIZE = 64;  // invocations per workgroup (one row per group)
const MAX_GROUPS_PER_DIM = 65535;  // WebGPU maxComputeWorkgroupsPerDimension
const SELF_TEST = {
  seed: 20261206,
  rows: 37,
  blocks: 5
};
const GPU_TOLERANCE = 1e-4;   // float order + dequantized x vs CPU kernel
const MAX_DISPATCHES = 4096;  // cap on dispatches per timing batch
const UNIFORM_BYTES = 16;     // Params padded to 16 bytes
const GB = 1e9;
const MS_PER_S = 1000;

const SHADER = `
struct Params {
  rows: u32,
  blocks: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_rows: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

// Byte k of word w holds value k (low nibble) and value k + 16 (high nibble),
// stored as q + 8.
fn low_nibbles(w: u32) -> vec4<f32> {
  return vec4<f32>(vec4<u32>(w, w >> 8u, w >> 16u, w >> 24u) & vec4<u32>(15u)) -
         vec4<f32>(8.0);
}
fn high_nibbles(w: u32) -> vec4<f32> {
  return vec4<f32>(vec4<u32>(w >> 4u, w >> 12u, w >> 20u, w >> 28u) & vec4<u32>(15u)) -
         vec4<f32>(8.0);
}

var<workgroup> partial: array<f32, ${WORKGROUP_SIZE}>;

// One workgroup per output row: invocation i reads blocks i, i + 64, ...,
// so neighbouring invocations read neighbouring 16-byte blocks (coalesced),
// then the 64 partial sums are added in a tree in workgroup memory.
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let row = group.x + group.y * ${MAX_GROUPS_PER_DIM}u;
  var acc = 0.0;
  for (var b = lane; row < params.rows && b < params.blocks; b += ${
    WORKGROUP_SIZE}u) {
    let index = row * params.blocks + b;
    let w = weights[index];
    let x0 = b * 8u;
    let d = dot(low_nibbles(w.x), x[x0]) + dot(low_nibbles(w.y), x[x0 + 1u]) +
            dot(low_nibbles(w.z), x[x0 + 2u]) + dot(low_nibbles(w.w), x[x0 + 3u]) +
            dot(high_nibbles(w.x), x[x0 + 4u]) + dot(high_nibbles(w.y), x[x0 + 5u]) +
            dot(high_nibbles(w.z), x[x0 + 6u]) + dot(high_nibbles(w.w), x[x0 + 7u]);
    acc += scales[index] * d;
  }
  partial[lane] = acc;
  workgroupBarrier();
  for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      partial[lane] += partial[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u && row < params.rows) {
    out_rows[row] = partial[0];
  }
}`;

/** A WebGPU device with the Q4 matvec pipeline. */
class GpuQ4 {
  constructor(device) {
    this.device = device;
    this.pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({code: SHADER}),
        entryPoint: 'main'
      },
    });
  }

  /** A buffer initialised with a typed array's bytes. */
  buffer(data, usage) {
    const buffer = this.device.createBuffer(
        {size: Math.max(data.byteLength, 4), usage, mappedAtCreation: true});
    new Uint8Array(buffer.getMappedRange())
        .set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
    buffer.unmap();
    return buffer;
  }

  /** Uploads one problem (Q4 matrix + f32 activations); returns a job. */
  prepare(wq, wd, xFloat, rows, blocks) {
    const STORAGE = GPUBufferUsage.STORAGE;
    const params = new Uint32Array(UNIFORM_BYTES / 4);
    params.set([rows, blocks]);
    const buffers = [
      this.buffer(wq, STORAGE),
      this.buffer(wd, STORAGE),
      this.buffer(xFloat, STORAGE),
      this.device.createBuffer(
          {size: rows * 4, usage: STORAGE | GPUBufferUsage.COPY_SRC}),
      this.buffer(params, GPUBufferUsage.UNIFORM),
    ];
    const bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries:
          buffers.map((buffer, binding) => ({binding, resource: {buffer}})),
    });
    return {bindGroup, buffers, out: buffers[3], rows, blocks};
  }

  /** Queues `count` matvecs of a job in one compute pass. */
  dispatch(job, count) {
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, job.bindGroup);
    // One workgroup per row, folded into 2D past the per-dimension limit.
    const x = Math.min(job.rows, MAX_GROUPS_PER_DIM);
    const y = Math.ceil(job.rows / MAX_GROUPS_PER_DIM);
    for (let i = 0; i < count; ++i) pass.dispatchWorkgroups(x, y);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  /** Resolves when the queued work has finished. */
  finish() {
    return this.device.queue.onSubmittedWorkDone();
  }

  /** Copies a job's output back: Float32Array rows. */
  async read(job) {
    const size = job.rows * 4;
    const staging = this.device.createBuffer(
        {size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(job.out, 0, staging, 0, size);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(staging.getMappedRange()).slice();
    staging.unmap();
    staging.destroy();
    return data;
  }

  release(job) {
    for (const buffer of job.buffers) buffer.destroy();
  }
}

/**
 * Compares the shader with the CPU kernel. Returns {ok, max_rel_error, error}.
 */
async function selfTest(gpu, cpuKernel) {
  const {rows, blocks} = SELF_TEST;
  const p = ref.randomProblem(ref.makeRng(SELF_TEST.seed), rows, blocks, 1);
  cpuKernel.reset();
  const out = cpuKernel.alloc(rows * 4);
  cpuKernel.matvec(
      cpuKernel.put(p.wq), cpuKernel.put(p.wd), cpuKernel.put(p.xq),
      cpuKernel.put(p.xd), out, rows, blocks);
  const want = ref.matvecQ4(p.wq, p.wd, p.xq, p.xd, rows, blocks);

  const job = gpu.prepare(p.wq, p.wd, p.xFloat, rows, blocks);
  gpu.dispatch(job, 1);
  const got = await gpu.read(job);
  gpu.release(job);

  const maxRel =
      ref.maxRelError(got, cpuKernel.readF32(out, rows), want.magnitude);
  const ok = maxRel <= GPU_TOLERANCE;
  return {
    ok,
    max_rel_error: maxRel,
    error: ok ? null : `shader error ${maxRel} > ${GPU_TOLERANCE}`,
  };
}

/** matvec speed in GB/s (weights + scales read per product). */
async function benchMatvec(
    gpu, {matvecRows: rows, matvecBlocks: blocks, seconds}) {
  const p = ref.randomProblem(ref.makeRng(SELF_TEST.seed + 1), rows, blocks, 1);
  const job = gpu.prepare(p.wq, p.wd, p.xFloat, rows, blocks);
  gpu.dispatch(job, 1);
  await gpu.finish();
  let perDispatch = 0;
  for (let count = 1;; count *= 2) {
    const start = performance.now();
    gpu.dispatch(job, count);
    await gpu.finish();
    const elapsed = (performance.now() - start) / MS_PER_S;
    perDispatch = elapsed / count;
    if (elapsed >= seconds || count >= MAX_DISPATCHES) break;
  }
  gpu.release(job);
  return (rows * blocks * (BLOCK_BYTES + SCALE_BYTES)) / perDispatch / GB;
}

/** The webgpu section (see the file comment). */
async function runWebgpu(config, cpuKernel, report) {
  const result = {
    available: false,
    self_test: null,
    matvec_f32_gbps: null,
    error: null,
  };
  let device = null;
  try {
    if (!navigator.gpu) {
      result.error = 'navigator.gpu missing (WebGPU off or unsupported)';
      return result;
    }
    const adapter = await navigator.gpu.requestAdapter(
        {powerPreference: 'high-performance'});
    if (!adapter) {
      result.error = 'no WebGPU adapter';
      return result;
    }
    result.available = true;
    device = await adapter.requestDevice();
    const gpu = new GpuQ4(device);
    report('öz test');
    result.self_test = await selfTest(gpu, cpuKernel);
    if (!result.self_test.ok) {
      result.error = 'self-test failed; nothing measured';
      return result;
    }
    report('matvec (f32)');
    result.matvec_f32_gbps = await benchMatvec(gpu, config);
  } catch (error) {
    result.error = String((error && error.message) || error);
  } finally {
    if (device) device.destroy();
  }
  return result;
}

P.runWebgpu = runWebgpu;
})(globalThis);
