/*
 * Probe entry point: reads the mode from the URL hash, runs the sections in
 * order (env, cpu, webgl2, webgpu), derives the estimates, and shows the
 * result as a summary table and as JSON for the "JSON kopyala" button.
 *
 * Hash options: (empty) full measurement with Qwen3.5-4B sizes; `quick` small
 * sizes for tests; `sections=cpu,webgl2,webgpu` a subset (env always runs).
 * Output: window.OdanaProbe.result (exactly the JSON shown), and
 * document.body.dataset.state = 'done' when finished. Field meanings:
 * probe/result.schema.json and docs/ARCHITECTURE.md section 10.
 *
 * Leaves to others: every measurement (env.js, cpu.js, webgl2.js, webgpu.js).
 *
 * Extending: a new section is a run function returning its object (never
 * throwing), an entry in SECTIONS and MODES, and a few summary rows.
 */
(function(root) {
'use strict';

const P = root.OdanaProbe;
const SCHEMA_VERSION = 1;
const MS_PER_S = 1000;
const GFLOP = 1e9;
const GB = 1e9;

/** Matrix shapes of one layer, split across workers by cpu.js. */
const SHAPES = {
  // Qwen3.5-4B Gated DeltaNet layer (ARCHITECTURE.md 2.1): W_qkvz 12288 +
  // W_ba 64 rows, W_out 4096 inputs, FFN 9216; attention layers are similar.
  'qwen35-4b': {
    name: 'qwen35-4b',
    hidden: 2560,
    mixerRows: 12352,
    mixerOutCols: 4096,
    ffn: 9216,
    layers: 32,
  },
  quick: {
    name: 'quick',
    hidden: 256,
    mixerRows: 512,
    mixerOutCols: 256,
    ffn: 512,
    layers: 32,
  },
};

/** Distinct worker counts above one, ascending. */
function multiWorkerCounts(counts) {
  return [...new Set(counts.map((c) => Math.max(2, c)))].sort((a, b) => a - b);
}

const MODES = {
  full: {
    cpu: {
      // 65536 x 4096 Q4 weights + scales = 168 MB, larger than any L3 cache.
      bench: {
        matvecRows: 65536,
        matvecBlocks: 128,
        matmulRows: 4096,
        matmulBlocks: 80,
        matmulTokens: 64,
        seconds: 0.5,
      },
      workerCounts: (cores) =>
          multiWorkerCounts([Math.floor(cores / 2), cores]),
      split: {rows: 1024, blocks: 80},
      sync: {shape: SHAPES['qwen35-4b'], residentLayers: 4, tokens: 3},
    },
    webgl2: {
      matvecRows: 16384,
      matvecBlocks: 128,
      matmulRows: 4096,
      matmulBlocks: 80,
      seconds: 0.5,
      drawSeconds: 0.2,
    },
    webgpu: {matvecRows: 16384, matvecBlocks: 128, seconds: 0.5},
  },
  quick: {
    cpu: {
      bench: {
        matvecRows: 256,
        matvecBlocks: 8,
        matmulRows: 64,
        matmulBlocks: 8,
        matmulTokens: 8,
        seconds: 0.02,
      },
      workerCounts: (cores) => multiWorkerCounts([Math.min(cores, 4)]),
      split: {rows: 64, blocks: 8},
      sync: {shape: SHAPES.quick, residentLayers: 2, tokens: 1},
    },
    webgl2: {
      matvecRows: 256,
      matvecBlocks: 8,
      matmulRows: 64,
      matmulBlocks: 8,
      seconds: 0.01,
      drawSeconds: 0.01,
    },
    webgpu: {matvecRows: 256, matvecBlocks: 8, seconds: 0.01},
  },
};

/** Inputs of the estimates (ARCHITECTURE.md sections 3 and 10.2). */
const ESTIMATE = {
  promptTokens: 6000,        // a typical panel prompt
  promptFlopsPerToken: 8e9,  // Qwen3.5-4B, ~2 FLOP per weight
  modelBytes: 2.7e9,         // Qwen3.5-4B Q4_K_M file
};

const SECTIONS = ['cpu', 'webgl2', 'webgpu'];
const SECTION_LABELS = {
  env: 'Ortam',
  cpu: 'CPU çalışanları',
  webgl2: 'WebGL2',
  webgpu: 'WebGPU',
};

/** Mode and sections from a URL hash such as "#quick&sections=webgpu". */
function parseOptions(hash) {
  const params = new URLSearchParams(hash.replace(/^#/, ''));
  const listed = params.get('sections');
  return {
    mode: params.has('quick') ? 'quick' : 'full',
    sections:
        new Set(listed ? listed.split(',').map((s) => s.trim()) : SECTIONS),
  };
}

/** WASM bytes embedded as base64 in <script id=...>. */
function embeddedWasm(id) {
  const text = document.getElementById(id).textContent.trim();
  return Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
}

/** Appends a status line; returns a function updating its detail text. */
function statusLine(label) {
  const item = document.createElement('li');
  item.textContent = label;
  item.dataset.state = 'running';
  document.getElementById('status').append(item);
  return {
    item,
    report: (detail) => (item.textContent = `${label}: ${detail}`),
    finish: (state) => {
      item.textContent = label;
      item.dataset.state = state;
    },
  };
}

/** Line state for a finished section object. */
function sectionState(section) {
  if (section && section.available === false) return 'absent';
  return section && section.error ? 'error' : 'done';
}

/** Runs one section with a status line. */
async function runSection(name, run) {
  const line = statusLine(SECTION_LABELS[name]);
  const section = await run(line.report);
  line.finish(sectionState(section));
  return section;
}

/** Estimates for a Qwen3.5-4B panel turn from the measured speeds. */
function estimates(result) {
  const out = {
    decode_tok_s_cpu: null,
    prompt_6k_s_cpu: null,
    decode_tok_s_webgl2: null,
    prompt_6k_s_webgl2: null,
  };
  const promptFlops = ESTIMATE.promptTokens * ESTIMATE.promptFlopsPerToken;
  const cpu = result.cpu;
  if (cpu && cpu.sync_sim && cpu.sync_sim.token_ms > 0) {
    out.decode_tok_s_cpu = MS_PER_S / cpu.sync_sim.token_ms;
  }
  const bestMatmul =
      cpu ? Math.max(0, ...cpu.runs.map((r) => r.matmul_gflops)) : 0;
  if (bestMatmul > 0) out.prompt_6k_s_cpu = promptFlops / (bestMatmul * GFLOP);
  const gl = result.webgl2;
  if (gl && gl.matvec_gbps > 0) {
    out.decode_tok_s_webgl2 = (gl.matvec_gbps * GB) / ESTIMATE.modelBytes;
  }
  if (gl && gl.matmul4_gflops > 0) {
    out.prompt_6k_s_webgl2 = promptFlops / (gl.matmul4_gflops * GFLOP);
  }
  return out;
}

/** Three significant digits, or a dash for null. */
function number(value, unit) {
  return value === null || value === undefined ?
      '—' :
      `${Number(value).toPrecision(3)}${unit ? ' ' + unit : ''}`;
}

/** Text for a self-test entry. */
function selfTestText(test) {
  if (!test) return '—';
  return test.ok ? `geçti (${number(test.max_rel_error)})` :
                   `KALDI: ${test.error}`;
}

/** [label, value] rows for the summary table. */
function summaryRows(result) {
  const {env, cpu, webgl2, webgpu, estimates: est} = result;
  const rows = [
    ['Çekirdek sayısı', String(env.cores)],
    ['crossOriginIsolated', String(env.cross_origin_isolated)],
    ['WebGL2', env.webgl2.available ? env.webgl2.renderer : 'yok'],
    [
      'WebGPU',
      env.webgpu.available ?
          `${env.webgpu.vendor} ${env.webgpu.architecture}, shader-f16: ${
              env.webgpu.shader_f16}` :
          'yok'
    ],
  ];
  if (cpu) {
    rows.push(['CPU öz test (simd)', selfTestText(cpu.self_test.simd)]);
    rows.push(['CPU öz test (relaxed)', selfTestText(cpu.self_test.relaxed)]);
    for (const run of cpu.runs) {
      rows.push([
        `CPU ${run.build}, ${run.workers} çalışan: matvec / matmul`,
        `${number(run.matvec_gbps, 'GB/s')} / ${
            number(run.matmul_gflops, 'GFLOP/s')}`,
      ]);
    }
    if (cpu.split_check) {
      rows.push(['Bölme denetimi', cpu.split_check.ok ? 'doğru' : 'YANLIŞ']);
    }
    if (cpu.sync_sim) {
      const s = cpu.sync_sim;
      rows.push([
        `Senkronlu token (${s.workers} çalışan, ${s.syncs_per_token} senkron)`,
        `${number(s.token_ms, 'ms')} (hesap ${number(s.compute_ms, 'ms')}, ` +
            `gidiş-dönüş ${number(s.sync_roundtrip_us, 'µs')})`,
      ]);
    }
    if (cpu.error) rows.push(['CPU hatası', cpu.error]);
  }
  if (webgl2) {
    rows.push(['WebGL2 öz test', selfTestText(webgl2.self_test)]);
    rows.push([
      'WebGL2 matvec / matmul (4 token) / çizim',
      `${number(webgl2.matvec_gbps, 'GB/s')} / ${
          number(webgl2.matmul4_gflops, 'GFLOP/s')} / ${
          number(webgl2.draw_us, 'µs')}`,
    ]);
    if (webgl2.error) rows.push(['WebGL2 hatası', webgl2.error]);
  }
  if (webgpu) {
    rows.push(['WebGPU öz test', selfTestText(webgpu.self_test)]);
    rows.push(['WebGPU matvec (f32)', number(webgpu.matvec_f32_gbps, 'GB/s')]);
    if (webgpu.error) rows.push(['WebGPU', webgpu.error]);
  }
  rows.push([
    'Tahmin: CPU çözümleme / 6k prompt',
    `${number(est.decode_tok_s_cpu, 'tok/s')} / ${
        number(est.prompt_6k_s_cpu, 's')}`
  ]);
  rows.push([
    'Tahmin: WebGL2 çözümleme / 6k prompt',
    `${number(est.decode_tok_s_webgl2, 'tok/s')} / ${
        number(est.prompt_6k_s_webgl2, 's')}`
  ]);
  return rows;
}

/** Fills the summary table. */
function renderSummary(result) {
  const table = document.getElementById('summary');
  table.replaceChildren(...summaryRows(result).map(([label, value]) => {
    const row = document.createElement('tr');
    const name = document.createElement('td');
    const cell = document.createElement('td');
    name.textContent = label;
    cell.textContent = value;
    cell.className = 'value';
    row.append(name, cell);
    return row;
  }));
}

/** Copies the JSON text; falls back to selecting it when the API is refused. */
async function copyJson() {
  const pre = document.getElementById('result-json');
  const state = document.getElementById('copy-state');
  try {
    await navigator.clipboard.writeText(pre.textContent);
    state.textContent = 'Kopyalandı.';
  } catch (error) {
    const range = document.createRange();
    range.selectNodeContents(pre);
    const selection = getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    const copied = document.execCommand('copy');
    state.textContent =
        copied ? 'Kopyalandı.' : 'Metin seçildi; Ctrl+C ile kopyalayın.';
  }
}

/**
 * Publishes the result: the JSON round trip turns non-finite numbers into
 * null, so the object, the shown text and the copied text are identical.
 */
function publish(result) {
  const clean = JSON.parse(JSON.stringify(result));
  P.result = clean;
  document.getElementById('result-json').textContent =
      JSON.stringify(clean, null, 2);
  renderSummary(clean);
}

/** Runs the probe (see the file comment). */
async function run() {
  const {mode, sections} = parseOptions(location.hash);
  const config = MODES[mode];
  document.getElementById('mode-note').textContent = mode === 'quick' ?
      'Hızlı mod (#quick): küçük boyutlar, yalnız sayfanın çalıştığını gösterir.' :
      'Tam ölçüm: Qwen3.5-4B boyutları.';
  const startedAt = new Date().toISOString();
  const start = performance.now();
  const relaxed = embeddedWasm('wasm-relaxed');
  const result = {
    schema_version: SCHEMA_VERSION,
    mode,
    started_at: startedAt,
    duration_s: 0,
    env: null,
    cpu: null,
    webgl2: null,
    webgpu: null,
    estimates: null,
  };
  result.env = await runSection('env', () => P.collectEnv(relaxed));
  const wasm = {
    simd: embeddedWasm('wasm-simd'),
    relaxed: result.env.relaxed_simd ? relaxed : null,
  };
  const cpuKernel =
      await P.Q4Kernel.create(wasm.simd);  // GPU self-test reference
  if (sections.has('cpu')) {
    result.cpu = await runSection(
        'cpu',
        (report) => P.runCpu(config.cpu, wasm, result.env.cores, report));
  }
  if (sections.has('webgl2')) {
    result.webgl2 = await runSection(
        'webgl2', (report) => P.runWebgl2(config.webgl2, cpuKernel, report));
  }
  if (sections.has('webgpu')) {
    result.webgpu = await runSection(
        'webgpu', (report) => P.runWebgpu(config.webgpu, cpuKernel, report));
  }
  result.estimates = estimates(result);
  result.duration_s = (performance.now() - start) / MS_PER_S;
  publish(result);
}

document.getElementById('copy-json').addEventListener('click', copyJson);
run()
    .catch((error) => {
      const line = statusLine('Sayfa');
      line.report(String((error && error.stack) || error));
      line.item.dataset.state = 'error';
    })
    .finally(() => (document.body.dataset.state = 'done'));
})(globalThis);
