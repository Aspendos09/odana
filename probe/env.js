/*
 * Environment section of the probe: what this browser and machine offer.
 *
 * Output: collectEnv(relaxedWasm) resolves to the `env` object of the result
 * JSON (probe/result.schema.json): user agent, cores, crossOriginIsolated,
 * SharedArrayBuffer, relaxed SIMD, WebGL2 renderer and limits, WebGPU adapter
 * and shader-f16. Never throws; what cannot be read is null or false.
 *
 * Leaves to others: measuring anything (cpu.js, webgl2.js, webgpu.js).
 *
 * Extending: a new field goes into the matching object here, the schema and
 * docs/ARCHITECTURE.md section 10.3.
 */
(function(root) {
'use strict';

/** WebGL2 renderer, vendor and the limits the shaders depend on. */
function webgl2Info() {
  const info = {
    available: false,
    renderer: null,
    vendor: null,
    max_texture_size: null,
    color_buffer_float: false,
  };
  const gl = document.createElement('canvas').getContext('webgl2');
  if (!gl) return info;
  info.available = true;
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  info.renderer = String(
      gl.getParameter(debug ? debug.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
  info.vendor =
      String(gl.getParameter(debug ? debug.UNMASKED_VENDOR_WEBGL : gl.VENDOR));
  info.max_texture_size = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  info.color_buffer_float = Boolean(gl.getExtension('EXT_color_buffer_float'));
  // Browsers cap live WebGL contexts; free this one for the measurement.
  const lose = gl.getExtension('WEBGL_lose_context');
  if (lose) lose.loseContext();
  return info;
}

/** String or null. */
function stringOrNull(value) {
  return typeof value === 'string' ? value : null;
}

/** WebGPU adapter description and shader-f16 support. */
async function webgpuInfo() {
  const info = {
    available: false,
    vendor: null,
    architecture: null,
    description: null,
    is_fallback: null,
    shader_f16: false,
  };
  try {
    if (!navigator.gpu) return info;
    const adapter = await navigator.gpu.requestAdapter(
        {powerPreference: 'high-performance'});
    if (!adapter) return info;
    info.available = true;
    const details = adapter.info ||
        (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
    info.vendor = stringOrNull(details.vendor);
    info.architecture = stringOrNull(details.architecture);
    info.description = stringOrNull(details.description);
    const fallback = typeof details.isFallbackAdapter === 'boolean' ?
        details.isFallbackAdapter :
        adapter.isFallbackAdapter;
    info.is_fallback = typeof fallback === 'boolean' ? fallback : null;
    info.shader_f16 =
        Boolean(adapter.features && adapter.features.has('shader-f16'));
  } catch (error) {
    // An adapter that cannot describe itself is reported as far as we got.
  }
  return info;
}

/** The env section (see the file comment). */
async function collectEnv(relaxedWasm) {
  return {
    user_agent: navigator.userAgent,
    platform: (navigator.userAgentData && navigator.userAgentData.platform) ||
        navigator.platform || '',
    cores: navigator.hardwareConcurrency || 1,
    device_memory_gb: typeof navigator.deviceMemory === 'number' ?
        navigator.deviceMemory :
        null,
    cross_origin_isolated: Boolean(root.crossOriginIsolated),
    shared_array_buffer: typeof SharedArrayBuffer !== 'undefined',
    relaxed_simd: Boolean(relaxedWasm) && WebAssembly.validate(relaxedWasm),
    webgl2: webgl2Info(),
    webgpu: await webgpuInfo(),
  };
}

root.OdanaProbe = root.OdanaProbe || {};
root.OdanaProbe.collectEnv = collectEnv;
})(globalThis);
