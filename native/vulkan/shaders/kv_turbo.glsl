// Shared helpers for Hadamard-rotated 4-bit Lloyd-Max KV cache (-DKV_TURBO).
// Layout per 128-dim block (17 uints = 68 bytes = 4.25 bits/element):
//   uint[0]      : float sigma = sqrt(mean(rotated_x^2))
//   uint[1..16]  : 8 x 4-bit N(0,1) Lloyd-Max indices per uint (dims 0..127)
// Requires local_size_x == 32 when WHT / quantization helpers are used;
// shaders that only unpack existing KV blocks define KV_TURBO_UNPACK_ONLY.

const float kTurbo4Centroids[16] = float[16](
    -2.7326, -2.0690, -1.6180, -1.2562,
    -0.9424, -0.6568, -0.3881, -0.1284,
     0.1284,  0.3881,  0.6568,  0.9424,
     1.2562,  1.6180,  2.0690,  2.7326);

vec4 TurboUnpackVec4(uint word, uint hi_half, float sigma) {
  uint s = word >> (hi_half * 16u);
  return vec4(
      kTurbo4Centroids[s & 15u],
      kTurbo4Centroids[(s >> 4u) & 15u],
      kTurbo4Centroids[(s >> 8u) & 15u],
      kTurbo4Centroids[(s >> 12u) & 15u]) * sigma;
}

#ifndef KV_TURBO_UNPACK_ONLY
shared float sh_wht[128];
shared float sh_rms[32];

float TurboSign(uint d) {
  uint h = ((d * 2654435761u) ^ 0x9e3779b9u);
  return ((h & 1u) != 0u) ? 1.0 : -1.0;
}

vec4 TurboSignVec4(uint lane) {
  uint d0 = lane * 4u;
  return vec4(TurboSign(d0), TurboSign(d0 + 1u), TurboSign(d0 + 2u),
              TurboSign(d0 + 3u));
}

void WHT128Shared(uint tid) {
  for (uint h = 1u; h < 128u; h <<= 1u) {
    for (uint pass = 0u; pass < 2u; ++pass) {
      uint p = tid + pass * 32u;
      uint i0 = ((p & ~(h - 1u)) << 1u) + (p & (h - 1u));
      uint i1 = i0 + h;
      float a = sh_wht[i0];
      float b = sh_wht[i1];
      sh_wht[i0] = a + b;
      sh_wht[i1] = a - b;
    }
    barrier();
  }
  const float inv_sqrt128 = 0.08838834764831845;
  for (uint k = 0u; k < 4u; ++k) {
    sh_wht[tid * 4u + k] *= inv_sqrt128;
  }
  barrier();
}

// Forward random-signed orthogonal Walsh-Hadamard transform on 128 dims.
// All 32 lanes in the workgroup must enter uniformly.
vec4 TurboForward128(uint lane, vec4 v) {
  vec4 vs = v * TurboSignVec4(lane);
  uint base = lane * 4u;
  sh_wht[base + 0u] = vs.x;
  sh_wht[base + 1u] = vs.y;
  sh_wht[base + 2u] = vs.z;
  sh_wht[base + 3u] = vs.w;
  barrier();
  WHT128Shared(lane);
  return vec4(sh_wht[base], sh_wht[base + 1u], sh_wht[base + 2u], sh_wht[base + 3u]);
}

// Inverse transform: R^T = diag(sign) * H (since H is symmetric & orthogonal).
vec4 TurboInverse128(uint lane, vec4 v) {
  uint base = lane * 4u;
  sh_wht[base + 0u] = v.x;
  sh_wht[base + 1u] = v.y;
  sh_wht[base + 2u] = v.z;
  sh_wht[base + 3u] = v.w;
  barrier();
  WHT128Shared(lane);
  vec4 out_v = vec4(sh_wht[base], sh_wht[base + 1u], sh_wht[base + 2u], sh_wht[base + 3u]);
  return out_v * TurboSignVec4(lane);
}

// Computes RMS across the 128 dims held in vec4 v (4 per lane), leaving sh_wht untouched.
float TurboRms128(uint lane, vec4 v) {
  sh_rms[lane] = dot(v, v);
  barrier();
  for (uint s = 16u; s > 0u; s >>= 1u) {
    if (lane < s) sh_rms[lane] += sh_rms[lane + s];
    barrier();
  }
  return sqrt(sh_rms[0] / 128.0);
}

uint TurboQuantize4(float x) {
  if (x >= 0.0) {
    if (x >= 1.0993) {
      if (x >= 1.8435) return (x >= 2.4008) ? 15u : 14u;
      return (x >= 1.4371) ? 13u : 12u;
    }
    if (x >= 0.5225) return (x >= 0.7996) ? 11u : 10u;
    return (x >= 0.2583) ? 9u : 8u;
  }
  if (x < -1.0993) {
    if (x < -1.8435) return (x < -2.4008) ? 0u : 1u;
    return (x < -1.4371) ? 2u : 3u;
  }
  if (x < -0.5225) return (x < -0.7996) ? 4u : 5u;
  return (x < -0.2583) ? 6u : 7u;
}

uint TurboPack8(uint base_idx, float inv_sigma) {
  uint w = 0u;
  for (uint k = 0u; k < 8u; ++k) {
    w |= TurboQuantize4(sh_wht[base_idx + k] * inv_sigma) << (4u * k);
  }
  return w;
}
#endif
