// Shared helpers for Hadamard-rotated 4-bit KV cache (-DKV_TURBO):
//   default       : 16-level N(0,1) Lloyd-Max LUT (sigma scale)
//   -DKV_TURBO_D4 : zero-LUT Dual-Shell Conway-Sloane D4 lattice (amax/7 scale)
// Layout per 128-dim block (17 uints = 68 bytes = 4.25 bits/element):
//   uint[0]      : float scale (sigma or amax/7)
//   uint[1..16]  : 8 x 4-bit indices or 2 x 16-bit D4 words per uint
// Requires local_size_x == 32 when WHT / quantization helpers are used;
// shaders that only unpack existing KV blocks define KV_TURBO_UNPACK_ONLY.

#ifdef KV_TURBO_D4
vec4 TurboUnpackVec4(uint word, uint hi_half, float scale) {
  uint s = (word >> (hi_half * 16u)) & 0xFFFFu;
  int u0 = bitfieldExtract(int(s), 0, 4);
  int u1 = bitfieldExtract(int(s), 4, 4);
  int u2 = bitfieldExtract(int(s), 8, 4);
  int q3_hi = bitfieldExtract(int(s), 12, 3);
  int u3 = (q3_hi << 1) | ((u0 ^ u1 ^ u2) & 1);
  float mult = ((s & 0x8000u) != 0u) ? 1.0 : 0.5;
  return vec4(u0, u1, u2, u3) * (scale * mult);
}
#else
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
#endif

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

// Computes max(|x|) across 128 dims held in vec4 v, leaving sh_wht untouched.
float TurboMax128(uint lane, vec4 v) {
  vec4 av = abs(v);
  sh_rms[lane] = max(max(av.x, av.y), max(av.z, av.w));
  barrier();
  for (uint s = 16u; s > 0u; s >>= 1u) {
    if (lane < s) sh_rms[lane] = max(sh_rms[lane], sh_rms[lane + s]);
    barrier();
  }
  return sh_rms[0];
}

#ifdef KV_TURBO_D4
float TurboBlockScale128(uint lane, vec4 v) {
  return TurboMax128(lane, v) * (1.0 / 7.0);
}

// Rounds x to the nearest even-sum D4 lattice point inside [-8..7]^4.
ivec4 D4NearestEven(vec4 x) {
  ivec4 q = ivec4(clamp(round(x), -8.0, 7.0));
  if (((q.x ^ q.y ^ q.z ^ q.w) & 1) == 0) return q;
  float best_cost = 1e30;
  int best_k = 0;
  int best_val = q.x;
  for (int k = 0; k < 4; ++k) {
    int step = (x[k] >= float(q[k])) ? 1 : -1;
    int cand = q[k] + step;
    if (cand < -8 || cand > 7) cand = q[k] - step;
    float cost = abs(x[k] - float(cand)) - abs(x[k] - float(q[k]));
    if (cost < best_cost) {
      best_cost = cost;
      best_k = k;
      best_val = cand;
    }
  }
  q[best_k] = best_val;
  return q;
}

uint D4Pack16(vec4 vn) {
  ivec4 q_hi = D4NearestEven(vn);
  ivec4 q_lo = D4NearestEven(vn * 2.0);
  vec4 d_hi = vec4(q_hi) - vn;
  vec4 d_lo = vec4(q_lo) * 0.5 - vn;
  uint shell = (dot(d_lo, d_lo) <= dot(d_hi, d_hi)) ? 0u : 1u;
  ivec4 q = (shell == 0u) ? q_lo : q_hi;
  int u3_lsb = (q.x ^ q.y ^ q.z) & 1;
  uint u0 = uint(q.x) & 15u;
  uint u1 = uint(q.y) & 15u;
  uint u2 = uint(q.z) & 15u;
  uint q3_hi = uint((q.w - u3_lsb) >> 1) & 7u;
  return u0 | (u1 << 4u) | (u2 << 8u) | (q3_hi << 12u) | (shell << 15u);
}

uint TurboPack8(uint base_idx, float inv_scale) {
  vec4 v0 = vec4(sh_wht[base_idx + 0u], sh_wht[base_idx + 1u],
                 sh_wht[base_idx + 2u], sh_wht[base_idx + 3u]) * inv_scale;
  vec4 v1 = vec4(sh_wht[base_idx + 4u], sh_wht[base_idx + 5u],
                 sh_wht[base_idx + 6u], sh_wht[base_idx + 7u]) * inv_scale;
  return D4Pack16(v0) | (D4Pack16(v1) << 16u);
}
#else
float TurboBlockScale128(uint lane, vec4 v) {
  return TurboRms128(lane, v);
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
#endif
