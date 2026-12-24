// Elementary functions without libm, for code shared by WASM and native
// builds (WASM has no libc; both builds must compute the same numbers).
//
// What it provides (double precision, constexpr): Exp, Log, Sin, Cos, Pow
// (positive base), Tanh, Erf, Sqrt (compiler builtin; WASM has a sqrt instruction).
// Accuracy: a few ulp for the arguments the models use (|x| < 700 for Exp,
// |x| < 1e4 for Sin/Cos); not for extreme values.
//
// What it leaves to others: vector math (kernels).
//
// Extending: a new function gets a series or a reduction to existing ones,
// plus static_assert checks against known values.

#pragma once

#include <stdint.h>

#include "base/bytes.h"

namespace odana {

inline constexpr double kLn2 = 0.693147180559945309417;
inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kTwoPi = 2 * kPi;
inline constexpr double kExpOverflow = 709.0;    // exp(709) ~ 8e307
inline constexpr double kExpUnderflow = -745.0;  // below the smallest double

/// Square root: the hardware instruction at run time; Newton's method during
/// constant evaluation (the builtin is not constexpr in Clang).
constexpr double Sqrt(double x) {
  if (!__builtin_is_constant_evaluated()) return __builtin_sqrt(x);
  if (!(x > 0)) return 0;
  double y = x > 1 ? x : 1;
  for (int i = 0; i < 100; ++i) y = (y + x / y) / 2;
  return y;
}

/// Nearest integer (ties away from zero) as int64.
constexpr int64_t RoundToInt(double x) {
  return x >= 0 ? int64_t(x + 0.5) : -int64_t(-x + 0.5);
}

/// 2^k for k in [-1022, 1023], built from the exponent bits.
constexpr double PowerOfTwo(int64_t k) {
  return BitCast<double>(uint64_t(k + 1023) << 52);
}

/// e^x: x = k ln2 + r with |r| <= ln2/2, e^r by Taylor series.
constexpr double Exp(double x) {
  if (x > kExpOverflow) return __builtin_inf();
  if (x < kExpUnderflow) return 0;
  const int64_t k = RoundToInt(x / kLn2);
  const double r = x - double(k) * kLn2;
  double term = 1, sum = 1;
  for (int n = 1; n < 20; ++n) {
    term *= r / n;
    sum += term;
  }
  // Split 2^k so each factor stays a normal double.
  return sum * PowerOfTwo(k / 2) * PowerOfTwo(k - k / 2);
}

/// e^x for x <= 0, relative error < 1e-6; below kExpMin it returns
/// e^kExpMin (~1e-38). Branch-free, unlike Exp and std::exp, so a loop of it
/// becomes vector code: x = n ln2 + r with |r| <= ln2 / 2, e^x = 2^n * e^r.
constexpr float ExpNonPositive(float x) {
  constexpr float kExpMin = -87.0f;          // 2^n stays a normal float
  constexpr float kLog2E = 1.44269504f;      // 1 / ln2
  constexpr float kLn2High = 0.693359375f;   // ln2 in two parts: n * kLn2High
  constexpr float kLn2Low = -2.12194440e-4f;  // is exact, the rest is small
  constexpr float kRound = 12582912.0f;  // 1.5 * 2^23: adding it rounds to int
  constexpr int32_t kExponentBias = 127;
  constexpr int32_t kMantissaBits = 23;
  x = x < kExpMin ? kExpMin : x;
  const float shifted = x * kLog2E + kRound;
  const float n = shifted - kRound;
  const float r = (x - n * kLn2High) - n * kLn2Low;
  // Taylor series of e^r to r^6: the next term is below 2e-7 at ln2 / 2.
  float p = 1.0f / 720.0f;
  p = p * r + 1.0f / 120.0f;
  p = p * r + 1.0f / 24.0f;
  p = p * r + 1.0f / 6.0f;
  p = p * r + 0.5f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  const int32_t exponent = BitCast<int32_t>(shifted) -
                           BitCast<int32_t>(kRound) + kExponentBias;
  return p * BitCast<float>(exponent << kMantissaBits);
}
static_assert(ExpNonPositive(0.0f) == 1.0f);
static_assert(ExpNonPositive(-1.0f) > 0.3678790f &&
              ExpNonPositive(-1.0f) < 0.3678799f);
static_assert(ExpNonPositive(-40.0f) > 4.24834e-18f &&
              ExpNonPositive(-40.0f) < 4.24836e-18f);

/// Natural log of x > 0: x = m 2^e with m in [sqrt(1/2), sqrt(2)),
/// log m = 2 atanh((m - 1)/(m + 1)) by series.
constexpr double Log(double x) {
  if (!(x > 0)) return -__builtin_inf();
  const uint64_t bits = BitCast<uint64_t>(x);
  int64_t e = int64_t((bits >> 52) & 0x7FF) - 1023;
  double m =
      BitCast<double>((bits & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull);
  if (m > 1.4142135623730951) {
    m /= 2;
    ++e;
  }
  const double s = (m - 1) / (m + 1);
  const double s2 = s * s;
  double term = s, sum = 0;
  for (int n = 1; n < 40; n += 2) {
    sum += term / n;
    term *= s2;
  }
  return 2 * sum + double(e) * kLn2;
}

/// x^y for x > 0.
constexpr double Pow(double x, double y) { return Exp(y * Log(x)); }

/// x reduced to [-pi, pi].
constexpr double ReduceAngle(double x) {
  return x - double(RoundToInt(x / kTwoPi)) * kTwoPi;
}

/// sin x by Taylor series on the reduced angle.
constexpr double Sin(double x) {
  const double r = ReduceAngle(x);
  double term = r, sum = r;
  for (int n = 1; n < 16; ++n) {
    term *= -r * r / ((2 * n) * (2 * n + 1));
    sum += term;
  }
  return sum;
}

/// cos x by Taylor series on the reduced angle.
constexpr double Cos(double x) {
  const double r = ReduceAngle(x);
  double term = 1, sum = 1;
  for (int n = 1; n < 16; ++n) {
    term *= -r * r / ((2 * n - 1) * (2 * n));
    sum += term;
  }
  return sum;
}

/// tanh x = 1 - 2 / (e^{2x} + 1), saturated beyond |x| > 20.
constexpr double Tanh(double x) {
  constexpr double kSaturate = 20;  // tanh(20) = 1 - 8e-18
  if (x > kSaturate) return 1;
  if (x < -kSaturate) return -1;
  return 1 - 2 / (Exp(2 * x) + 1);
}

/// erf x by its Maclaurin series for |x| < 4 (terms up to ~1e5, so ~1e-11
/// absolute error in double); +-1 beyond (erf 4 = 1 - 1.5e-8, below float
/// resolution near 1).
constexpr double Erf(double x) {
  constexpr double kSaturate = 4;
  constexpr double kTwoOverSqrtPi = 1.12837916709551257390;
  if (x >= kSaturate) return 1;
  if (x <= -kSaturate) return -1;
  // sum_n (-1)^n x^(2n+1) / (n! (2n+1))
  double power = x, sum = x;
  for (int n = 1; n < 90; ++n) {
    power *= -x * x / n;
    sum += power / (2 * n + 1);
  }
  return kTwoOverSqrtPi * sum;
}

/// |a - b| <= tolerance * max(1, |b|).
constexpr bool Near(double a, double b, double tolerance) {
  const double diff = a > b ? a - b : b - a;
  const double scale = b > 1 || b < -1 ? (b > 0 ? b : -b) : 1;
  return diff <= tolerance * scale;
}

// Compile-time checks against known values.
static_assert(Near(Exp(1), 2.718281828459045, 1e-14));
static_assert(Near(Exp(-20), 2.061153622438558e-09, 1e-14));
static_assert(Near(Log(10), 2.302585092994046, 1e-14));
static_assert(Near(Tanh(0.5), 0.46211715726000974, 1e-14));
static_assert(Near(Erf(0.5), 0.5204998778130465, 1e-12));
static_assert(Near(Erf(-2.5), -0.999593047982555, 1e-12));
static_assert(Near(Erf(3.9), 0.9999999652077514, 1e-10));
static_assert(Near(Log(1e6), 13.815510557964274, 1e-14));
static_assert(Near(Pow(1e6, -0.5), 0.001, 1e-13));
static_assert(Near(Sin(1), 0.8414709848078965, 1e-14));
static_assert(Near(Cos(2047), 0.24971525821383958, 1e-11));
static_assert(Near(Sqrt(2), 1.4142135623730951, 2.3e-16));  // 1 ulp

}  // namespace odana
