// Host-only summary statistics for timing samples (no CUDA dependency, so it
// can be unit-tested with any C++ compiler: see tests/test_stats.cpp).
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace timing {

struct Stats {
  int n = 0;
  double median = NAN, q1 = NAN, q3 = NAN, iqr = NAN;
  double mean = NAN, stdev = NAN, cv = NAN;  // cv = sample stdev / mean
  double min = NAN, max = NAN;
};

// Quantile of an already sorted vector, linear interpolation between order
// statistics (same as numpy's default "linear" method).
inline double quantile_sorted(const std::vector<double>& s, double q) {
  if (s.empty()) return NAN;
  double pos = q * (double)(s.size() - 1);
  size_t lo = (size_t)std::floor(pos), hi = (size_t)std::ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - (double)lo);
}

inline Stats compute_stats(std::vector<double> v) {
  Stats r;
  r.n = (int)v.size();
  if (v.empty()) return r;
  std::sort(v.begin(), v.end());
  r.min = v.front();
  r.max = v.back();
  r.median = quantile_sorted(v, 0.5);
  r.q1 = quantile_sorted(v, 0.25);
  r.q3 = quantile_sorted(v, 0.75);
  r.iqr = r.q3 - r.q1;
  double sum = 0;
  for (double x : v) sum += x;
  r.mean = sum / (double)v.size();
  if (v.size() > 1) {
    double ss = 0;
    for (double x : v) ss += (x - r.mean) * (x - r.mean);
    r.stdev = std::sqrt(ss / (double)(v.size() - 1));
  } else {
    r.stdev = 0;
  }
  r.cv = r.mean != 0 ? r.stdev / r.mean : NAN;
  return r;
}

}  // namespace timing
