// Unit test for harness/stats.h. Built and run by tests/test_timing_harness.py.
#include <cmath>
#include <cstdio>
#include <vector>

#include "../harness/stats.h"

static int failures = 0;
static void check(bool ok, const char* what) {
  if (!ok) { printf("FAIL: %s\n", what); ++failures; }
}
static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

int main() {
  // numpy reference: np.percentile([1,2,3,4,5,6,7,8], [25,50,75]) = [2.75, 4.5, 6.25]
  timing::Stats s = timing::compute_stats({8, 1, 7, 2, 6, 3, 5, 4});
  check(s.n == 8, "n");
  check(near(s.median, 4.5), "median even");
  check(near(s.q1, 2.75), "q1");
  check(near(s.q3, 6.25), "q3");
  check(near(s.iqr, 3.5), "iqr");
  check(near(s.mean, 4.5), "mean");
  check(near(s.stdev, std::sqrt(6.0)), "sample stdev");  // var = 42/7 = 6
  check(near(s.cv, std::sqrt(6.0) / 4.5), "cv");
  check(near(s.min, 1) && near(s.max, 8), "min/max");

  timing::Stats odd = timing::compute_stats({3, 1, 2});
  check(near(odd.median, 2), "median odd");

  timing::Stats one = timing::compute_stats({5});
  check(near(one.median, 5) && near(one.stdev, 0) && near(one.cv, 0), "single sample");

  timing::Stats same = timing::compute_stats(std::vector<double>(50, 12.5));
  check(near(same.cv, 0) && near(same.iqr, 0), "constant samples");

  timing::Stats empty = timing::compute_stats({});
  check(empty.n == 0 && std::isnan(empty.median), "empty");

  if (failures == 0) printf("test_stats: all passed\n");
  return failures == 0 ? 0 : 1;
}
