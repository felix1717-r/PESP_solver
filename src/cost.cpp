#include "cost.h"

#include <cstdint>

// For each activity and residue r, pick the cheapest duration with D≡r (mod 60).
// If W>=0, increasing D increases cost => choose the smallest feasible D.
// If W<0, increasing D decreases cost => choose the largest feasible D.
namespace {

int mod60(int v) {
  int r = v % 60;
  if (r < 0) {
    r += 60;
  }
  return r;
}

}  // namespace

CostTables build_costs(const Instance& inst) {
  CostTables tables;
  const int m = static_cast<int>(inst.activities.size());
  tables.best_duration.resize(m);
  tables.cost.resize(m);

  for (int i = 0; i < m; ++i) {
    const auto& act = inst.activities[i];
    int modL = mod60(act.L);
    int modU = mod60(act.U);
    for (int r = 0; r < 60; ++r) {
      int d = 0;
      if (act.W >= 0) {
        int delta = (r - modL + 60) % 60;
        d = act.L + delta;
        if (d > act.U) {
          tables.best_duration[i][r] = -1;
          tables.cost[i][r] = (1LL << 60);
        } else {
          tables.best_duration[i][r] = d;
          // IMPORTANT: compute (d - L) in int64 to avoid 32-bit overflow, which
          // can create bogus negative costs/objectives even when W>=0.
          const int64_t diff =
              static_cast<int64_t>(d) - static_cast<int64_t>(act.L);
          tables.cost[i][r] = diff * static_cast<int64_t>(act.W);
        }
      } else {
        int delta = (modU - r + 60) % 60;
        d = act.U - delta;
        if (d < act.L) {
          tables.best_duration[i][r] = -1;
          tables.cost[i][r] = (1LL << 60);
        } else {
          tables.best_duration[i][r] = d;
          const int64_t diff =
              static_cast<int64_t>(d) - static_cast<int64_t>(act.L);
          tables.cost[i][r] = diff * static_cast<int64_t>(act.W);
        }
      }
    }
  }

  return tables;
}
