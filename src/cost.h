#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "instance.h"

// Per-activity residue costs derived from the verifier objective:
//   Objective = Σ (D[a] - L[a]) * W[a]
//
// For each activity and residue r, we choose a concrete duration D in [L,U]
// with D mod 60 = r that minimizes the above contribution (ties don't matter).
struct CostTables {
  std::vector<std::array<int, 60>> best_duration;
  std::vector<std::array<int64_t, 60>> cost;
};

CostTables build_costs(const Instance& inst);
