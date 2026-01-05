#pragma once

#include <cstdint>
#include <vector>

#include "cost.h"
#include "instance.h"

// "Ignore ladder": build a small sequence of relaxed cost tables by zeroing the
// costs of selected "free" arcs (arcs whose residue is unconstrained, i.e. all
// residues are allowed). This can make the early search easier; we later
// re-evaluate solutions under the true cost.
struct IgnoreLevel {
  CostTables cost;
  std::vector<int> ignored_edges;
};

struct IgnoreLadder {
  std::vector<IgnoreLevel> levels;
};

IgnoreLadder build_ignore_ladder(const Instance& master, const CostTables& cost,
                                 int levels, int64_t weight_budget);
