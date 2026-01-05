#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "cost.h"
#include "instance.h"

// Loopy min-sum belief propagation on the factor graph of events (nodes) and
// activities (edges).
//
// This is used purely as a heuristic to produce per-event value preferences
// (lower belief => better) that guide the feasibility search / branching.
std::vector<std::array<int64_t, 60>> run_belief_propagation(
    const Instance& inst, const CostTables& cost, int iterations);
