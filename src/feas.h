#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "instance.h"

// Feasibility phase: finds any assignment of event times t[e] ∈ {0..59} that
// satisfies all activity residue constraints.
//
// This is a small-period CSP (60 values per event). We run AC-3 style pruning on
// a directed arc set (both directions for each activity), then backtrack using
// "minimum remaining values" (MRV). Optionally a per-node preference ordering
// can guide branching towards low objective residues.
struct FeasibilitySolver {
  explicit FeasibilitySolver(const Instance& inst);

  bool solve(std::vector<int>& t, std::mt19937& rng, double time_limit_sec,
             const std::vector<std::array<int64_t, 60>>* preference = nullptr);

 private:
  struct Arc {
    int from = 0;
    int to = 0;
    int activity = 0;
    bool forward = true;
  };

  const Instance& inst_;
  std::vector<Arc> arcs_;
  std::vector<std::vector<int>> arcs_to_;
};
