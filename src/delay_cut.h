#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "cost.h"
#include "instance.h"
#include "search.h"

// "Delay cut" move: pick a delay d and a node subset S, then shift all nodes in
// S by +d (mod 60). This changes the residues of boundary edges only, so the
// cost delta can be evaluated quickly.
//
// We search for a good subset using an FM-style (Fiduccia–Mattheyses) local
// improvement on a 2-way partition. This provides occasional large, structured
// moves to escape local minima.
struct DelayCutOptions {
  int rounds = 0;
  std::vector<int> ds;
  int max_iters = 200;
  int64_t allow_worse = 0;
  bool random_init = false;
};

SearchStats delay_cut(const Instance& inst, const CostTables& cost,
                      Candidate& cand, std::mt19937& rng,
                      const DelayCutOptions& opt);
