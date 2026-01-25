#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "cost.h"
#include "instance.h"

// Local search primitives.
//
// The candidate solution is a vector of event times `t[e]` in {0..59}. The
// objective is evaluated using precomputed per-activity residue costs.
struct SearchStats {
  int64_t attempts = 0;
  int64_t feasible = 0;
  int64_t infeasible = 0;
  int64_t accepts = 0;
  int64_t worse_accepts = 0;
  int64_t allow_worse = 0;
  int64_t net_gain = 0;
  double time_sec = 0.0;
  double temp_start = 0.0;
  double temp_end = 0.0;
  int64_t obj_in = 0;
  int64_t obj_out = 0;
};

// Search state for a single schedule.
struct Candidate {
  std::vector<int> t;
  int64_t obj = 0;
  double gain_rate_recent = 0.0;
  int stagnation_slices = 0;
};

int64_t compute_objective(const Instance& inst, const CostTables& cost,
                          const std::vector<int>& t);

bool is_feasible(const Instance& inst, const std::vector<int>& t);

SearchStats local_descent(const Instance& inst, const CostTables& cost,
                          Candidate& cand, std::mt19937& rng,
                          double time_limit_sec);

SearchStats random_perturb(const Instance& inst, const CostTables& cost,
                           Candidate& cand, std::mt19937& rng, int moves);

SearchStats node_sa(const Instance& inst, const CostTables& cost,
                    Candidate& cand, std::mt19937& rng, double time_limit_sec,
                    double temp_start, double temp_end);

SearchStats pair_reopt(const Instance& inst, const CostTables& cost,
                       Candidate& cand, std::mt19937& rng,
                       const std::vector<int>& edge_pool, int attempts);

double hamming_distance(const std::vector<int>& a,
                        const std::vector<int>& b);
