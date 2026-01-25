#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cost.h"
#include "instance.h"
#include "search.h"

// Higher-level neighborhoods used by the main solver loop.
//
// These moves exploit the structure of PESP:
// - "subtree shift" shifts all nodes in a tree subtree by a constant delta
//   (mod 60), only changing residues on the cut boundary.
// - "subset shift" and related moves shift general node subsets.
// - "line" moves use optional GTFS-like line/stop metadata to apply structured
//   shifts and small dynamic-programming re-optimizations along lines.
struct TreeCache {
  std::vector<int> parent;
  std::vector<int> parent_edge;
  std::vector<std::vector<int>> children;
  std::vector<int> order;
  std::vector<int> tin;
  std::vector<int> tout;
};

struct LineGroup {
  std::vector<int> nodes;
  struct BoundaryEdge {
    int idx = 0;
    int sign = 0;
    int node = 0;
  };
  std::vector<BoundaryEdge> boundary;
  std::vector<int> path_nodes;
  std::vector<int> path_edge_idx;
  std::vector<int> path_edge_sign;
  // Optional pattern library for the group's internal line edges (drive/wait).
  // Each pattern is a vector of relative event times in {0..59} aligned with
  // `nodes` (which equals `path_nodes` for valid path groups).
  std::vector<std::vector<uint8_t>> base_patterns;
  std::vector<int64_t> base_pattern_internal_cost;
};

struct LineCache {
  std::vector<LineGroup> groups;
  std::vector<int> node_group;
  std::vector<std::vector<int>> group_adj;
  std::vector<std::tuple<int, int, int>> change_edges;
  std::vector<uint8_t> activity_type;
  std::vector<int> event_stop;
  std::vector<std::vector<int>> stop_events;
};

TreeCache build_spanning_tree(const Instance& inst);

SearchStats subtree_shift(const Instance& inst, const CostTables& cost,
                          const TreeCache& tree, Candidate& cand,
                          std::mt19937& rng, int attempts,
                          int64_t allow_worse = 0);

SearchStats subset_shift(const Instance& inst, const CostTables& cost,
                         Candidate& cand, std::mt19937& rng, int attempts,
                         int min_size, int max_size, int64_t allow_worse = 0);

SearchStats subtree_sa(const Instance& inst, const CostTables& cost,
                       const TreeCache& tree, Candidate& cand,
                       std::mt19937& rng, double time_limit_sec,
                       double temp_start, double temp_end);

LineCache build_line_cache(const Instance& inst, const std::string& events_path,
                           const std::string& activities_path);

void build_line_patterns(const Instance& inst, const CostTables& cost,
                         LineCache& lines, std::mt19937& rng,
                         int patterns_per_group);

SearchStats line_shift(const Instance& inst, const CostTables& cost,
                       const LineCache& lines, Candidate& cand,
                       std::mt19937& rng, int max_passes,
                       int64_t allow_worse = 0);

SearchStats line_sa(const Instance& inst, const CostTables& cost,
                    const LineCache& lines, Candidate& cand,
                    std::mt19937& rng, double time_limit_sec,
                    double temp_start, double temp_end);

SearchStats line_reopt(const Instance& inst, const CostTables& cost,
                       const LineCache& lines, Candidate& cand,
                       std::mt19937& rng, int max_lines);

SearchStats line_group_shift(const Instance& inst, const CostTables& cost,
                             const LineCache& lines, Candidate& cand,
                             std::mt19937& rng, int attempts, int min_groups,
                             int max_groups, int64_t allow_worse = 0);

SearchStats line_master_reopt(const Instance& inst, const CostTables& cost,
                              const LineCache& lines, Candidate& cand,
                              std::mt19937& rng, int max_sweeps,
                              int max_patterns_per_group,
                              double time_limit_sec);

SearchStats stop_tree_reopt(const Instance& inst, const CostTables& cost,
                            const LineCache& lines, Candidate& cand,
                            std::mt19937& rng, int attempts, int max_nodes);

SearchStats tree_subproblem_reopt(const Instance& inst, const CostTables& cost,
                                  const TreeCache& tree, Candidate& cand,
                                  std::mt19937& rng, int attempts,
                                  int max_nodes, int64_t allow_worse = 0);

SearchStats tree_subproblem_reopt_seeded(
    const Instance& inst, const CostTables& cost, const TreeCache& tree,
    Candidate& cand, std::mt19937& rng, const std::vector<int>& seed_nodes,
    int attempts, int max_nodes, int64_t allow_worse = 0);
