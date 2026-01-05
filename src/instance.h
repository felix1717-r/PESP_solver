#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

// PESP input model (period T=60).
//
// The solver works on periodic event times t[e] in {0..59}. Each activity
// (constraint) a: u -> v allows a subset of residues r = (t[v]-t[u]) mod 60
// based on its [L,U] bounds. The verifier ultimately checks feasibility and
// objective consistency using the printed per-activity durations.
struct Activity {
  int id = 0;
  int u = 0;
  int v = 0;
  int L = 0;
  int U = 0;
  int W = 0;
  uint64_t allowed_mask = 0;
};

// Parsed instance plus precomputed adjacency and constraint propagation tables.
//
// `allow_uv[i][tu]` is a bitmask of feasible `tv` values for activity i given
// t[u]=tu; `allow_vu[i][tv]` is the reverse direction (for AC-3 style pruning).
struct Instance {
  int num_events = 0;
  std::vector<int> event_ids;
  std::vector<Activity> activities;
  std::vector<std::vector<int>> out_edges;
  std::vector<std::vector<int>> in_edges;
  std::vector<std::vector<int>> neighbors;
  std::vector<std::array<uint64_t, 60>> allow_uv;
  std::vector<std::array<uint64_t, 60>> allow_vu;
  int64_t objective_offset = 0;

  static Instance load(const std::string& path);
};
