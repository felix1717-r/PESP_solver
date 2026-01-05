#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "cost.h"
#include "instance.h"

// Preprocessing for PESP on period 60.
//
// The goal is to shrink/clean the instance while preserving feasibility and the
// verifier objective:
// - Contract fixed-duration arcs (L==U), propagating modular offsets.
// - Remove bridges by selecting their best residue and adding the cost as a
//   constant offset (bridges don't participate in cycle constraints).
// - Apply degree-2 elimination (exact), optionally augmented with heuristic
//   contractions.
//
// The mapping stores enough information to reconstruct an event-time assignment
// for the original instance and to output durations for eliminated activities.
struct Degree2ElimRecord {
  int node = -1;
  int a = -1;
  int b = -1;
  std::array<uint8_t, 60> arg_tx0{};
};

struct PreprocessMapping {
  std::vector<int> duration_override;
  std::vector<int> orig_event_to_comp;
  std::vector<uint8_t> orig_event_offset;
  std::vector<int> comp_rep_event_id;
  std::vector<int> comp_to_final_node;
  std::vector<int> final_node_to_comp;
  std::vector<Degree2ElimRecord> degree2_elim;
};

struct PreprocessedProblem {
  Instance inst;
  CostTables cost;
  PreprocessMapping map;
};

PreprocessedProblem preprocess_instance(const Instance& orig,
                                        const CostTables& orig_cost,
                                        bool enable_heuristic_contractions);

std::vector<int> reconstruct_original_event_times(
    const PreprocessMapping& map, const std::vector<int>& reduced_t);
