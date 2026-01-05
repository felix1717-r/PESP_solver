#include "ignore_ladder.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

// Picks a prefix of high-|W| "free arcs" (allowed mask = all residues) and
// temporarily sets their cost to 0 to create a relaxed objective.
namespace {

constexpr int kPeriod = 60;
constexpr uint64_t kFullMask = (1ULL << kPeriod) - 1ULL;

struct FreeArc {
  int idx = -1;
  int64_t key = 0;
  int id = 0;
};

}  // namespace

IgnoreLadder build_ignore_ladder(const Instance& master, const CostTables& cost,
                                 int levels, int64_t weight_budget) {
  if (levels <= 0) {
    return IgnoreLadder{};
  }
  if (master.num_events <= 0) {
    throw std::runtime_error("build_ignore_ladder: empty instance.");
  }

  std::vector<FreeArc> free_arcs;
  free_arcs.reserve(master.activities.size());
  int64_t total_key = 0;
  for (int i = 0; i < static_cast<int>(master.activities.size()); ++i) {
    const auto& act = master.activities[i];
    if (act.allowed_mask != kFullMask) {
      continue;
    }
    // Prioritize edges with large absolute weight: they influence the objective
    // most and often provide slack for diversification.
    int64_t key = std::llabs(static_cast<int64_t>(act.W));
    if (key <= 0) {
      continue;
    }
    free_arcs.push_back({i, key, act.id});
    total_key += key;
  }

  if (free_arcs.empty()) {
    return IgnoreLadder{};
  }
  if (weight_budget <= 0) {
    weight_budget = std::max<int64_t>(1, total_key / 4);
  }

  std::sort(free_arcs.begin(), free_arcs.end(),
            [](const FreeArc& a, const FreeArc& b) {
              if (a.key != b.key) {
                return a.key > b.key;
              }
              if (a.id != b.id) {
                return a.id < b.id;
              }
              return a.idx < b.idx;
            });

  IgnoreLadder ladder;
  ladder.levels.reserve(levels);

  std::vector<uint8_t> removed(master.activities.size(), 0);
  std::vector<int> ignored_edges;
  ignored_edges.reserve(master.activities.size());
  int cursor = 0;
  int64_t prefix = 0;

  for (int lv = 1; lv <= levels; ++lv) {
    int64_t target = (weight_budget * lv) / levels;
    while (cursor < static_cast<int>(free_arcs.size()) && prefix < target) {
      int idx = free_arcs[cursor].idx;
      if (!removed[idx]) {
        removed[idx] = 1;
        ignored_edges.push_back(idx);
      }
      prefix += free_arcs[cursor].key;
      cursor += 1;
    }

    IgnoreLevel level;
    level.cost = cost;
    level.ignored_edges = ignored_edges;
    for (int idx : level.ignored_edges) {
      if (idx < 0 || idx >= static_cast<int>(level.cost.cost.size())) {
        continue;
      }
      for (int r = 0; r < kPeriod; ++r) {
        level.cost.cost[idx][r] = 0;
      }
    }

    ladder.levels.push_back(std::move(level));
  }

  return ladder;
}
