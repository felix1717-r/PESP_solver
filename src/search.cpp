#include "search.h"

#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

// Cost / feasibility evaluation and a few small, composable neighborhoods.
//
// Mental model:
// - We keep event times `t[e]` in the small domain {0..59} (period 60).
// - Each activity edge constrains only the residue r = (t[v]-t[u]) mod 60.
// - `cost.cost[i][r]` already encodes the verifier objective contribution for
//   picking the best concrete duration D with D mod 60 = r (or `kInfCost` if no
//   such D exists in [L,U]).
//
// Therefore:
// - A schedule is feasible iff every used residue is allowed (mask bit set).
// - The objective is just a sum of per-edge residue costs (+ a constant offset
//   introduced by preprocessing).
namespace {

constexpr int64_t kInfCost = (1LL << 60);
constexpr uint64_t kMask60 = (1ULL << 60) - 1ULL;

int mod60(int v) {
  int r = v % 60;
  if (r < 0) {
    r += 60;
  }
  return r;
}

uint64_t rot60(uint64_t mask, int shift) {
  mask &= kMask60;
  shift %= 60;
  if (shift < 0) {
    shift += 60;
  }
  if (shift == 0) {
    return mask;
  }
  return ((mask << shift) | (mask >> (60 - shift))) & kMask60;
}

uint64_t bitreverse64(uint64_t v) {
  v = ((v & 0x5555555555555555ULL) << 1) | ((v >> 1) & 0x5555555555555555ULL);
  v = ((v & 0x3333333333333333ULL) << 2) | ((v >> 2) & 0x3333333333333333ULL);
  v = ((v & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((v >> 4) & 0x0F0F0F0F0F0F0F0FULL);
  v = ((v & 0x00FF00FF00FF00FFULL) << 8) | ((v >> 8) & 0x00FF00FF00FF00FFULL);
  v = ((v & 0x0000FFFF0000FFFFULL) << 16) |
      ((v >> 16) & 0x0000FFFF0000FFFFULL);
  v = (v << 32) | (v >> 32);
  return v;
}

uint64_t negate_mod60_mask(uint64_t mask) {
  // Map r -> (-r mod 60): keep bit 0, reverse bits 1..59.
  uint64_t x = (mask >> 1) & ((1ULL << 59) - 1ULL);
  uint64_t r = bitreverse64(x);
  uint64_t y = r >> (64 - 59);
  return ((y << 1) & kMask60) | (mask & 1ULL);
}

int pick_bit_from_mask(uint64_t mask, std::mt19937& rng) {
  int cnt = __builtin_popcountll(mask);
  if (cnt <= 0) {
    return -1;
  }
  std::uniform_int_distribution<int> dist(0, cnt - 1);
  int k = dist(rng);
  uint64_t x = mask;
  while (k-- > 0) {
    x &= (x - 1);
  }
  return static_cast<int>(__builtin_ctzll(x));
}

uint64_t feasible_values_mask(const Instance& inst, const std::vector<int>& t,
                              int node) {
  // Values x for `t[node]` that keep all incident residues feasible.
  uint64_t dom = kMask60;
  for (int idx : inst.out_edges[node]) {
    const auto& act = inst.activities[idx];
    uint64_t val_mask = rot60(negate_mod60_mask(act.allowed_mask), t[act.v]);
    dom &= val_mask;
    if (dom == 0) {
      return 0;
    }
  }
  for (int idx : inst.in_edges[node]) {
    const auto& act = inst.activities[idx];
    uint64_t val_mask = rot60(act.allowed_mask, t[act.u]);
    dom &= val_mask;
    if (dom == 0) {
      return 0;
    }
  }
  return dom;
}

int64_t local_cost_for_value(const Instance& inst, const CostTables& cost,
                             const std::vector<int>& t, int node, int value) {
  // Contribution of incident edges if we set t[node]=value (others fixed).
  //
  // This is the key primitive used by several neighborhoods:
  // - local descent: pick the best value for a node
  // - random perturbation / SA: evaluate candidate reassignments
  //
  // If any incident edge becomes infeasible, return kInfCost.
  int64_t sum = 0;
  for (int idx : inst.out_edges[node]) {
    const auto& act = inst.activities[idx];
    int r = mod60(t[act.v] - value);
    int64_t c = cost.cost[idx][r];
    if (c >= kInfCost) {
      return kInfCost;
    }
    sum += c;
  }
  for (int idx : inst.in_edges[node]) {
    const auto& act = inst.activities[idx];
    int r = mod60(value - t[act.u]);
    int64_t c = cost.cost[idx][r];
    if (c >= kInfCost) {
      return kInfCost;
    }
    sum += c;
  }
  return sum;
}

bool best_value_for_node(const Instance& inst, const CostTables& cost,
                         const std::vector<int>& t, int node, int& best_val,
                         int64_t& best_cost, int64_t& cur_cost) {
  // Compute the best feasible value for a single node w.r.t. its incident edges.
  //
  // NOTE: This does not look at non-incident edges, so it is "exact" for the
  // delta evaluation when only this node changes (which is how it is used).
  cur_cost = local_cost_for_value(inst, cost, t, node, t[node]);
  if (cur_cost >= kInfCost) {
    return false;
  }
  best_val = t[node];
  best_cost = cur_cost;
  for (int val = 0; val < 60; ++val) {
    if (val == t[node]) {
      continue;
    }
    int64_t cost_val = local_cost_for_value(inst, cost, t, node, val);
    if (cost_val < best_cost) {
      best_cost = cost_val;
      best_val = val;
    }
  }
  return true;
}

}  // namespace

int64_t compute_objective(const Instance& inst, const CostTables& cost,
                          const std::vector<int>& t) {
  // Full objective: offset (from preprocessing) + sum of per-activity costs.
  //
  // Returning kInfCost means "infeasible under these residue cost tables",
  // i.e. at least one activity residue has no feasible duration.
  int64_t total = inst.objective_offset;
  const int m = static_cast<int>(inst.activities.size());
  for (int i = 0; i < m; ++i) {
    const auto& act = inst.activities[i];
    int r = mod60(t[act.v] - t[act.u]);
    int64_t c = cost.cost[i][r];
    if (c >= kInfCost) {
      return kInfCost;
    }
    total += c;
  }
  return total;
}

bool is_feasible(const Instance& inst, const std::vector<int>& t) {
  // Fast feasibility check: every edge residue must be in its allowed mask.
  const int m = static_cast<int>(inst.activities.size());
  for (int i = 0; i < m; ++i) {
    const auto& act = inst.activities[i];
    int r = mod60(t[act.v] - t[act.u]);
    if (((act.allowed_mask >> r) & 1ULL) == 0) {
      return false;
    }
  }
  return true;
}

SearchStats local_descent(const Instance& inst, const CostTables& cost,
                          Candidate& cand, std::mt19937& rng,
                          double time_limit_sec) {
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;

  const int n = inst.num_events;
  std::vector<int> order(n);
  for (int i = 0; i < n; ++i) {
    order[i] = i;
  }

  auto time_exceeded = [&]() {
    auto now = Clock::now();
    return std::chrono::duration<double>(now - start).count() >= time_limit_sec;
  };

  // Simple greedy coordinate descent:
  // - visit nodes in random order
  // - for each node, set it to its best improving value (if any)
  // Stop when a full sweep finds no improvement.
  while (!time_exceeded()) {
    std::shuffle(order.begin(), order.end(), rng);
    bool improved = false;
    for (int node : order) {
      if (time_exceeded()) {
        break;
      }
      ++stats.attempts;
      int best_val = cand.t[node];
      int64_t best_cost = 0;
      int64_t cur_cost = 0;
      if (!best_value_for_node(inst, cost, cand.t, node, best_val, best_cost,
                               cur_cost)) {
        continue;
      }
      // Take the best improving move for this node (best-improvement per node).
      if (best_val != cand.t[node] && best_cost < cur_cost) {
        cand.t[node] = best_val;
        cand.obj += (best_cost - cur_cost);
        stats.accepts += 1;
        stats.net_gain += (cur_cost - best_cost);
        improved = true;
      }
    }
    if (!improved) {
      break;
    }
  }

  auto end = Clock::now();
  stats.time_sec = std::chrono::duration<double>(end - start).count();
  stats.obj_out = cand.obj;
  return stats;
}

SearchStats random_perturb(const Instance& inst, const CostTables& cost,
                           Candidate& cand, std::mt19937& rng, int moves) {
  SearchStats stats;
  stats.obj_in = cand.obj;

  const int n = inst.num_events;
  std::uniform_int_distribution<int> node_dist(0, n - 1);
  std::uniform_int_distribution<int> val_dist(0, 59);

  // Diversification move: apply a few random feasible coordinate changes.
  // This intentionally accepts non-improving steps to escape small basins.
  for (int i = 0; i < moves; ++i) {
    int node = node_dist(rng);
    int64_t cur_cost = local_cost_for_value(inst, cost, cand.t, node,
                                            cand.t[node]);
    if (cur_cost >= kInfCost) {
      continue;
    }
    // Randomly pick a different feasible value for this node.
    std::vector<int> feasible_vals;
    feasible_vals.reserve(60);
    for (int v = 0; v < 60; ++v) {
      int64_t c = local_cost_for_value(inst, cost, cand.t, node, v);
      if (c < kInfCost) {
        feasible_vals.push_back(v);
      }
    }
    if (feasible_vals.size() <= 1) {
      continue;
    }
    int pick = feasible_vals[val_dist(rng) % feasible_vals.size()];
    if (pick == cand.t[node]) {
      continue;
    }
    int64_t new_cost = local_cost_for_value(inst, cost, cand.t, node, pick);
    if (new_cost >= kInfCost) {
      continue;
    }
    int64_t delta = new_cost - cur_cost;
    cand.t[node] = pick;
    cand.obj += delta;
    stats.attempts += 1;
    stats.feasible += 1;
    stats.accepts += 1;
    stats.net_gain += (cur_cost - new_cost);
    if (delta > 0) {
      stats.worse_accepts += 1;
    }
  }

  stats.obj_out = cand.obj;
  return stats;
}

SearchStats node_sa(const Instance& inst, const CostTables& cost,
                    Candidate& cand, std::mt19937& rng, double time_limit_sec,
                    double temp_start, double temp_end) {
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;
  bool auto_temp = (temp_start <= 0.0 || temp_end <= 0.0);
  double temp_start_used = temp_start;
  double temp_end_used = temp_end;
  if (auto_temp) {
    temp_start_used = 1e4;
    temp_end_used = 1e2;
  }
  stats.temp_start = temp_start_used;
  stats.temp_end = temp_end_used;

  constexpr int kMaxTempSamples = 16;
  constexpr int kMinTempSamples = 6;
  std::array<int64_t, kMaxTempSamples> pos_samples{};
  int pos_count = 0;
  bool calibrated = !auto_temp;

  const int n = inst.num_events;
  std::uniform_int_distribution<int> node_dist(0, n - 1);
  std::uniform_real_distribution<double> prob_dist(0.0, 1.0);

  auto elapsed_sec = [&]() {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };

  // Simulated annealing on a single random node per step.
  // The move set is intentionally tiny; it is cheap and complements the larger
  // structured moves in moves.cpp.
  while (elapsed_sec() < time_limit_sec) {
    double progress = elapsed_sec() / std::max(1e-6, time_limit_sec);
    double temp = temp_start_used *
                  std::pow(temp_end_used / std::max(1e-9, temp_start_used),
                           progress);
    int node = node_dist(rng);
    int cur_val = cand.t[node];
    int64_t cur_cost = local_cost_for_value(inst, cost, cand.t, node, cur_val);
    if (cur_cost >= kInfCost) {
      stats.infeasible += 1;
      continue;
    }

    // Sample only values that keep all incident residues feasible (fast mask
    // intersection), to avoid wasting most proposals on infeasible moves.
    uint64_t dom = feasible_values_mask(inst, cand.t, node);
    if (dom == 0) {
      stats.infeasible += 1;
      continue;
    }
    dom &= ~(1ULL << cur_val);
    if (dom == 0) {
      continue;
    }
    int new_val = pick_bit_from_mask(dom, rng);
    if (new_val < 0) {
      continue;
    }
    int64_t new_cost =
        local_cost_for_value(inst, cost, cand.t, node, new_val);
    if (new_cost >= kInfCost) {
      stats.infeasible += 1;
      continue;
    }
    int64_t delta = new_cost - cur_cost;
    bool accept = delta <= 0;
    if (!accept) {
      double prob = std::exp(-static_cast<double>(delta) / temp);
      if (prob_dist(rng) < prob) {
        accept = true;
      }
    }
    stats.attempts += 1;
    stats.feasible += 1;
    if (auto_temp && !calibrated && delta > 0 && pos_count < kMaxTempSamples) {
      pos_samples[pos_count++] = delta;
      if (pos_count >= kMinTempSamples) {
        std::array<int64_t, kMaxTempSamples> tmp = pos_samples;
        std::sort(tmp.begin(), tmp.begin() + pos_count);
        int64_t med = tmp[pos_count / 2];
        const double target_prob = 0.25;
        const double denom = std::log(1.0 / target_prob);
        double t0 = static_cast<double>(med) / std::max(1e-9, denom);
        t0 = std::max(1.0, std::min(1e12, t0));
        double t1 = std::max(1e-6, t0 * 0.01);
        temp_start_used = t0;
        temp_end_used = t1;
        stats.temp_start = temp_start_used;
        stats.temp_end = temp_end_used;
        calibrated = true;
      }
    }
    if (accept) {
      cand.t[node] = new_val;
      cand.obj += delta;
      stats.accepts += 1;
      if (delta < 0) {
        stats.net_gain += -delta;
      } else if (delta > 0) {
        stats.worse_accepts += 1;
      }
    }
  }

  auto end = Clock::now();
  stats.time_sec = std::chrono::duration<double>(end - start).count();
  stats.obj_out = cand.obj;
  return stats;
}

SearchStats pair_reopt(const Instance& inst, const CostTables& cost,
                       Candidate& cand, std::mt19937& rng,
                       const std::vector<int>& edge_pool, int attempts) {
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;
  if (edge_pool.empty() || attempts <= 0) {
    stats.obj_out = cand.obj;
    return stats;
  }

  std::uniform_int_distribution<int> edge_dist(
      0, static_cast<int>(edge_pool.size()) - 1);

  struct PairEdge {
    int idx = 0;
    uint8_t type = 0;
    int other_time = 0;
  };

  // Two-node exact re-optimization:
  // - sample an edge (u,v)
  // - collect all edges incident to u or v
  // - brute force over (t[u], t[v]) in 60x60 to minimize the local subproblem
  // This is cheap enough to run frequently and can fix tight "two-node" traps.
  for (int attempt = 0; attempt < attempts; ++attempt) {
    int edge_idx = edge_pool[edge_dist(rng)];
    const auto& edge_act = inst.activities[edge_idx];
    int u = edge_act.u;
    int v = edge_act.v;
    if (u == v) {
      continue;
    }

    std::vector<int> edges;
    edges.reserve(inst.out_edges[u].size() + inst.in_edges[u].size() +
                  inst.out_edges[v].size() + inst.in_edges[v].size());
    edges.insert(edges.end(), inst.out_edges[u].begin(),
                 inst.out_edges[u].end());
    edges.insert(edges.end(), inst.in_edges[u].begin(),
                 inst.in_edges[u].end());
    edges.insert(edges.end(), inst.out_edges[v].begin(),
                 inst.out_edges[v].end());
    edges.insert(edges.end(), inst.in_edges[v].begin(),
                 inst.in_edges[v].end());
    if (edges.empty()) {
      continue;
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    std::vector<PairEdge> info;
    info.reserve(edges.size());
    for (int idx : edges) {
      const auto& act = inst.activities[idx];
      PairEdge entry;
      entry.idx = idx;
      if (act.u == u && act.v == v) {
        entry.type = 0;
      } else if (act.u == v && act.v == u) {
        entry.type = 1;
      } else if (act.u == u) {
        entry.type = 2;
        entry.other_time = cand.t[act.v];
      } else if (act.v == u) {
        entry.type = 3;
        entry.other_time = cand.t[act.u];
      } else if (act.u == v) {
        entry.type = 4;
        entry.other_time = cand.t[act.v];
      } else if (act.v == v) {
        entry.type = 5;
        entry.other_time = cand.t[act.u];
      } else {
        continue;
      }
      info.push_back(entry);
    }
    if (info.empty()) {
      continue;
    }

    auto eval_cost = [&](int tu, int tv, int64_t cap) -> int64_t {
      // Evaluate the local objective contributed by the collected incident
      // edges, given candidate times for u and v and fixed times elsewhere.
      int64_t sum = 0;
      for (const auto& entry : info) {
        int r = 0;
        switch (entry.type) {
          case 0:
            r = mod60(tv - tu);
            break;
          case 1:
            r = mod60(tu - tv);
            break;
          case 2:
            r = mod60(entry.other_time - tu);
            break;
          case 3:
            r = mod60(tu - entry.other_time);
            break;
          case 4:
            r = mod60(entry.other_time - tv);
            break;
          case 5:
            r = mod60(tv - entry.other_time);
            break;
          default:
            r = 0;
            break;
        }
        int64_t c = cost.cost[entry.idx][r];
        if (c >= kInfCost) {
          return kInfCost;
        }
        sum += c;
        if (sum >= cap) {
          return sum;
        }
      }
      return sum;
    };

    int cur_u = cand.t[u];
    int cur_v = cand.t[v];
    int64_t cur_cost = eval_cost(cur_u, cur_v, kInfCost);
    if (cur_cost >= kInfCost) {
      continue;
    }
    int best_u = cur_u;
    int best_v = cur_v;
    int64_t best_cost = cur_cost;
    for (int tu = 0; tu < 60; ++tu) {
      for (int tv = 0; tv < 60; ++tv) {
        if (tu == cur_u && tv == cur_v) {
          continue;
        }
        int64_t val = eval_cost(tu, tv, best_cost);
        if (val < best_cost) {
          best_cost = val;
          best_u = tu;
          best_v = tv;
        }
      }
    }

    stats.attempts += 1;
    if (best_cost < cur_cost) {
      cand.t[u] = best_u;
      cand.t[v] = best_v;
      cand.obj += (best_cost - cur_cost);
      stats.accepts += 1;
      stats.net_gain += (cur_cost - best_cost);
    }
  }

  auto end = Clock::now();
  stats.time_sec = std::chrono::duration<double>(end - start).count();
  stats.obj_out = cand.obj;
  return stats;
}

double hamming_distance(const std::vector<int>& a,
                        const std::vector<int>& b) {
  // Diversity metric for the candidate pool in main.cpp.
  if (a.empty() || b.empty() || a.size() != b.size()) {
    return 0.0;
  }
  int diff = 0;
  const int n = static_cast<int>(a.size());
  for (int i = 0; i < n; ++i) {
    if (a[i] != b[i]) {
      diff += 1;
    }
  }
  return static_cast<double>(diff) / static_cast<double>(n);
}
