#include "delay_cut.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <random>

// Implementation notes:
// - For a fixed d, every boundary edge contributes either delta_plus or
//   delta_minus depending on its direction across the cut.
// - `compute_flip_delta(node)` updates the partition by considering only edges
//   incident to that node (fast incremental evaluation).
namespace {

constexpr int kPeriod = 60;
constexpr int kMaxD = (kPeriod - 1) / 2;
constexpr int64_t kInfCost = (1LL << 60);

int mod60(int v) {
  int r = v % kPeriod;
  if (r < 0) {
    r += kPeriod;
  }
  return r;
}

struct CutEval {
  int d = 0;
  int64_t delta = 0;
  std::vector<uint8_t> side;
};

}  // namespace

SearchStats delay_cut(const Instance& inst, const CostTables& cost,
                      Candidate& cand, std::mt19937& rng,
                      const DelayCutOptions& opt) {
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;

  const int n = inst.num_events;
  const int m = static_cast<int>(inst.activities.size());
  if (opt.rounds <= 0 || n <= 1 || m <= 0) {
    stats.obj_out = cand.obj;
    stats.time_sec = 0.0;
    return stats;
  }

  std::vector<int> ds = opt.ds;
  if (ds.empty()) {
    for (int d = 1; d <= kMaxD; ++d) {
      ds.push_back(d);
    }
  }
  for (int& d : ds) {
    d = std::max(1, std::min(kMaxD, d));
  }
  std::sort(ds.begin(), ds.end());
  ds.erase(std::unique(ds.begin(), ds.end()), ds.end());

  std::vector<int64_t> delta_plus(m, kInfCost);
  std::vector<int64_t> delta_minus(m, kInfCost);

  auto edge_contrib = [&](int ei, uint8_t su, uint8_t sv) -> int64_t {
    // Only edges crossing the cut change residue (and therefore cost).
    if (su == sv) {
      return 0;
    }
    if (su == 0 && sv == 1) {
      return delta_plus[ei];
    }
    return delta_minus[ei];
  };

  auto compute_flip_delta = [&](int node, const std::vector<uint8_t>& side)
      -> int64_t {
    // Delta if we flip this node's side, touching only incident edges.
    uint8_t su = side[node];
    uint8_t su2 = static_cast<uint8_t>(1U - su);
    int64_t total = 0;

    for (int ei : inst.out_edges[node]) {
      const auto& act = inst.activities[ei];
      uint8_t sv = side[act.v];
      int64_t cur = edge_contrib(ei, su, sv);
      int64_t nxt = edge_contrib(ei, su2, sv);
      if (cur >= kInfCost || nxt >= kInfCost) {
        return kInfCost;
      }
      total += (nxt - cur);
      if (total >= kInfCost) {
        return kInfCost;
      }
    }
    for (int ei : inst.in_edges[node]) {
      const auto& act = inst.activities[ei];
      uint8_t sw = side[act.u];
      int64_t cur = edge_contrib(ei, sw, su);
      int64_t nxt = edge_contrib(ei, sw, su2);
      if (cur >= kInfCost || nxt >= kInfCost) {
        return kInfCost;
      }
      total += (nxt - cur);
      if (total >= kInfCost) {
        return kInfCost;
      }
    }
    return total;
  };

  auto eval_best_cut_for_d = [&](int d) -> CutEval {
    // Precompute per-edge residue deltas for shifting one endpoint by +d/-d.
    for (int ei = 0; ei < m; ++ei) {
      const auto& act = inst.activities[ei];
      int r0 = mod60(cand.t[act.v] - cand.t[act.u]);
      int64_t c0 = cost.cost[ei][r0];
      int64_t cp = cost.cost[ei][mod60(r0 + d)];
      int64_t cm = cost.cost[ei][mod60(r0 - d)];
      if (c0 >= kInfCost) {
        delta_plus[ei] = kInfCost;
        delta_minus[ei] = kInfCost;
        continue;
      }
      delta_plus[ei] = (cp >= kInfCost) ? kInfCost : (cp - c0);
      delta_minus[ei] = (cm >= kInfCost) ? kInfCost : (cm - c0);
    }

    std::vector<int64_t> flip_delta(n, kInfCost);

    auto compute_total_delta = [&](const std::vector<uint8_t>& side) -> int64_t {
      int64_t total = 0;
      for (int ei = 0; ei < m; ++ei) {
        const auto& act = inst.activities[ei];
        int64_t contrib = edge_contrib(ei, side[act.u], side[act.v]);
        if (contrib >= kInfCost) {
          return kInfCost;
        }
        total += contrib;
        if (total >= kInfCost) {
          return kInfCost;
        }
      }
      return total;
    };

    auto fm_pass = [&](std::vector<uint8_t>& side, int64_t& cur_delta) -> bool {
      // Greedy FM pass: repeatedly move the best unlocked node, then rollback
      // to the best prefix.
      std::vector<uint8_t> locked(n, 0);
      for (int i = 0; i < n; ++i) {
        flip_delta[i] = compute_flip_delta(i, side);
      }

      std::vector<int> moved;
      moved.reserve(n);
      int64_t delta_now = cur_delta;
      int64_t best_abs = cur_delta;
      int best_k = -1;
      int steps = std::min(n, opt.max_iters);

      for (int step = 0; step < steps; ++step) {
        int best_node = -1;
        int64_t best_val = kInfCost;
        for (int i = 0; i < n; ++i) {
          if (locked[i]) {
            continue;
          }
          int64_t val = flip_delta[i];
          if (val < best_val) {
            best_val = val;
            best_node = i;
          }
        }
        if (best_node == -1 || best_val >= kInfCost) {
          break;
        }

        locked[best_node] = 1;
        moved.push_back(best_node);
        delta_now += best_val;
        if (delta_now < best_abs) {
          best_abs = delta_now;
          best_k = static_cast<int>(moved.size()) - 1;
        }

        side[best_node] = static_cast<uint8_t>(1U - side[best_node]);
        flip_delta[best_node] = kInfCost;
        for (int nb : inst.neighbors[best_node]) {
          if (!locked[nb]) {
            flip_delta[nb] = compute_flip_delta(nb, side);
          }
        }
      }

      if (best_abs >= cur_delta) {
        for (int i = static_cast<int>(moved.size()) - 1; i >= 0; --i) {
          side[moved[i]] = static_cast<uint8_t>(1U - side[moved[i]]);
        }
        return false;
      }

      for (int i = static_cast<int>(moved.size()) - 1; i > best_k; --i) {
        side[moved[i]] = static_cast<uint8_t>(1U - side[moved[i]]);
      }
      cur_delta = best_abs;
      return true;
    };

    auto optimize = [&](std::vector<uint8_t> side) -> CutEval {
      int64_t total_delta = compute_total_delta(side);
      if (total_delta < kInfCost) {
        for (int pass = 0; pass < 2; ++pass) {
          if (!fm_pass(side, total_delta)) {
            break;
          }
        }
      }
      CutEval out;
      out.d = d;
      out.delta = total_delta;
      out.side = std::move(side);
      return out;
    };

    CutEval best = optimize(std::vector<uint8_t>(n, 0));

    if (opt.random_init) {
      std::vector<uint8_t> side_rand(n, 0);
      std::uniform_int_distribution<int> node_dist(0, n - 1);
      int flips = std::min(500, std::max(100, n / 2));
      for (int i = 0; i < flips; ++i) {
        int node = node_dist(rng);
        if (compute_flip_delta(node, side_rand) >= kInfCost) {
          continue;
        }
        side_rand[node] = static_cast<uint8_t>(1U - side_rand[node]);
      }
      CutEval cand_rand = optimize(std::move(side_rand));
      if (cand_rand.delta < best.delta) {
        best = std::move(cand_rand);
      }
    }

    std::vector<uint8_t> side = std::move(best.side);
    int64_t total_delta = best.delta;

    // Consider complement if feasible and better.
    int64_t comp_delta = 0;
    bool comp_ok = true;
    for (int ei = 0; ei < m; ++ei) {
      const auto& act = inst.activities[ei];
      uint8_t su = side[act.u];
      uint8_t sv = side[act.v];
      if (su == sv) {
        continue;
      }
      int64_t contrib = (su == 0 && sv == 1) ? delta_minus[ei] : delta_plus[ei];
      if (contrib >= kInfCost) {
        comp_ok = false;
        break;
      }
      comp_delta += contrib;
      if (comp_delta >= kInfCost) {
        comp_ok = false;
        break;
      }
    }
    if (comp_ok && comp_delta < total_delta) {
      for (auto& v : side) {
        v = static_cast<uint8_t>(1U - v);
      }
      total_delta = comp_delta;
    }

    CutEval out;
    out.d = d;
    out.delta = total_delta;
    out.side = std::move(side);
    return out;
  };

  for (int round = 0; round < opt.rounds; ++round) {
    CutEval best;
    best.delta = opt.allow_worse + 1;
    best.d = 0;
    for (int d : ds) {
      CutEval cur = eval_best_cut_for_d(d);
      stats.attempts += 1;
      if (cur.delta < best.delta) {
        best = std::move(cur);
      }
    }

    if (best.d == 0) {
      break;
    }

    if (opt.allow_worse <= 0 && best.delta >= 0) {
      break;
    }
    if (best.delta > opt.allow_worse) {
      break;
    }

    for (int i = 0; i < n; ++i) {
      if (best.side[i]) {
        cand.t[i] = mod60(cand.t[i] + best.d);
      }
    }

    cand.obj += best.delta;
    stats.accepts += 1;
    if (best.delta < 0) {
      stats.net_gain += -best.delta;
    }
  }

  auto end = Clock::now();
  stats.time_sec = std::chrono::duration<double>(end - start).count();
  stats.obj_out = cand.obj;
  return stats;
}
