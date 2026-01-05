#include "bp.h"

#include <algorithm>

// Min-sum (a.k.a. max-product in log-space) BP for a cyclic graph.
// Messages are 60-vectors. We normalize after each update to avoid drift.
namespace {

constexpr int64_t kInfCost = (1LL << 60);

int mod60(int v) {
  int r = v % 60;
  if (r < 0) {
    r += 60;
  }
  return r;
}

void normalize(std::array<int64_t, 60>& msg) {
  // Shift so that min(msg)=0; does not affect argmin decisions.
  int64_t best = msg[0];
  for (int i = 1; i < 60; ++i) {
    if (msg[i] < best) {
      best = msg[i];
    }
  }
  for (int i = 0; i < 60; ++i) {
    msg[i] -= best;
  }
}

}  // namespace

std::vector<std::array<int64_t, 60>> run_belief_propagation(
    const Instance& inst, const CostTables& cost, int iterations) {
  const int n = inst.num_events;
  const int m = static_cast<int>(inst.activities.size());

  std::vector<std::array<int64_t, 60>> msg_uv(m);
  std::vector<std::array<int64_t, 60>> msg_vu(m);
  std::vector<std::array<int64_t, 60>> next_uv(m);
  std::vector<std::array<int64_t, 60>> next_vu(m);
  std::vector<std::array<int64_t, 60>> belief(n);

  for (int i = 0; i < m; ++i) {
    msg_uv[i].fill(0);
    msg_vu[i].fill(0);
  }

  for (int iter = 0; iter < iterations; ++iter) {
    // Combine incoming messages into node "beliefs".
    for (int u = 0; u < n; ++u) {
      belief[u].fill(0);
      for (int idx : inst.out_edges[u]) {
        for (int val = 0; val < 60; ++val) {
          belief[u][val] += msg_vu[idx][val];
        }
      }
      for (int idx : inst.in_edges[u]) {
        for (int val = 0; val < 60; ++val) {
          belief[u][val] += msg_uv[idx][val];
        }
      }
    }

    for (int i = 0; i < m; ++i) {
      const auto& act = inst.activities[i];
      const auto& bu = belief[act.u];
      const auto& bv = belief[act.v];

      std::array<int64_t, 60> temp_uv{};
      std::array<int64_t, 60> temp_vu{};

      // Message to v: min over u of (edge_cost(residue) + bu[u] - old_msg).
      for (int tv = 0; tv < 60; ++tv) {
        int64_t best = kInfCost;
        for (int tu = 0; tu < 60; ++tu) {
          int r = mod60(tv - tu);
          int64_t edge_cost = cost.cost[i][r];
          if (edge_cost >= kInfCost) {
            continue;
          }
          int64_t val = edge_cost + bu[tu] - msg_vu[i][tu];
          if (val < best) {
            best = val;
          }
        }
        temp_uv[tv] = best;
      }

      // Symmetric message to u.
      for (int tu = 0; tu < 60; ++tu) {
        int64_t best = kInfCost;
        for (int tv = 0; tv < 60; ++tv) {
          int r = mod60(tv - tu);
          int64_t edge_cost = cost.cost[i][r];
          if (edge_cost >= kInfCost) {
            continue;
          }
          int64_t val = edge_cost + bv[tv] - msg_uv[i][tv];
          if (val < best) {
            best = val;
          }
        }
        temp_vu[tu] = best;
      }

      normalize(temp_uv);
      normalize(temp_vu);
      next_uv[i] = temp_uv;
      next_vu[i] = temp_vu;
    }

    msg_uv.swap(next_uv);
    msg_vu.swap(next_vu);
  }

  // Final beliefs after the last message update.
  for (int u = 0; u < n; ++u) {
    belief[u].fill(0);
    for (int idx : inst.out_edges[u]) {
      for (int val = 0; val < 60; ++val) {
        belief[u][val] += msg_vu[idx][val];
      }
    }
    for (int idx : inst.in_edges[u]) {
      for (int val = 0; val < 60; ++val) {
        belief[u][val] += msg_uv[idx][val];
      }
    }
  }

  return belief;
}
