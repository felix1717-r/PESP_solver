#include "moves.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cctype>
#include <fstream>
#include <queue>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

// Neighborhood operators used during the main local search.
//
// Most operators are "shift" moves: add a constant delta (mod 60) to a selected
// node subset. This preserves internal residues and only affects boundary edges,
// so the objective delta can be evaluated quickly.
//
// Why shift moves:
// - Constraints depend only on differences t[v]-t[u] (mod 60).
// - Shifting a set S by +delta keeps all residues for edges fully inside S (and
//   fully outside S) unchanged.
// - Only boundary edges crossing (S, V\\S) change residue, so we can compute
//   the delta cost by looking at those boundary edges only.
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
  // Rotate within the low 60 bits.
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

uint64_t negate_delta_mask(uint64_t mask) {
  // Map delta -> (-delta mod 60): keep bit 0, reverse bits 1..59.
  uint64_t x = (mask >> 1) & ((1ULL << 59) - 1ULL);
  uint64_t r = bitreverse64(x);
  uint64_t y = r >> (64 - 59);
  return ((y << 1) & kMask60) | (mask & 1ULL);
}

int pick_delta_from_mask(uint64_t mask, std::mt19937& rng) {
  // Return an index of a set bit (0..59) chosen uniformly among set bits.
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

int find_edge_between(const Instance& inst, int u, int v) {
  // Return any activity index connecting u and v (either direction), or -1.
  for (int idx : inst.out_edges[u]) {
    const auto& act = inst.activities[idx];
    if (act.v == v) {
      return idx;
    }
  }
  for (int idx : inst.in_edges[u]) {
    const auto& act = inst.activities[idx];
    if (act.u == v) {
      return idx;
    }
  }
  return -1;
}

bool in_subtree(const TreeCache& tree, int root, int node) {
  // Euler-tour interval test using precomputed tin/tout.
  return tree.tin[root] <= tree.tin[node] && tree.tin[node] < tree.tout[root];
}

struct BoundaryEdge {
  int idx = 0;
  int sign = 0;
  int residue = 0;
};

bool starts_with_digit(const std::string& line) {
  for (char c : line) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      continue;
    }
    return std::isdigit(static_cast<unsigned char>(c)) != 0;
  }
  return false;
}

std::string trim_token(const std::string& token) {
  size_t start = token.find_first_not_of(" \t\r\n\"");
  if (start == std::string::npos) {
    return "";
  }
  size_t end = token.find_last_not_of(" \t\r\n\"");
  return token.substr(start, end - start + 1);
}

bool parse_event_line(const std::string& line, int& event_id, int& stop_id,
                      int& line_id, char& dir) {
  // Parses a GTFS-like `events` file line (semicolon-separated).
  // Only used when optional metadata is provided.
  if (!starts_with_digit(line)) {
    return false;
  }
  std::stringstream ss(line);
  std::string token;
  std::vector<std::string> parts;
  while (std::getline(ss, token, ';')) {
    parts.push_back(trim_token(token));
  }
  if (parts.size() < 5) {
    return false;
  }
  try {
    event_id = std::stoi(parts[0]);
    stop_id = std::stoi(parts[2]);
    line_id = std::stoi(parts[3]);
  } catch (...) {
    return false;
  }
  dir = 0;
  for (char c : parts[4]) {
    if (c == '>' || c == '<') {
      dir = c;
      break;
    }
  }
  if (dir == 0) {
    return false;
  }
  return true;
}

}  // namespace

TreeCache build_spanning_tree(const Instance& inst) {
  // Build an arbitrary spanning forest over the undirected event graph.
  // The resulting Euler order supports fast subtree membership checks.
  //
  // This structure is reused by multiple moves:
  // - `subtree_shift`: pick a connected set cheaply (tree subtree)
  // - `subtree_sa` / `tree_subproblem_reopt`: build small subtrees/subproblems
  //   from the tree neighborhood.
  const int n = inst.num_events;
  TreeCache tree;
  tree.parent.assign(n, -1);
  tree.parent_edge.assign(n, -1);
  tree.children.assign(n, {});
  tree.tin.assign(n, 0);
  tree.tout.assign(n, 0);
  tree.order.reserve(n);

  std::queue<int> q;
  for (int start = 0; start < n; ++start) {
    if (tree.parent[start] != -1) {
      continue;
    }
    tree.parent[start] = start;
    tree.parent_edge[start] = -1;
    q.push(start);
    while (!q.empty()) {
      int u = q.front();
      q.pop();
      for (int v : inst.neighbors[u]) {
        if (tree.parent[v] != -1) {
          continue;
        }
        tree.parent[v] = u;
        tree.parent_edge[v] = find_edge_between(inst, u, v);
        tree.children[u].push_back(v);
        q.push(v);
      }
    }
  }

  int timer = 0;
  std::vector<std::pair<int, int>> stack;
  stack.reserve(n);
  for (int root = 0; root < n; ++root) {
    if (tree.parent[root] != root) {
      continue;
    }
    stack.push_back({root, 0});
    while (!stack.empty()) {
      int node = stack.back().first;
      int& idx = stack.back().second;
      if (idx == 0) {
        tree.tin[node] = timer++;
        tree.order.push_back(node);
      }
      if (idx < static_cast<int>(tree.children[node].size())) {
        int child = tree.children[node][idx++];
        stack.push_back({child, 0});
      } else {
        tree.tout[node] = timer;
        stack.pop_back();
      }
    }
  }

  return tree;
}

SearchStats subtree_shift(const Instance& inst, const CostTables& cost,
                          const TreeCache& tree, Candidate& cand,
                          std::mt19937& rng, int attempts,
                          int64_t allow_worse) {
  // Randomly pick a subtree and compute the best constant delta that improves
  // boundary-edge cost while keeping all boundary residues feasible.
  //
  // Implementation sketch:
  // - Choose a root in the tree; subtree is nodes in Euler interval [tin,tout).
  // - Collect all original activities (edges) that cross the cut.
  // - For each delta in {1..59}, evaluate the total boundary delta cost:
  //     residue' = residue + sign*delta (mod 60)
  //   where `sign` depends on which endpoint is inside the subtree.
  // - Apply the best improving delta to all subtree nodes.
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;

  const int n = inst.num_events;
  if (n <= 1) {
    stats.obj_out = cand.obj;
    return stats;
  }
  if (allow_worse < 0) {
    allow_worse = 0;
  }
  stats.allow_worse = allow_worse;

  std::uniform_int_distribution<int> node_dist(1, n - 1);

  for (int a = 0; a < attempts; ++a) {
    int root = node_dist(rng);
    std::vector<BoundaryEdge> boundary;
    boundary.reserve(inst.activities.size());

    for (int i = 0; i < static_cast<int>(inst.activities.size()); ++i) {
      const auto& act = inst.activities[i];
      bool in_u = in_subtree(tree, root, act.u);
      bool in_v = in_subtree(tree, root, act.v);
      if (in_u == in_v) {
        continue;
      }
      int r = mod60(cand.t[act.v] - cand.t[act.u]);
      int sign = in_u ? -1 : 1;
      boundary.push_back({i, sign, r});
    }

    if (boundary.empty()) {
      continue;
    }

    int best_delta = 0;
    int64_t best_delta_cost = (allow_worse > 0) ? (allow_worse + 1) : 0;
    bool any_feasible = false;
    for (int delta = 1; delta < 60; ++delta) {
      int64_t delta_cost = 0;
      bool feasible = true;
      for (const auto& edge : boundary) {
        int new_r = mod60(edge.residue + edge.sign * delta);
        int64_t new_cost = cost.cost[edge.idx][new_r];
        if (new_cost >= kInfCost) {
          feasible = false;
          break;
        }
        delta_cost += new_cost - cost.cost[edge.idx][edge.residue];
        if (delta_cost >= kInfCost) {
          feasible = false;
          break;
        }
      }
      if (!feasible) {
        continue;
      }
      any_feasible = true;
      if (delta_cost < best_delta_cost) {
        best_delta_cost = delta_cost;
        best_delta = delta;
      }
    }

    stats.attempts += 1;
    stats.feasible += any_feasible ? 1 : 0;
    stats.infeasible += any_feasible ? 0 : 1;
    bool accept = false;
    if (allow_worse <= 0) {
      accept = (best_delta != 0 && best_delta_cost < 0);
    } else {
      accept = (best_delta != 0 && best_delta_cost <= allow_worse);
    }
    if (accept) {
      for (int i = tree.tin[root]; i < tree.tout[root]; ++i) {
        int node = tree.order[i];
        cand.t[node] = mod60(cand.t[node] + best_delta);
      }
      cand.obj += best_delta_cost;
      stats.accepts += 1;
      stats.net_gain += -best_delta_cost;
      if (best_delta_cost > 0) {
        stats.worse_accepts += 1;
        break;
      }
    }
  }

  auto end = Clock::now();
  stats.time_sec = std::chrono::duration<double>(end - start).count();
  stats.obj_out = cand.obj;
  return stats;
}

SearchStats line_master_reopt(const Instance& inst, const CostTables& cost,
                              const LineCache& lines, Candidate& cand,
                              std::mt19937& rng, int max_sweeps,
                              int max_patterns_per_group,
                              double time_limit_sec) {
  // Coordinate line groups at a coarser granularity than per-node local search:
  //
  // - Each line group g has a (pattern, shift) assignment.
  // - A pattern is a vector of relative event times (aligned with group.nodes).
  // - The shift is an additive offset applied to all nodes in the group.
  //
  // This move performs coordinate descent over groups, selecting the best
  // (pattern, shift) among a small pattern library and all 60 shifts.
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;
  if (lines.groups.empty() || cand.t.empty() || max_sweeps <= 0) {
    stats.obj_out = cand.obj;
    return stats;
  }
  if (max_patterns_per_group < 1) {
    max_patterns_per_group = 1;
  }
  if (time_limit_sec <= 0.0) {
    time_limit_sec = 1e9;
  }

  const int n = inst.num_events;
  if (static_cast<int>(cand.t.size()) != n) {
    stats.obj_out = cand.obj;
    return stats;
  }

  const int gcount = static_cast<int>(lines.groups.size());
  std::vector<int> pos(n, -1);
  for (int gid = 0; gid < gcount; ++gid) {
    const auto& group = lines.groups[gid];
    for (int i = 0; i < static_cast<int>(group.nodes.size()); ++i) {
      int node = group.nodes[i];
      if (node >= 0 && node < n) {
        pos[node] = i;
      }
    }
  }

  auto hash_pattern = [](const std::vector<uint8_t>& rel) -> uint64_t {
    uint64_t h = 1469598103934665603ULL;
    for (uint8_t v : rel) {
      h ^= static_cast<uint64_t>(v);
      h *= 1099511628211ULL;
    }
    h ^= static_cast<uint64_t>(rel.size()) * 0x9e3779b97f4a7c15ULL;
    return h;
  };

  auto compute_path_internal_cost = [&](const LineGroup& group,
                                        const std::vector<uint8_t>& rel)
      -> int64_t {
    if (group.path_edge_idx.empty()) {
      return 0;
    }
    if (group.path_edge_idx.size() + 1 != group.nodes.size()) {
      return 0;
    }
    int64_t total = 0;
    for (size_t i = 1; i < group.nodes.size(); ++i) {
      int edge_idx = group.path_edge_idx[i - 1];
      int sign = group.path_edge_sign[i - 1];
      int prev = static_cast<int>(rel[i - 1]);
      int cur = static_cast<int>(rel[i]);
      int r = (sign > 0) ? mod60(cur - prev) : mod60(prev - cur);
      int64_t c = cost.cost[edge_idx][r];
      if (c >= kInfCost) {
        return kInfCost;
      }
      total += c;
      if (total >= kInfCost) {
        return kInfCost;
      }
    }
    return total;
  };

  struct GroupPatternPool {
    std::vector<std::vector<uint8_t>> rel;
    std::vector<int64_t> internal_cost;
  };
  std::vector<GroupPatternPool> pool(static_cast<size_t>(gcount));

  std::vector<int> cur_pat(gcount, 0);
  std::vector<int> cur_shift(gcount, 0);

  for (int gid = 0; gid < gcount; ++gid) {
    const auto& group = lines.groups[gid];
    if (group.nodes.empty()) {
      continue;
    }

    int anchor = cand.t[group.nodes[0]];
    cur_shift[gid] = anchor;

    std::vector<uint8_t> rel0;
    rel0.reserve(group.nodes.size());
    for (int node : group.nodes) {
      rel0.push_back(static_cast<uint8_t>(mod60(cand.t[node] - anchor)));
    }

    std::unordered_set<uint64_t> seen;
    seen.reserve(static_cast<size_t>(max_patterns_per_group * 2));
    seen.insert(hash_pattern(rel0));
    pool[static_cast<size_t>(gid)].rel.push_back(std::move(rel0));
    // Pattern 0 is derived from the current candidate, so its internal cost is
    // exactly the candidate's internal cost for that group (up to a constant
    // shift). We only model path-internal edges here; shift-only groups should
    // keep `internal_cost=0`.
    if (!group.path_edge_idx.empty() &&
        group.path_edge_idx.size() + 1 == group.nodes.size()) {
      pool[static_cast<size_t>(gid)].internal_cost.push_back(
          compute_path_internal_cost(group,
                                     pool[static_cast<size_t>(gid)].rel[0]));
    } else {
      pool[static_cast<size_t>(gid)].internal_cost.push_back(0);
    }

    const int available = static_cast<int>(group.base_patterns.size());
    const int cap =
        std::min(available, std::max(0, max_patterns_per_group - 1));
    for (int i = 0; i < cap; ++i) {
      const auto& p = group.base_patterns[static_cast<size_t>(i)];
      uint64_t h = hash_pattern(p);
      if (seen.find(h) != seen.end()) {
        continue;
      }
      seen.insert(h);
      pool[static_cast<size_t>(gid)].rel.push_back(p);
      int64_t ic =
          group.base_pattern_internal_cost.empty()
              ? compute_path_internal_cost(group, p)
              : group.base_pattern_internal_cost[static_cast<size_t>(i)];
      pool[static_cast<size_t>(gid)].internal_cost.push_back(ic);
      if (static_cast<int>(pool[static_cast<size_t>(gid)].rel.size()) >=
          max_patterns_per_group) {
        break;
      }
    }
  }

  struct BoundaryTerm {
    int idx = 0;
    int sign = 0;
    int node = 0;
    int other = 0;
    int other_val = 0;
    int64_t old_cost = 0;
  };

  std::vector<int> order(gcount, 0);
  for (int i = 0; i < gcount; ++i) {
    order[i] = i;
  }

  auto elapsed_sec = [&]() -> double {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };

  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    if (elapsed_sec() >= time_limit_sec) {
      break;
    }
    bool improved = false;
    std::shuffle(order.begin(), order.end(), rng);
    for (int gid : order) {
      if (elapsed_sec() >= time_limit_sec) {
        break;
      }
      const auto& group = lines.groups[gid];
      if (group.nodes.empty()) {
        continue;
      }
      auto& gp = pool[static_cast<size_t>(gid)];
      if (gp.rel.empty()) {
        continue;
      }

      const int cur_p = cur_pat[gid];
      const int cur_s = cur_shift[gid];
      const int64_t cur_internal =
          (cur_p >= 0 && cur_p < static_cast<int>(gp.internal_cost.size()))
              ? gp.internal_cost[static_cast<size_t>(cur_p)]
              : 0;

      std::vector<BoundaryTerm> boundary;
      boundary.reserve(group.boundary.size());
      for (const auto& entry : group.boundary) {
        int idx = entry.idx;
        const auto& act = inst.activities[idx];
        int node = entry.node;
        int other = (node == act.u) ? act.v : act.u;
        int node_val = cand.t[node];
        int other_val = cand.t[other];
        int r_old =
            (entry.sign < 0) ? mod60(other_val - node_val)
                             : mod60(node_val - other_val);
        int64_t c_old = cost.cost[idx][r_old];
        if (c_old >= kInfCost) {
          // Candidate should be feasible; if not, skip this group update.
          boundary.clear();
          break;
        }
        boundary.push_back({idx, entry.sign, node, other, other_val, c_old});
      }
      if (group.boundary.size() > 0 && boundary.empty()) {
        continue;
      }

      int best_p = cur_p;
      int best_s = cur_s;
      int64_t best_delta = 0;

      stats.attempts += 1;

      const bool shift_matters = !boundary.empty();
      for (int p = 0; p < static_cast<int>(gp.rel.size()); ++p) {
        if (elapsed_sec() >= time_limit_sec) {
          break;
        }
        int64_t internal_delta = 0;
        if (p >= 0 && p < static_cast<int>(gp.internal_cost.size()) &&
            cur_internal < kInfCost) {
          int64_t next_internal = gp.internal_cost[static_cast<size_t>(p)];
          if (next_internal >= kInfCost) {
            continue;
          }
          internal_delta = next_internal - cur_internal;
        }

        int s_start = shift_matters ? 0 : cur_s;
        int s_end = shift_matters ? 59 : cur_s;
        for (int s = s_start; s <= s_end; ++s) {
          if (p == cur_p && s == cur_s) {
            continue;
          }
          int64_t delta = internal_delta;
          bool feasible = true;
          const auto& rel = gp.rel[static_cast<size_t>(p)];
          for (const auto& term : boundary) {
            int pnode = (term.node >= 0 && term.node < n) ? pos[term.node] : -1;
            if (pnode < 0 || pnode >= static_cast<int>(rel.size())) {
              feasible = false;
              break;
            }
            int new_val = mod60(
                static_cast<int>(rel[static_cast<size_t>(pnode)]) + s);
            int r_new =
                (term.sign < 0) ? mod60(term.other_val - new_val)
                                : mod60(new_val - term.other_val);
            int64_t c_new = cost.cost[term.idx][r_new];
            if (c_new >= kInfCost) {
              feasible = false;
              break;
            }
            delta += (c_new - term.old_cost);
            if (delta >= kInfCost) {
              feasible = false;
              break;
            }
          }
          if (!feasible) {
            continue;
          }
          if (delta < best_delta) {
            best_delta = delta;
            best_p = p;
            best_s = s;
          }
        }
      }

      if (best_delta < 0) {
        const auto& rel = gp.rel[static_cast<size_t>(best_p)];
        for (int i = 0; i < static_cast<int>(group.nodes.size()); ++i) {
          cand.t[group.nodes[static_cast<size_t>(i)]] =
              mod60(static_cast<int>(rel[static_cast<size_t>(i)]) + best_s);
        }
        cand.obj += best_delta;
        cur_pat[gid] = best_p;
        cur_shift[gid] = best_s;
        stats.accepts += 1;
        stats.net_gain += -best_delta;
        improved = true;
      }
    }

    if (!improved) {
      break;
    }
  }

  stats.time_sec = elapsed_sec();
  stats.obj_out = cand.obj;
  return stats;
}

SearchStats stop_tree_reopt(const Instance& inst, const CostTables& cost,
                            const LineCache& lines, Candidate& cand,
                            std::mt19937& rng, int attempts, int max_nodes) {
  // Specialized re-optimization when we have line/stop metadata:
  // - Pick a stop with multiple events.
  // - Build a small graph over those events using "change" edges.
  // - Extract a small connected subgraph (bounded by `max_nodes`).
  // - Solve the induced subproblem exactly with DP on a tree (60-state DP),
  //   then apply if improving.
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;
  if (lines.stop_events.empty() || attempts <= 0 || max_nodes < 2) {
    stats.obj_out = cand.obj;
    return stats;
  }

  std::vector<int> stop_pool;
  stop_pool.reserve(lines.stop_events.size());
  for (int i = 0; i < static_cast<int>(lines.stop_events.size()); ++i) {
    if (lines.stop_events[i].size() >= 2) {
      stop_pool.push_back(i);
    }
  }
  if (stop_pool.empty()) {
    stats.obj_out = cand.obj;
    return stats;
  }

  std::uniform_int_distribution<int> stop_dist(
      0, static_cast<int>(stop_pool.size()) - 1);

  for (int a = 0; a < attempts; ++a) {
    const auto& stop_events = lines.stop_events[stop_pool[stop_dist(rng)]];
    if (stop_events.size() < 2) {
      continue;
    }

    std::unordered_map<int, int> local;
    local.reserve(stop_events.size() * 2);
    for (int i = 0; i < static_cast<int>(stop_events.size()); ++i) {
      local[stop_events[i]] = i;
    }

    std::vector<std::vector<std::pair<int, int>>> adj(stop_events.size());
    for (int i = 0; i < static_cast<int>(stop_events.size()); ++i) {
      int u = stop_events[i];
      for (int idx : inst.out_edges[u]) {
        if (lines.activity_type[idx] != 3) {
          continue;
        }
        const auto& act = inst.activities[idx];
        int v = act.v;
        auto it = local.find(v);
        if (it == local.end()) {
          continue;
        }
        int j = it->second;
        if (i < j) {
          adj[i].push_back({j, idx});
          adj[j].push_back({i, idx});
        }
      }
      for (int idx : inst.in_edges[u]) {
        if (lines.activity_type[idx] != 3) {
          continue;
        }
        const auto& act = inst.activities[idx];
        int v = act.u;
        auto it = local.find(v);
        if (it == local.end()) {
          continue;
        }
        int j = it->second;
        if (i < j) {
          adj[i].push_back({j, idx});
          adj[j].push_back({i, idx});
        }
      }
    }

    std::vector<int> candidate_roots;
    candidate_roots.reserve(stop_events.size());
    for (int i = 0; i < static_cast<int>(adj.size()); ++i) {
      if (!adj[i].empty()) {
        candidate_roots.push_back(i);
      }
    }
    if (candidate_roots.empty()) {
      continue;
    }
    std::uniform_int_distribution<int> root_dist(
        0, static_cast<int>(candidate_roots.size()) - 1);
    int root_local = candidate_roots[root_dist(rng)];

    std::vector<int> parent_local(stop_events.size(), -1);
    std::vector<int> parent_edge(stop_events.size(), -1);
    std::vector<char> in_tree(stop_events.size(), 0);
    std::vector<int> tree_nodes;
    tree_nodes.reserve(max_nodes);

    std::queue<int> q;
    in_tree[root_local] = 1;
    tree_nodes.push_back(root_local);
    q.push(root_local);

    while (!q.empty() && static_cast<int>(tree_nodes.size()) < max_nodes) {
      int cur = q.front();
      q.pop();
      auto neighbors = adj[cur];
      std::shuffle(neighbors.begin(), neighbors.end(), rng);
      for (const auto& entry : neighbors) {
        int nb = entry.first;
        if (in_tree[nb]) {
          continue;
        }
        in_tree[nb] = 1;
        parent_local[nb] = cur;
        parent_edge[nb] = entry.second;
        tree_nodes.push_back(nb);
        q.push(nb);
        if (static_cast<int>(tree_nodes.size()) >= max_nodes) {
          break;
        }
      }
    }

    if (tree_nodes.size() < 2) {
      continue;
    }

    const int tcount = static_cast<int>(tree_nodes.size());
    std::vector<int> local_to_tree(stop_events.size(), -1);
    std::vector<int> node_global(tcount, -1);
    for (int i = 0; i < tcount; ++i) {
      int local_idx = tree_nodes[i];
      local_to_tree[local_idx] = i;
      node_global[i] = stop_events[local_idx];
    }

    std::vector<int> parent(tcount, -1);
    std::vector<int> parent_edge_idx(tcount, -1);
    std::vector<std::vector<int>> children(tcount);
    int root = local_to_tree[root_local];
    for (int i = 0; i < tcount; ++i) {
      int local_idx = tree_nodes[i];
      int par_local = parent_local[local_idx];
      if (par_local < 0) {
        continue;
      }
      int par_tree = local_to_tree[par_local];
      parent[i] = par_tree;
      parent_edge_idx[i] = parent_edge[local_idx];
      children[par_tree].push_back(i);
    }

    std::vector<char> in_tree_global(inst.num_events, 0);
    for (int node : node_global) {
      in_tree_global[node] = 1;
    }

    std::vector<std::array<int64_t, 60>> unary(tcount);
    for (int i = 0; i < tcount; ++i) {
      for (int r = 0; r < 60; ++r) {
        unary[i][r] = 0;
      }
      int node = node_global[i];
      for (int idx : inst.out_edges[node]) {
        const auto& act = inst.activities[idx];
        int other = act.v;
        if (in_tree_global[other]) {
          continue;
        }
        for (int r = 0; r < 60; ++r) {
          if (unary[i][r] >= kInfCost) {
            continue;
          }
          int residue = mod60(cand.t[other] - r);
          int64_t c = cost.cost[idx][residue];
          if (c >= kInfCost) {
            unary[i][r] = kInfCost;
          } else {
            unary[i][r] += c;
          }
        }
      }
      for (int idx : inst.in_edges[node]) {
        const auto& act = inst.activities[idx];
        int other = act.u;
        if (in_tree_global[other]) {
          continue;
        }
        for (int r = 0; r < 60; ++r) {
          if (unary[i][r] >= kInfCost) {
            continue;
          }
          int residue = mod60(r - cand.t[other]);
          int64_t c = cost.cost[idx][residue];
          if (c >= kInfCost) {
            unary[i][r] = kInfCost;
          } else {
            unary[i][r] += c;
          }
        }
      }
    }

    std::vector<int> postorder;
    postorder.reserve(tcount);
    std::vector<std::pair<int, int>> stack;
    stack.push_back({root, 0});
    while (!stack.empty()) {
      auto [node, state] = stack.back();
      stack.pop_back();
      if (state == 0) {
        stack.push_back({node, 1});
        for (int child : children[node]) {
          stack.push_back({child, 0});
        }
      } else {
        postorder.push_back(node);
      }
    }

    std::vector<std::array<int64_t, 60>> dp(tcount);
    std::vector<std::array<int, 60>> choice(tcount);
    for (int node : postorder) {
      for (int r = 0; r < 60; ++r) {
        dp[node][r] = unary[node][r];
      }
      for (int child : children[node]) {
        int edge_idx = parent_edge_idx[child];
        const auto& act = inst.activities[edge_idx];
        int parent_node = node_global[node];
        int child_node = node_global[child];
        for (int rp = 0; rp < 60; ++rp) {
          if (dp[node][rp] >= kInfCost) {
            choice[child][rp] = 0;
            continue;
          }
          int64_t best_cost = kInfCost;
          int best_rc = 0;
          for (int rc = 0; rc < 60; ++rc) {
            if (dp[child][rc] >= kInfCost) {
              continue;
            }
            int residue = 0;
            if (act.u == parent_node && act.v == child_node) {
              residue = mod60(rc - rp);
            } else {
              residue = mod60(rp - rc);
            }
            int64_t edge_cost = cost.cost[edge_idx][residue];
            if (edge_cost >= kInfCost) {
              continue;
            }
            int64_t total = dp[child][rc] + edge_cost;
            if (total < best_cost) {
              best_cost = total;
              best_rc = rc;
            }
          }
          if (best_cost >= kInfCost) {
            dp[node][rp] = kInfCost;
          } else {
            dp[node][rp] += best_cost;
          }
          choice[child][rp] = best_rc;
        }
      }
    }

    int best_root = 0;
    int64_t best_root_cost = kInfCost;
    for (int r = 0; r < 60; ++r) {
      if (dp[root][r] < best_root_cost) {
        best_root_cost = dp[root][r];
        best_root = r;
      }
    }
    if (best_root_cost >= kInfCost) {
      continue;
    }

    std::vector<int> assigned(tcount, 0);
    assigned[root] = best_root;
    std::vector<int> stack_nodes;
    stack_nodes.push_back(root);
    while (!stack_nodes.empty()) {
      int node = stack_nodes.back();
      stack_nodes.pop_back();
      for (int child : children[node]) {
        assigned[child] = choice[child][assigned[node]];
        stack_nodes.push_back(child);
      }
    }

    int64_t backup_obj = cand.obj;
    std::vector<int> old_values(tcount, 0);
    for (int i = 0; i < tcount; ++i) {
      int node = node_global[i];
      old_values[i] = cand.t[node];
      cand.t[node] = assigned[i];
    }
    int64_t new_obj = compute_objective(inst, cost, cand.t);
    stats.attempts += 1;
    if (new_obj < backup_obj) {
      cand.obj = new_obj;
      stats.accepts += 1;
      stats.net_gain += (backup_obj - new_obj);
    } else {
      for (int i = 0; i < tcount; ++i) {
        int node = node_global[i];
        cand.t[node] = old_values[i];
      }
      cand.obj = backup_obj;
    }
  }

  auto end = Clock::now();
  stats.time_sec = std::chrono::duration<double>(end - start).count();
  stats.obj_out = cand.obj;
  return stats;
}

SearchStats tree_subproblem_reopt(const Instance& inst, const CostTables& cost,
                                  const TreeCache& tree, Candidate& cand,
                                  std::mt19937& rng, int attempts,
                                  int max_nodes, int64_t allow_worse) {
  // Generic exact re-optimization on a small connected node set:
  // - Build a small connected subgraph by expanding from a random root using
  //   the spanning tree adjacency.
  // - Treat it as a tree-shaped subproblem with boundary conditions fixed to
  //   the current schedule.
  // - Run a 60-state DP bottom-up to find the best assignment for those nodes.
  //
  // This is slower than `subtree_shift`, but much more expressive because it
  // can set different nodes to different values (not just a constant shift).
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;
  if (attempts <= 0 || max_nodes < 2) {
    stats.obj_out = cand.obj;
    return stats;
  }
  if (allow_worse < 0) {
    allow_worse = 0;
  }
  stats.allow_worse = allow_worse;

  const int n = inst.num_events;
  std::uniform_int_distribution<int> node_dist(0, n - 1);

  for (int a = 0; a < attempts; ++a) {
    int root = node_dist(rng);
    std::vector<char> in_sub(n, 0);
    std::vector<int> parent_sub(n, -1);
    std::vector<int> parent_edge_sub(n, -1);
    std::vector<int> nodes;
    nodes.reserve(max_nodes);

    std::queue<int> q;
    in_sub[root] = 1;
    parent_sub[root] = root;
    nodes.push_back(root);
    q.push(root);

    while (!q.empty() && static_cast<int>(nodes.size()) < max_nodes) {
      int u = q.front();
      q.pop();
      std::vector<std::pair<int, int>> neighbors;
      int p = tree.parent[u];
      if (p != u && p >= 0) {
        int edge_idx = tree.parent_edge[u];
        if (edge_idx >= 0) {
          neighbors.push_back({p, edge_idx});
        }
      }
      for (int child : tree.children[u]) {
        int edge_idx = tree.parent_edge[child];
        if (edge_idx >= 0) {
          neighbors.push_back({child, edge_idx});
        }
      }
      std::shuffle(neighbors.begin(), neighbors.end(), rng);
      for (const auto& entry : neighbors) {
        int nb = entry.first;
        if (in_sub[nb]) {
          continue;
        }
        in_sub[nb] = 1;
        parent_sub[nb] = u;
        parent_edge_sub[nb] = entry.second;
        nodes.push_back(nb);
        q.push(nb);
        if (static_cast<int>(nodes.size()) >= max_nodes) {
          break;
        }
      }
    }

    if (nodes.size() < 2) {
      continue;
    }

    const int tcount = static_cast<int>(nodes.size());
    std::vector<int> node_index(n, -1);
    for (int i = 0; i < tcount; ++i) {
      node_index[nodes[i]] = i;
    }

    std::vector<int> parent(tcount, -1);
    std::vector<int> parent_edge_idx(tcount, -1);
    std::vector<std::vector<int>> children(tcount);
    int root_idx = node_index[root];
    for (int i = 0; i < tcount; ++i) {
      int node = nodes[i];
      int par = parent_sub[node];
      if (par < 0 || par == node) {
        continue;
      }
      int par_idx = node_index[par];
      parent[i] = par_idx;
      parent_edge_idx[i] = parent_edge_sub[node];
      children[par_idx].push_back(i);
    }

    std::vector<std::array<int64_t, 60>> unary(tcount);
    for (int i = 0; i < tcount; ++i) {
      for (int r = 0; r < 60; ++r) {
        unary[i][r] = 0;
      }
      int node = nodes[i];
      for (int idx : inst.out_edges[node]) {
        const auto& act = inst.activities[idx];
        int other = act.v;
        if (in_sub[other]) {
          continue;
        }
        for (int r = 0; r < 60; ++r) {
          if (unary[i][r] >= kInfCost) {
            continue;
          }
          int residue = mod60(cand.t[other] - r);
          int64_t c = cost.cost[idx][residue];
          if (c >= kInfCost) {
            unary[i][r] = kInfCost;
          } else {
            unary[i][r] += c;
          }
        }
      }
      for (int idx : inst.in_edges[node]) {
        const auto& act = inst.activities[idx];
        int other = act.u;
        if (in_sub[other]) {
          continue;
        }
        for (int r = 0; r < 60; ++r) {
          if (unary[i][r] >= kInfCost) {
            continue;
          }
          int residue = mod60(r - cand.t[other]);
          int64_t c = cost.cost[idx][residue];
          if (c >= kInfCost) {
            unary[i][r] = kInfCost;
          } else {
            unary[i][r] += c;
          }
        }
      }
    }

    std::vector<int> postorder;
    postorder.reserve(tcount);
    std::vector<std::pair<int, int>> stack;
    stack.push_back({root_idx, 0});
    while (!stack.empty()) {
      auto [node, state] = stack.back();
      stack.pop_back();
      if (state == 0) {
        stack.push_back({node, 1});
        for (int child : children[node]) {
          stack.push_back({child, 0});
        }
      } else {
        postorder.push_back(node);
      }
    }

    std::vector<std::array<int64_t, 60>> dp(tcount);
    std::vector<std::array<int, 60>> choice(tcount);
    for (int node : postorder) {
      for (int r = 0; r < 60; ++r) {
        dp[node][r] = unary[node][r];
      }
      for (int child : children[node]) {
        int edge_idx = parent_edge_idx[child];
        if (edge_idx < 0) {
          continue;
        }
        const auto& act = inst.activities[edge_idx];
        int parent_node = nodes[node];
        int child_node = nodes[child];
        for (int rp = 0; rp < 60; ++rp) {
          if (dp[node][rp] >= kInfCost) {
            choice[child][rp] = 0;
            continue;
          }
          int64_t best_cost = kInfCost;
          int best_rc = 0;
          for (int rc = 0; rc < 60; ++rc) {
            if (dp[child][rc] >= kInfCost) {
              continue;
            }
            int residue = 0;
            if (act.u == parent_node && act.v == child_node) {
              residue = mod60(rc - rp);
            } else {
              residue = mod60(rp - rc);
            }
            int64_t edge_cost = cost.cost[edge_idx][residue];
            if (edge_cost >= kInfCost) {
              continue;
            }
            int64_t total = dp[child][rc] + edge_cost;
            if (total < best_cost) {
              best_cost = total;
              best_rc = rc;
            }
          }
          if (best_cost >= kInfCost) {
            dp[node][rp] = kInfCost;
          } else {
            dp[node][rp] += best_cost;
          }
          choice[child][rp] = best_rc;
        }
      }
    }

    int best_root = 0;
    int64_t best_root_cost = kInfCost;
    for (int r = 0; r < 60; ++r) {
      if (dp[root_idx][r] < best_root_cost) {
        best_root_cost = dp[root_idx][r];
        best_root = r;
      }
    }
    if (best_root_cost >= kInfCost) {
      continue;
    }

    std::vector<int> assigned(tcount, 0);
    assigned[root_idx] = best_root;
    std::vector<int> stack_nodes;
    stack_nodes.push_back(root_idx);
    while (!stack_nodes.empty()) {
      int node = stack_nodes.back();
      stack_nodes.pop_back();
      for (int child : children[node]) {
        assigned[child] = choice[child][assigned[node]];
        stack_nodes.push_back(child);
      }
    }

    int64_t backup_obj = cand.obj;
    std::vector<int> old_values(tcount, 0);
    for (int i = 0; i < tcount; ++i) {
      int node = nodes[i];
      old_values[i] = cand.t[node];
      cand.t[node] = assigned[i];
    }
    int64_t new_obj = compute_objective(inst, cost, cand.t);
    stats.attempts += 1;
    bool accept = false;
    if (new_obj >= kInfCost) {
      accept = false;
    } else if (allow_worse <= 0) {
      accept = (new_obj < backup_obj);
    } else {
      accept = (new_obj <= backup_obj + allow_worse);
    }
    if (accept) {
      cand.obj = new_obj;
      stats.accepts += 1;
      stats.net_gain += (backup_obj - new_obj);
      if (new_obj > backup_obj) {
        stats.worse_accepts += 1;
        break;
      }
    } else {
      for (int i = 0; i < tcount; ++i) {
        int node = nodes[i];
        cand.t[node] = old_values[i];
      }
      cand.obj = backup_obj;
    }
  }

  auto end = Clock::now();
  stats.time_sec = std::chrono::duration<double>(end - start).count();
  stats.obj_out = cand.obj;
  return stats;
}

SearchStats tree_subproblem_reopt_seeded(
    const Instance& inst, const CostTables& cost, const TreeCache& tree,
    Candidate& cand, std::mt19937& rng, const std::vector<int>& seed_nodes,
    int attempts, int max_nodes, int64_t allow_worse) {
  // Targeted "ruin-and-recreate" variant of `tree_subproblem_reopt`:
  // - choose the root from a provided set of seed nodes (typically endpoints
  //   of currently expensive activities)
  // - expand via spanning-tree adjacency, biased toward other seed nodes
  // - solve the induced tree subproblem exactly via 60-state DP
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;
  if (attempts <= 0 || max_nodes < 2) {
    stats.obj_out = cand.obj;
    return stats;
  }
  if (allow_worse < 0) {
    allow_worse = 0;
  }
  stats.allow_worse = allow_worse;

  const int n = inst.num_events;
  std::vector<char> is_seed(n, 0);
  std::vector<int> seeds;
  seeds.reserve(seed_nodes.size());
  for (int v : seed_nodes) {
    if (v >= 0 && v < n && !is_seed[v]) {
      is_seed[v] = 1;
      seeds.push_back(v);
    }
  }

  std::uniform_int_distribution<int> node_dist(0, n - 1);
  std::uniform_int_distribution<int> seed_dist(0,
                                               std::max<int>(0, (int)seeds.size() - 1));

  for (int a = 0; a < attempts; ++a) {
    int root = !seeds.empty() ? seeds[seed_dist(rng)] : node_dist(rng);

    std::vector<char> in_sub(n, 0);
    std::vector<int> parent_sub(n, -1);
    std::vector<int> parent_edge_sub(n, -1);
    std::vector<int> nodes;
    nodes.reserve(max_nodes);

    std::queue<int> q;
    in_sub[root] = 1;
    parent_sub[root] = root;
    nodes.push_back(root);
    q.push(root);

    while (!q.empty() && static_cast<int>(nodes.size()) < max_nodes) {
      int u = q.front();
      q.pop();
      std::vector<std::pair<int, int>> neighbors;
      int p = tree.parent[u];
      if (p != u && p >= 0) {
        int edge_idx = tree.parent_edge[u];
        if (edge_idx >= 0) {
          neighbors.push_back({p, edge_idx});
        }
      }
      for (int child : tree.children[u]) {
        int edge_idx = tree.parent_edge[child];
        if (edge_idx >= 0) {
          neighbors.push_back({child, edge_idx});
        }
      }
      std::shuffle(neighbors.begin(), neighbors.end(), rng);
      std::stable_sort(neighbors.begin(), neighbors.end(),
                       [&](const auto& a1, const auto& a2) {
                         return is_seed[a1.first] > is_seed[a2.first];
                       });
      for (const auto& entry : neighbors) {
        int nb = entry.first;
        if (in_sub[nb]) {
          continue;
        }
        in_sub[nb] = 1;
        parent_sub[nb] = u;
        parent_edge_sub[nb] = entry.second;
        nodes.push_back(nb);
        q.push(nb);
        if (static_cast<int>(nodes.size()) >= max_nodes) {
          break;
        }
      }
    }

    if (nodes.size() < 2) {
      continue;
    }

    const int tcount = static_cast<int>(nodes.size());
    std::vector<int> node_index(n, -1);
    for (int i = 0; i < tcount; ++i) {
      node_index[nodes[i]] = i;
    }

    std::vector<int> parent(tcount, -1);
    std::vector<int> parent_edge_idx(tcount, -1);
    std::vector<std::vector<int>> children(tcount);
    int root_idx = node_index[root];
    for (int i = 0; i < tcount; ++i) {
      int node = nodes[i];
      int par = parent_sub[node];
      if (par < 0 || par == node) {
        continue;
      }
      int par_idx = node_index[par];
      parent[i] = par_idx;
      parent_edge_idx[i] = parent_edge_sub[node];
      children[par_idx].push_back(i);
    }

    std::vector<std::array<int64_t, 60>> unary(tcount);
    for (int i = 0; i < tcount; ++i) {
      for (int r = 0; r < 60; ++r) {
        unary[i][r] = 0;
      }
      int node = nodes[i];
      for (int idx : inst.out_edges[node]) {
        const auto& act = inst.activities[idx];
        int other = act.v;
        if (in_sub[other]) {
          continue;
        }
        for (int r = 0; r < 60; ++r) {
          if (unary[i][r] >= kInfCost) {
            continue;
          }
          int residue = mod60(cand.t[other] - r);
          int64_t c = cost.cost[idx][residue];
          if (c >= kInfCost) {
            unary[i][r] = kInfCost;
          } else {
            unary[i][r] += c;
          }
        }
      }
      for (int idx : inst.in_edges[node]) {
        const auto& act = inst.activities[idx];
        int other = act.u;
        if (in_sub[other]) {
          continue;
        }
        for (int r = 0; r < 60; ++r) {
          if (unary[i][r] >= kInfCost) {
            continue;
          }
          int residue = mod60(r - cand.t[other]);
          int64_t c = cost.cost[idx][residue];
          if (c >= kInfCost) {
            unary[i][r] = kInfCost;
          } else {
            unary[i][r] += c;
          }
        }
      }
    }

    std::vector<std::array<int64_t, 60>> dp(tcount);
    std::vector<std::array<int, 60>> choice(tcount);
    std::vector<int> topo;
    topo.reserve(tcount);
    std::vector<int> stack;
    stack.reserve(tcount);
    stack.push_back(root_idx);
    while (!stack.empty()) {
      int node = stack.back();
      stack.pop_back();
      topo.push_back(node);
      for (int ch : children[node]) {
        stack.push_back(ch);
      }
    }
    std::reverse(topo.begin(), topo.end());

    for (int node : topo) {
      for (int r = 0; r < 60; ++r) {
        dp[node][r] = unary[node][r];
      }
      for (int child : children[node]) {
        int edge_idx = parent_edge_idx[child];
        if (edge_idx < 0) {
          continue;
        }
        const auto& act = inst.activities[edge_idx];
        int parent_node = nodes[node];
        int child_node = nodes[child];
        for (int rp = 0; rp < 60; ++rp) {
          if (dp[node][rp] >= kInfCost) {
            choice[child][rp] = 0;
            continue;
          }
          int64_t best_cost = kInfCost;
          int best_rc = 0;
          for (int rc = 0; rc < 60; ++rc) {
            if (dp[child][rc] >= kInfCost) {
              continue;
            }
            int residue = 0;
            if (act.u == parent_node && act.v == child_node) {
              residue = mod60(rc - rp);
            } else {
              residue = mod60(rp - rc);
            }
            int64_t edge_cost = cost.cost[edge_idx][residue];
            if (edge_cost >= kInfCost) {
              continue;
            }
            int64_t total = dp[child][rc] + edge_cost;
            if (total < best_cost) {
              best_cost = total;
              best_rc = rc;
            }
          }
          if (best_cost >= kInfCost) {
            dp[node][rp] = kInfCost;
          } else {
            dp[node][rp] += best_cost;
          }
          choice[child][rp] = best_rc;
        }
      }
    }

    int best_root = 0;
    int64_t best_root_cost = kInfCost;
    for (int r = 0; r < 60; ++r) {
      if (dp[root_idx][r] < best_root_cost) {
        best_root_cost = dp[root_idx][r];
        best_root = r;
      }
    }
    if (best_root_cost >= kInfCost) {
      continue;
    }

    std::vector<int> assigned(tcount, 0);
    assigned[root_idx] = best_root;
    std::vector<int> stack_nodes;
    stack_nodes.push_back(root_idx);
    while (!stack_nodes.empty()) {
      int node = stack_nodes.back();
      stack_nodes.pop_back();
      for (int child : children[node]) {
        assigned[child] = choice[child][assigned[node]];
        stack_nodes.push_back(child);
      }
    }

    int64_t backup_obj = cand.obj;
    std::vector<int> old_values(tcount, 0);
    for (int i = 0; i < tcount; ++i) {
      int node = nodes[i];
      old_values[i] = cand.t[node];
      cand.t[node] = assigned[i];
    }
    int64_t new_obj = compute_objective(inst, cost, cand.t);
    stats.attempts += 1;
    bool accept = false;
    if (new_obj >= kInfCost) {
      accept = false;
    } else if (allow_worse <= 0) {
      accept = (new_obj < backup_obj);
    } else {
      accept = (new_obj <= backup_obj + allow_worse);
    }
    if (accept) {
      cand.obj = new_obj;
      stats.accepts += 1;
      stats.net_gain += (backup_obj - new_obj);
      if (new_obj > backup_obj) {
        stats.worse_accepts += 1;
        break;
      }
    } else {
      for (int i = 0; i < tcount; ++i) {
        int node = nodes[i];
        cand.t[node] = old_values[i];
      }
      cand.obj = backup_obj;
    }
  }

  auto end = Clock::now();
  stats.time_sec = std::chrono::duration<double>(end - start).count();
  stats.obj_out = cand.obj;
  return stats;
}

SearchStats subset_shift(const Instance& inst, const CostTables& cost,
                         Candidate& cand, std::mt19937& rng, int attempts,
                         int min_size, int max_size, int64_t allow_worse) {
  // Random connected-subset shift (cut move without line metadata).
  //
  // Compared to `subtree_shift`, the subset is built by a randomized BFS/DFS
  // over the neighbor graph, so it is not constrained to a tree subtree.
  // We still only apply a constant shift to the selected subset, so boundary
  // evaluation stays cheap.
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;

  const int n = inst.num_events;
  if (n <= 1) {
    stats.obj_out = cand.obj;
    return stats;
  }
  if (allow_worse < 0) {
    allow_worse = 0;
  }
  stats.allow_worse = allow_worse;

  if (min_size < 1) {
    min_size = 1;
  }
  if (max_size < min_size) {
    max_size = min_size;
  }
  if (max_size > n) {
    max_size = n;
  }

  std::uniform_int_distribution<int> node_dist(0, n - 1);
  std::uniform_int_distribution<int> size_dist(min_size, max_size);

  std::vector<int> seen(n, 0);
  std::vector<int> in_subset(n, 0);
  int mark_id = 1;
  std::vector<int> subset_nodes;
  subset_nodes.reserve(max_size);

  for (int a = 0; a < attempts; ++a) {
    int target_size = size_dist(rng);
    subset_nodes.clear();
    std::queue<int> q;
    int seed = node_dist(rng);
    mark_id += 1;
    seen[seed] = mark_id;
    q.push(seed);

    while (!q.empty() && static_cast<int>(subset_nodes.size()) < target_size) {
      int u = q.front();
      q.pop();
      subset_nodes.push_back(u);
      in_subset[u] = mark_id;
      for (int v : inst.neighbors[u]) {
        if (seen[v] == mark_id) {
          continue;
        }
        seen[v] = mark_id;
        q.push(v);
      }
    }

    if (subset_nodes.empty()) {
      continue;
    }

    std::vector<BoundaryEdge> boundary;
    boundary.reserve(inst.activities.size());
    for (int i = 0; i < static_cast<int>(inst.activities.size()); ++i) {
      const auto& act = inst.activities[i];
      bool in_u = in_subset[act.u] == mark_id;
      bool in_v = in_subset[act.v] == mark_id;
      if (in_u == in_v) {
        continue;
      }
      int r = mod60(cand.t[act.v] - cand.t[act.u]);
      int sign = in_u ? -1 : 1;
      boundary.push_back({i, sign, r});
    }

    if (boundary.empty()) {
      continue;
    }

    int best_delta = 0;
    int64_t best_delta_cost = (allow_worse > 0) ? (allow_worse + 1) : 0;
    bool any_feasible = false;
    for (int delta = 1; delta < 60; ++delta) {
      int64_t delta_cost = 0;
      bool feasible = true;
      for (const auto& edge : boundary) {
        int new_r = mod60(edge.residue + edge.sign * delta);
        int64_t new_cost = cost.cost[edge.idx][new_r];
        if (new_cost >= kInfCost) {
          feasible = false;
          break;
        }
        delta_cost += new_cost - cost.cost[edge.idx][edge.residue];
        if (delta_cost >= kInfCost) {
          feasible = false;
          break;
        }
      }
      if (!feasible) {
        continue;
      }
      any_feasible = true;
      if (delta_cost < best_delta_cost) {
        best_delta_cost = delta_cost;
        best_delta = delta;
      }
    }

    stats.attempts += 1;
    stats.feasible += any_feasible ? 1 : 0;
    stats.infeasible += any_feasible ? 0 : 1;
    bool accept = false;
    if (allow_worse <= 0) {
      accept = (best_delta != 0 && best_delta_cost < 0);
    } else {
      accept = (best_delta != 0 && best_delta_cost <= allow_worse);
    }
    if (accept) {
      for (int node : subset_nodes) {
        cand.t[node] = mod60(cand.t[node] + best_delta);
      }
      cand.obj += best_delta_cost;
      stats.accepts += 1;
      stats.net_gain += -best_delta_cost;
      if (best_delta_cost > 0) {
        stats.worse_accepts += 1;
        break;
      }
    }
  }

  auto end = Clock::now();
  stats.time_sec = std::chrono::duration<double>(end - start).count();
  stats.obj_out = cand.obj;
  return stats;
}

SearchStats subtree_sa(const Instance& inst, const CostTables& cost,
                       const TreeCache& tree, Candidate& cand,
                       std::mt19937& rng, double time_limit_sec,
                       double temp_start, double temp_end) {
  // Simulated annealing over subtree shifts:
  // - sample a subtree root
  // - sample a delta (1..59)
  // - accept if improving or with SA probability depending on delta_cost
  //
  // This gives occasional accepted "worse" moves at the start and focuses on
  // improvements as temperature cools.
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;

  const int n = inst.num_events;
  if (n <= 1) {
    stats.obj_out = cand.obj;
    return stats;
  }

  std::uniform_int_distribution<int> node_dist(1, n - 1);
  std::uniform_real_distribution<double> prob_dist(0.0, 1.0);

  auto elapsed_sec = [&]() {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };

  bool auto_temp = (temp_start <= 0.0 || temp_end <= 0.0);
  double temp_start_used = temp_start;
  double temp_end_used = temp_end;
  if (auto_temp) {
    // Conservative fallback until we observe real delta magnitudes.
    temp_start_used = 1e6;
    temp_end_used = 1e4;
  }
  stats.temp_start = temp_start_used;
  stats.temp_end = temp_end_used;

  constexpr int kMaxTempSamples = 16;
  constexpr int kMinTempSamples = 6;
  std::array<int64_t, kMaxTempSamples> pos_samples{};
  int pos_count = 0;
  bool calibrated = !auto_temp;

  while (elapsed_sec() < time_limit_sec) {
    double progress = elapsed_sec() / std::max(1e-6, time_limit_sec);
    double temp = temp_start_used *
                  std::pow(temp_end_used / std::max(1e-9, temp_start_used),
                           progress);
    int root = node_dist(rng);

    std::vector<BoundaryEdge> boundary;
    boundary.reserve(inst.activities.size());
    for (int i = 0; i < static_cast<int>(inst.activities.size()); ++i) {
      const auto& act = inst.activities[i];
      bool in_u = in_subtree(tree, root, act.u);
      bool in_v = in_subtree(tree, root, act.v);
      if (in_u == in_v) {
        continue;
      }
      int r = mod60(cand.t[act.v] - cand.t[act.u]);
      int sign = in_u ? -1 : 1;
      boundary.push_back({i, sign, r});
    }

    if (boundary.empty()) {
      continue;
    }

    uint64_t feasible_delta_mask = kMask60 & ~1ULL;  // deltas 1..59
    for (const auto& edge : boundary) {
      const auto& act = inst.activities[edge.idx];
      uint64_t mask = rot60(act.allowed_mask, 60 - edge.residue);
      if (edge.sign < 0) {
        mask = negate_delta_mask(mask);
      }
      feasible_delta_mask &= mask;
      if (feasible_delta_mask == 0) {
        break;
      }
    }
    if (feasible_delta_mask == 0) {
      stats.infeasible += 1;
      continue;
    }
    int delta = pick_delta_from_mask(feasible_delta_mask, rng);
    if (delta <= 0) {
      stats.infeasible += 1;
      continue;
    }
    int64_t delta_cost = 0;
    bool feasible = true;
    for (const auto& edge : boundary) {
      int new_r = mod60(edge.residue + edge.sign * delta);
      int64_t new_cost = cost.cost[edge.idx][new_r];
      if (new_cost >= kInfCost) {
        feasible = false;
        break;
      }
      delta_cost += new_cost - cost.cost[edge.idx][edge.residue];
      if (delta_cost >= kInfCost) {
        feasible = false;
        break;
      }
    }

    if (!feasible) {
      stats.infeasible += 1;
      continue;
    }
    stats.attempts += 1;
    stats.feasible += 1;
    if (auto_temp && !calibrated && delta_cost > 0 && pos_count < kMaxTempSamples) {
      pos_samples[pos_count++] = delta_cost;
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

    bool accept = delta_cost <= 0;
    if (!accept && temp > 1e-6) {
      double prob = std::exp(-static_cast<double>(delta_cost) / temp);
      accept = prob_dist(rng) < prob;
    }

    if (accept) {
      for (int i = tree.tin[root]; i < tree.tout[root]; ++i) {
        int node = tree.order[i];
        cand.t[node] = mod60(cand.t[node] + delta);
      }
      cand.obj += delta_cost;
      stats.accepts += 1;
      stats.net_gain += -delta_cost;
      if (delta_cost > 0) {
        stats.worse_accepts += 1;
      }
    }
  }

  stats.time_sec = elapsed_sec();
  stats.obj_out = cand.obj;
  return stats;
}

LineCache build_line_cache(const Instance& inst, const std::string& events_path,
                           const std::string& activities_path) {
  // Build structured groups from optional CSV metadata:
  // - Events.csv provides: event_id -> (stop_id, line_id, direction).
  // - Activities.csv provides activity types (drive/wait/change/etc).
  //
  // We map metadata onto the internal dense event indices and activity indices,
  // then precompute:
  // - a set of "line groups" (paths) with boundary edges,
  // - auxiliary sets for "change edges" and "stop events".
  //
  // All of this is optional; if the files are missing or parsing fails, the
  // solver falls back to purely graph-based neighborhoods.
  LineCache cache;
  const int n = inst.num_events;
  cache.node_group.assign(n, -1);
  cache.event_stop.assign(n, -1);

  int max_event_id = 0;
  for (int id : inst.event_ids) {
    if (id > max_event_id) {
      max_event_id = id;
    }
  }
  std::vector<int> id_map(max_event_id + 1, -1);
  for (int i = 0; i < static_cast<int>(inst.event_ids.size()); ++i) {
    id_map[inst.event_ids[i]] = i;
  }

  std::ifstream in(events_path);
  if (!in) {
    return cache;
  }

  std::unordered_map<long long, int> group_map;
  std::unordered_map<int, int> stop_map;
  std::string line;
  while (std::getline(in, line)) {
    int event_id = 0;
    int stop_id = 0;
    int line_id = 0;
    char dir = 0;
    if (!parse_event_line(line, event_id, stop_id, line_id, dir)) {
      continue;
    }
    if (event_id < 0 || event_id >= static_cast<int>(id_map.size())) {
      continue;
    }
    int idx = id_map[event_id];
    if (idx < 0) {
      continue;
    }
    if (stop_id >= 0) {
      cache.event_stop[idx] = stop_id;
      int stop_idx = 0;
      auto stop_it = stop_map.find(stop_id);
      if (stop_it == stop_map.end()) {
        stop_idx = static_cast<int>(cache.stop_events.size());
        stop_map[stop_id] = stop_idx;
        cache.stop_events.push_back({});
      } else {
        stop_idx = stop_it->second;
      }
      cache.stop_events[stop_idx].push_back(idx);
    }
    if (cache.node_group[idx] != -1) {
      continue;
    }
    long long key = (static_cast<long long>(line_id) << 1) +
                    (dir == '<' ? 1 : 0);
    int group_id = 0;
    auto it = group_map.find(key);
    if (it == group_map.end()) {
      group_id = static_cast<int>(cache.groups.size());
      group_map[key] = group_id;
      cache.groups.push_back(LineGroup{});
    } else {
      group_id = it->second;
    }
    cache.groups[group_id].nodes.push_back(idx);
    cache.node_group[idx] = group_id;
  }

  if (cache.groups.empty()) {
    return cache;
  }

  cache.group_adj.assign(cache.groups.size(), {});
  cache.change_edges.clear();

  int max_act_id = 0;
  for (const auto& act : inst.activities) {
    if (act.id > max_act_id) {
      max_act_id = act.id;
    }
  }
  std::vector<int> act_id_to_idx(max_act_id + 1, -1);
  for (int i = 0; i < static_cast<int>(inst.activities.size()); ++i) {
    act_id_to_idx[inst.activities[i].id] = i;
  }

  std::vector<uint8_t> is_line_edge(inst.activities.size(), 0);
  cache.activity_type.assign(inst.activities.size(), 0);
  std::ifstream acts_in(activities_path);
  if (acts_in) {
    while (std::getline(acts_in, line)) {
      if (!starts_with_digit(line)) {
        continue;
      }
      std::stringstream ss(line);
      std::string token;
      std::vector<std::string> parts;
      while (std::getline(ss, token, ';')) {
        parts.push_back(trim_token(token));
      }
      if (parts.size() < 2) {
        continue;
      }
      int act_id = 0;
      try {
        act_id = std::stoi(parts[0]);
      } catch (...) {
        continue;
      }
      if (act_id < 0 || act_id >= static_cast<int>(act_id_to_idx.size())) {
        continue;
      }
      int idx = act_id_to_idx[act_id];
      if (idx < 0) {
        continue;
      }
      const std::string& type = parts[1];
      if (type == "drive") {
        is_line_edge[idx] = 1;
        cache.activity_type[idx] = 1;
      } else if (type == "wait") {
        is_line_edge[idx] = 1;
        cache.activity_type[idx] = 2;
      } else if (type == "change") {
        cache.activity_type[idx] = 3;
      }
    }
  }

  for (auto& group : cache.groups) {
    group.boundary.clear();
    group.path_nodes.clear();
    group.path_edge_idx.clear();
    group.path_edge_sign.clear();
  }

  std::vector<std::vector<std::tuple<int, int, int>>> line_edges(
      cache.groups.size());

  for (int i = 0; i < static_cast<int>(inst.activities.size()); ++i) {
    const auto& act = inst.activities[i];
    int g_u = cache.node_group[act.u];
    int g_v = cache.node_group[act.v];
    if (g_u == g_v) {
      if (g_u >= 0 && is_line_edge[i]) {
        line_edges[g_u].push_back({act.u, act.v, i});
      }
      continue;
    }
    if (g_u >= 0) {
      cache.groups[g_u].boundary.push_back({i, -1, act.u});
    }
    if (g_v >= 0) {
      cache.groups[g_v].boundary.push_back({i, 1, act.v});
    }
    if (g_u >= 0 && g_v >= 0) {
      cache.group_adj[g_u].push_back(g_v);
      cache.group_adj[g_v].push_back(g_u);
      cache.change_edges.push_back({i, g_u, g_v});
    }
  }

  for (size_t g = 0; g < cache.groups.size(); ++g) {
    auto& group = cache.groups[g];
    if (group.nodes.empty()) {
      continue;
    }
    if (group.nodes.size() == 1) {
      group.path_nodes = group.nodes;
      continue;
    }
    if (line_edges[g].empty()) {
      continue;
    }

    std::unordered_map<int, int> local;
    local.reserve(group.nodes.size());
    for (int i = 0; i < static_cast<int>(group.nodes.size()); ++i) {
      local[group.nodes[i]] = i;
    }

    std::vector<std::vector<std::pair<int, int>>> adj(group.nodes.size());
    for (const auto& edge : line_edges[g]) {
      int u = std::get<0>(edge);
      int v = std::get<1>(edge);
      int idx = std::get<2>(edge);
      auto it_u = local.find(u);
      auto it_v = local.find(v);
      if (it_u == local.end() || it_v == local.end()) {
        continue;
      }
      int lu = it_u->second;
      int lv = it_v->second;
      adj[lu].push_back({lv, idx});
      adj[lv].push_back({lu, idx});
    }

    bool valid = true;
    int endpoints = 0;
    int start = -1;
    for (int i = 0; i < static_cast<int>(adj.size()); ++i) {
      int deg = static_cast<int>(adj[i].size());
      if (deg == 1) {
        endpoints += 1;
        start = i;
      } else if (deg == 0) {
        valid = false;
        break;
      } else if (deg > 2) {
        valid = false;
        break;
      }
    }
    if (!valid || endpoints == 0) {
      continue;
    }

    std::vector<int> order_local;
    std::vector<int> edge_idx;
    std::vector<int> edge_sign;
    order_local.reserve(group.nodes.size());
    edge_idx.reserve(group.nodes.size() - 1);
    edge_sign.reserve(group.nodes.size() - 1);

    int prev = -1;
    int cur = start;
    while (true) {
      order_local.push_back(cur);
      int next = -1;
      int edge = -1;
      for (const auto& entry : adj[cur]) {
        if (entry.first == prev) {
          continue;
        }
        next = entry.first;
        edge = entry.second;
        break;
      }
      if (next == -1) {
        break;
      }
      int u = group.nodes[cur];
      int v = group.nodes[next];
      const auto& act = inst.activities[edge];
      int sign = 0;
      if (act.u == u && act.v == v) {
        sign = 1;
      } else if (act.u == v && act.v == u) {
        sign = -1;
      } else {
        valid = false;
        break;
      }
      edge_idx.push_back(edge);
      edge_sign.push_back(sign);
      prev = cur;
      cur = next;
    }

    if (!valid ||
        static_cast<int>(order_local.size()) !=
            static_cast<int>(group.nodes.size())) {
      continue;
    }

    group.path_nodes.clear();
    for (int idx : order_local) {
      group.path_nodes.push_back(group.nodes[idx]);
    }
    group.path_edge_idx = std::move(edge_idx);
    group.path_edge_sign = std::move(edge_sign);
    group.nodes = group.path_nodes;
  }

  for (auto& adj : cache.group_adj) {
    std::sort(adj.begin(), adj.end());
    adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
  }

  return cache;
}

void build_line_patterns(const Instance& inst, const CostTables& cost,
                         LineCache& lines, std::mt19937& rng,
                         int patterns_per_group) {
  // Precompute a small pattern library per line group.
  //
  // A "pattern" is a vector of relative times (mod 60) for all events in the
  // group. The global shift is handled separately by line-shift / master moves,
  // so patterns can be anchored with t[first]=0.
  //
  // Patterns are generated only for groups whose induced internal subgraph is a
  // simple path (w.r.t. the activities in the instance). Otherwise, we keep the
  // pattern library empty and fall back to shift-only behavior.
  if (patterns_per_group <= 0 || lines.groups.empty()) {
    return;
  }

  const int n = inst.num_events;
  const int m = static_cast<int>(inst.activities.size());
  std::vector<int> edge_mark(static_cast<size_t>(m), 0);
  int mark_id = 1;

  auto compute_internal_cost =
      [&](const LineGroup& group,
          const std::vector<uint8_t>& rel) -> int64_t {
    if (group.path_edge_idx.empty()) {
      return 0;
    }
    if (group.path_edge_idx.size() + 1 != group.nodes.size()) {
      return kInfCost;
    }
    int64_t total = 0;
    for (size_t i = 1; i < group.nodes.size(); ++i) {
      int edge_idx = group.path_edge_idx[i - 1];
      int sign = group.path_edge_sign[i - 1];
      int prev = static_cast<int>(rel[i - 1]);
      int cur = static_cast<int>(rel[i]);
      int r = (sign > 0) ? mod60(cur - prev) : mod60(prev - cur);
      int64_t c = cost.cost[edge_idx][r];
      if (c >= kInfCost) {
        return kInfCost;
      }
      total += c;
      if (total >= kInfCost) {
        return kInfCost;
      }
    }
    return total;
  };

  auto hash_pattern = [](const std::vector<uint8_t>& rel) -> uint64_t {
    // FNV-1a 64-bit.
    uint64_t h = 1469598103934665603ULL;
    for (uint8_t v : rel) {
      h ^= static_cast<uint64_t>(v);
      h *= 1099511628211ULL;
    }
    // Mix length to reduce collisions for small patterns.
    h ^= static_cast<uint64_t>(rel.size()) * 0x9e3779b97f4a7c15ULL;
    return h;
  };

  // Compute patterns group-by-group.
  for (size_t gid = 0; gid < lines.groups.size(); ++gid) {
    auto& group = lines.groups[gid];
    group.base_patterns.clear();
    group.base_pattern_internal_cost.clear();
    if (group.nodes.empty()) {
      continue;
    }
    if (group.nodes.size() == 1) {
      group.base_patterns.push_back(std::vector<uint8_t>{0});
      group.base_pattern_internal_cost.push_back(0);
      continue;
    }

    // Verify that all internal activities of the group coincide with the path
    // edges we expose. Otherwise, pattern changes could invalidate constraints
    // that our 1D DP doesn't model.
    mark_id += 1;
    int internal_edges = 0;
    for (int u : group.nodes) {
      for (int idx : inst.out_edges[u]) {
        const auto& act = inst.activities[idx];
        int v = act.v;
        if (v >= 0 && v < n && lines.node_group[v] == static_cast<int>(gid)) {
          if (edge_mark[idx] != mark_id) {
            edge_mark[idx] = mark_id;
            internal_edges += 1;
          }
        }
      }
      for (int idx : inst.in_edges[u]) {
        const auto& act = inst.activities[idx];
        int v = act.u;
        if (v >= 0 && v < n && lines.node_group[v] == static_cast<int>(gid)) {
          if (edge_mark[idx] != mark_id) {
            edge_mark[idx] = mark_id;
            internal_edges += 1;
          }
        }
      }
    }

    const bool is_path_group =
        !group.path_edge_idx.empty() &&
        (group.path_edge_idx.size() + 1 == group.nodes.size()) &&
        (internal_edges == static_cast<int>(group.path_edge_idx.size()));
    if (!is_path_group) {
      continue;
    }

    const int k = static_cast<int>(group.nodes.size());
    std::vector<int> base_residue(k - 1, 0);

    auto solve_dp = [&](const std::vector<int>& penalize_residue,
                        const std::vector<int64_t>& penalize_amount)
        -> std::vector<uint8_t> {
      std::vector<std::array<int64_t, 60>> dp(static_cast<size_t>(k));
      std::vector<std::array<int, 60>> parent(static_cast<size_t>(k));
      for (int v = 0; v < 60; ++v) {
        dp[0][v] = (v == 0) ? 0 : kInfCost;
        parent[0][v] = -1;
      }
      for (int i = 1; i < k; ++i) {
        int edge_idx = group.path_edge_idx[static_cast<size_t>(i - 1)];
        int sign = group.path_edge_sign[static_cast<size_t>(i - 1)];
        for (int v = 0; v < 60; ++v) {
          int64_t best = kInfCost;
          int best_prev = -1;
          for (int pv = 0; pv < 60; ++pv) {
            int64_t prev_cost = dp[static_cast<size_t>(i - 1)][pv];
            if (prev_cost >= kInfCost) {
              continue;
            }
            int r = (sign > 0) ? mod60(v - pv) : mod60(pv - v);
            int64_t edge_cost = cost.cost[edge_idx][r];
            if (edge_cost >= kInfCost) {
              continue;
            }
            if (!penalize_residue.empty() &&
                penalize_residue[static_cast<size_t>(i - 1)] == r) {
              edge_cost += penalize_amount[static_cast<size_t>(i - 1)];
            }
            int64_t cand_cost = prev_cost + edge_cost;
            if (cand_cost < best) {
              best = cand_cost;
              best_prev = pv;
            }
          }
          dp[static_cast<size_t>(i)][v] = best;
          parent[static_cast<size_t>(i)][v] = best_prev;
        }
      }

      int best_val = -1;
      int64_t best_cost = kInfCost;
      for (int v = 0; v < 60; ++v) {
        int64_t c = dp[static_cast<size_t>(k - 1)][v];
        if (c < best_cost) {
          best_cost = c;
          best_val = v;
        }
      }
      if (best_val < 0 || best_cost >= kInfCost) {
        return {};
      }

      std::vector<uint8_t> rel(static_cast<size_t>(k), 0);
      int cur = best_val;
      for (int i = k - 1; i >= 0; --i) {
        rel[static_cast<size_t>(i)] = static_cast<uint8_t>(cur);
        cur = parent[static_cast<size_t>(i)][cur];
        if (i > 0 && cur < 0) {
          return {};
        }
      }
      // Already anchored with t[0]=0.
      return rel;
    };

    // Base pattern: exact best along the line (internal edges only).
    std::vector<uint8_t> base = solve_dp({}, {});
    if (base.empty()) {
      continue;
    }
    int64_t base_cost = compute_internal_cost(group, base);
    if (base_cost >= kInfCost) {
      continue;
    }
    for (int i = 1; i < k; ++i) {
      int sign = group.path_edge_sign[static_cast<size_t>(i - 1)];
      int prev = static_cast<int>(base[static_cast<size_t>(i - 1)]);
      int cur = static_cast<int>(base[static_cast<size_t>(i)]);
      base_residue[static_cast<size_t>(i - 1)] =
          (sign > 0) ? mod60(cur - prev) : mod60(prev - cur);
    }

    std::unordered_set<uint64_t> seen;
    seen.reserve(static_cast<size_t>(patterns_per_group * 2));
    seen.insert(hash_pattern(base));
    group.base_patterns.push_back(std::move(base));
    group.base_pattern_internal_cost.push_back(base_cost);

    // Additional diverse patterns: penalize a few residues from the base
    // pattern to encourage alternative slack distributions.
    const int max_extra_tries = std::max(4, patterns_per_group * 3);
    std::uniform_int_distribution<int> edge_dist(0, k - 2);
    for (int attempt = 0;
         attempt < max_extra_tries &&
         static_cast<int>(group.base_patterns.size()) < patterns_per_group;
         ++attempt) {
      std::vector<int> penalize_res(static_cast<size_t>(k - 1), -1);
      std::vector<int64_t> penalize_amt(static_cast<size_t>(k - 1), 0);
      int picks = std::min(4, k - 1);
      for (int p = 0; p < picks; ++p) {
        int epos = edge_dist(rng);
        int r = base_residue[static_cast<size_t>(epos)];
        int edge_idx = group.path_edge_idx[static_cast<size_t>(epos)];
        int64_t c = cost.cost[edge_idx][r];
        int64_t penalty = std::max<int64_t>(1, c / 10 + 1);
        penalize_res[static_cast<size_t>(epos)] = r;
        penalize_amt[static_cast<size_t>(epos)] = penalty;
      }

      std::vector<uint8_t> rel = solve_dp(penalize_res, penalize_amt);
      if (rel.empty()) {
        continue;
      }
      uint64_t h = hash_pattern(rel);
      if (seen.find(h) != seen.end()) {
        continue;
      }
      int64_t internal = compute_internal_cost(group, rel);
      if (internal >= kInfCost) {
        continue;
      }
      seen.insert(h);
      group.base_patterns.push_back(std::move(rel));
      group.base_pattern_internal_cost.push_back(internal);
    }

    // Sort by internal cost (best first) so we can truncate cheaply later.
    std::vector<int> order(group.base_patterns.size(), 0);
    for (int i = 0; i < static_cast<int>(order.size()); ++i) {
      order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      return group.base_pattern_internal_cost[static_cast<size_t>(a)] <
             group.base_pattern_internal_cost[static_cast<size_t>(b)];
    });
    std::vector<std::vector<uint8_t>> sorted_patterns;
    std::vector<int64_t> sorted_costs;
    sorted_patterns.reserve(group.base_patterns.size());
    sorted_costs.reserve(group.base_patterns.size());
    for (int idx : order) {
      sorted_patterns.push_back(std::move(group.base_patterns[idx]));
      sorted_costs.push_back(group.base_pattern_internal_cost[idx]);
    }
    group.base_patterns = std::move(sorted_patterns);
    group.base_pattern_internal_cost = std::move(sorted_costs);
  }
}

SearchStats line_shift(const Instance& inst, const CostTables& cost,
                       const LineCache& lines, Candidate& cand,
                       std::mt19937& rng, int max_passes,
                       int64_t allow_worse) {
  // Shift entire line groups (or parts) by a constant delta.
  //
  // This is analogous to `subtree_shift`, but the subset is aligned with line
  // structure (train line / direction), which often matches real constraints.
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;
  if (lines.groups.empty()) {
    stats.obj_out = cand.obj;
    return stats;
  }
  if (allow_worse < 0) {
    allow_worse = 0;
  }
  stats.allow_worse = allow_worse;

  std::vector<int> order(lines.groups.size());
  for (int i = 0; i < static_cast<int>(order.size()); ++i) {
    order[i] = i;
  }

  bool used_worse = false;
  for (int pass = 0; pass < max_passes; ++pass) {
    bool improved = false;
    std::shuffle(order.begin(), order.end(), rng);
    for (int gid : order) {
      const auto& group = lines.groups[gid];
      if (group.boundary.empty() || group.nodes.empty()) {
        continue;
      }
      int best_delta = 0;
      int64_t best_delta_cost = (allow_worse > 0 && !used_worse)
                                    ? (allow_worse + 1)
                                    : 0;
      bool any_feasible = false;
      for (int delta = 1; delta < 60; ++delta) {
        int64_t delta_cost = 0;
        bool feasible = true;
      for (const auto& entry : group.boundary) {
        int idx = entry.idx;
        int sign = entry.sign;
          const auto& act = inst.activities[idx];
          int r = mod60(cand.t[act.v] - cand.t[act.u]);
          int new_r = mod60(r + sign * delta);
          int64_t new_cost = cost.cost[idx][new_r];
          if (new_cost >= kInfCost) {
            feasible = false;
            break;
          }
          delta_cost += new_cost - cost.cost[idx][r];
          if (delta_cost >= kInfCost) {
            feasible = false;
            break;
          }
        }
        if (!feasible) {
          continue;
        }
        any_feasible = true;
        if (delta_cost < best_delta_cost) {
          best_delta_cost = delta_cost;
          best_delta = delta;
        }
      }
      stats.attempts += 1;
      stats.feasible += any_feasible ? 1 : 0;
      stats.infeasible += any_feasible ? 0 : 1;
      bool accept = false;
      if (allow_worse <= 0 || used_worse) {
        accept = (best_delta != 0 && best_delta_cost < 0);
      } else {
        accept = (best_delta != 0 && best_delta_cost <= allow_worse);
      }
      if (accept) {
        for (int node : group.nodes) {
          cand.t[node] = mod60(cand.t[node] + best_delta);
        }
        cand.obj += best_delta_cost;
        stats.accepts += 1;
        stats.net_gain += -best_delta_cost;
        improved = true;
        if (best_delta_cost > 0) {
          stats.worse_accepts += 1;
          used_worse = true;
          break;
        }
      }
    }
    if (!improved) {
      break;
    }
    if (used_worse) {
      break;
    }
  }

  auto end = Clock::now();
  stats.time_sec = std::chrono::duration<double>(end - start).count();
  stats.obj_out = cand.obj;
  return stats;
}

SearchStats line_sa(const Instance& inst, const CostTables& cost,
                    const LineCache& lines, Candidate& cand,
                    std::mt19937& rng, double time_limit_sec,
                    double temp_start, double temp_end) {
  // Simulated annealing variant of `line_shift`.
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;
  if (lines.groups.empty()) {
    stats.obj_out = cand.obj;
    return stats;
  }

  std::uniform_int_distribution<int> group_dist(
      0, static_cast<int>(lines.groups.size()) - 1);
  std::uniform_real_distribution<double> prob_dist(0.0, 1.0);

  auto elapsed_sec = [&]() {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };

  bool auto_temp = (temp_start <= 0.0 || temp_end <= 0.0);
  double temp_start_used = temp_start;
  double temp_end_used = temp_end;
  if (auto_temp) {
    // Conservative fallback until we observe real delta magnitudes.
    temp_start_used = 5e5;
    temp_end_used = 1e3;
  }
  stats.temp_start = temp_start_used;
  stats.temp_end = temp_end_used;

  constexpr int kMaxTempSamples = 16;
  constexpr int kMinTempSamples = 6;
  std::array<int64_t, kMaxTempSamples> pos_samples{};
  int pos_count = 0;
  bool calibrated = !auto_temp;

  while (elapsed_sec() < time_limit_sec) {
    double progress = elapsed_sec() / std::max(1e-6, time_limit_sec);
    double temp = temp_start_used *
                  std::pow(temp_end_used / std::max(1e-9, temp_start_used),
                           progress);
    const auto& group = lines.groups[group_dist(rng)];
    if (group.boundary.empty() || group.nodes.empty()) {
      continue;
    }
    uint64_t feasible_delta_mask = kMask60 & ~1ULL;  // deltas 1..59
    for (const auto& entry : group.boundary) {
      int idx = entry.idx;
      int sign = entry.sign;
      const auto& act = inst.activities[idx];
      int r0 = mod60(cand.t[act.v] - cand.t[act.u]);
      uint64_t mask = rot60(act.allowed_mask, 60 - r0);
      if (sign < 0) {
        mask = negate_delta_mask(mask);
      }
      feasible_delta_mask &= mask;
      if (feasible_delta_mask == 0) {
        break;
      }
    }
    if (feasible_delta_mask == 0) {
      stats.infeasible += 1;
      continue;
    }
    int delta = pick_delta_from_mask(feasible_delta_mask, rng);
    if (delta <= 0) {
      stats.infeasible += 1;
      continue;
    }
    int64_t delta_cost = 0;
    bool feasible = true;
    for (const auto& entry : group.boundary) {
      int idx = entry.idx;
      int sign = entry.sign;
      const auto& act = inst.activities[idx];
      int r = mod60(cand.t[act.v] - cand.t[act.u]);
      int new_r = mod60(r + sign * delta);
      int64_t new_cost = cost.cost[idx][new_r];
      if (new_cost >= kInfCost) {
        feasible = false;
        break;
      }
      delta_cost += new_cost - cost.cost[idx][r];
      if (delta_cost >= kInfCost) {
        feasible = false;
        break;
      }
    }
    if (!feasible) {
      stats.infeasible += 1;
      continue;
    }
    stats.attempts += 1;
    stats.feasible += 1;
    if (auto_temp && !calibrated && delta_cost > 0 && pos_count < kMaxTempSamples) {
      pos_samples[pos_count++] = delta_cost;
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
    bool accept = delta_cost <= 0;
    if (!accept && temp > 1e-6) {
      double prob = std::exp(-static_cast<double>(delta_cost) / temp);
      accept = prob_dist(rng) < prob;
    }
    if (accept) {
      for (int node : group.nodes) {
        cand.t[node] = mod60(cand.t[node] + delta);
      }
      cand.obj += delta_cost;
      stats.accepts += 1;
      stats.net_gain += -delta_cost;
      if (delta_cost > 0) {
        stats.worse_accepts += 1;
      }
    }
  }

  stats.time_sec = elapsed_sec();
  stats.obj_out = cand.obj;
  return stats;
}

SearchStats line_reopt(const Instance& inst, const CostTables& cost,
                       const LineCache& lines, Candidate& cand,
                       std::mt19937& rng, int max_lines) {
  // Exact re-optimization along a line path using dynamic programming.
  //
  // Each line group exposes a path `p0 - p1 - ... - pk-1` (internal events).
  // We solve the 1D chain problem exactly with a 60-state DP:
  // - unary[i][val] accumulates costs of boundary edges touching node i if it is
  //   assigned to `val` (other endpoint outside the path is fixed).
  // - transition cost between i-1 and i is the activity cost for the residue
  //   implied by (val_prev, val_cur).
  // This DP returns the best assignment for the entire path, which we apply if
  // it improves the current schedule under the given `cost` table.
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;
  if (lines.groups.empty() || max_lines <= 0) {
    stats.obj_out = cand.obj;
    return stats;
  }

  std::vector<int> order(lines.groups.size());
  for (int i = 0; i < static_cast<int>(order.size()); ++i) {
    order[i] = i;
  }
  std::shuffle(order.begin(), order.end(), rng);

  int processed = 0;
  const int n = inst.num_events;
  std::vector<int> pos(n, -1);

  for (int gid : order) {
    if (processed >= max_lines) {
      break;
    }
    const auto& group = lines.groups[gid];
    if (group.path_nodes.empty()) {
      continue;
    }
    const int k = static_cast<int>(group.path_nodes.size());
    if (k == 0) {
      continue;
    }

    for (int i = 0; i < k; ++i) {
      pos[group.path_nodes[i]] = i;
    }

    std::vector<std::array<int64_t, 60>> unary(k);
    for (int i = 0; i < k; ++i) {
      unary[i].fill(0);
    }

    bool feasible = true;
    for (const auto& entry : group.boundary) {
      int idx = entry.idx;
      int sign = entry.sign;
      int node = entry.node;
      int p = pos[node];
      if (p < 0) {
        continue;
      }
      const auto& act = inst.activities[idx];
      int other = (node == act.u) ? act.v : act.u;
      int t_other = cand.t[other];
      for (int val = 0; val < 60; ++val) {
        int r = (sign < 0) ? mod60(t_other - val) : mod60(val - t_other);
        int64_t c = cost.cost[idx][r];
        if (c >= kInfCost) {
          unary[p][val] = kInfCost;
        } else if (unary[p][val] < kInfCost) {
          unary[p][val] += c;
          if (unary[p][val] >= kInfCost) {
            unary[p][val] = kInfCost;
          }
        }
      }
    }

    std::vector<std::array<int64_t, 60>> dp(k);
    std::vector<std::array<int, 60>> parent(k);
    for (int v = 0; v < 60; ++v) {
      dp[0][v] = unary[0][v];
      parent[0][v] = -1;
    }

    for (int i = 1; i < k; ++i) {
      int edge_idx = group.path_edge_idx[i - 1];
      int sign = group.path_edge_sign[i - 1];
      for (int v = 0; v < 60; ++v) {
        int64_t best = kInfCost;
        int best_prev = -1;
        for (int pv = 0; pv < 60; ++pv) {
          if (dp[i - 1][pv] >= kInfCost) {
            continue;
          }
          int r = (sign > 0) ? mod60(v - pv) : mod60(pv - v);
          int64_t edge_cost = cost.cost[edge_idx][r];
          if (edge_cost >= kInfCost) {
            continue;
          }
          int64_t cand_cost = dp[i - 1][pv] + edge_cost;
          if (cand_cost < best) {
            best = cand_cost;
            best_prev = pv;
          }
        }
        if (best >= kInfCost || unary[i][v] >= kInfCost) {
          dp[i][v] = kInfCost;
          parent[i][v] = -1;
        } else {
          dp[i][v] = best + unary[i][v];
          parent[i][v] = best_prev;
        }
      }
    }

    int best_val = -1;
    int64_t best_cost = kInfCost;
    for (int v = 0; v < 60; ++v) {
      if (dp[k - 1][v] < best_cost) {
        best_cost = dp[k - 1][v];
        best_val = v;
      }
    }
    if (best_val < 0 || best_cost >= kInfCost) {
      feasible = false;
    }

    if (!feasible) {
      for (int i = 0; i < k; ++i) {
        pos[group.path_nodes[i]] = -1;
      }
      continue;
    }

    std::vector<int> new_vals(k, 0);
    int cur = best_val;
    for (int i = k - 1; i >= 0; --i) {
      new_vals[i] = cur;
      cur = parent[i][cur];
      if (i > 0 && cur < 0) {
        feasible = false;
        break;
      }
    }

    if (!feasible) {
      for (int i = 0; i < k; ++i) {
        pos[group.path_nodes[i]] = -1;
      }
      continue;
    }

    int64_t old_cost = 0;
    int64_t new_cost = 0;
    for (const auto& entry : group.boundary) {
      int idx = entry.idx;
      int sign = entry.sign;
      int node = entry.node;
      int p = pos[node];
      if (p < 0) {
        continue;
      }
      const auto& act = inst.activities[idx];
      int other = (node == act.u) ? act.v : act.u;
      int t_other = cand.t[other];
      int old_val = cand.t[node];
      int new_val = new_vals[p];
      int r_old = (sign < 0) ? mod60(t_other - old_val)
                             : mod60(old_val - t_other);
      int r_new = (sign < 0) ? mod60(t_other - new_val)
                             : mod60(new_val - t_other);
      int64_t c_old = cost.cost[idx][r_old];
      int64_t c_new = cost.cost[idx][r_new];
      if (c_old >= kInfCost || c_new >= kInfCost) {
        feasible = false;
        break;
      }
      old_cost += c_old;
      new_cost += c_new;
    }

    if (feasible) {
      for (int i = 1; i < k; ++i) {
        int edge_idx = group.path_edge_idx[i - 1];
        int sign = group.path_edge_sign[i - 1];
        int old_prev = cand.t[group.path_nodes[i - 1]];
        int old_cur = cand.t[group.path_nodes[i]];
        int new_prev = new_vals[i - 1];
        int new_cur = new_vals[i];
        int r_old = (sign > 0) ? mod60(old_cur - old_prev)
                               : mod60(old_prev - old_cur);
        int r_new = (sign > 0) ? mod60(new_cur - new_prev)
                               : mod60(new_prev - new_cur);
        int64_t c_old = cost.cost[edge_idx][r_old];
        int64_t c_new = cost.cost[edge_idx][r_new];
        if (c_old >= kInfCost || c_new >= kInfCost) {
          feasible = false;
          break;
        }
        old_cost += c_old;
        new_cost += c_new;
      }
    }

    stats.attempts += 1;
    if (feasible && new_cost < old_cost) {
      for (int i = 0; i < k; ++i) {
        cand.t[group.path_nodes[i]] = new_vals[i];
      }
      int64_t delta = new_cost - old_cost;
      cand.obj += delta;
      stats.accepts += 1;
      stats.net_gain += -delta;
    }

    for (int i = 0; i < k; ++i) {
      pos[group.path_nodes[i]] = -1;
    }

    processed += 1;
  }

  auto end = Clock::now();
  stats.time_sec = std::chrono::duration<double>(end - start).count();
  stats.obj_out = cand.obj;
  return stats;
}

SearchStats line_group_shift(const Instance& inst, const CostTables& cost,
                             const LineCache& lines, Candidate& cand,
                             std::mt19937& rng, int attempts, int min_groups,
                             int max_groups, int64_t allow_worse) {
  // Shift multiple line groups at once.
  //
  // Motivation: sometimes the best improving move requires synchronizing
  // offsets across several lines (e.g., shifting a cluster of connected lines).
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  SearchStats stats;
  stats.obj_in = cand.obj;
  if (lines.groups.empty() || lines.change_edges.empty() || attempts <= 0) {
    stats.obj_out = cand.obj;
    return stats;
  }
  if (allow_worse < 0) {
    allow_worse = 0;
  }
  stats.allow_worse = allow_worse;

  
  const int gcount = static_cast<int>(lines.groups.size());
  if (min_groups < 1) {
    min_groups = 1;
  }
  if (max_groups < min_groups) {
    max_groups = min_groups;
  }
  if (max_groups > gcount) {
    max_groups = gcount;
  }

  std::uniform_int_distribution<int> group_dist(0, gcount - 1);
  std::uniform_int_distribution<int> size_dist(min_groups, max_groups);

  std::vector<int> mark(gcount, 0);
  int mark_id = 1;
  std::vector<int> subset_groups;
  std::vector<int> boundary_indices;
  subset_groups.reserve(max_groups);

  bool used_worse = false;
  for (int a = 0; a < attempts; ++a) {
    int target = size_dist(rng);
    subset_groups.clear();
    std::queue<int> q;
    int seed = group_dist(rng);
    mark_id += 1;
    mark[seed] = mark_id;
    q.push(seed);

    while (!q.empty() && static_cast<int>(subset_groups.size()) < target) {
      int g = q.front();
      q.pop();
      subset_groups.push_back(g);
      for (int nb : lines.group_adj[g]) {
        if (mark[nb] == mark_id) {
          continue;
        }
        mark[nb] = mark_id;
        q.push(nb);
      }
    }

    if (subset_groups.empty()) {
      continue;
    }

    std::vector<BoundaryEdge> boundary;
    boundary.reserve(lines.change_edges.size());
    for (const auto& edge : lines.change_edges) {
      int idx = std::get<0>(edge);
      int g_u = std::get<1>(edge);
      int g_v = std::get<2>(edge);
      bool in_u = mark[g_u] == mark_id;
      bool in_v = mark[g_v] == mark_id;
      if (in_u == in_v) {
        continue;
      }
      const auto& act = inst.activities[idx];
      int r = mod60(cand.t[act.v] - cand.t[act.u]);
      int sign = in_u ? -1 : 1;
      boundary.push_back({idx, sign, r});
    }

    if (boundary.empty()) {
      continue;
    }

    int best_delta = 0;
    int64_t best_delta_cost = (allow_worse > 0 && !used_worse)
                                  ? (allow_worse + 1)
                                  : 0;
    bool any_feasible = false;
    for (int delta = 1; delta < 60; ++delta) {
      int64_t delta_cost = 0;
      bool feasible = true;
      for (const auto& edge : boundary) {
        int new_r = mod60(edge.residue + edge.sign * delta);
        int64_t new_cost = cost.cost[edge.idx][new_r];
        if (new_cost >= kInfCost) {
          feasible = false;
          break;
        }
        delta_cost += new_cost - cost.cost[edge.idx][edge.residue];
        if (delta_cost >= kInfCost) {
          feasible = false;
          break;
        }
      }
      if (!feasible) {
        continue;
      }
      any_feasible = true;
      if (delta_cost < best_delta_cost) {
        best_delta_cost = delta_cost;
        best_delta = delta;
      }
    }

    stats.attempts += 1;
    stats.feasible += any_feasible ? 1 : 0;
    stats.infeasible += any_feasible ? 0 : 1;
    bool accept = false;
    if (allow_worse <= 0 || used_worse) {
      accept = (best_delta != 0 && best_delta_cost < 0);
    } else {
      accept = (best_delta != 0 && best_delta_cost <= allow_worse);
    }
    if (accept) {
      for (int g : subset_groups) {
        for (int node : lines.groups[g].nodes) {
          cand.t[node] = mod60(cand.t[node] + best_delta);
        }
      }
      cand.obj += best_delta_cost;
      stats.accepts += 1;
      stats.net_gain += -best_delta_cost;
      if (best_delta_cost > 0) {
        stats.worse_accepts += 1;
        used_worse = true;
        break;
      }
    }
  }

  auto end = Clock::now();
  stats.time_sec = std::chrono::duration<double>(end - start).count();
  stats.obj_out = cand.obj;
  return stats;
}
