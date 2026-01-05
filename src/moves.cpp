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

int mod60(int v) {
  int r = v % 60;
  if (r < 0) {
    r += 60;
  }
  return r;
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
                          std::mt19937& rng, int attempts) {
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
    int64_t best_delta_cost = 0;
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
      if (delta_cost < best_delta_cost) {
        best_delta_cost = delta_cost;
        best_delta = delta;
      }
    }

    stats.attempts += 1;
    if (best_delta != 0 && best_delta_cost < 0) {
      for (int i = tree.tin[root]; i < tree.tout[root]; ++i) {
        int node = tree.order[i];
        cand.t[node] = mod60(cand.t[node] + best_delta);
      }
      cand.obj += best_delta_cost;
      stats.accepts += 1;
      stats.net_gain += -best_delta_cost;
    }
  }

  auto end = Clock::now();
  stats.time_sec = std::chrono::duration<double>(end - start).count();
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
                                  int max_nodes) {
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
    if (new_obj < backup_obj) {
      cand.obj = new_obj;
      stats.accepts += 1;
      stats.net_gain += (backup_obj - new_obj);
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
                         int min_size, int max_size) {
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
    int64_t best_delta_cost = 0;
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
      if (delta_cost < best_delta_cost) {
        best_delta_cost = delta_cost;
        best_delta = delta;
      }
    }

    stats.attempts += 1;
    if (best_delta != 0 && best_delta_cost < 0) {
      for (int node : subset_nodes) {
        cand.t[node] = mod60(cand.t[node] + best_delta);
      }
      cand.obj += best_delta_cost;
      stats.accepts += 1;
      stats.net_gain += -best_delta_cost;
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
  std::uniform_int_distribution<int> delta_dist(1, 59);
  std::uniform_real_distribution<double> prob_dist(0.0, 1.0);

  auto elapsed_sec = [&]() {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };

  while (elapsed_sec() < time_limit_sec) {
    double progress = elapsed_sec() / std::max(1e-6, time_limit_sec);
    double temp = temp_start * std::pow(temp_end / temp_start, progress);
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

    int delta = delta_dist(rng);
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

    stats.attempts += 1;
    if (!feasible) {
      continue;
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

SearchStats line_shift(const Instance& inst, const CostTables& cost,
                       const LineCache& lines, Candidate& cand,
                       std::mt19937& rng, int max_passes) {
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

  std::vector<int> order(lines.groups.size());
  for (int i = 0; i < static_cast<int>(order.size()); ++i) {
    order[i] = i;
  }

  for (int pass = 0; pass < max_passes; ++pass) {
    bool improved = false;
    std::shuffle(order.begin(), order.end(), rng);
    for (int gid : order) {
      const auto& group = lines.groups[gid];
      if (group.boundary.empty() || group.nodes.empty()) {
        continue;
      }
      int best_delta = 0;
      int64_t best_delta_cost = 0;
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
        if (delta_cost < best_delta_cost) {
          best_delta_cost = delta_cost;
          best_delta = delta;
        }
      }
      stats.attempts += 1;
      if (best_delta != 0 && best_delta_cost < 0) {
        for (int node : group.nodes) {
          cand.t[node] = mod60(cand.t[node] + best_delta);
        }
        cand.obj += best_delta_cost;
        stats.accepts += 1;
        stats.net_gain += -best_delta_cost;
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
  std::uniform_int_distribution<int> delta_dist(1, 59);
  std::uniform_real_distribution<double> prob_dist(0.0, 1.0);

  auto elapsed_sec = [&]() {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };

  while (elapsed_sec() < time_limit_sec) {
    double progress = elapsed_sec() / std::max(1e-6, time_limit_sec);
    double temp = temp_start * std::pow(temp_end / temp_start, progress);
    const auto& group = lines.groups[group_dist(rng)];
    if (group.boundary.empty() || group.nodes.empty()) {
      continue;
    }
    int delta = delta_dist(rng);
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
    stats.attempts += 1;
    if (!feasible) {
      continue;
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
                             int max_groups) {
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
    int64_t best_delta_cost = 0;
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
      if (delta_cost < best_delta_cost) {
        best_delta_cost = delta_cost;
        best_delta = delta;
      }
    }

    stats.attempts += 1;
    if (best_delta != 0 && best_delta_cost < 0) {
      for (int g : subset_groups) {
        for (int node : lines.groups[g].nodes) {
          cand.t[node] = mod60(cand.t[node] + best_delta);
        }
      }
      cand.obj += best_delta_cost;
      stats.accepts += 1;
      stats.net_gain += -best_delta_cost;
    }
  }

  auto end = Clock::now();
  stats.time_sec = std::chrono::duration<double>(end - start).count();
  stats.obj_out = cand.obj;
  return stats;
}
