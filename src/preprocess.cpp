#include "preprocess.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

// Preprocessing pipeline (see preprocess.h for high-level intent).
//
// This file contains the implementation for:
// - DSU with modular potentials for contracting fixed arcs.
// - Bridge detection and safe objective offsetting.
// - Exact degree-2 elimination with reconstruction data.
namespace {

constexpr int kPeriod = 60;
constexpr int64_t kInfCost = (1LL << 60);

int mod60(int v) {
  int r = v % kPeriod;
  if (r < 0) {
    r += kPeriod;
  }
  return r;
}

struct DsuMod {
  std::vector<int> parent;
  std::vector<uint8_t> rank;
  std::vector<uint8_t> pot;

  explicit DsuMod(int n) : parent(n), rank(n, 0), pot(n, 0) {
    for (int i = 0; i < n; ++i) {
      parent[i] = i;
    }
  }

  std::pair<int, uint8_t> find(int x) {
    if (parent[x] == x) {
      return {x, pot[x]};
    }
    auto [root, up] = find(parent[x]);
    uint8_t new_pot = static_cast<uint8_t>((pot[x] + up) % kPeriod);
    parent[x] = root;
    pot[x] = new_pot;
    return {root, new_pot};
  }

  bool unite(int x, int y, int diff_y_minus_x) {
    // Enforce: t[y] = t[x] + diff (mod 60).
    auto [rx, px] = find(x);
    auto [ry, py] = find(y);
    int want = mod60(px + diff_y_minus_x - py);
    if (rx == ry) {
      return want == 0;
    }
    if (rank[rx] < rank[ry]) {
      std::swap(rx, ry);
      want = mod60(-want);
    }
    parent[ry] = rx;
    pot[ry] = static_cast<uint8_t>(want);
    if (rank[rx] == rank[ry]) {
      rank[rx] += 1;
    }
    return true;
  }
};

struct EdgeData {
  int u = 0;
  int v = 0;
  int orig_activity = -1;
  int id = 0;
  int weight = 0;
  bool weight_defined = false;
  uint64_t allowed_mask = 0;
  std::array<int64_t, 60> cost{};
  std::array<int, 60> best_duration{};
  bool active = true;
};

void build_allow_tables(uint64_t mask, std::array<uint64_t, 60>& allow_uv,
                        std::array<uint64_t, 60>& allow_vu) {
  // Same tables as in Instance::load, but for synthetic edges created here.
  for (int val = 0; val < kPeriod; ++val) {
    uint64_t mask_uv = 0;
    uint64_t mask_vu = 0;
    for (int r = 0; r < kPeriod; ++r) {
      if ((mask >> r) & 1ULL) {
        int tv = (val + r) % kPeriod;
        mask_uv |= (1ULL << tv);
        int tu = (val - r) % kPeriod;
        if (tu < 0) {
          tu += kPeriod;
        }
        mask_vu |= (1ULL << tu);
      }
    }
    allow_uv[val] = mask_uv;
    allow_vu[val] = mask_vu;
  }
}

int64_t min_cost_for_edge(const EdgeData& e, int& best_r) {
  int64_t best = kInfCost;
  best_r = -1;
  for (int r = 0; r < kPeriod; ++r) {
    int64_t c = e.cost[r];
    if (c >= kInfCost) {
      continue;
    }
    if (c < best) {
      best = c;
      best_r = r;
    }
  }
  return best;
}

std::vector<int> compute_bridges(int n_nodes, const std::vector<EdgeData>& edges,
                                 const std::vector<std::vector<int>>& inc) {
  // Standard bridge-finding (Tarjan lowlink) on the current active multigraph.
  std::vector<std::vector<std::pair<int, int>>> adj(n_nodes);
  for (int ei = 0; ei < static_cast<int>(edges.size()); ++ei) {
    if (!edges[ei].active) {
      continue;
    }
    int u = edges[ei].u;
    int v = edges[ei].v;
    if (u == v) {
      continue;
    }
    adj[u].push_back({v, ei});
    adj[v].push_back({u, ei});
  }

  std::vector<int> tin(n_nodes, -1);
  std::vector<int> low(n_nodes, -1);
  int timer = 0;
  std::vector<int> bridges;

  std::function<void(int, int)> dfs = [&](int v, int parent_edge) {
    tin[v] = timer;
    low[v] = timer;
    timer += 1;
    for (const auto& [to, eid] : adj[v]) {
      if (eid == parent_edge) {
        continue;
      }
      if (tin[to] != -1) {
        low[v] = std::min(low[v], tin[to]);
      } else {
        dfs(to, eid);
        low[v] = std::min(low[v], low[to]);
        if (low[to] > tin[v]) {
          bridges.push_back(eid);
        }
      }
    }
  };

  for (int i = 0; i < n_nodes; ++i) {
    if (!inc[i].empty() && tin[i] == -1) {
      dfs(i, -1);
    }
  }

  std::sort(bridges.begin(), bridges.end());
  bridges.erase(std::unique(bridges.begin(), bridges.end()), bridges.end());
  return bridges;
}

}  // namespace

PreprocessedProblem preprocess_instance(const Instance& orig,
                                        const CostTables& orig_cost,
                                        bool enable_heuristic_contractions) {
  const int n0 = orig.num_events;
  const int m0 = static_cast<int>(orig.activities.size());
  if (n0 <= 0 || m0 <= 0) {
    throw std::runtime_error("Empty instance.");
  }

  PreprocessMapping map;
  map.duration_override.assign(m0, -1);

  DsuMod dsu(n0);
  for (int i = 0; i < m0; ++i) {
    const auto& act = orig.activities[i];
    if (act.L == act.U) {
      map.duration_override[i] = act.L;
      // Fixed arcs pin a modular offset and can be safely contracted.
      int r = mod60(act.L);
      if (!dsu.unite(act.u, act.v, r)) {
        throw std::runtime_error("Fixed-arc contraction found inconsistency.");
      }
    }
  }

  map.orig_event_to_comp.assign(n0, -1);
  map.orig_event_offset.assign(n0, 0);

  std::vector<int> root_to_comp(n0, -1);
  std::vector<int> comp_rep_event_id;
  comp_rep_event_id.reserve(n0);

  for (int e = 0; e < n0; ++e) {
    auto [root, pot] = dsu.find(e);
    int comp = root_to_comp[root];
    if (comp == -1) {
      comp = static_cast<int>(comp_rep_event_id.size());
      root_to_comp[root] = comp;
      comp_rep_event_id.push_back(orig.event_ids[e]);
    } else {
      comp_rep_event_id[comp] = std::min(comp_rep_event_id[comp], orig.event_ids[e]);
    }
    map.orig_event_to_comp[e] = comp;
    map.orig_event_offset[e] = pot;
  }
  map.comp_rep_event_id = comp_rep_event_id;

  const int n_comp = static_cast<int>(map.comp_rep_event_id.size());
  std::vector<EdgeData> edges;
  edges.reserve(m0 + 1024);
  int next_id = 0;
  for (const auto& act : orig.activities) {
    next_id = std::max(next_id, act.id + 1);
  }

  int64_t objective_offset = 0;
  std::vector<std::vector<int>> inc(n_comp);
  inc.assign(n_comp, {});

  auto add_edge = [&](EdgeData e) {
    int idx = static_cast<int>(edges.size());
    edges.push_back(e);
    if (e.active && e.u != e.v) {
      inc[e.u].push_back(idx);
      inc[e.v].push_back(idx);
    }
  };

  for (int i = 0; i < m0; ++i) {
    if (map.duration_override[i] != -1) {
      continue;
    }
    const auto& act = orig.activities[i];
    int cu = map.orig_event_to_comp[act.u];
    int cv = map.orig_event_to_comp[act.v];
    int du = map.orig_event_offset[act.u];
    int dv = map.orig_event_offset[act.v];
    int delta = mod60(dv - du);
    if (cu == cv) {
      // Internal edge after contraction: only checks consistency and adds a
      // constant objective contribution (duration is determined by residue).
      int r_orig = delta;
      if (((act.allowed_mask >> r_orig) & 1ULL) == 0) {
        throw std::runtime_error("Internal arc violates contracted offsets.");
      }
      int d = orig_cost.best_duration[i][r_orig];
      if (d < 0) {
        throw std::runtime_error("Internal arc has no feasible duration.");
      }
      map.duration_override[i] = d;
      objective_offset += orig_cost.cost[i][r_orig];
      continue;
    }

    EdgeData e;
    e.u = cu;
    e.v = cv;
    e.orig_activity = i;
    e.id = act.id;
    e.weight = act.W;
    e.weight_defined = true;
    e.allowed_mask = 0;
    for (int r = 0; r < kPeriod; ++r) {
      int r_orig = mod60(r + delta);
      e.cost[r] = orig_cost.cost[i][r_orig];
      e.best_duration[r] = orig_cost.best_duration[i][r_orig];
      if (((act.allowed_mask >> r_orig) & 1ULL) != 0) {
        e.allowed_mask |= (1ULL << r);
      }
    }
    if (e.allowed_mask == 0) {
      throw std::runtime_error("Edge has empty residue mask after shift.");
    }
    add_edge(e);
  }

  // Remove bridges (edges not on any cycle). In periodic timetabling, a bridge
  // only fixes the relative offset between its sides; because the sides can be
  // shifted independently, the bridge objective can always attain its best
  // residue. We therefore delete the constraint and add its best cost as a
  // constant objective offset (and record the chosen duration for output).
  {
    auto bridges = compute_bridges(n_comp, edges, inc);
    for (int eid : bridges) {
      if (eid < 0 || eid >= static_cast<int>(edges.size()) || !edges[eid].active) {
        continue;
      }
      const EdgeData& e = edges[eid];
      if (e.orig_activity < 0) {
        continue;
      }
      int best_r = -1;
      int64_t best = min_cost_for_edge(e, best_r);
      if (best_r < 0 || best >= kInfCost) {
        throw std::runtime_error("Bridge edge has no feasible residue.");
      }
      objective_offset += best;
      map.duration_override[e.orig_activity] = e.best_duration[best_r];
      edges[eid].active = false;
    }
  }

  std::vector<int> degree(n_comp, 0);
  for (int ei = 0; ei < static_cast<int>(edges.size()); ++ei) {
    if (!edges[ei].active) {
      continue;
    }
    int u = edges[ei].u;
    int v = edges[ei].v;
    if (u == v) {
      continue;
    }
    degree[u] += 1;
    degree[v] += 1;
  }

  std::vector<uint8_t> node_active(n_comp, 1);
  std::deque<int> queue;
  for (int i = 0; i < n_comp; ++i) {
    if (degree[i] == 2) {
      queue.push_back(i);
    }
  }

  auto compute_degree2_elim = [&](int x, int e1, int e2) {
    int a = edges[e1].u == x ? edges[e1].v : edges[e1].u;
    int b = edges[e2].u == x ? edges[e2].v : edges[e2].u;
    int u = std::min(a, b);
    int v = std::max(a, b);

    Degree2ElimRecord rec;
    rec.node = x;
    rec.a = u;
    rec.b = v;
    rec.arg_tx0.fill(0);

    std::array<int64_t, 60> new_cost{};
    new_cost.fill(kInfCost);
    uint64_t new_mask = 0;

    for (int r_uv = 0; r_uv < kPeriod; ++r_uv) {
      int ta = 0;
      int tb = r_uv;
      int64_t best_sum = kInfCost;
      int best_tx = 0;
      for (int tx = 0; tx < kPeriod; ++tx) {
        auto time_of = [&](int node) -> int {
          if (node == u) {
            return ta;
          }
          if (node == v) {
            return tb;
          }
          if (node == x) {
            return tx;
          }
          if (node == a) {
            return (a == u) ? ta : tb;
          }
          if (node == b) {
            return (b == u) ? ta : tb;
          }
          return 0;
        };

        auto eval = [&](int ei) -> int64_t {
          const auto& e = edges[ei];
          int tu = time_of(e.u);
          int tv = time_of(e.v);
          int r = mod60(tv - tu);
          return e.cost[r];
        };

        int64_t c1 = eval(e1);
        if (c1 >= kInfCost) {
          continue;
        }
        int64_t c2 = eval(e2);
        if (c2 >= kInfCost) {
          continue;
        }
        int64_t sum = c1 + c2;
        if (sum < best_sum) {
          best_sum = sum;
          best_tx = tx;
        }
      }
      if (best_sum < kInfCost) {
        new_cost[r_uv] = best_sum;
        new_mask |= (1ULL << r_uv);
        rec.arg_tx0[r_uv] = static_cast<uint8_t>(best_tx);
      }
    }

    if (new_mask == 0) {
      throw std::runtime_error("Degree-2 elimination produced empty mask.");
    }

    EdgeData derived;
    derived.u = u;
    derived.v = v;
    derived.orig_activity = -1;
    derived.id = next_id++;
    derived.allowed_mask = new_mask;
    derived.weight_defined = edges[e1].weight_defined && edges[e2].weight_defined &&
                             edges[e1].weight == edges[e2].weight;
    derived.weight = derived.weight_defined ? edges[e1].weight : 0;
    for (int r = 0; r < kPeriod; ++r) {
      if ((new_mask >> r) & 1ULL) {
        derived.cost[r] = new_cost[r];
        derived.best_duration[r] = 0;
      } else {
        derived.cost[r] = kInfCost;
        derived.best_duration[r] = -1;
      }
    }

    return std::make_tuple(rec, derived);
  };

  while (!queue.empty()) {
    int x = queue.front();
    queue.pop_front();
    if (!node_active[x] || degree[x] != 2) {
      continue;
    }

    int e1 = -1;
    int e2 = -1;
    for (int ei : inc[x]) {
      if (ei < 0 || ei >= static_cast<int>(edges.size())) {
        continue;
      }
      if (!edges[ei].active) {
        continue;
      }
      if (edges[ei].u == edges[ei].v) {
        continue;
      }
      if (e1 == -1) {
        e1 = ei;
      } else if (ei != e1) {
        e2 = ei;
        break;
      }
    }
    if (e1 == -1 || e2 == -1) {
      continue;
    }

    int a = edges[e1].u == x ? edges[e1].v : edges[e1].u;
    int b = edges[e2].u == x ? edges[e2].v : edges[e2].u;
    if (a == b) {
      continue;
    }

    if (!enable_heuristic_contractions) {
      if (!edges[e1].weight_defined || !edges[e2].weight_defined ||
          edges[e1].weight != edges[e2].weight) {
        continue;
      }
    }

    auto [rec, derived] = compute_degree2_elim(x, e1, e2);
    map.degree2_elim.push_back(rec);

    // Deactivate removed pieces.
    node_active[x] = 0;
    edges[e1].active = false;
    edges[e2].active = false;

    auto dec_deg = [&](int node) {
      if (node >= 0 && node < n_comp && degree[node] > 0) {
        degree[node] -= 1;
      }
    };

    dec_deg(edges[e1].u);
    dec_deg(edges[e1].v);
    dec_deg(edges[e2].u);
    dec_deg(edges[e2].v);

    // Add derived edge.
    int derived_idx = static_cast<int>(edges.size());
    edges.push_back(derived);
    inc[derived.u].push_back(derived_idx);
    inc[derived.v].push_back(derived_idx);
    degree[derived.u] += 1;
    degree[derived.v] += 1;

    if (degree[derived.u] == 2) {
      queue.push_back(derived.u);
    }
    if (degree[derived.v] == 2) {
      queue.push_back(derived.v);
    }
  }

  // Build final node set.
  map.comp_to_final_node.assign(n_comp, -1);
  std::vector<int> final_to_comp;
  final_to_comp.reserve(n_comp);

  for (int c = 0; c < n_comp; ++c) {
    if (!node_active[c]) {
      continue;
    }
    if (degree[c] == 0) {
      continue;
    }
    int idx = static_cast<int>(final_to_comp.size());
    map.comp_to_final_node[c] = idx;
    final_to_comp.push_back(c);
  }

  if (final_to_comp.empty()) {
    int c0 = map.orig_event_to_comp[0];
    map.comp_to_final_node[c0] = 0;
    final_to_comp.push_back(c0);
  }
  map.final_node_to_comp = final_to_comp;

  // Assemble reduced instance and cost tables.
  Instance inst;
  inst.num_events = static_cast<int>(final_to_comp.size());
  inst.event_ids.reserve(inst.num_events);
  for (int comp : final_to_comp) {
    inst.event_ids.push_back(map.comp_rep_event_id[comp]);
  }
  inst.out_edges.assign(inst.num_events, {});
  inst.in_edges.assign(inst.num_events, {});
  inst.neighbors.assign(inst.num_events, {});
  inst.objective_offset = objective_offset;

  std::vector<EdgeData> active_edges;
  active_edges.reserve(edges.size());
  for (const auto& e : edges) {
    if (!e.active) {
      continue;
    }
    int fu = map.comp_to_final_node[e.u];
    int fv = map.comp_to_final_node[e.v];
    if (fu < 0 || fv < 0) {
      continue;
    }
    active_edges.push_back(e);
  }

  inst.activities.clear();
  inst.activities.reserve(active_edges.size());
  CostTables cost;
  cost.cost.resize(active_edges.size());
  cost.best_duration.resize(active_edges.size());
  inst.allow_uv.resize(active_edges.size());
  inst.allow_vu.resize(active_edges.size());

  for (int i = 0; i < static_cast<int>(active_edges.size()); ++i) {
    const auto& e = active_edges[i];
    int fu = map.comp_to_final_node[e.u];
    int fv = map.comp_to_final_node[e.v];
    Activity act;
    act.id = e.id;
    act.u = fu;
    act.v = fv;
    act.L = 0;
    act.U = 0;
    act.W = 0;
    act.allowed_mask = e.allowed_mask;
    inst.activities.push_back(act);
    inst.out_edges[fu].push_back(i);
    inst.in_edges[fv].push_back(i);
    inst.neighbors[fu].push_back(fv);
    inst.neighbors[fv].push_back(fu);
    cost.cost[i] = e.cost;
    cost.best_duration[i] = e.best_duration;
    build_allow_tables(act.allowed_mask, inst.allow_uv[i], inst.allow_vu[i]);
  }

  // Ensure deterministic adjacency order for search neighborhoods.
  for (auto& nbr : inst.neighbors) {
    std::sort(nbr.begin(), nbr.end());
    nbr.erase(std::unique(nbr.begin(), nbr.end()), nbr.end());
  }

  PreprocessedProblem out;
  out.inst = std::move(inst);
  out.cost = std::move(cost);
  out.map = std::move(map);
  return out;
}

std::vector<int> reconstruct_original_event_times(
    const PreprocessMapping& map, const std::vector<int>& reduced_t) {
  const int n0 = static_cast<int>(map.orig_event_to_comp.size());
  const int n_comp = static_cast<int>(map.comp_rep_event_id.size());
  if (static_cast<int>(map.final_node_to_comp.size()) !=
      static_cast<int>(reduced_t.size())) {
    throw std::runtime_error("reconstruct_original_event_times: size mismatch.");
  }

  std::vector<int> comp_time(n_comp, 0);
  for (int i = 0; i < static_cast<int>(map.final_node_to_comp.size()); ++i) {
    int c = map.final_node_to_comp[i];
    if (c >= 0 && c < n_comp) {
      comp_time[c] = mod60(reduced_t[i]);
    }
  }

  for (int idx = static_cast<int>(map.degree2_elim.size()) - 1; idx >= 0; --idx) {
    const auto& rec = map.degree2_elim[idx];
    int a = rec.a;
    int b = rec.b;
    int x = rec.node;
    if (a < 0 || b < 0 || x < 0 || a >= n_comp || b >= n_comp || x >= n_comp) {
      continue;
    }
    int ra = comp_time[a];
    int rb = comp_time[b];
    int r = mod60(rb - ra);
    int tx = mod60(ra + rec.arg_tx0[r]);
    comp_time[x] = tx;
  }

  std::vector<int> orig_t(n0, 0);
  for (int e = 0; e < n0; ++e) {
    int comp = map.orig_event_to_comp[e];
    int off = map.orig_event_offset[e];
    if (comp < 0 || comp >= n_comp) {
      orig_t[e] = 0;
      continue;
    }
    orig_t[e] = mod60(comp_time[comp] + off);
  }

  return orig_t;
}
