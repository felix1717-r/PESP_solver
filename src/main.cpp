#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <queue>
#include <sstream>
#include <cctype>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <vector>

// Standalone heuristic solver for periodic timetabling (PESP) with period T=60.
//
// Output contract:
// - Writes `solution.txt` in the current working directory.
// - One line per activity id (ascending): `id; duration;`
//
// High-level approach:
// 1) Parse instance, build per-residue costs and feasibility masks.
// 2) Find any feasible event-time assignment with a small CSP solver (AC-3 + DFS)
//    optionally guided by belief-propagation preferences.
// 3) Improve objective via a portfolio of local-search neighborhoods.
//
// How to read this file:
// - main() is mostly "orchestration": build data, then run a timed loop that
//   alternates intensification (local improvements) and diversification
//   (escaping stagnation).
// - The move implementations live in:
//     * src/search.cpp  (cheap, generic neighborhoods)
//     * src/moves.cpp   (structured/expensive neighborhoods)
//     * src/feas.cpp    (feasibility CSP to produce a starting schedule)
#include "bp.h"
#include "cost.h"
#include "delay_cut.h"
#include "feas.h"
#include "ignore_ladder.h"
#include "instance.h"
#include "moves.h"
#include "search.h"

namespace {

constexpr int64_t kInfCost = (1LL << 60);
bool g_verbose = false;

struct Timer {
  using Clock = std::chrono::steady_clock;
  Clock::time_point start = Clock::now();
  double elapsed() const {
    return std::chrono::duration<double>(Clock::now() - start).count();
  }
};

int mod60(int v) {
  int r = v % 60;
  if (r < 0) {
    r += 60;
  }
  return r;
}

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

bool parse_solution_line(const std::string& line, int& id, int& duration) {
  if (!starts_with_digit(line)) {
    return false;
  }
  std::stringstream ss(line);
  std::string token;
  std::vector<std::string> parts;
  while (std::getline(ss, token, ';')) {
    parts.push_back(trim_token(token));
  }
  if (parts.size() < 2) {
    return false;
  }
  try {
    id = std::stoi(parts[0]);
    duration = std::stoi(parts[1]);
  } catch (...) {
    return false;
  }
  return true;
}

bool build_event_times_from_solution(const Instance& inst,
                                    const std::string& solution_path,
                                    std::vector<int>& t_out) {
  // Parse `solution.txt` (id; duration;) and reconstruct event times modulo 60
  // from the implied residues.
  const int n = inst.num_events;
  const int m = static_cast<int>(inst.activities.size());
  if (n <= 0 || m <= 0) {
    return false;
  }

  std::unordered_map<int, int> id_to_idx;
  id_to_idx.reserve(static_cast<size_t>(m) * 2);
  for (int i = 0; i < m; ++i) {
    id_to_idx[inst.activities[i].id] = i;
  }

  std::vector<int> residue(static_cast<size_t>(m), -1);
  std::vector<char> seen(static_cast<size_t>(m), 0);
  int seen_count = 0;

  std::ifstream in(solution_path);
  if (!in) {
    return false;
  }
  std::string line;
  while (std::getline(in, line)) {
    int id = 0;
    int duration = 0;
    if (!parse_solution_line(line, id, duration)) {
      continue;
    }
    auto it = id_to_idx.find(id);
    if (it == id_to_idx.end()) {
      continue;
    }
    int idx = it->second;
    if (idx < 0 || idx >= m) {
      continue;
    }
    const auto& act = inst.activities[idx];
    if (duration < act.L || duration > act.U) {
      return false;
    }
    int r = mod60(duration);
    if (((act.allowed_mask >> r) & 1ULL) == 0) {
      return false;
    }
    if (!seen[static_cast<size_t>(idx)]) {
      seen[static_cast<size_t>(idx)] = 1;
      seen_count += 1;
    }
    residue[static_cast<size_t>(idx)] = r;
  }

  if (seen_count != m) {
    return false;
  }

  std::vector<std::vector<std::pair<int, int>>> adj(static_cast<size_t>(n));
  for (int i = 0; i < m; ++i) {
    int r = residue[static_cast<size_t>(i)];
    if (r < 0) {
      return false;
    }
    const auto& act = inst.activities[i];
    adj[static_cast<size_t>(act.u)].push_back({act.v, r});
    adj[static_cast<size_t>(act.v)].push_back({act.u, mod60(-r)});
  }

  t_out.assign(static_cast<size_t>(n), -1);
  std::queue<int> q;
  for (int root = 0; root < n; ++root) {
    if (t_out[static_cast<size_t>(root)] != -1) {
      continue;
    }
    t_out[static_cast<size_t>(root)] = 0;
    q.push(root);
    while (!q.empty()) {
      int u = q.front();
      q.pop();
      int tu = t_out[static_cast<size_t>(u)];
      for (const auto& [v, diff] : adj[static_cast<size_t>(u)]) {
        int tv = mod60(tu + diff);
        if (t_out[static_cast<size_t>(v)] == -1) {
          t_out[static_cast<size_t>(v)] = tv;
          q.push(v);
        } else if (t_out[static_cast<size_t>(v)] != tv) {
          return false;
        }
      }
    }
  }
  return is_feasible(inst, t_out);
}

std::vector<int> parse_delaycut_ds(const std::string& spec) {
  // Formats:
  // - "k"        => {1,2,...,k} (clamped to 1..29)
  // - "a,b,c"    => explicit list (each clamped to 1..29)
  std::vector<int> out;
  if (spec.empty()) {
    return out;
  }
  auto clamp_d = [](int d) { return std::max(1, std::min(29, d)); };
  if (spec.find(',') != std::string::npos) {
    size_t pos = 0;
    while (pos < spec.size()) {
      size_t next = spec.find(',', pos);
      std::string token =
          spec.substr(pos, next == std::string::npos ? std::string::npos
                                                     : next - pos);
      if (!token.empty()) {
        out.push_back(clamp_d(std::stoi(token)));
      }
      if (next == std::string::npos) {
        break;
      }
      pos = next + 1;
    }
  } else {
    int max_d = clamp_d(std::stoi(spec));
    for (int d = 1; d <= max_d; ++d) {
      out.push_back(d);
    }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

void log_phase(const std::string& name, const SearchStats& stats) {
  // Helper to keep stderr logs consistent across phases.
  if (!g_verbose) {
    return;
  }
  double gain_per_sec = stats.time_sec > 0.0
                            ? static_cast<double>(stats.net_gain) /
                                  stats.time_sec
                            : 0.0;
  std::cerr << "[phase] " << name << " " << std::fixed << std::setprecision(3)
            << stats.time_sec << " attempts " << stats.attempts << " accepts "
            << stats.accepts << " obj_in " << stats.obj_in << " obj_out "
            << stats.obj_out << " net_gain " << stats.net_gain
            << " gain_per_sec " << gain_per_sec;
  if (stats.feasible > 0 || stats.infeasible > 0) {
    std::cerr << " feasible " << stats.feasible << " infeasible "
              << stats.infeasible;
  }
  if (stats.worse_accepts > 0) {
    std::cerr << " worse_accepts " << stats.worse_accepts;
  }
  if (stats.allow_worse > 0) {
    std::cerr << " allow_worse " << stats.allow_worse;
  }
  if (stats.temp_start > 0.0 || stats.temp_end > 0.0) {
    std::cerr << " temp " << stats.temp_start << "->" << stats.temp_end;
  }
  std::cerr << "\n";
}

void log_phase_time(const std::string& name, double seconds) {
  if (!g_verbose) {
    return;
  }
  std::cerr << "[phase] " << name << " " << std::fixed << std::setprecision(3)
            << seconds << "\n";
}

__int128 abs128(int64_t v) { return v < 0 ? -static_cast<__int128>(v) : v; }

// Upper bound on |objective| for schedules on this instance.
//
// The verifier objective is Σ (D-L)*W, where D is always in [L,U]. Therefore
// |(D-L)*W| <= (U-L)*|W| per activity. We add |objective_offset| from
// preprocessing and clamp to int64 range.
int64_t objective_abs_bound(const Instance& inst) {
  __int128 bound = abs128(inst.objective_offset);
  for (const auto& act : inst.activities) {
    __int128 span = static_cast<__int128>(act.U) - static_cast<__int128>(act.L);
    if (span < 0) {
      span = -span;
    }
    __int128 w = static_cast<__int128>(act.W);
    if (w < 0) {
      w = -w;
    }
    bound += span * w;
    if (bound > static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
      return std::numeric_limits<int64_t>::max();
    }
  }
  return static_cast<int64_t>(bound);
}

bool objective_looks_corrupt(int64_t obj, int64_t abs_bound) {
  if (obj >= kInfCost) {
    return true;
  }
  if (abs_bound <= 0) {
    return false;
  }
  return abs128(obj) > static_cast<__int128>(abs_bound);
}

struct Options {
  std::string instance_path;
  double time_limit = 60.0;
  int64_t target_obj = 30000000;
  uint32_t seed = 12345;
  std::string warm_start_path;
  bool trace = false;
  bool verbose = false;
  int ignore_levels = 0;
  int64_t ignore_budget = 0;
  int delaycut_rounds = 0;
  std::string delaycut_ds;
  int delaycut_max_iters = 200;
  int64_t delaycut_allow_worse = 0;
  bool delaycut_random = false;
  int archive_size = 40;
  double archive_min_hamming = 0.12;
  int teleport_stagnation = 4;
  double teleport_prob = 0.35;
  double teleport_min_hamming = 0.18;
  int teleport_score_topk = 80;
  int ruin_recreate_stagnation = 3;
  int ruin_recreate_topk_edges = 120;
  int ruin_recreate_attempts = 20;
  int ruin_recreate_nodes = 140;
  double uphill_scale = 1.0;
  int uphill_start = 2;
};

Options parse_args(int argc, char** argv) {
  // Lightweight flag parser (intentionally no external deps).
  if (argc < 2) {
    throw std::runtime_error(
        "Usage: ./solver <instance> [--time_limit s] [--seed n] "
        "[--target_obj v] [--trace] [--verbose] "
        "[--warm_start path] "
        "[--ignore_levels k] "
        "[--ignore_budget w] [--delaycut_rounds k] [--delaycut_ds list|max] "
        "[--delaycut_max_iters k] [--delaycut_allow_worse v] "
        "[--delaycut_random] [--archive_size k] [--archive_min_hamming x] "
        "[--teleport_stagnation k] [--teleport_prob p] "
        "[--teleport_min_hamming x] [--teleport_score_topk k] "
        "[--ruin_recreate_stagnation k] [--ruin_recreate_topk_edges k] "
        "[--ruin_recreate_attempts k] [--ruin_recreate_nodes k] "
        "[--uphill_scale x] [--uphill_start k]");
  }
  Options opt;
  opt.instance_path = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--time_limit" && i + 1 < argc) {
      opt.time_limit = std::stod(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      opt.seed = static_cast<uint32_t>(std::stoul(argv[++i]));
    } else if (arg == "--target_obj" && i + 1 < argc) {
      opt.target_obj = std::stoll(argv[++i]);
    } else if (arg == "--warm_start" && i + 1 < argc) {
      opt.warm_start_path = argv[++i];
    } else if (arg == "--trace") {
      opt.trace = true;
    } else if (arg == "--verbose") {
      opt.verbose = true;
    } else if (arg == "--ignore_levels" && i + 1 < argc) {
      opt.ignore_levels = std::stoi(argv[++i]);
    } else if (arg == "--ignore_budget" && i + 1 < argc) {
      opt.ignore_budget = std::stoll(argv[++i]);
    } else if (arg == "--delaycut_rounds" && i + 1 < argc) {
      opt.delaycut_rounds = std::stoi(argv[++i]);
    } else if (arg == "--delaycut_ds" && i + 1 < argc) {
      opt.delaycut_ds = argv[++i];
    } else if (arg == "--delaycut_max_iters" && i + 1 < argc) {
      opt.delaycut_max_iters = std::stoi(argv[++i]);
    } else if (arg == "--delaycut_allow_worse" && i + 1 < argc) {
      opt.delaycut_allow_worse = std::stoll(argv[++i]);
    } else if (arg == "--delaycut_random") {
      opt.delaycut_random = true;
    } else if (arg == "--archive_size" && i + 1 < argc) {
      opt.archive_size = std::max(0, std::stoi(argv[++i]));
    } else if (arg == "--archive_min_hamming" && i + 1 < argc) {
      opt.archive_min_hamming = std::stod(argv[++i]);
    } else if (arg == "--teleport_stagnation" && i + 1 < argc) {
      opt.teleport_stagnation = std::max(0, std::stoi(argv[++i]));
    } else if (arg == "--teleport_prob" && i + 1 < argc) {
      opt.teleport_prob = std::stod(argv[++i]);
    } else if (arg == "--teleport_min_hamming" && i + 1 < argc) {
      opt.teleport_min_hamming = std::stod(argv[++i]);
    } else if (arg == "--teleport_score_topk" && i + 1 < argc) {
      opt.teleport_score_topk = std::max(0, std::stoi(argv[++i]));
    } else if (arg == "--ruin_recreate_stagnation" && i + 1 < argc) {
      opt.ruin_recreate_stagnation = std::max(0, std::stoi(argv[++i]));
    } else if (arg == "--ruin_recreate_topk_edges" && i + 1 < argc) {
      opt.ruin_recreate_topk_edges = std::max(0, std::stoi(argv[++i]));
    } else if (arg == "--ruin_recreate_attempts" && i + 1 < argc) {
      opt.ruin_recreate_attempts = std::max(0, std::stoi(argv[++i]));
    } else if (arg == "--ruin_recreate_nodes" && i + 1 < argc) {
      opt.ruin_recreate_nodes = std::max(0, std::stoi(argv[++i]));
    } else if (arg == "--uphill_scale" && i + 1 < argc) {
      opt.uphill_scale = std::max(0.0, std::stod(argv[++i]));
    } else if (arg == "--uphill_start" && i + 1 < argc) {
      opt.uphill_start = std::max(0, std::stoi(argv[++i]));
    }
  }
  return opt;
}

uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

uint64_t schedule_hash(const std::vector<int>& t) {
  // Hash of the full schedule vector; used only for de-dup in archives/pools.
  uint64_t h = 0x6eed0e9da4d94a4fULL;
  for (size_t i = 0; i < t.size(); ++i) {
    uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(t[i]));
    x ^= splitmix64(static_cast<uint64_t>(i) + 0x9e3779b97f4a7c15ULL);
    h ^= splitmix64(x + (h << 1));
  }
  return h;
}

void write_solution(const std::string& path, const Instance& inst,
                    const CostTables& cost, const std::vector<int>& t) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Failed to open solution file for writing.");
  }

  for (size_t i = 0; i < inst.activities.size(); ++i) {
    const auto& act = inst.activities[i];
    int r = mod60(t[static_cast<size_t>(act.v)] - t[static_cast<size_t>(act.u)]);
    int duration = cost.best_duration[i][r];
    if (duration < 0) {
      throw std::runtime_error("No feasible duration for activity.");
    }
    out << act.id << "; " << duration << ";\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Options opt = parse_args(argc, argv);
    g_verbose = opt.verbose;
    Timer global_timer;

    auto load_start = Timer::Clock::now();
    // 1) Load the instance and derive per-residue objective costs.
    //
    // `Instance` stores feasible residues per activity (allowed_mask) and
    // adjacency lists for fast neighborhood evaluation.
    //
    // `CostTables` turns the verifier objective into a simple lookup:
    // `cost.cost[i][r]` = min_{D in [L,U], D mod 60 = r} (D-L)*W
    Instance orig = Instance::load(opt.instance_path);
    CostTables orig_cost = build_costs(orig);
    Instance inst = orig;
    CostTables cost = orig_cost;

    // 2) Build helper structures used by local search.
    FeasibilitySolver feas(inst);
    TreeCache tree = build_spanning_tree(inst);
    LineCache lines;
    bool have_lines = false;
    int line_full_pass = 0;
    {
      // Optional: load additional line/stop metadata (if present next to the
      // instance). When available, we can run much stronger line-based moves.
      std::filesystem::path inst_path(opt.instance_path);
      std::filesystem::path base_dir = inst_path.parent_path() / inst_path.stem();
      std::filesystem::path events_path = base_dir / "Events.csv";
      std::filesystem::path activities_path = base_dir / "Activities.csv";
      if (std::filesystem::exists(events_path) &&
          std::filesystem::exists(activities_path)) {
        lines =
            build_line_cache(inst, events_path.string(), activities_path.string());
        have_lines = !lines.groups.empty();
        if (have_lines) {
          if (g_verbose) {
            std::cerr << "[stat] LINE_GROUPS " << lines.groups.size() << "\n";
          }
          line_full_pass = static_cast<int>(lines.groups.size());
        }
      }
    }
    double load_time = std::chrono::duration<double>(Timer::Clock::now() -
                                                     load_start)
                           .count();
    log_phase_time("load+precompute", load_time);

    CostTables cost_change;
    bool have_change_cost = false;
    if (have_lines && lines.activity_type.size() == inst.activities.size()) {
      // Alternate objective that emphasizes (i.e., downweights) specific
      // activity types (typically "change" / transfer edges). This is used as a
      // "focus lens" in some probe/escape phases: optimize under cost_change,
      // then evaluate under the true cost to keep only real improvements.
      const int change_scale = 5;
      cost_change = cost;
      for (size_t i = 0; i < inst.activities.size(); ++i) {
        uint8_t type = lines.activity_type[i];
        if (type == 1 || type == 2) {
          for (int r = 0; r < 60; ++r) {
            if (cost_change.cost[i][r] < kInfCost) {
              cost_change.cost[i][r] = cost_change.cost[i][r] / change_scale;
            }
          }
        }
      }
      have_change_cost = true;
    }

    IgnoreLadder ignore_ladder;
    if (opt.ignore_levels > 0) {
      // Another optional diversification mechanism: build multiple relaxed cost
      // tables by zeroing some "free arcs". We can escape local minima by
      // temporarily optimizing a relaxed objective, then pulling the solution
      // back to the true objective.
      ignore_ladder =
          build_ignore_ladder(inst, cost, opt.ignore_levels, opt.ignore_budget);
      if (!ignore_ladder.levels.empty()) {
        if (g_verbose) {
          std::cerr << "[stat] IGNORE_LEVELS " << ignore_ladder.levels.size()
                    << "\n";
        }
      }
    }

    std::vector<int> gls_penalty(inst.activities.size(), 0);
    CostTables cost_gls = cost;
    std::vector<int64_t> gls_edge_costs(inst.activities.size(), 0);
    int64_t gls_lambda = 0;
    bool gls_ready = false;
    auto rebuild_gls = [&]() {
      // Guided Local Search (GLS):
      // Maintain penalties on "problematic" edges and solve a temporarily
      // modified objective: cost + lambda * penalty.
      for (size_t i = 0; i < inst.activities.size(); ++i) {
        int64_t penalty = static_cast<int64_t>(gls_penalty[i]) * gls_lambda;
        for (int r = 0; r < 60; ++r) {
          if (cost.cost[i][r] >= kInfCost) {
            cost_gls.cost[i][r] = kInfCost;
          } else {
            cost_gls.cost[i][r] = cost.cost[i][r] + penalty;
          }
        }
      }
      gls_ready = true;
    };
    auto update_gls = [&](const std::vector<int>& t) {
      // Compute edge utilities and increment penalties of the top few edges.
      // Utility here is proportional to current cost and inversely proportional
      // to how often we've penalized that edge already.
      int64_t total = 0;
      for (size_t i = 0; i < inst.activities.size(); ++i) {
        const auto& act = inst.activities[i];
        int r = mod60(t[act.v] - t[act.u]);
        int64_t c = cost.cost[i][r];
        gls_edge_costs[i] = c;
        if (c < kInfCost) {
          total += c;
        }
      }
      int64_t avg = total / std::max<int64_t>(1, inst.activities.size());
      gls_lambda = std::max<int64_t>(1, avg / 5);
      std::vector<std::pair<int64_t, int>> util;
      util.reserve(inst.activities.size());
      for (size_t i = 0; i < inst.activities.size(); ++i) {
        if (gls_edge_costs[i] >= kInfCost) {
          continue;
        }
        int64_t u = gls_edge_costs[i] / (1 + gls_penalty[i]);
        util.push_back({u, static_cast<int>(i)});
      }
      int topk = std::min(50, static_cast<int>(util.size()));
      if (topk > 0) {
        std::nth_element(util.begin(), util.begin() + topk - 1, util.end(),
                         [](const auto& a, const auto& b) {
                           return a.first > b.first;
                         });
        for (int i = 0; i < topk; ++i) {
          gls_penalty[util[i].second] += 1;
        }
        rebuild_gls();
      }
    };

    std::vector<std::array<int64_t, 60>> preference;
    std::vector<std::array<int64_t, 60>> preference_change;
    const std::vector<std::array<int64_t, 60>>* pref_ptr = nullptr;
    const std::vector<std::array<int64_t, 60>>* pref_change_ptr = nullptr;
    if (opt.time_limit > 5.0) {
      // Belief propagation is used only to guide feasibility search:
      // it produces a "soft ranking" of values for each node (lower is better).
      // The CSP solver then branches on better-looking values first.
      int bp_iters = opt.time_limit >= 20.0 ? 8 : 5;
      auto bp_start = Timer::Clock::now();
      preference = run_belief_propagation(inst, cost, bp_iters);
      double bp_time = std::chrono::duration<double>(Timer::Clock::now() -
                                                     bp_start)
                           .count();
      log_phase_time("bp", bp_time);
      pref_ptr = &preference;
      if (have_change_cost) {
        int bp_change_iters = std::max(4, bp_iters - 2);
        auto bp_change_start = Timer::Clock::now();
        preference_change = run_belief_propagation(inst, cost_change,
                                                   bp_change_iters);
        double bp_change_time =
            std::chrono::duration<double>(Timer::Clock::now() -
                                          bp_change_start)
                .count();
        log_phase_time("bp_change", bp_change_time);
        pref_change_ptr = &preference_change;
      }
    }

    std::ofstream trace_file;
    if (opt.trace) {
      trace_file.open("trace.csv");
      trace_file << "time,objective\n";
    }

    std::mt19937 rng(opt.seed);

    if (have_lines) {
      // Precompute a small pattern library per line group. This enables
      // coarse-grained (pattern, shift) coordination across lines.
      auto pat_start = Timer::Clock::now();
      int patterns_per_group = 6;
      build_line_patterns(inst, cost, lines, rng, patterns_per_group);
      double pat_time =
          std::chrono::duration<double>(Timer::Clock::now() - pat_start)
              .count();
      log_phase_time("line_patterns", pat_time);
    }

    DelayCutOptions delay_opt;
    delay_opt.rounds = opt.delaycut_rounds;
    delay_opt.ds = parse_delaycut_ds(opt.delaycut_ds);
    delay_opt.max_iters = opt.delaycut_max_iters;
    delay_opt.allow_worse = opt.delaycut_allow_worse;
    delay_opt.random_init = opt.delaycut_random;
    if (delay_opt.rounds > 0 && delay_opt.ds.empty()) {
      for (int d = 1; d <= 6; ++d) {
        delay_opt.ds.push_back(d);
      }
    }

    // 3) Candidate pool search.
    //
    // We keep a small pool of feasible candidates and repeatedly pick one to
    // improve. This helps avoid over-committing to a single basin early on.
    const int n = inst.num_events;
    const int shift_attempts_probe = std::max(10, n / 200);
    const int shift_attempts_slice = std::min(120, std::max(30, n / 30));
    const int subset_attempts_slice = 20;
    const int subset_attempts_escape = 40;
    const int subset_min_size = std::max(20, n / 200);
    const int subset_max_size = std::min(n, std::max(200, n / 10));
    const int tree_sub_attempts_slice = std::min(20, std::max(6, n / 400));
    const int tree_sub_attempts_escape = std::min(40, std::max(12, n / 200));
    const int tree_sub_max_nodes = 12;
    std::vector<Candidate> pool;
    pool.reserve(8);

    Candidate best;
    best.obj = kInfCost;
    const int64_t obj_abs_bound = objective_abs_bound(inst);

    std::vector<std::vector<int>> ignore_seed_t(ignore_ladder.levels.size());
    std::vector<int64_t> ignore_seed_master_obj(ignore_ladder.levels.size(),
                                                kInfCost);

    if (!opt.warm_start_path.empty()) {
      std::vector<int> warm_t_orig;
      bool ok = build_event_times_from_solution(orig, opt.warm_start_path,
                                                warm_t_orig);
      if (ok) {
        std::vector<int> warm_t = std::move(warm_t_orig);
        if (is_feasible(inst, warm_t)) {
          Candidate warm;
          warm.t = std::move(warm_t);
          warm.obj = compute_objective(inst, cost, warm.t);
          if (!objective_looks_corrupt(warm.obj, obj_abs_bound) &&
              warm.obj < kInfCost) {
            if (g_verbose) {
              std::cerr << "[stat] WARM_START_OBJECTIVE " << warm.obj << "\n";
            }
            bool is_new_best = warm.obj < best.obj;
            pool.push_back(std::move(warm));
            if (is_new_best) {
              best = pool.back();
              std::cerr << "[stat] BEST_OBJECTIVE " << best.obj << "\n";
              if (!ignore_ladder.levels.empty()) {
                for (size_t li = 0; li < ignore_ladder.levels.size(); ++li) {
                  ignore_seed_t[li] = best.t;
                  ignore_seed_master_obj[li] = best.obj;
                }
              }
            }
          }
        }
      }
    }

    double probe_budget = opt.time_limit * 0.2;
    if (probe_budget < 2.0) {
      probe_budget = std::min(2.0, opt.time_limit * 0.5);
    }
    int max_candidates = 8;
    if (opt.time_limit < 30.0) {
      max_candidates = 6;
    }
    if (opt.time_limit < 10.0) {
      max_candidates = 3;
    }

    int cand_id = 0;
    while (cand_id < max_candidates &&
           global_timer.elapsed() < probe_budget) {
      double remaining = opt.time_limit - global_timer.elapsed();
      if (remaining <= 0.5) {
        break;
      }

      Candidate cand;
      bool change_focus = have_change_cost && (cand_id % 2 == 1);
      const auto* cand_pref = pref_ptr;
      if (change_focus && pref_change_ptr) {
        cand_pref = pref_change_ptr;
      } else if (cand_id % 3 == 2) {
        cand_pref = nullptr;
      }
      if (!feas.solve(cand.t, rng, std::min(1.5, remaining * 0.5),
                      cand_pref)) {
        break;
      }
      cand.obj = compute_objective(inst, cost, cand.t);
      if (cand.obj >= kInfCost) {
        continue;
      }

      int64_t obj_before = cand.obj;
      if (change_focus && have_lines) {
        cand.obj = compute_objective(inst, cost_change, cand.t);
        int change_lines = std::min(line_full_pass, 80);
        for (int pass = 0; pass < 2; ++pass) {
          SearchStats cf_line =
              line_reopt(inst, cost_change, lines, cand, rng, change_lines);
          if (cf_line.attempts > 0) {
            log_phase("probe_change_dp_" + std::to_string(cand_id) + "_" +
                          std::to_string(pass),
                      cf_line);
          }
          if (cf_line.net_gain == 0) {
            break;
          }
        }
        SearchStats cf_shift =
            line_shift(inst, cost_change, lines, cand, rng, 1);
        if (cf_shift.attempts > 0) {
          log_phase("probe_change_line_" + std::to_string(cand_id), cf_shift);
        }
        SearchStats cf_local =
            local_descent(inst, cost_change, cand, rng, 0.08);
        if (cf_local.attempts > 0) {
          log_phase("probe_change_local_" + std::to_string(cand_id), cf_local);
        }
        cand.obj = compute_objective(inst, cost, cand.t);
        if (cand.obj >= kInfCost) {
          continue;
        }
      }

      if (have_lines) {
        double master_time = std::min(0.15, remaining * 0.15);
        if (master_time > 0.01) {
          SearchStats master =
              line_master_reopt(inst, cost, lines, cand, rng, 2, 6, master_time);
          if (master.attempts > 0) {
            log_phase("probe_line_master_" + std::to_string(cand_id), master);
          }
        }
      }

      double sa_time = std::min(0.2, remaining * 0.2);
      SearchStats sa;
      if (sa_time > 0.02) {
        sa = subtree_sa(inst, cost, tree, cand, rng, sa_time, 0.0, 0.0);
        log_phase("probe_sa_" + std::to_string(cand_id), sa);
      }
      double slice = std::min(0.8, probe_budget - global_timer.elapsed());
      if (slice < 0.1) {
        slice = std::min(0.1, remaining);
      }
      SearchStats stats =
          local_descent(inst, cost, cand, rng, std::max(0.05, slice));
      log_phase("probe_" + std::to_string(cand_id), stats);
      SearchStats shift =
          subtree_shift(inst, cost, tree, cand, rng, shift_attempts_probe);
      if (shift.attempts > 0) {
        log_phase("probe_shift_" + std::to_string(cand_id), shift);
      }
      SearchStats line;
      if (have_lines) {
        line = line_shift(inst, cost, lines, cand, rng, 2);
        if (line.attempts > 0) {
          log_phase("probe_line_" + std::to_string(cand_id), line);
        }
      }
      SearchStats line_sa_stats;
      if (have_lines) {
        line_sa_stats =
            line_sa(inst, cost, lines, cand, rng, 0.1, 0.0, 0.0);
        if (line_sa_stats.attempts > 0) {
          log_phase("probe_line_sa_" + std::to_string(cand_id), line_sa_stats);
        }
      }
      SearchStats line_dp_stats;
      if (have_lines) {
        int max_lines = std::min(line_full_pass, 40);
        line_dp_stats = line_reopt(inst, cost, lines, cand, rng, max_lines);
        if (line_dp_stats.attempts > 0) {
          log_phase("probe_line_dp_" + std::to_string(cand_id), line_dp_stats);
        }
      }
      SearchStats post = local_descent(inst, cost, cand, rng, 0.05);
      if (post.attempts > 0) {
        log_phase("probe_post_" + std::to_string(cand_id), post);
      }
      double gain_time =
          stats.time_sec + shift.time_sec + post.time_sec + sa.time_sec +
          line.time_sec + line_sa_stats.time_sec + line_dp_stats.time_sec;
      int64_t gain_total =
          stats.net_gain + shift.net_gain + post.net_gain + sa.net_gain +
          line.net_gain + line_sa_stats.net_gain + line_dp_stats.net_gain;
      cand.gain_rate_recent =
          gain_time > 0.0 ? static_cast<double>(gain_total) / gain_time : 0.0;
      cand.stagnation_slices = gain_total > 0 ? 0 : 1;

      // Defensive objective recomputation:
      // Some neighborhoods update `cand.obj` incrementally; if a rare bug
      // corrupts that accumulator, we can incorrectly accept a nonsensical
      // "best" (often a huge negative) and terminate early.
      cand.obj = compute_objective(inst, cost, cand.t);
      if (objective_looks_corrupt(cand.obj, obj_abs_bound)) {
        cand_id++;
        continue;
      }
      if (cand.obj < best.obj) {
        best = cand;
        std::cerr << "[stat] BEST_OBJECTIVE " << best.obj << "\n";
        if (!ignore_ladder.levels.empty()) {
          for (size_t li = 0; li < ignore_ladder.levels.size(); ++li) {
            ignore_seed_t[li] = best.t;
            ignore_seed_master_obj[li] = best.obj;
          }
        }
      }

      if (opt.trace && trace_file) {
        trace_file << global_timer.elapsed() << "," << best.obj << "\n";
      }

      pool.push_back(std::move(cand));
      cand_id++;

      if (best.obj <= opt.target_obj) {
        break;
      }

      if (cand.obj >= obj_before && global_timer.elapsed() > probe_budget) {
        break;
      }
    }

    if (pool.empty()) {
      Candidate cand;
      if (!feas.solve(cand.t, rng, std::min(5.0, opt.time_limit), pref_ptr)) {
        std::cerr << "Failed to find a feasible timetable.\n";
        return 1;
      }
      cand.obj = compute_objective(inst, cost, cand.t);
      best = cand;
      pool.push_back(std::move(cand));
    }

    struct Snapshot {
      std::vector<int> t;
      int64_t obj = kInfCost;
      double when_sec = 0.0;
      uint64_t h = 0;
    };

    auto clamp01 = [](double x) { return std::max(0.0, std::min(1.0, x)); };
    opt.archive_min_hamming = clamp01(opt.archive_min_hamming);
    opt.teleport_min_hamming = clamp01(opt.teleport_min_hamming);
    opt.teleport_prob = clamp01(opt.teleport_prob);

    std::vector<Snapshot> archive;
    archive.reserve(static_cast<size_t>(std::max(0, opt.archive_size)));
    std::unordered_set<uint64_t> archive_hashes;

    auto maybe_add_snapshot = [&](const Candidate& cand) {
      if (opt.archive_size <= 0) {
        return;
      }
      if (cand.t.empty() || cand.obj >= kInfCost) {
        return;
      }
      Snapshot s;
      s.t = cand.t;
      s.obj = cand.obj;
      s.when_sec = global_timer.elapsed();
      s.h = schedule_hash(s.t);
      if (archive_hashes.find(s.h) != archive_hashes.end()) {
        return;
      }
      for (const auto& e : archive) {
        if (hamming_distance(e.t, s.t) < opt.archive_min_hamming) {
          return;
        }
      }
      if (static_cast<int>(archive.size()) < opt.archive_size) {
        archive_hashes.insert(s.h);
        archive.push_back(std::move(s));
        return;
      }
      // Replace policy: keep diversity, but allow some "worse" checkpoints by
      // random replacement half the time (helps backtracking/teleporting).
      int worst_idx = 0;
      for (int i = 1; i < static_cast<int>(archive.size()); ++i) {
        if (archive[i].obj > archive[worst_idx].obj) {
          worst_idx = i;
        }
      }
      std::uniform_int_distribution<int> pick_idx(
          0, static_cast<int>(archive.size()) - 1);
      int idx = (std::uniform_int_distribution<int>(0, 1)(rng) == 0)
                    ? worst_idx
                    : pick_idx(rng);
      archive_hashes.erase(archive[idx].h);
      archive[idx] = std::move(s);
      archive_hashes.insert(archive[idx].h);
    };

    auto try_teleport = [&](Candidate& cand) -> bool {
      if (opt.teleport_prob <= 0.0 || opt.teleport_stagnation <= 0 ||
          static_cast<int>(cand.stagnation_slices) < opt.teleport_stagnation) {
        return false;
      }
      if (archive.empty()) {
        return false;
      }
      std::uniform_real_distribution<double> u01(0.0, 1.0);
      if (u01(rng) > opt.teleport_prob) {
        return false;
      }

      std::vector<int> eligible;
      eligible.reserve(archive.size());
      for (int i = 0; i < static_cast<int>(archive.size()); ++i) {
        double d = hamming_distance(cand.t, archive[i].t);
        if (d >= opt.teleport_min_hamming) {
          eligible.push_back(i);
        }
      }
      if (eligible.empty()) {
        for (int i = 0; i < static_cast<int>(archive.size()); ++i) {
          eligible.push_back(i);
        }
      }

      int pick_idx = eligible[0];
      if (opt.teleport_score_topk <= 0) {
        std::uniform_int_distribution<int> pick(
            0, static_cast<int>(eligible.size()) - 1);
        pick_idx = eligible[pick(rng)];
      } else {
        // Complementarity-based selection: prefer checkpoints that are good on
        // the currently most expensive edges.
        const int m = static_cast<int>(inst.activities.size());
        std::vector<std::pair<int64_t, int>> edge_costs;
        edge_costs.reserve(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) {
          const auto& act = inst.activities[i];
          int r = mod60(cand.t[act.v] - cand.t[act.u]);
          int64_t c = cost.cost[i][r];
          if (c >= kInfCost) {
            continue;
          }
          edge_costs.push_back({c, i});
        }
        int topk = std::min(opt.teleport_score_topk,
                            static_cast<int>(edge_costs.size()));
        if (topk <= 0) {
          std::uniform_int_distribution<int> pick(
              0, static_cast<int>(eligible.size()) - 1);
          pick_idx = eligible[pick(rng)];
        } else {
          std::nth_element(edge_costs.begin(), edge_costs.begin() + topk - 1,
                           edge_costs.end(),
                           [](const auto& a, const auto& b) {
                             return a.first > b.first;
                           });
          std::vector<int> top_edges;
          top_edges.reserve(static_cast<size_t>(topk));
          for (int i = 0; i < topk; ++i) {
            top_edges.push_back(edge_costs[i].second);
          }

          int64_t best_score = std::numeric_limits<int64_t>::max();
          int64_t best_obj = kInfCost;
          for (int idx : eligible) {
            const Snapshot& s = archive[idx];
            int64_t score = 0;
            for (int ei : top_edges) {
              const auto& act = inst.activities[ei];
              int r = mod60(s.t[act.v] - s.t[act.u]);
              int64_t c = cost.cost[ei][r];
              if (c >= kInfCost) {
                score = std::numeric_limits<int64_t>::max() / 4;
                break;
              }
              score += c;
              if (score < 0 || score >= std::numeric_limits<int64_t>::max() / 4) {
                break;
              }
            }
            if (score < best_score || (score == best_score && s.obj < best_obj)) {
              best_score = score;
              best_obj = s.obj;
              pick_idx = idx;
            }
          }
        }
      }

      const Snapshot& s = archive[pick_idx];
      cand.t = s.t;
      cand.obj = s.obj;
      cand.gain_rate_recent = 0.0;
      cand.stagnation_slices = 0;
      return true;
    };

    struct UphillSummary {
      int64_t worse_shift = 0;
      int64_t worse_exact = 0;
      int64_t worse_sa = 0;
      int64_t sa_feasible = 0;
      int64_t sa_infeasible = 0;
    };
    UphillSummary uphill;

    auto uphill_budget = [&](const Candidate& c, double mult) -> int64_t {
      if (opt.uphill_scale <= 0.0) {
        return 0;
      }
      int s = static_cast<int>(c.stagnation_slices) - std::max(0, opt.uphill_start) +
              1;
      if (s <= 0) {
        return 0;
      }
      const int m = static_cast<int>(inst.activities.size());
      int64_t base = 1;
      if (m > 0 && c.obj != 0) {
        __int128 abs_obj = abs128(c.obj);
        if (abs_obj > static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
          abs_obj = static_cast<__int128>(std::numeric_limits<int64_t>::max());
        }
        base = std::max<int64_t>(1, static_cast<int64_t>(abs_obj) / m);
      }
      double base_d = static_cast<double>(base);
      double allow_d =
          opt.uphill_scale * mult * (8.0 * static_cast<double>(s)) * base_d;
      double cap_d = opt.uphill_scale * mult * 250.0 * base_d;
      double out_d = std::min(allow_d, cap_d);
      if (!(out_d > 0.0)) {
        return 0;
      }
      if (out_d > static_cast<double>(std::numeric_limits<int64_t>::max())) {
        return std::numeric_limits<int64_t>::max();
      }
      return static_cast<int64_t>(out_d);
    };

    int slice_id = 0;
    while (global_timer.elapsed() < opt.time_limit &&
           best.obj > opt.target_obj) {
      // Choose which candidate from the pool to work on next.
      //
      // Score is a mixture of:
      // - exploitation: recent improvement rate (gain_rate_recent)
      // - exploration: novelty relative to current global best (Hamming distance)
      // - gap: how far behind the global best this candidate is
      double max_gain = 0.0;
      for (const auto& cand : pool) {
        if (cand.gain_rate_recent > max_gain) {
          max_gain = cand.gain_rate_recent;
        }
      }
      int best_idx = 0;
      double best_score = -1e9;
      for (int i = 0; i < static_cast<int>(pool.size()); ++i) {
        const auto& cand = pool[i];
        double norm_gain = max_gain > 0.0 ? cand.gain_rate_recent / max_gain : 0;
        double novelty =
            best.t.empty() ? 0.0 : hamming_distance(cand.t, best.t);
        double gap = 0.0;
        if (best.obj < kInfCost && cand.obj > best.obj) {
          gap = static_cast<double>(cand.obj - best.obj) /
                static_cast<double>(best.obj + 1);
        }
        double score = 0.6 * norm_gain + 0.3 * novelty + 0.1 * gap;
        if (score > best_score) {
          best_score = score;
          best_idx = i;
        }
      }

      Candidate& cand = pool[best_idx];
      double remaining = opt.time_limit - global_timer.elapsed();
      if (remaining <= 0.05) {
        break;
      }
      double slice = std::min(1.0, remaining);
      int64_t allow_worse_shift = uphill_budget(cand, 1.0);
      int64_t allow_worse_exact = uphill_budget(cand, 2.0);
      if (g_verbose && allow_worse_shift > 0 && slice_id % 50 == 0) {
        std::cerr << "[stat] UPHILL_BUDGET slice " << slice_id
                  << " stagnation " << cand.stagnation_slices << " shift "
                  << allow_worse_shift << " exact " << allow_worse_exact << "\n";
      }

      // "Slice" = small time window of mostly improving moves.
      maybe_add_snapshot(cand);
      SearchStats stats =
          local_descent(inst, cost, cand, rng, std::max(0.03, slice * 0.08));
      if (stats.net_gain > 0 || slice_id % 50 == 0) {
        log_phase("slice_" + std::to_string(slice_id), stats);
      }

      int64_t slice_gain = stats.net_gain;
      double slice_time = stats.time_sec;
      if (remaining > 0.05) {
        SearchStats shift =
            subtree_shift(inst, cost, tree, cand, rng, shift_attempts_slice,
                         allow_worse_shift);
        uphill.worse_shift += shift.worse_accepts;
        if (shift.net_gain > 0 || slice_id % 50 == 0) {
          log_phase("slice_shift_" + std::to_string(slice_id), shift);
        }
        slice_gain += shift.net_gain;
        slice_time += shift.time_sec;
        if (shift.net_gain != 0) {
          SearchStats post =
              local_descent(inst, cost, cand, rng, std::max(0.05, slice * 0.2));
          if (post.net_gain > 0 || slice_id % 50 == 0) {
            log_phase("slice_post_" + std::to_string(slice_id), post);
          }
          slice_gain += post.net_gain;
          slice_time += post.time_sec;
        }
      }

      if (slice_gain <= 0 && remaining > 0.1) {
        SearchStats cut =
            subset_shift(inst, cost, cand, rng, subset_attempts_slice,
                         subset_min_size, subset_max_size, allow_worse_shift);
        uphill.worse_shift += cut.worse_accepts;
        if (cut.net_gain > 0 || slice_id % 50 == 0) {
          log_phase("slice_cut_" + std::to_string(slice_id), cut);
        }
        slice_gain += cut.net_gain;
        slice_time += cut.time_sec;
        if (cut.net_gain != 0) {
          SearchStats post =
              local_descent(inst, cost, cand, rng, std::max(0.05, slice * 0.2));
          if (post.net_gain > 0 || slice_id % 50 == 0) {
            log_phase("slice_cut_post_" + std::to_string(slice_id), post);
          }
          slice_gain += post.net_gain;
          slice_time += post.time_sec;
        }
      }

      if (have_lines && slice_gain <= 0) {
        SearchStats group_shift =
            line_group_shift(inst, cost, lines, cand, rng, 3, 2, 6,
                             allow_worse_shift);
        uphill.worse_shift += group_shift.worse_accepts;
        if (group_shift.net_gain > 0 || slice_id % 50 == 0) {
          log_phase("slice_line_group_" + std::to_string(slice_id), group_shift);
        }
        slice_gain += group_shift.net_gain;
        slice_time += group_shift.time_sec;
      }

      if (have_lines) {
        for (int pass = 0; pass < 3; ++pass) {
          SearchStats line_dp =
              line_reopt(inst, cost, lines, cand, rng, line_full_pass);
          if (line_dp.net_gain > 0 || slice_id % 50 == 0) {
            log_phase("slice_line_dp_" + std::to_string(slice_id), line_dp);
          }
          slice_gain += line_dp.net_gain;
          slice_time += line_dp.time_sec;

          SearchStats line =
              line_shift(inst, cost, lines, cand, rng, 2, allow_worse_shift);
          uphill.worse_shift += line.worse_accepts;
          if (line.net_gain > 0 || slice_id % 50 == 0) {
            log_phase("slice_line_" + std::to_string(slice_id), line);
          }
          slice_gain += line.net_gain;
          slice_time += line.time_sec;

          if (line_dp.net_gain == 0 && line.net_gain == 0) {
            break;
          }
        }
      }

      if (have_lines && slice_gain <= 0) {
        double rem = opt.time_limit - global_timer.elapsed();
        double master_time = std::min(0.12, rem * 0.06);
        if (master_time > 0.01) {
          SearchStats master =
              line_master_reopt(inst, cost, lines, cand, rng, 2, 6, master_time);
          if (master.net_gain > 0 || slice_id % 50 == 0) {
            log_phase("slice_line_master_" + std::to_string(slice_id), master);
          }
          slice_gain += master.net_gain;
          slice_time += master.time_sec;
        }
      }

      if (slice_gain <= 0) {
        // Stagnation: try a bigger "escape" portfolio that may include
        // non-improving moves (SA / random perturb) and exact subproblem solves.
        SearchStats tree_sub = tree_subproblem_reopt(
            inst, cost, tree, cand, rng, tree_sub_attempts_slice,
            tree_sub_max_nodes, allow_worse_exact);
        uphill.worse_exact += tree_sub.worse_accepts;
        if (tree_sub.net_gain > 0 || slice_id % 50 == 0) {
          log_phase("slice_tree_sub_" + std::to_string(slice_id), tree_sub);
        }
        slice_gain += tree_sub.net_gain;
        slice_time += tree_sub.time_sec;
      }

      if (slice_gain <= 0) {
        auto gls_start = Timer::Clock::now();
        std::vector<int> backup_t = cand.t;
        int64_t backup_obj = cand.obj;
        update_gls(cand.t);
        bool accept = false;
        int64_t full_obj = backup_obj;
        if (gls_ready) {
          cand.obj = compute_objective(inst, cost_gls, cand.t);
          if (have_lines) {
            line_reopt(inst, cost_gls, lines, cand, rng, line_full_pass);
          }
          local_descent(inst, cost_gls, cand, rng, 0.05);
          full_obj = compute_objective(inst, cost, cand.t);
          accept = full_obj < backup_obj;
        }
        if (accept) {
          cand.obj = full_obj;
        } else {
          cand.t = std::move(backup_t);
          cand.obj = backup_obj;
        }
        double gls_time =
            std::chrono::duration<double>(Timer::Clock::now() - gls_start)
                .count();
        SearchStats gls_stats;
        gls_stats.obj_in = backup_obj;
        gls_stats.obj_out = cand.obj;
        gls_stats.attempts = 1;
        gls_stats.accepts = accept ? 1 : 0;
        gls_stats.net_gain = accept ? (backup_obj - full_obj) : 0;
        gls_stats.time_sec = gls_time;
        if (gls_stats.net_gain > 0 || slice_id % 50 == 0) {
          log_phase("slice_gls_" + std::to_string(slice_id), gls_stats);
        }
        slice_gain += gls_stats.net_gain;
        slice_time += gls_stats.time_sec;
      }

      int64_t recomputed = compute_objective(inst, cost, cand.t);
      if (recomputed < kInfCost) {
        cand.obj = recomputed;
      }

      if (slice_gain > 0) {
        cand.gain_rate_recent =
            static_cast<double>(slice_gain) / std::max(0.001, slice_time);
        cand.stagnation_slices = 0;
      } else {
        cand.gain_rate_recent = 0.0;
        cand.stagnation_slices += 1;
      }

      if (remaining > 0.2 && try_teleport(cand)) {
        SearchStats shake = random_perturb(inst, cost, cand, rng,
                                           std::max(3, inst.num_events / 20));
        if (shake.attempts > 0) {
          log_phase("teleport_shake_" + std::to_string(slice_id), shake);
        }
        double sa_time = std::min(0.25, remaining * 0.15);
        if (sa_time > 0.02) {
          SearchStats sa =
              subtree_sa(inst, cost, tree, cand, rng, sa_time, 0.0, 0.0);
          uphill.worse_sa += sa.worse_accepts;
          uphill.sa_feasible += sa.feasible;
          uphill.sa_infeasible += sa.infeasible;
          log_phase("teleport_sa_" + std::to_string(slice_id), sa);
        }
        SearchStats post =
            local_descent(inst, cost, cand, rng, std::max(0.05, slice * 0.2));
        if (post.attempts > 0) {
          log_phase("teleport_post_" + std::to_string(slice_id), post);
        }
        cand.obj = compute_objective(inst, cost, cand.t);
      }

      int64_t allow_worse_shift_escape = uphill_budget(cand, 1.0);
      int64_t allow_worse_exact_escape = uphill_budget(cand, 2.0);

      if (cand.stagnation_slices >= 2 && remaining > 0.2) {
        if (opt.ruin_recreate_attempts > 0 && opt.ruin_recreate_nodes >= 2 &&
            opt.ruin_recreate_stagnation > 0 &&
            cand.stagnation_slices >= opt.ruin_recreate_stagnation) {
          // Build seed nodes from the endpoints of currently expensive edges.
          const int m = static_cast<int>(inst.activities.size());
          std::vector<std::pair<int64_t, int>> edge_costs;
          edge_costs.reserve(static_cast<size_t>(m));
          for (int i = 0; i < m; ++i) {
            const auto& act = inst.activities[i];
            int r = mod60(cand.t[act.v] - cand.t[act.u]);
            int64_t c = cost.cost[i][r];
            if (c >= kInfCost) {
              continue;
            }
            edge_costs.push_back({c, i});
          }
          int topk = std::min(opt.ruin_recreate_topk_edges,
                              static_cast<int>(edge_costs.size()));
          if (topk > 0) {
            std::nth_element(edge_costs.begin(), edge_costs.begin() + topk - 1,
                             edge_costs.end(),
                             [](const auto& a, const auto& b) {
                               return a.first > b.first;
                             });
          }
          std::vector<int> seed_nodes;
          seed_nodes.reserve(static_cast<size_t>(std::max(0, topk * 2)));
          std::vector<char> seen_seed(inst.num_events, 0);
          for (int i = 0; i < topk; ++i) {
            const auto& act = inst.activities[edge_costs[i].second];
            if (!seen_seed[act.u]) {
              seen_seed[act.u] = 1;
              seed_nodes.push_back(act.u);
            }
            if (!seen_seed[act.v]) {
              seen_seed[act.v] = 1;
              seed_nodes.push_back(act.v);
            }
          }
          SearchStats rr = tree_subproblem_reopt_seeded(
              inst, cost, tree, cand, rng, seed_nodes,
              opt.ruin_recreate_attempts, opt.ruin_recreate_nodes,
              allow_worse_exact_escape);
          uphill.worse_exact += rr.worse_accepts;
          if (rr.attempts > 0) {
            log_phase("escape_ruin_" + std::to_string(slice_id), rr);
          }
          if (rr.net_gain > 0) {
            SearchStats post = local_descent(
                inst, cost, cand, rng, std::max(0.05, remaining * 0.06));
            if (post.attempts > 0) {
              log_phase("escape_ruin_post_" + std::to_string(slice_id), post);
            }
            continue;
          }
        }

        if (!ignore_ladder.levels.empty()) {
          double ladder_time = std::min(0.25, remaining * 0.15);
          double per_level =
              ladder_time /
              static_cast<double>(
                  std::max<size_t>(1, ignore_ladder.levels.size()));
          bool improved = false;
          for (int li = static_cast<int>(ignore_ladder.levels.size()) - 1;
               li >= 0; --li) {
            if (global_timer.elapsed() + 0.05 >= opt.time_limit) {
              break;
            }
            Candidate tmp;
            tmp.t = (!ignore_seed_t[li].empty() ? ignore_seed_t[li] : cand.t);
            tmp.obj = compute_objective(inst, ignore_ladder.levels[li].cost,
                                        tmp.t);
            if (tmp.obj >= kInfCost) {
              continue;
            }
            local_descent(inst, ignore_ladder.levels[li].cost, tmp, rng,
                          std::max(0.01, per_level * 0.4));
            subset_shift(inst, ignore_ladder.levels[li].cost, tmp, rng,
                         std::max(10, subset_attempts_escape / 4),
                         subset_min_size, subset_max_size);
            if (have_lines) {
              line_reopt(inst, ignore_ladder.levels[li].cost, lines, tmp, rng,
                         std::min(line_full_pass, 80));
            }

            int64_t master_obj = compute_objective(inst, cost, tmp.t);
            if (master_obj < ignore_seed_master_obj[li]) {
              ignore_seed_master_obj[li] = master_obj;
              ignore_seed_t[li] = tmp.t;
            }
            if (master_obj < cand.obj) {
              cand.t = tmp.t;
              cand.obj = master_obj;
              cand.stagnation_slices = 0;
              SearchStats post = local_descent(
                  inst, cost, cand, rng, std::max(0.05, per_level * 0.5));
              if (post.attempts > 0) {
                log_phase("escape_ignore_" + std::to_string(slice_id), post);
              }
              improved = true;
              break;
            }
          }
          if (improved) {
            continue;
          }
        }

        if (delay_opt.rounds > 0) {
          SearchStats dc_stats = delay_cut(inst, cost, cand, rng, delay_opt);
          if (dc_stats.attempts > 0) {
            log_phase("escape_delaycut_" + std::to_string(slice_id), dc_stats);
          }
          if (dc_stats.net_gain > 0) {
            SearchStats post = local_descent(
                inst, cost, cand, rng, std::max(0.05, remaining * 0.05));
            if (post.attempts > 0) {
              log_phase("escape_delaycut_post_" + std::to_string(slice_id),
                        post);
            }
            continue;
          }
        }

        SearchStats change_dp;
        if (have_change_cost && have_lines) {
          cand.obj = compute_objective(inst, cost_change, cand.t);
          change_dp = line_reopt(inst, cost_change, lines, cand, rng,
                                 line_full_pass);
          if (change_dp.attempts > 0) {
            log_phase("escape_change_dp_" + std::to_string(slice_id),
                      change_dp);
          }
          cand.obj = compute_objective(inst, cost, cand.t);
        }
        double sa_time = std::min(0.3, remaining * 0.3);
        SearchStats sa =
            subtree_sa(inst, cost, tree, cand, rng, sa_time, 0.0, 0.0);
        uphill.worse_sa += sa.worse_accepts;
        uphill.sa_feasible += sa.feasible;
        uphill.sa_infeasible += sa.infeasible;
        double node_sa_time = std::min(0.2, remaining * 0.2);
        SearchStats node_sa_stats =
            node_sa(inst, cost, cand, rng, node_sa_time, 0.0, 0.0);
        uphill.worse_sa += node_sa_stats.worse_accepts;
        uphill.sa_feasible += node_sa_stats.feasible;
        uphill.sa_infeasible += node_sa_stats.infeasible;
        int moves = std::max(1, n / 50);
        SearchStats cut =
            subset_shift(inst, cost, cand, rng, subset_attempts_escape,
                         subset_min_size, subset_max_size,
                         allow_worse_shift_escape);
        uphill.worse_shift += cut.worse_accepts;
        SearchStats line;
        if (have_lines) {
          line = line_shift(inst, cost, lines, cand, rng, 3,
                            allow_worse_shift_escape);
          uphill.worse_shift += line.worse_accepts;
        }
        SearchStats line_dp;
        if (have_lines) {
          line_dp = line_reopt(inst, cost, lines, cand, rng, line_full_pass);
        }
        SearchStats line_group;
        if (have_lines) {
          line_group =
              line_group_shift(inst, cost, lines, cand, rng, 5, 2, 12,
                               allow_worse_shift_escape);
          uphill.worse_shift += line_group.worse_accepts;
        }
        SearchStats tree_sub = tree_subproblem_reopt(
            inst, cost, tree, cand, rng, tree_sub_attempts_escape,
            tree_sub_max_nodes, allow_worse_exact_escape);
        uphill.worse_exact += tree_sub.worse_accepts;
        SearchStats shake = random_perturb(inst, cost, cand, rng, moves);
        SearchStats post =
            local_descent(inst, cost, cand, rng, std::max(0.05, slice * 0.3));
        log_phase("escape_sa_" + std::to_string(slice_id), sa);
        log_phase("escape_node_sa_" + std::to_string(slice_id), node_sa_stats);
        log_phase("escape_cut_" + std::to_string(slice_id), cut);
        if (line.attempts > 0) {
          log_phase("escape_line_" + std::to_string(slice_id), line);
        }
        if (line_dp.attempts > 0) {
          log_phase("escape_line_dp_" + std::to_string(slice_id), line_dp);
        }
        if (line_group.attempts > 0) {
          log_phase("escape_line_group_" + std::to_string(slice_id), line_group);
        }
        if (tree_sub.attempts > 0) {
          log_phase("escape_tree_sub_" + std::to_string(slice_id), tree_sub);
        }
        log_phase("escape_" + std::to_string(slice_id), shake);
        log_phase("post_escape_" + std::to_string(slice_id), post);
        cand.obj = compute_objective(inst, cost, cand.t);
        if (post.net_gain > 0) {
          cand.stagnation_slices = 0;
        }
      }

      if (!objective_looks_corrupt(cand.obj, obj_abs_bound) &&
          cand.obj < best.obj) {
        best = cand;
        std::cerr << "[stat] BEST_OBJECTIVE " << best.obj << "\n";
        if (!ignore_ladder.levels.empty()) {
          for (size_t li = 0; li < ignore_ladder.levels.size(); ++li) {
            ignore_seed_t[li] = best.t;
            ignore_seed_master_obj[li] = best.obj;
          }
        }
      }

      if (opt.trace && trace_file) {
        trace_file << global_timer.elapsed() << "," << best.obj << "\n";
      }

      slice_id++;
    }

    if (best.obj >= kInfCost) {
      std::cerr << "No feasible candidate found.\n";
      return 1;
    }

    if (objective_looks_corrupt(best.obj, obj_abs_bound)) {
      best.obj = compute_objective(inst, cost, best.t);
    }
    write_solution("solution.txt", inst, cost, best.t);
    std::cerr << "[stat] FINAL_OBJECTIVE " << best.obj << "\n";
    std::cerr << "[stat] UPHILL_SUMMARY worse_shift " << uphill.worse_shift
              << " worse_exact " << uphill.worse_exact << " worse_sa "
              << uphill.worse_sa << " sa_feasible " << uphill.sa_feasible
              << " sa_infeasible " << uphill.sa_infeasible << "\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }
}
