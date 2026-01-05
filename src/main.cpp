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
#include "preprocess.h"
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
            << " gain_per_sec " << gain_per_sec << "\n";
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
  bool trace = false;
  bool verbose = false;
  bool preprocess = false;
  bool preprocess_heuristic = false;
  int ignore_levels = 0;
  int64_t ignore_budget = 0;
  int delaycut_rounds = 0;
  std::string delaycut_ds;
  int delaycut_max_iters = 200;
  int64_t delaycut_allow_worse = 0;
  bool delaycut_random = false;
};

Options parse_args(int argc, char** argv) {
  // Lightweight flag parser (intentionally no external deps).
  if (argc < 2) {
    throw std::runtime_error(
        "Usage: ./solver <instance> [--time_limit s] [--seed n] "
        "[--target_obj v] [--trace] [--verbose] [--no_preprocess] "
        "[--preprocess] [--preprocess_heuristic] [--ignore_levels k] "
        "[--ignore_budget w] [--delaycut_rounds k] [--delaycut_ds list|max] "
        "[--delaycut_max_iters k] [--delaycut_allow_worse v] "
        "[--delaycut_random]");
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
    } else if (arg == "--trace") {
      opt.trace = true;
    } else if (arg == "--verbose") {
      opt.verbose = true;
    } else if (arg == "--preprocess") {
      opt.preprocess = true;
    } else if (arg == "--no_preprocess") {
      opt.preprocess = false;
    } else if (arg == "--preprocess_heuristic") {
      opt.preprocess_heuristic = true;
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
    }
  }
  return opt;
}

void write_solution_original(const std::string& path, const Instance& orig,
                             const CostTables& orig_cost,
                             const PreprocessMapping* map,
                             const std::vector<int>& reduced_t) {
  // Write per-activity durations for the original instance, reconstructing
  // event times if preprocessing contracted the problem.
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Failed to open solution file for writing.");
  }
  std::vector<int> orig_t;
  if (map) {
    orig_t = reconstruct_original_event_times(*map, reduced_t);
  } else {
    orig_t = reduced_t;
  }

  for (size_t i = 0; i < orig.activities.size(); ++i) {
    const auto& act = orig.activities[i];
    int duration = -1;
    if (map && i < map->duration_override.size() &&
        map->duration_override[i] != -1) {
      duration = map->duration_override[i];
    } else {
      int r = (orig_t[act.v] - orig_t[act.u]) % 60;
      if (r < 0) {
        r += 60;
      }
      duration = orig_cost.best_duration[i][r];
    }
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
    PreprocessedProblem prep;
    Instance inst = orig;
    CostTables cost = orig_cost;
    const PreprocessMapping* mapping = nullptr;
    if (opt.preprocess) {
      // Optional: shrink the instance while preserving feasibility/objective.
      // The mapping stores enough info to reconstruct original event times and
      // to output durations for eliminated activities.
      prep = preprocess_instance(orig, orig_cost, opt.preprocess_heuristic);
      inst = prep.inst;
      cost = prep.cost;
      mapping = &prep.map;
    }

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
      double sa_time = std::min(0.2, remaining * 0.2);
      SearchStats sa;
      if (sa_time > 0.02) {
        sa = subtree_sa(inst, cost, tree, cand, rng, sa_time, 1e6, 1e3);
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
            line_sa(inst, cost, lines, cand, rng, 0.1, 5e5, 1e3);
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

      // "Slice" = small time window of mostly improving moves.
      SearchStats stats =
          local_descent(inst, cost, cand, rng, std::max(0.03, slice * 0.08));
      if (stats.net_gain > 0 || slice_id % 50 == 0) {
        log_phase("slice_" + std::to_string(slice_id), stats);
      }

      int64_t slice_gain = stats.net_gain;
      double slice_time = stats.time_sec;
      if (remaining > 0.05) {
        SearchStats shift =
            subtree_shift(inst, cost, tree, cand, rng, shift_attempts_slice);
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
                         subset_min_size, subset_max_size);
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
            line_group_shift(inst, cost, lines, cand, rng, 3, 2, 6);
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

          SearchStats line = line_shift(inst, cost, lines, cand, rng, 2);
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

      if (slice_gain <= 0) {
        // Stagnation: try a bigger "escape" portfolio that may include
        // non-improving moves (SA / random perturb) and exact subproblem solves.
        SearchStats tree_sub = tree_subproblem_reopt(
            inst, cost, tree, cand, rng, tree_sub_attempts_slice,
            tree_sub_max_nodes);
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

      if (cand.stagnation_slices >= 2 && remaining > 0.2) {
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
            subtree_sa(inst, cost, tree, cand, rng, sa_time, 1e6, 1e4);
        double node_sa_time = std::min(0.2, remaining * 0.2);
        SearchStats node_sa_stats =
            node_sa(inst, cost, cand, rng, node_sa_time, 1e4, 1e2);
        int moves = std::max(1, n / 50);
        SearchStats cut =
            subset_shift(inst, cost, cand, rng, subset_attempts_escape,
                         subset_min_size, subset_max_size);
        SearchStats line;
        if (have_lines) {
          line = line_shift(inst, cost, lines, cand, rng, 3);
        }
        SearchStats line_dp;
        if (have_lines) {
          line_dp = line_reopt(inst, cost, lines, cand, rng, line_full_pass);
        }
        SearchStats line_group;
        if (have_lines) {
          line_group =
              line_group_shift(inst, cost, lines, cand, rng, 5, 2, 12);
        }
        SearchStats tree_sub = tree_subproblem_reopt(
            inst, cost, tree, cand, rng, tree_sub_attempts_escape,
            tree_sub_max_nodes);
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
    write_solution_original("solution.txt", orig, orig_cost, mapping, best.t);
    std::cerr << "[stat] FINAL_OBJECTIVE " << best.obj << "\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }
}
