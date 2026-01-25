#include "feas.h"

#include <algorithm>
#include <chrono>
#include <functional>

namespace {

constexpr uint64_t kFullDomain = (1ULL << 60) - 1ULL;

int pick_value(uint64_t dom) {
  // Deterministic: return the first remaining value.
  for (int v = 0; v < 60; ++v) {
    if ((dom >> v) & 1ULL) {
      return v;
    }
  }
  return 0;
}

std::vector<int> values_from_domain(uint64_t dom) {
  std::vector<int> vals;
  for (int v = 0; v < 60; ++v) {
    if ((dom >> v) & 1ULL) {
      vals.push_back(v);
    }
  }
  return vals;
}

int domain_size(uint64_t dom) {
  return __builtin_popcountll(dom);
}

}  // namespace

FeasibilitySolver::FeasibilitySolver(const Instance& inst) : inst_(inst) {
  const int m = static_cast<int>(inst_.activities.size());
  arcs_.reserve(m * 2);
  arcs_to_.assign(inst_.num_events, {});

  // Build the constraint graph as directed arcs in both directions; AC-3 uses
  // `arcs_to_[x]` to find all constraints whose head is x.
  for (int i = 0; i < m; ++i) {
    const auto& act = inst_.activities[i];
    Arc uv{act.u, act.v, i, true};
    Arc vu{act.v, act.u, i, false};
    int idx_uv = static_cast<int>(arcs_.size());
    arcs_.push_back(uv);
    int idx_vu = static_cast<int>(arcs_.size());
    arcs_.push_back(vu);
    arcs_to_[uv.to].push_back(idx_uv);
    arcs_to_[vu.to].push_back(idx_vu);
  }
}

bool FeasibilitySolver::solve(
    std::vector<int>& t, std::mt19937& rng, double time_limit_sec,
    const std::vector<std::array<int64_t, 60>>* preference) {
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();

  const int n = inst_.num_events;
  std::vector<uint64_t> dom(n, kFullDomain);
  std::vector<std::pair<int, uint64_t>> changes;
  changes.reserve(n * 4);

  auto time_exceeded = [&]() {
    auto now = Clock::now();
    return std::chrono::duration<double>(now - start).count() >= time_limit_sec;
  };

  auto revise = [&](const Arc& arc) {
    // Remove values from dom[from] that have no supporting value in dom[to].
    uint64_t d_from = dom[arc.from];
    uint64_t d_to = dom[arc.to];
    uint64_t new_d_from = d_from;
    const auto& table = arc.forward ? inst_.allow_uv[arc.activity]
                                    : inst_.allow_vu[arc.activity];
    for (int val = 0; val < 60; ++val) {
      if ((d_from >> val) & 1ULL) {
        if ((table[val] & d_to) == 0) {
          new_d_from &= ~(1ULL << val);
        }
      }
    }
    if (new_d_from != d_from) {
      changes.emplace_back(arc.from, d_from);
      dom[arc.from] = new_d_from;
      return true;
    }
    return false;
  };

  auto ac3 = [&](std::vector<int>& queue) {
    size_t q_head = 0;
    while (q_head < queue.size()) {
      if (time_exceeded()) {
        return false;
      }
      int arc_idx = queue[q_head++];
      const Arc& arc = arcs_[arc_idx];
      if (revise(arc)) {
        if (dom[arc.from] == 0) {
          return false;
        }
        // Any arc into arc.from may now be affected.
        for (int in_arc : arcs_to_[arc.from]) {
          if (arcs_[in_arc].from == arc.to) {
            continue;
          }
          queue.push_back(in_arc);
        }
      }
    }
    return true;
  };

  auto set_domain = [&](int var, uint64_t new_dom) {
    if (dom[var] != new_dom) {
      changes.emplace_back(var, dom[var]);
      dom[var] = new_dom;
    }
  };

  auto restore = [&](size_t mark) {
    while (changes.size() > mark) {
      dom[changes.back().first] = changes.back().second;
      changes.pop_back();
    }
  };

  set_domain(0, 1ULL);
  std::vector<int> init_queue;
  init_queue.reserve(arcs_.size());
  for (int arc_idx : arcs_to_[0]) {
    init_queue.push_back(arc_idx);
  }
  if (!ac3(init_queue)) {
    return false;
  }

  std::function<bool()> dfs = [&]() {
    if (time_exceeded()) {
      return false;
    }
    int var = -1;
    int best_size = 100;
    // MRV: branch on the smallest remaining domain (>1).
    for (int i = 0; i < n; ++i) {
      int size = domain_size(dom[i]);
      if (size == 0) {
        return false;
      }
      if (size > 1 && size < best_size) {
        best_size = size;
        var = i;
      }
    }
    if (var == -1) {
      t.assign(n, 0);
      for (int i = 0; i < n; ++i) {
        t[i] = pick_value(dom[i]);
      }
      return true;
    }

    auto values = values_from_domain(dom[var]);
    if (preference && var < static_cast<int>(preference->size())) {
      const auto& pref = (*preference)[var];
      // Preference: smaller score first (typically derived from costs).
      std::stable_sort(values.begin(), values.end(),
                       [&](int a, int b) { return pref[a] < pref[b]; });
      if (values.size() > 4) {
        std::shuffle(values.begin(), values.begin() + 4, rng);
      } else {
        std::shuffle(values.begin(), values.end(), rng);
      }
    } else {
      std::shuffle(values.begin(), values.end(), rng);
    }
    for (int val : values) {
      size_t mark = changes.size();
      set_domain(var, 1ULL << val);
      std::vector<int> queue = arcs_to_[var];
      if (ac3(queue) && dfs()) {
        return true;
      }
      restore(mark);
      if (time_exceeded()) {
        return false;
      }
    }
    return false;
  };

  return dfs();
}
