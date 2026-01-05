#include "instance.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

// Instance parsing + preprocessing:
// - Only lines whose first non-space character is a digit are considered.
// - The first 6 integers are read as: id, u, v, L, U, W.
// - Events are remapped to dense indices; activities are sorted by id.
// - For each activity we precompute:
//     * `allowed_mask` (feasible residues r),
//     * arc-consistency tables `allow_uv` and `allow_vu` for fast propagation.
namespace {

struct RawActivity {
  int id = 0;
  int u = 0;
  int v = 0;
  int L = 0;
  int U = 0;
  int W = 0;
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

std::vector<int> parse_ints(const std::string& line, int max_count) {
  std::vector<int> out;
  out.reserve(max_count);
  int i = 0;
  const int n = static_cast<int>(line.size());
  while (i < n && static_cast<int>(out.size()) < max_count) {
    // Skip to next number token (supports leading '-' for negatives).
    while (i < n && !std::isdigit(static_cast<unsigned char>(line[i])) &&
           line[i] != '-') {
      ++i;
    }
    if (i >= n) {
      break;
    }
    int sign = 1;
    if (line[i] == '-') {
      sign = -1;
      ++i;
    }
    int value = 0;
    while (i < n && std::isdigit(static_cast<unsigned char>(line[i]))) {
      value = value * 10 + (line[i] - '0');
      ++i;
    }
    out.push_back(sign * value);
  }
  return out;
}

int mod60(int v) {
  int r = v % 60;
  if (r < 0) {
    r += 60;
  }
  return r;
}

}  // namespace

Instance Instance::load(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Failed to open instance file: " + path);
  }

  std::vector<RawActivity> raw;
  raw.reserve(4096);
  int max_event_id = 0;

  std::string line;
  while (std::getline(in, line)) {
    if (!starts_with_digit(line)) {
      continue;
    }
    auto ints = parse_ints(line, 6);
    if (ints.size() < 6) {
      continue;
    }
    // Keep raw ids for sorting; map to dense indices after collecting.
    RawActivity ra;
    ra.id = ints[0];
    ra.u = ints[1];
    ra.v = ints[2];
    ra.L = ints[3];
    ra.U = ints[4];
    ra.W = ints[5];
    raw.push_back(ra);
    if (ra.u > max_event_id) {
      max_event_id = ra.u;
    }
    if (ra.v > max_event_id) {
      max_event_id = ra.v;
    }
  }

  if (raw.empty()) {
    throw std::runtime_error("No activities found in instance file.");
  }

  std::sort(raw.begin(), raw.end(),
            [](const RawActivity& a, const RawActivity& b) {
              return a.id < b.id;
            });

  std::vector<int> id_map(max_event_id + 1, -1);
  std::vector<int> event_ids;
  event_ids.reserve(max_event_id + 1);
  for (const auto& ra : raw) {
    if (id_map[ra.u] == -1) {
      id_map[ra.u] = 0;
      event_ids.push_back(ra.u);
    }
    if (id_map[ra.v] == -1) {
      id_map[ra.v] = 0;
      event_ids.push_back(ra.v);
    }
  }
  std::sort(event_ids.begin(), event_ids.end());
  for (int i = 0; i < static_cast<int>(event_ids.size()); ++i) {
    id_map[event_ids[i]] = i;
  }

  Instance inst;
  inst.num_events = static_cast<int>(event_ids.size());
  inst.event_ids = std::move(event_ids);
  inst.activities.resize(raw.size());
  inst.out_edges.assign(inst.num_events, {});
  inst.in_edges.assign(inst.num_events, {});
  inst.neighbors.assign(inst.num_events, {});
  inst.allow_uv.resize(raw.size());
  inst.allow_vu.resize(raw.size());

  for (size_t i = 0; i < raw.size(); ++i) {
    const auto& ra = raw[i];
    Activity act;
    act.id = ra.id;
    act.u = id_map[ra.u];
    act.v = id_map[ra.v];
    act.L = ra.L;
    act.U = ra.U;
    act.W = ra.W;

    // Build feasible residue mask: r is allowed if r + 60*k ∈ [L,U].
    uint64_t mask = 0;
    int modL = mod60(ra.L);
    for (int r = 0; r < 60; ++r) {
      int delta = (r - modL + 60) % 60;
      int d0 = ra.L + delta;
      if (d0 <= ra.U) {
        mask |= (1ULL << r);
      }
    }
    if (mask == 0) {
      throw std::runtime_error("Activity has empty residue mask.");
    }
    act.allowed_mask = mask;
    inst.activities[i] = act;
    inst.out_edges[act.u].push_back(static_cast<int>(i));
    inst.in_edges[act.v].push_back(static_cast<int>(i));
    inst.neighbors[act.u].push_back(act.v);
    inst.neighbors[act.v].push_back(act.u);

    // Precompute arc-consistency tables for domain propagation.
    std::array<uint64_t, 60> allow_uv{};
    std::array<uint64_t, 60> allow_vu{};
    for (int val = 0; val < 60; ++val) {
      uint64_t mask_uv = 0;
      uint64_t mask_vu = 0;
      for (int r = 0; r < 60; ++r) {
        if ((mask >> r) & 1ULL) {
          int tv = (val + r) % 60;
          mask_uv |= (1ULL << tv);
          int tu = (val - r) % 60;
          if (tu < 0) {
            tu += 60;
          }
          mask_vu |= (1ULL << tu);
        }
      }
      allow_uv[val] = mask_uv;
      allow_vu[val] = mask_vu;
    }
    inst.allow_uv[i] = allow_uv;
    inst.allow_vu[i] = allow_vu;
  }

  return inst;
}
