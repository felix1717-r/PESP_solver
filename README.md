# PESP (T=60) heuristic solver

This repository contains a standalone C++20 heuristic solver for a periodic event scheduling / periodic timetabling instance with fixed period `T = 60`.

The solver writes `solution.txt` in the current working directory. The provided `verify` binary can be used to validate feasibility and objective.

## Build

```bash
make -j -B
```

## Run

```bash
./solver R1L1.txt --time_limit 300 --seed <seed> --ignore_levels 4 --delaycut_random  --delaycut_rounds 3 --target_obj <obj>
```

Common flags:
- `--time_limit <seconds>`: wall-clock time budget (default: `60`)
- `--seed <n>`: RNG seed (default: `12345`), does not guarentee determinism... Since program is time bound
- `--target_obj <v>`: stop early once objective drops below `v` (default: `30000000`)
- `--trace`: emit more progress logs to stderr
- `--preprocess`: enable instance preprocessing (contractions / eliminations) (worse behaviour)
- `--preprocess_heuristic`: enable additional heuristic contractions during preprocessing (worse behaviour)
- `--ignore_levels <k>`, `--ignore_budget <w>`: enable an “ignore ladder” of relaxed objectives (level 4 seems good)
- `--delaycut_rounds <k>`: enable `k` rounds of the delay-cut move (4 rounds seem good)
- `--delaycut_ds <list|max>`: comma-separated list of `d` values, or a single max `d` meaning `1..d`
- `--delaycut_max_iters <k>`: FM iterations per delay-cut evaluation (default: `200`)
- `--delaycut_allow_worse <v>`: allow non-improving delay-cuts up to `v` (default: `0`)
- `--delaycut_random`: use randomized initial partitions in delay-cut

## Solver overview

The solver is a fast heuristic for the periodic event scheduling problem with
fixed period `T = 60`. It works on *event times* `t[e]` in `{0..59}` and treats
every activity as a residue constraint.

### Core model + objective

- Each activity `a: u -> v` only constrains the residue
  `r = (t[v] - t[u]) mod 60`.
- For each activity and residue `r`, the solver precomputes the **best concrete
  duration** `D in [L,U]` with `D mod 60 = r`. This yields:
  - `cost[i][r] = min (D - L) * W`
  - `best_duration[i][r] = argmin D`
- The objective of a timetable is simply the sum of `cost[i][r]` across all
  activities, plus a constant `objective_offset` introduced by preprocessing.

### Preprocessing (optional, actually worse...)

When `--preprocess` is enabled, the instance is reduced while preserving both
feasibility and objective:

1) **Contract fixed arcs** (`L == U`) by propagating modular offsets.
2) **Remove bridges** (edges not on any cycle). Their best residue is fixed and
   its cost is added to `objective_offset`.
3) **Degree-2 elimination** to remove nodes of degree 2 exactly. With
   `--preprocess_heuristic`, additional contractions are allowed even when the
   two incident edges do not share a uniform weight.

A mapping is stored so the solver can reconstruct original event times and
durations in `solution.txt`.

### Feasibility seed

The search starts from a feasible assignment produced by a small CSP solver:

- Arc-consistency (AC-3 style) prunes infeasible residue pairs.
- DFS/backtracking assigns event times.
- Optional belief-propagation preferences can bias the search toward good
  initial residues. (no idea how to find them...)

### Candidate pool search

Instead of committing to a single start, the solver builds a small pool of
feasible candidates and improves them over time:

- **Probe phase**: generates up to a handful of candidates, runs quick local
  improvement and structured moves.
- **Main loop**: repeatedly picks the candidate with the best score
  (recent gain rate + novelty vs. best + gap to best) and tries to improve it.

### Local search neighborhoods

The solver mixes cheap and structured moves:

- **Local descent**: greedy per-node best-improvement.
- **Subtree/line shifts**: shift a subtree or line group by a constant delta.
- **Line DP reoptimization**: exact DP on a line group (if line metadata exists, so in this case only set-01 is doable).
- **Subset shifts**: random connected subgraph shifts.
- **Tree subproblem reopt**: exact DP on a small tree-shaped subproblem.
- **Simulated annealing + random perturb**: occasional non-improving moves.

If `Events.csv` and `Activities.csv` exist in a sibling directory named after the
instance (e.g. `R1L1/Events.csv`), stronger line- and stop-based moves are used.

### Escaping local minima

When progress stalls, the solver tries larger diversification steps:

- **Guided Local Search (GLS)**: adds temporary penalties to expensive edges.
- **Ignore ladder** (`--ignore_levels`, `--ignore_budget`): optimizes relaxed
  objectives where some free arcs have zero cost, then maps back to the true
  objective.
- **Delay-cut** (`--delaycut_*`): finds a cut (node subset) and shifts it by a
  delay `d` using an FM-style local search.

### Output

The final event times `t` are converted back to per-activity durations using
`best_duration[i][r]`, reconstructed through the preprocessing mapping if needed,
and written as `solution.txt`.

## Verify

```bash
./verify R1L1.txt solution.txt
```

## IO conventions

### Instance format

Only lines whose first non-space character is a digit are parsed. From those lines, the first six integers are read as:

`id, u, v, L, U, W`

Activities are sorted by `id` and event ids are remapped to dense indices internally.

### `solution.txt` format (strict)

The output must contain exactly one line per activity id in ascending id order:

```text
id; duration;
```

The trailing semicolon after `duration` is required.

## Notes

- It appears that multi-portfolio runs, or basically just using multiprocessing, result in degraded performance. Since the actual solver relies on a single core, multiprocessing can degrade the performance of all cores (lower clock rate).

- All runs were done in less than 300 seconds, which I think is pretty cool! Just keep in mind, that because the code isn't deterministic, it can take some tries, to replicate.

- The verifier program is also custom, and in turn a bit faster than the official variant.

- That should probably have come a lot earlier, but just as a disclaimer, I only functioned as the orchestrator for this repo. The entire coding aspect was done by ChatGPT-5.2-agent. 

