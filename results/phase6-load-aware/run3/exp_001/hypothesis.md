# Hypothesis - Round 001

## Diagnosis of Baseline (`exp_000`: `random`)
- The baseline `random` strategy suffers from disconnected proposals (`feasible_rate = 0.6` on `cantilever_2d`, `0.8` on `cantilever_3d` and `multi_load_dev` seed 29), wasting up to 2 out of 5 evaluation steps per episode.
- It ignores `request["problem"]["load_axes"]`, `domain` geometry, and the strain-energy field `request["best"]["energy"]` returned after feasible evaluations.

## Hypothesis
Replacing random sampling with a two-stage **Load-Axis-Aware Analytical Initializer + Filtered Strain-Energy BESO Refinement** will:
1. Achieve **100% feasibility** (`feasible_rate = 1.0`) across all cases and seeds by bridging all `pads` components via positive-cost Dijkstra shortest paths inside `domain` and growing to `target` via Best-First Connected Frontier Growth.
2. Substantially reduce initial (`step=0`) compliance by prioritizing cells with large bending lever arm $|x_a - c_a|^2$ along active `load_axes` (`[1]` -> I/flange layout; `[1, 2]` -> hollow box/closed-section layout), longitudinal moment taper $(1 - x/L)$, and direct geodesic load paths (`d_clamp + d_load`).
3. Monotonically refine topology over `steps 1..4` by computing a domain-normalized spatial filter of `best["energy"]`, removing the lowest-sensitivity movable solid cells (excluding them from immediate re-selection), and regrowing to `target` along the highest-sensitivity connected frontier with step-size decay on rejected moves.
