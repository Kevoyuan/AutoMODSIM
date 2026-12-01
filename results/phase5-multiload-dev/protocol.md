# Phase 5: Multi-Load Development Suite, Matched-Budget Control & 5-Seed Blind Evaluation

## Motivation

In Phase 4 (`--refinement 2`), development only included single-load cases (`cantilever_2d`, `cantilever_3d`), leaving autonomous policies blind to multi-directional bending before blind evaluation on Case B (`multi_load`), and blind statistics used only 2 seeds without an equal-budget random-search control.

## Protocol

1. **Expanded development suite (`DEV`)**:
   - `cantilever_2d` `(16, 6)`
   - `cantilever_3d` `(10, 5, 4)`
   - `multi_load_dev` `(8, 5, 4)` — asymmetric dual-load 3D cantilever (`ny=5 != nz=4`, distinct from held-out `multi_load` `(10, 5, 4)` and blind Case B `(11, 4, 5)`).
   - Evaluated on seeds `11` and `29` at `--refinement 2` (0.5 mm mesh spacing).

2. **Three independent Codex CLI trajectories**:
   - 16 iterations (`exp_000` `random` baseline + 15 Codex revisions), `budget=5` proposals per `(case, seed)`, `--fem-budget 500`, `--seconds 3600`, `--experiment-seconds 360`, `--patience 16`.

3. **Matched-budget `random` heuristic control**:
   - Continuous `random` search on `DEV` with `80` charged solves per `(case, seed)` (`480` total charged solves at `refinement=2`, proposal cap `320`), matching the maximum per-pair solve budget of a 16-iteration trajectory.
   - On blind Cases A and B, evaluate both `initial-25` (25 charged solves, matched to single-episode deployment budget) and `initial-80` (80 charged solves, extra-solve control).

4. **5-seed blind fine-mesh evaluation with 95% confidence intervals**:
   - Cases A (`cantilever_3d` `(12, 6, 3)`, `E=82000`, `F=12`, `fraction=0.72`) and B (`multi_load` `(11, 4, 5)`, `E=62000`, `F=9`, `fraction=0.77`).
   - Five independent held-out seeds: `(47, 53, 67, 71, 83)`.
   - 25 charged solves per `(case, seed)` (100-proposal cap), selected binary geometry evaluated at half spacing (`level=2`).
   - Report mean, sample SD, and 95% Student-$t$ confidence intervals ($df=4$, $t_{0.975,4}=2.776$) alongside `phase4-best` (`phase4-fine-mesh/run1`) and converged SIMP (`simp-24`, `simp-100`).
