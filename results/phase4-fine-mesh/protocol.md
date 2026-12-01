# Phase 4 Fine-Mesh Protocol

Run three independent live Codex CLI research trajectories using the updated
fine-mesh evaluator (`--refinement 2`, 0.5 mm spacing) on the development suite
(`cantilever_2d`, `cantilever_3d`, seeds 11 and 29).

- **Development budget**: 16 iterations (`exp_000` baseline + up to 15 Codex
  revisions), 5 proposals per case/seed, 350 total FEM ceiling, 3600s wall-clock
  limit, 300s per-experiment limit.
- **Evaluator check**: Score frozen Phase 3 policies (`initial`, `prior`, `run1`,
  `run2`, `run3`) under both `refinement=1` and `refinement=2`.
- **Converged SIMP baseline**: Run 50 SIMP iterations (100 total solves: 50 soft
  + 50 binary) on blind Cases A and B, recording checkpoints at 10, 24, 50, and
  100 total solves, evaluated at half mesh spacing (`level=2`).
- **Blind fine-mesh evaluation**: Freeze each Phase 4 accepted policy and
  evaluate alongside `initial`, `phase3-best` (`phase3-replication/run3`), and
  SIMP baselines on Cases A and B (seeds 53 and 83, 25 charged solves per pair,
  100-proposal ceiling, half-spacing `level=2`).
