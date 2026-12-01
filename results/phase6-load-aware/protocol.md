# Phase 6: Load-Axis Conditioning (`load_axes`) & Model-Agnostic Exchange Study

## Motivation

Phase 5 demonstrated that adding `multi_load_dev` enabled autonomous policies to match 100-solve converged SIMP on biaxial Case B (`-11.06%` vs `-11.08%`) using 25 solves, but degraded uniaxial Case A (`+11.53%`, `+33.29%`) because `request["problem"]` did not explicitly expose active load directions (`load_axes`), leading policies to adopt a load-agnostic hollow box-beam shell (`max(|y|, |z|)`). In addition, Phases 3–5 only tested OpenAI Codex CLI.

## Protocol

1. **Explicit `load_axes` in `Problem` (`request["problem"]["load_axes"]`)**:
   - Uniaxial cases (`cantilever_2d`, `cantilever_3d`, `bracket_3d`, Case A): `load_axes = [1]`.
   - Biaxial cases (`multi_load_dev`, `multi_load`, Case B): `load_axes = [1, 2]`.
2. **Three independent isolated subagent trajectories via `toporesearch exchange-editor`**:
   - 6 iterations (`exp_000` `random` baseline + 5 autonomous revisions per run), `budget=5` proposals per `(case, seed)` on `DEV` (`cantilever_2d`, `cantilever_3d`, `multi_load_dev`), `--refinement 2` (0.5 mm), `--fem-budget 200`, run sequentially (one trajectory at a time).
   - Each trajectory interacts strictly through its isolated exchange directory (`round_001`..`round_005`) without repository or solver access.
3. **5-seed blind fine-mesh evaluation with 95% CIs**:
   - Identical blind benchmark to Phase 5: Cases A and B across seeds `(47, 53, 67, 71, 83)`, 25 charged solves per pair (100-proposal cap), half-spacing (`level=2`) fine-mesh evaluation, compared against `initial-25`, `phase4-best`, `phase5-run3`, `simp-24`, and `simp-100`.
