# Phase 9 Outer-Loop Control Study: LLM (`gpt-6.2-sol`) vs. Non-LLM Algorithm Discovery

This experiment directly tests TopoResearch's core outer-loop research hypothesis under matched development compute: **given the same non-cantilever starting algorithm (`reference_beso`), the same development boundary conditions (`simply_supported` and `mounting_bracket`), and the exact same 144-FEM-call development budget (6 iterations × 4 episodes × 6 FEM calls), how does an LLM coding agent compare against non-LLM automated algorithm search on unseen held-out boundary conditions?**

Run ID: `run_20261201T214911Z_60814f77` · Config manifest SHA-256: `9d5b8369952bbe31` (full provenance in [summary.json](summary.json)) · Maximum `scikit-fem` P1 discrepancy across all 27 held-out evaluations: **`7.48e-13`**.

---

## 1. Experimental Protocol (Matched Outer-Loop Budget)

- **Common Starting Point (`exp_000`)**: `reference_beso` (domain-agnostic Huang & Xie BESO; `score = 1.0000`).
- **Development Suite (4 episodes/round × 6 calls = 24 FEM calls/round, 144 calls/trajectory)**:
  - `bridge_dev` (`SimplySupportedProblem`, `10×5×3`, `fraction=0.65`, `load_axes=(1,)`) with seeds `11, 29`
  - `mount_dev` (`MountingBracketProblem`, `9×6×3`, `fraction=0.70`, `load_axes=(1,)`) with seeds `11, 29`
- **Three Outer-Loop Methods × 2 Independent Trajectories**:
  1. `llm_codex_run1`, `llm_codex_run2`: `toporesearch codex-editor --model gpt-6.2-sol --effort medium`
  2. `non_llm_evolution_run1`, `non_llm_evolution_run2`: evolutionary mutation over the 8-dimensional BC-agnostic algorithm genome (`toporesearch/outer_baselines.py`)
  3. `non_llm_random_run1`, `non_llm_random_run2`: uniform deduplicated search over the same 8-dimensional algorithm genome space
- **Blind Held-Out Evaluation Suite (24 FEM calls, seed `53`, audited at 0.5 mm `refinement=2` with internal P1, `skfem` P1, and `skfem` Q1)**:
  - `bridge_heldout_long` (`SimplySupportedProblem`, `14×5×3`, `fraction=0.60`, `load_axes=(1,)`)
  - `bridge_heldout_deep` (`SimplySupportedProblem`, `12×6×3`, `fraction=0.65`, `load_axes=(1,)`)
  - `mount_heldout_biaxial` (`MountingBracketProblem`, `10×6×3`, `fraction=0.70`, `load_axes=(1, 2)` — unseen dual-axis loading during outer-loop development; shared geometry specification with `mounting_bracket_biaxial` in Phase 9 ablation)

> **Execution Isolation Note**: All six outer-loop development trajectories and held-out evaluations ran under `engine.py`'s default process-isolated `python -I worker.py` execution (`SandboxPolicy(mode="process")` equivalent, `trusted-local` mode; `run_outer_study.py` itself does not expose a `--sandbox` CLI flag). By manual and SHA-256 audit, every archived `accepted.py` imports only Python stdlib, `numpy`, and `scipy` without accessing repository held-out definitions; for untrusted models, `run_outer_loop(..., sandbox=SandboxPolicy(mode="docker"))` and `toporesearch compare --sandbox docker` enforce container isolation.

---

## 2. Development Loop Results (144 FEM Calls Each)

| Trajectory | Family | Status | Winner | Kept / Total | Dev Score (↓) | Gain vs. `exp_000` | Dev FEM Calls | Editor Time | Total Wall Time | LLM Tokens |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llm_codex_run1` | `llm_codex` | complete | `exp_003` | 4 / 6 | 0.9537 | +4.63% | 144 | 614.2 s | 643.6 s | 145,074 |
| `llm_codex_run2` | `llm_codex` | complete | `exp_003` | 4 / 6 | **0.9282** | **+7.18%** | 144 | 566.6 s | 603.1 s | 199,165 |
| `non_llm_evolution_run1` | `non_llm_evolution` | complete | `exp_001` | 2 / 6 | 0.9770 | +2.30% | 144 | 1.7 s | 41.9 s | 0 |
| `non_llm_evolution_run2` | `non_llm_evolution` | complete | `exp_000` | 1 / 6 | 1.0000 | +0.00% | 144 | 2.4 s | 54.0 s | 0 |
| `non_llm_random_run1` | `non_llm_random` | complete | `exp_005` | 3 / 6 | 0.9521 | +4.79% | 144 | 1.3 s | 35.3 s | 0 |
| `non_llm_random_run2` | `non_llm_random` | complete | `exp_004` | 3 / 6 | 0.9524 | +4.76% | 144 | 1.3 s | 28.4 s | 0 |

All six trajectories completed 100% of their 144 development FEM calls with zero syntax/feasibility crashes. Notice the **`11.2×–22.7×` pairwise wall-time ratio** (`603.1–643.6 s`, mean `623.4 s` and `145,074–199,165` tokens for Codex vs. `28.4–54.0 s`, mean `39.9 s` and `0` tokens for the non-LLM genome editors; mean ratio `~15.6×`).

---

## 3. Blind Held-Out Transfer (24 FEM Calls, 0.5 mm `refinement=2`)

| Strategy | `bridge_heldout_long` (`P1_r2` / `Q1_r2`) | `bridge_heldout_deep` (`P1_r2` / `Q1_r2`) | `mount_heldout_biaxial` (`P1_r2` / `Q1_r2`) |
| --- | ---: | ---: | ---: |
| `reference_beso` *(start baseline)* | 0.003906 / 0.004241 | 0.002193 / 0.002368 | 0.043263 / 0.048541 |
| `general_simp` *(classical SIMP)* | 0.004069 / 0.004428 | 0.002188 / 0.002361 | 0.043156 / 0.047853 |
| `phase6_cantilever_transfer` *(prior Phase 6)* | 0.004803 / 0.005473 | 0.002095 / **0.002221** | **0.040630** / **0.045568** |
| **`llm_codex_run2`** | **0.003842** / **0.004181** | **0.002092** / 0.002248 | 0.042685 / 0.048366 |
| `llm_codex_run1` | 0.004019 / 0.004371 | 0.002150 / 0.002308 | 0.046286 / 0.052217 |
| `non_llm_evolution_run1` | 0.003944 / 0.004302 | 0.002117 / 0.002264 | 0.044279 / 0.049781 |
| `non_llm_evolution_run2` *(no keep)* | 0.003906 / 0.004241 | 0.002193 / 0.002368 | 0.043263 / 0.048541 |
| `non_llm_random_run1` | 0.004169 / 0.004573 | 0.002107 / 0.002260 | 0.051891 / 0.059473 |
| `non_llm_random_run2` | 0.003910 / 0.004262 | 0.002121 / 0.002277 | 0.042407 / 0.047397 |

---

## 4. Objective Scientific Takeaways

1. **Prior overfitting risk vs. targeted outer-loop discovery**: Freezing the earlier cantilever-tuned `phase6` algorithm and transferring it directly to a slender simply-supported beam (`bridge_heldout_long`) caused a **+23.0% compliance degradation** relative to `reference_beso` (`0.004803` vs `0.003906`) because its root-taper assumption misaligned with mid-span bending. Re-running the outer loop on non-cantilever development cases produced `llm_codex_run2`, which explicitly generalized across `bc_type` (discounting overhang outside simply-supported pads, using sectional centroid bending leverage + shear webs, `log1p`-normalized strain energy, and opposing-face rib bridging + through-path removal penalties in [trajectories/llm_codex_run2/accepted.py](trajectories/llm_codex_run2/accepted.py)).
2. **Peak capability vs. seed variance and cost**: `llm_codex_run2` achieved the best development score (`0.9282`, `+7.18%`), ranked **1st overall** on both unseen simply-supported bridges (`0.003842`, `0.002092` P1), and outperformed `reference_beso` and `general_simp` across all three held-out cases. However, `llm_codex_run1` regressed on the unseen biaxial bracket (`0.046286` vs `0.043263`), and `non_llm_random_run2` (`bbox_shell` + `symmetrize=True` + `gaussian_hybrid`) outperformed both Codex trajectories on `mount_heldout_biaxial` (`0.042407`) at ~1/21 the wall-clock time (`28.4 s` vs `603.1–643.6 s`, pairwise range `11.2×–22.7×`) and zero LLM tokens.
3. **Conclusion**: Under a small 6-iteration budget, an LLM coding agent can synthesize domain-specific structural priors and operators outside a fixed parameter space (`llm_codex_run2`), yielding higher peak transferability than fixed-template search, **but** individual trajectories exhibit non-trivial variance across unseen loading regimes (`llm_codex_run1`) and carry substantially higher runtime/token overhead.

---

## 5. Reproduce

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python results/phase9-outer-loop/run_outer_study.py --publish
```
