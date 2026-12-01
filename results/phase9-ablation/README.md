# Phase 9 Ablation, Sensitivity, and Boundary-Condition Generalization

This study separates the causal sources of `phase6`'s advantage across 100-FEM-call trajectories, tests hyperparameter sensitivity of the `reference_beso` control, and evaluates cross-solver verified generalization onto two non-cantilever boundary conditions (`simply_supported` and `mounting_bracket`).

Run ID: `run_20261201T214202Z_4f580a77` · Config manifest SHA-256: `1fc6d7446c0fa486` (full hash in [summary.json](summary.json)) · Maximum `scikit-fem` P1 compliance discrepancy across all audited designs: **`4.45e-12`**.

---

## 1. Component Ablation (100 FEM Calls, 6 Variants × 5 Cases)

We decompose `phase6` into six self-contained variants:
1. `random`: uniform random flange/web/taper sampling (`no prior, no BESO`).
2. `ai_prior_only`: Phase 6's load-aware spatial prior at step 0, followed by smooth random prior perturbations without FEM strain-energy feedback (`prior only, no BESO`).
3. `reference_beso`: domain-agnostic Huang & Xie sensitivity-filtered BESO (`r=1.5, max_swap_frac=0.04`, `no AI prior`).
4. `ai_prior_plus_ref_beso`: Phase 6's load-aware prior at step 0 followed by standard `reference_beso` updates (`AI prior + standard BESO`).
5. `phase6_iso_no_sym`: Phase 6 prior and adaptive schedule, but with isotropic BESO stencil and transverse symmetry denoising disabled.
6. `full_phase6`: frozen Phase 6 winner (`results/phase6-load-aware/run1/accepted.py`).

### Audited 0.5 mm (`refinement=2`) P1 Compliance at Calls `1 / 24 / 100` & Search Diagnostics

| Case | Variant | Unique masks (/100) | Duplicate proposals | Last imp. call | `P1_r2 @ 1` | `P1_r2 @ 24` | `P1_r2 @ 100` | `skfem Q1_r2 @ 24` | `skfem Q1_r2 @ 100` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rectangle_z` | `random` | 45 | 55 | 7 | 0.054070 | 0.031226 | 0.031226 | 0.033319 | 0.033319 |
| | `ai_prior_only` | 19 | 81 | 16 | **0.028895** | 0.028929 | 0.028929 | **0.030623** | **0.030623** |
| | `reference_beso` | 87 | 13 | 86 | 0.054750 | 0.030495 | 0.030081 | 0.032837 | 0.032277 |
| | `ai_prior_plus_ref_beso` | 100 | 0 | 55 | **0.028895** | 0.028962 | 0.029022 | 0.030840 | 0.030985 |
| | `phase6_iso_no_sym` | 67 | 33 | 13 | **0.028895** | 0.029024 | 0.029024 | 0.031332 | 0.031332 |
| | `full_phase6` | 58 | 42 | 5 | **0.028895** | **0.028755** | **0.028755** | 0.030882 | 0.030882 |
| `rectangle_yz` | `random` | 45 | 55 | 36 | 0.037979 | 0.029821 | 0.029785 | 0.032541 | 0.032583 |
| | `ai_prior_only` | 32 | 68 | 62 | **0.024469** | 0.024448 | 0.024460 | **0.025608** | **0.025675** |
| | `reference_beso` | 88 | 12 | 55 | 0.046171 | 0.026836 | 0.026366 | 0.028846 | 0.028206 |
| | `ai_prior_plus_ref_beso` | 98 | 2 | 56 | **0.024469** | **0.024295** | 0.024367 | 0.025746 | 0.025901 |
| | `phase6_iso_no_sym` | 91 | 9 | 85 | **0.024469** | 0.024319 | **0.024314** | 0.025813 | 0.025817 |
| | `full_phase6` | 94 | 6 | 70 | **0.024469** | 0.024436 | 0.024392 | 0.026011 | 0.025932 |
| `bracket_z` | `random` | 31 | 69 | 23 | 0.276789 | 0.098883 | 0.098883 | 0.111904 | 0.111904 |
| | `ai_prior_only` | 52 | 48 | 65 | 0.123359 | 0.105251 | 0.098837 | 0.139633 | 0.125934 |
| | `reference_beso` | 71 | 29 | 87 | **0.095363** | 0.068278 | 0.066845 | 0.076371 | 0.074504 |
| | `ai_prior_plus_ref_beso` | 90 | 10 | 72 | 0.123359 | 0.071141 | 0.071147 | 0.082331 | 0.082397 |
| | `phase6_iso_no_sym` | 52 | 48 | 50 | 0.123359 | 0.065742 | **0.064888** | **0.072937** | **0.071855** |
| | `full_phase6` | 47 | 53 | 21 | 0.123359 | **0.065736** | 0.065736 | 0.073152 | 0.073152 |
| `bracket_yz` | `random` | 31 | 69 | 2 | 0.177975 | 0.092668 | 0.092668 | 0.107385 | 0.107385 |
| | `ai_prior_only` | 99 | 1 | 35 | **0.078289** | 0.073686 | 0.071785 | 0.086219 | 0.083152 |
| | `reference_beso` | 84 | 16 | 56 | 0.087367 | 0.067660 | 0.064788 | 0.077529 | 0.073807 |
| | `ai_prior_plus_ref_beso` | 83 | 17 | 96 | **0.078289** | 0.062189 | 0.061819 | 0.070653 | 0.070655 |
| | `phase6_iso_no_sym` | 34 | 66 | 8 | **0.078289** | **0.060073** | **0.060073** | **0.068280** | **0.068280** |
| | `full_phase6` | 33 | 67 | 7 | **0.078289** | **0.060073** | **0.060073** | **0.068280** | **0.068280** |
| `holed_cantilever_z` | `random` | 30 | 70 | 25 | 0.156718 | 0.070319 | 0.069632 | 0.078274 | 0.077246 |
| | `ai_prior_only` | 60 | 40 | 62 | **0.108463** | 0.089766 | 0.082798 | 0.114306 | 0.102407 |
| | `reference_beso` | 80 | 20 | 93 | 0.276164 | 0.080389 | 0.076440 | 0.095095 | 0.089953 |
| | `ai_prior_plus_ref_beso` | 92 | 8 | 74 | **0.108463** | 0.072976 | 0.072908 | 0.088733 | 0.088588 |
| | `phase6_iso_no_sym` | 92 | 8 | 62 | **0.108463** | 0.066360 | 0.064101 | 0.075708 | 0.071550 |
| | `full_phase6` | 83 | 17 | 51 | **0.108463** | **0.063857** | **0.063073** | **0.071692** | **0.070474** |

### Causal Findings
1. **Regime split between rectangular and non-rectangular domains**:
   - On **rectangular cantilevers** (`rectangle_z`, `rectangle_yz`), `ai_prior_only` achieves `0.028895` and `0.024469` on **call 1**, accounting for ~98% of `full_phase6`'s final gain and outperforming `reference_beso` even after 100 calls (`0.030081`, `0.026366`). Here, `phase6`'s primary contribution is **physics-informed initialization**.
   - On **non-rectangular / holed domains** (`bracket_z`, `bracket_yz`, `holed_cantilever_z`), `ai_prior_only` alone is uncompetitive (`0.098837`, `0.071785`, `0.082798` at call 100). Instead, Phase 6's BESO refinements (`ai_prior_plus_ref_beso` -> `phase6_iso_no_sym` -> `full_phase6`) deliver substantial gains: reducing `holed_cantilever_z` from `0.108463` (call 1) to `0.072976` (`ai_prior_plus_ref_beso`), `0.066360` (`phase6_iso_no_sym`), and `0.063857` (`full_phase6`) at call 24.
2. **Exact diagnosis of high-budget stagnation**: `full_phase6` evaluates only `33–58` unique masks across `100` calls on `rectangle_z`, `bracket_z`, and `bracket_yz` (`42–67` duplicate proposals, `last_improvement_fem_call = 5, 21, 7`), because `staleness` saturates its `offset` scan and decays `swap_frac` to `0.008`, trapping the search on repeated local masks.

---

## 2. `reference_beso` Hyperparameter Sensitivity (24 FEM Calls)

| Case | `r=1.2, f=0.02` | `r=1.2, f=0.04` | `r=1.2, f=0.06` | `r=1.5, f=0.02` | `r=1.5, f=0.04` (default) | `r=1.5, f=0.06` | `r=2.0, f=0.02` | `r=2.0, f=0.04` | `r=2.0, f=0.06` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rectangle_z` (`P1_r2`) | 0.030260 | **0.030059** | **0.030059** | 0.030922 | 0.030495 | 0.030495 | 0.030903 | 0.030985 | 0.030985 |
| `bracket_z` (`P1_r2`) | 0.068278 | 0.067594 | **0.067073** | 0.068317 | 0.068278 | 0.068278 | 0.074168 | 0.073540 | 0.075692 |

Even under its best tuned grid configuration (`r=1.2`), `reference_beso` (`0.030059` on `rectangle_z`, `0.067073` on `bracket_z`) still trails `full_phase6` (`0.028755`, `0.065736`) at 24 calls.

---

## 3. Non-Cantilever Boundary-Condition Generalization (24 FEM Calls)

Both `toporesearch/fem.py` and `toporesearch/cross_solver.py` (`scikit-fem` P1/Q1) and `GeneralSIMP` were extended to `simply_supported` (left bottom pinned, right bottom `u_y` roller, top-center load) and `mounting_bracket` (two discrete left mounting ears fixed, lower right eccentric load).

| Case | `bc_type` | Strategy | `P1_r2` | `skfem P1_r2` | P1 Rel. Err | `skfem Q1_r2` |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `simply_supported_bridge` (`12×5×3`, f=0.65, y) | `simply_supported` | `full_phase6` | **0.002653** | **0.002653** | `2.25e-13` | **0.002904** |
| | | `reference_beso` | 0.002744 | 0.002744 | `3.60e-13` | 0.003001 |
| | | `general_simp` | 0.002753 | 0.002753 | `3.22e-13` | 0.002993 |
| `mounting_bracket_biaxial` (`10×6×3`, f=0.70, y/z) | `mounting_bracket` | `full_phase6` | **0.040630** | **0.040630** | `9.62e-14` | **0.045568** |
| | | `reference_beso` | 0.043263 | 0.043263 | `4.88e-13` | 0.048541 |
| | | `general_simp` | 0.043156 | 0.043156 | `7.48e-13` | 0.047853 |

`toporesearch/fem.py` agrees with `scikit-fem` P1 to `<= 7.48e-13` across all nine combinations (maximum `4.88e-13` among `phase6` / `reference_beso`, `7.48e-13` for `general_simp`), and `full_phase6`'s pad-connecting Dijkstra initialization plus anisotropic BESO transfers competitively even out-of-family (`-3.3%` on `simply_supported_bridge` and `-5.9%` on `mounting_bracket_biaxial` vs. `general_simp`). Note that `mounting_bracket_biaxial` shares the same geometry and biaxial load specification as `mount_heldout_biaxial` in [Phase 9 Outer-Loop](../phase9-outer-loop/README.md) (remaining outside that study's development suite). All Phase 9 ablation benchmarks already used voxel-aligned boundary dimensions and completed 100% of their budgets.

---

## 4. Reproduce

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python results/phase9-ablation/run_ablation.py --publish
```
