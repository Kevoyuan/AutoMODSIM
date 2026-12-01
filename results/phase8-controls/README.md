# Phase 8: Strong Non-LLM Controls, Independent Cross-Solver Verification, and Runtime Profiling

This study directly addresses four gaps identified in the second technical audit:

1. **Strong non-LLM controls (`toporesearch/baselines.py`)**: compares the frozen LLM-discovered `phase6` strategy against an expert hand-written Bi-directional Evolutionary Structural Optimization (`expert_beso`), a derivative-free parameter optimizer over the original random-baseline prior (`parametric_search`), a masked-domain filtered SIMP (`general_simp`, supporting non-rectangular domains including L-brackets and holed domains), and the built-in `hybrid` rule.
2. **Independent third-party FEM cross-solver verification (`toporesearch/cross_solver.py`)**: re-solves every frozen winning binary mask using `scikit-fem 12.0.2` with both P1 tetrahedra (`MeshTet` + `ElementTetP1`) and trilinear Q1 hexahedra (`MeshHex` + `ElementHex1`), sharing zero stiffness-assembly or traction code with `toporesearch/fem.py`.
3. **Out-of-family geometry**: adds `holed_cantilever_z` (`11 × 6 × 3` with a central through-hole `x ∈ [3, 8), y ∈ [2, 4)`), which disrupts simple beam-web assumptions.
4. **Runtime profiling & matched wall-clock budget**: isolates `worker.py` subprocess spawn overhead from algorithm/FEM time and compares `phase6`, `expert_beso`, and `general_simp` under a common 5.0-second in-process wall-clock budget.

All raw numbers and mask hashes are archived in [summary.json](summary.json).

---

## 1. Matched 24-FEM-call Comparison & Independent `scikit-fem` Audit (0.5 mm, `refinement=2`)

Across all 25 winning binary masks, the maximum relative compliance discrepancy between `toporesearch/fem.py` (P1) and independent `scikit-fem` P1 (`MeshTet`) was **`1.26e-12`** (machine precision).

| Case | Metric (0.5 mm) | `phase6` (LLM) | `expert_beso` | `parametric_search` | `general_simp` | `hybrid` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `rectangle_z` (`11×5×4`, z) | `P1_r2` | **0.028755** | 0.030495 | 0.031072 | 0.033115 | 0.030126 |
| | `skfem Q1_r2` | **0.030882** | 0.032837 | 0.033104 | 0.037199 | 0.032363 |
| `rectangle_yz` (`11×5×4`, y/z) | `P1_r2` | **0.024436** | 0.026836 | 0.029785 | 0.024568 | 0.028155 |
| | `skfem Q1_r2` | 0.026011 | 0.028846 | 0.032583 | **0.025847** | 0.030958 |
| `bracket_z` (`10×6×3`, z) | `P1_r2` | **0.065736** | 0.068278 | 0.098976 | 0.076206 | 0.075158 |
| | `skfem Q1_r2` | **0.073152** | 0.076371 | 0.113645 | 0.088475 | 0.085439 |
| `bracket_yz` (`10×6×3`, y/z) | `P1_r2` | **0.060073** | 0.067660 | 0.092668 | 0.082329 | 0.080374 |
| | `skfem Q1_r2` | **0.068280** | 0.077529 | 0.107385 | 0.105275 | 0.092577 |
| `holed_cantilever_z` (`11×6×3`, hole, z) | `P1_r2` | **0.063857** | 0.080389 | 0.069360 | 0.068816 | 0.074452 (17 calls) |
| | `skfem Q1_r2` | **0.071692** | 0.095095 | 0.077036 | 0.079446 | 0.085613 |

### Key findings
- **Cross-solver integrity**: `toporesearch/fem.py` matches `scikit-fem` P1 to `1.26e-12` relative error across rectangles, L-brackets, and the holed domain.
- **Cross-element ranking consistency**: On 4 of 5 cases (`rectangle_z`, `bracket_z`, `bracket_yz`, `holed_cantilever_z`), `phase6` achieves the lowest compliance under **both** P1 tetrahedra and independent Q1 hexahedra, outperforming `expert_beso` (by 3.7%–20.6% on P1, 4.2%–24.6% on Q1), `parametric_search`, `general_simp`, and `hybrid`.
- **Honest reversal on `rectangle_yz`**: On the dual-axis rectangle, `phase6` narrowly leads `general_simp` on P1 (`0.024436` vs `0.024568`, `-0.54%`), whereas independent Q1 hexahedra slightly favor `general_simp` (`0.025847` vs `0.026011`, `+0.63%`). This independently confirms Phase 7's `Within margin` call.

---

## 2. Runtime Profiling Breakdown (`rectangle_z`, 24 FEM calls)

| Method | Subprocess total | In-process total | Subprocess spawn overhead | `propose_design` Python time | FEM solve time |
| --- | ---: | ---: | ---: | ---: | ---: |
| `phase6` | 53.20 s | 2.02 s | 51.18 s (**96.2%**) | 0.10 s | 1.91 s |
| `expert_beso` | 35.08 s | 0.84 s | 34.24 s (**97.6%**) | 0.07 s | 0.76 s |
| `parametric_search` | 18.90 s | 1.09 s | 17.81 s (**94.2%**) | 0.03 s | 1.05 s |
| `general_simp` | — (in-process) | 0.60 s | 0.00 s | — | — |

The 3.75×–4.13× wall-clock slowdown observed in Phase 7 came overwhelmingly (**94%–98%**) from spawning a fresh isolated `python -I worker.py` subprocess on every single proposal, not from the discovered algorithm's own Python compute (`0.10 s` total across 24 calls).

---

## 3. Matched Wall-Clock Budget (5.0 s In-Process)

| Case | Method | Completed FEM calls | `P1_r2` (0.5 mm) | `skfem Q1_r2` (0.5 mm) |
| --- | --- | ---: | ---: | ---: |
| `rectangle_z` | `phase6` | 179 | **0.028755** | **0.030882** |
| | `general_simp` | 148 | 0.029284 | 0.031300 |
| | `expert_beso` | 279 | 0.029995 | 0.032160 |
| `bracket_z` | `phase6` | 513 | **0.065736** | **0.073152** |
| | `expert_beso` | 582 | 0.066136 | 0.073431 |
| | `general_simp` | 400 | 0.069070 | 0.076620 |

When given 5 seconds of equal in-process compute, `expert_beso` narrows the gap on `bracket_z` to `0.6%` (`0.066136` vs `0.065736`), and `general_simp` closes most of its 24-call deficit on `rectangle_z` (`0.029284` vs `0.028755`). This reinforces that the discovered algorithm's primary strength is **sample efficiency under a tight FEM-call budget** (thanks to its load-aware initialization plus BESO refinement), rather than asymptotic superiority over unlimited-budget classical optimizers.

---

## 4. Reproduce

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python results/phase8-controls/run_study.py
```

### Scope and remaining limitations
- All five cases in this study remain cantilever-style end-loaded voxel domains (`x = 0` fixed, `x = L` loaded), though `toporesearch/cross_solver.py` also provides an independent simply-supported bridge solver (`solve_skfem_bridge_q1`) for future boundary-condition expansion.
- `phase6` was discovered during an outer LLM loop whose token and development FEM costs are separate from the inner 24-call evaluation budget.
