# Phase 8: Strong Non-LLM Controls, Independent Cross-Solver Verification, and Provenance-Checked Runtime Profiling

This study directly addresses the methodological and reproducibility controls requested across technical audits:

1. **Strong non-LLM controls (`toporesearch/baselines.py`)**: compares the frozen LLM-discovered `phase6` strategy against a standard sensitivity-filtered Bi-directional Evolutionary Structural Optimization baseline (`reference_beso`, Huang & Xie 2007/2010), a derivative-free parameter optimizer over the original random-baseline prior (`parametric_search`), a masked-domain filtered SIMP (`general_simp`, supporting non-rectangular domains including L-brackets and holed domains), and the built-in `hybrid` rule.
2. **Independent third-party FEM cross-solver verification (`toporesearch/cross_solver.py`)**: re-solves every frozen winning binary mask using `scikit-fem 12.0.2` with both P1 tetrahedra (`MeshTet` + `ElementTetP1`) and trilinear Q1 hexahedra (`MeshHex` + `ElementHex1`), sharing zero stiffness-assembly or traction code with `toporesearch/fem.py`.
3. **Out-of-family geometry**: adds `holed_cantilever_z` (`11 × 6 × 3` with a central through-hole `x ∈ [3, 8), y ∈ [2, 4)`), which disrupts simple beam-web assumptions.
4. **Provenance-verified runtime profiling & unbounded matched wall-clock budget**: records exact per-step `worker_seconds`, `fem_seconds`, and `seconds` plus SHA-256 bindings (`trace.json`, `best.json`, `summary.json`, `best.npz`) in `manifest.json`, reports residual `process_and_controller_overhead_s`, and removes the artificial 200-iteration cap on `general_simp` in the 5.0-second wall-clock study while logging `termination_reason`, `final_max_dx`, and `last_improvement_fem_call`.

Run ID: `run_20261201T231441Z_dd9e6db3` · Config manifest SHA-256: `26cb5ab9247e173d3b78c42131e1a26c61efe8735f4120484665a9f49548af20` · All raw numbers, episode timings, and mask hashes are archived in [summary.json](summary.json).

---

## 1. Matched 24-FEM-call Comparison & Independent `scikit-fem` Audit (0.5 mm, `refinement=2`)

Across all 25 winning binary masks, the maximum relative compliance discrepancy between `toporesearch/fem.py` (P1) and independent `scikit-fem` P1 (`MeshTet`) was **`1.26e-12`** (machine precision).

| Case | Metric (0.5 mm) | `phase6` (LLM) | `reference_beso` | `parametric_search` | `general_simp` | `hybrid` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `rectangle_z` (`11×5×4`, z) | `P1_r2` | **0.028755** | 0.030495 | 0.031072 | 0.033115 | 0.030126 |
| | `skfem Q1_r2` | **0.030882** | 0.032837 | 0.033104 | 0.037199 | 0.032363 |
| `rectangle_yz` (`11×5×4`, y/z) | `P1_r2` | **0.024436** | 0.026836 | 0.029785 | 0.024568 | 0.028155 |
| | `skfem Q1_r2` | 0.026011 | 0.028846 | 0.032583 | **0.025847** | 0.030958 |
| `bracket_z` (`10×6×3`, z) | `P1_r2` | **0.065736** | 0.068278 | 0.098976 | 0.076206 | 0.075158 |
| | `skfem Q1_r2` | **0.073152** | 0.076371 | 0.113645 | 0.088475 | 0.085439 |
| `bracket_yz` (`10×6×3`, y/z) | `P1_r2` | **0.060073** | 0.067660 | 0.092668 | 0.082329 | 0.080374 |
| | `skfem Q1_r2` | **0.068280** | 0.077529 | 0.107385 | 0.105275 | 0.092577 |
| `holed_cantilever_z` (`11×6×3`, hole, z) | `P1_r2` | **0.063857** | 0.080389 | 0.069360 | 0.068816 | 0.074452 (17/24 calls, incomplete) |
| | `skfem Q1_r2` | **0.071692** | 0.095095 | 0.077036 | 0.079446 | 0.085613 (17/24 calls, incomplete) |

### Key findings
- **Cross-solver integrity**: `toporesearch/fem.py` matches `scikit-fem` P1 to `1.26e-12` relative error across rectangles, L-brackets, and the holed domain.
- **Cross-element ranking consistency**: On 4 of 5 cases (`rectangle_z`, `bracket_z`, `bracket_yz`, `holed_cantilever_z`), `phase6` achieves the lowest compliance under **both** P1 tetrahedra and independent Q1 hexahedra, outperforming `reference_beso` (by 3.7%–20.6% on P1, 4.2%–24.6% on Q1), `parametric_search`, `general_simp`, and `hybrid`. Note that `hybrid` on `holed_cantilever_z` reached only 17 of 24 FEM calls within the 96-proposal cap (`budget_reached=false`, `complete=false`) due to disconnected proposals.
- **Honest reversal on `rectangle_yz`**: On the dual-axis rectangle, `phase6` narrowly leads `general_simp` on P1 (`0.024436` vs `0.024568`, `-0.54%`), whereas independent Q1 hexahedra slightly favor `general_simp` (`0.025847` vs `0.026011`, `+0.63%`). This independently confirms Phase 7's `Within margin` call.

---

## 2. Provenance-Verified Runtime Profiling (`rectangle_z`, 24 FEM calls)

Every figure below reconciles directly with the archived `episodes` and `manifest.json` records in this same run (`verify_summary_consistency` checks finiteness, non-negativity, component upper bounds, and exact sums). Note how `general_simp` runs in-process without a proposal worker: its archived `fem_seconds_sum` (`0.35 s`) records the sum of per-iteration `trace.seconds` (`solve + projection + binary FEM evaluation + OC update` over 12 iterations), and its `controller_io_seconds` (`0.09 s`) captures graph setup plus final summary I/O rather than pure FEM isolation. For worker-isolated strategies, `process_and_controller_overhead_s` reports `max(0, subprocess_total_s - inprocess_total_s)` between the subprocess-isolated run and the in-process benchmark (note run-to-run variance in FEM solve timing between the two separate runs, e.g., `0.40 s` vs `0.37 s` for `phase6`):

| Method | Subprocess total | Worker (`python -I` + I/O) | Logged step/FEM (`fem_seconds_sum`) | Init / Controller I/O | In-process total | Residual overhead (`sub - inproc`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `phase6` | 5.65 s | 5.18 s | 0.40 s | 0.07 s | 0.39 s | 5.26 s (**93.1%**) |
| `reference_beso` | 7.42 s | 6.72 s | 0.54 s | 0.17 s | 0.36 s | 7.07 s (**95.2%**) |
| `parametric_search` | 5.57 s | 5.08 s | 0.42 s | 0.08 s | 0.35 s | 5.23 s (**93.7%**) |
| `general_simp` | — (in-process) | — | 0.35 s (12 full SIMP steps) | 0.09 s (setup/IO) | 0.44 s | 0.00 s |

In-process `propose_design` Python computation alone takes only `0.008–0.019 s` across 24 calls (`0.019 s` for `phase6`, `0.019 s` for `reference_beso`, `0.008 s` for `parametric_search`), compared with `5.08–6.72 s` inside `subprocess_worker_s` and `5.23–7.07 s` (`93.1%–95.2%` of subprocess wall time) in total residual overhead between the worker-isolated and in-process loops (individual shares between interpreter startup and JSON serialization were not separately instrumented).

---

## 3. Matched Wall-Clock Budget (5.0 s In-Process, No Iteration Cap)

All runs below executed for the full 5.0-second wall-clock budget (`termination_reason="wall_clock_budget"`), with no artificial iteration cap on `general_simp`:

| Case | Method | Wall time | FEM calls (iters) | Last improvement call | Final max Δx | `P1_r2` (0.5 mm) | `skfem Q1_r2` (0.5 mm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rectangle_z` | `phase6` | 5.00 s | 314 | 5 | — | **0.028755** | **0.030882** |
| | `general_simp` | 5.01 s | 350 (175) | 62 | `2.03e-03` | 0.029284 | 0.031300 |
| | `reference_beso` | 5.01 s | 345 | 288 | — | 0.029937 | 0.032051 |
| `bracket_z` | `phase6` | 5.00 s | 670 | 21 | — | **0.065736** | **0.073152** |
| | `reference_beso` | 5.01 s | 645 | 406 | — | 0.066136 | 0.073431 |
| | `general_simp` | 5.00 s | 724 (362) | 406 | `3.04e-04` | 0.069146 | 0.076719 |

Notice an important diagnostic finding: `phase6` achieves its winning mask by call **5** (`rectangle_z`) and call **21** (`bracket_z`), making zero further improvements across the remaining hundreds of evaluations (`314` and `670` calls). In contrast, `general_simp` last improved at call `62` on `rectangle_z` and call `406` on `bracket_z`, while `reference_beso` continued improving through calls `288` (`rectangle_z`) and `406` (`bracket_z`). Dissecting the cause of `phase6`'s plateau is addressed in [Phase 9 Ablation](../phase9-ablation/README.md).

---

## 4. Reproduce (Append-Only Archiving)

Each execution allocates a unique `runs/phase8-controls/run_<timestamp>_<id>/` directory (never deleting prior runs). Reuse from a previous run requires full SHA-256 manifest verification (`case`, `strategy`, `evaluator`, `seed`, `budget`, `runtime_seconds > 0`, plus bound `trace.json`, `best.json`, `summary.json`, and `best.npz` mask checksums):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python results/phase8-controls/run_study.py --publish
```

Optional manifest-verified reuse into a fresh run directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python results/phase8-controls/run_study.py --reuse-from runs/phase8-controls/<run_id>
```

### Scope and remaining limitations
- All five cases in this study remain cantilever-style end-loaded voxel domains (`x = 0` fixed, `x = L` loaded). Cross-boundary-condition evaluation (`simply_supported` and `mounting_bracket`) and outer-loop LLM vs. non-LLM discovery controls are reported separately in [Phase 9 Ablation](../phase9-ablation/README.md) and [Phase 9 Outer-Loop](../phase9-outer-loop/README.md).
- `phase6` was discovered during an outer LLM loop whose token and development FEM costs are separate from the inner 24-call evaluation budget.
