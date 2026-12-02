# TopoResearch Technical Report: Autonomous Algorithm Discovery and Evaluation Pitfalls in Finite Element-Based Structural Design

> **Final Project Technical Report** · Version `v2.1.0` · Based on CPU-based finite element analysis, independent `scikit-fem` cross-verification, and multi-stage controlled experiments across Phases 1–9

![TopoResearch closed-loop autonomous algorithm discovery architecture](figures/architecture.png)

---

## Abstract

Inspired by Karpathy's `autoresearch`, **TopoResearch** (formerly AutoMODSIM) investigates how large language model (LLM) coding agents can autonomously discover, evaluate, and refine physics-constrained structural optimization algorithms using closed-loop CPU-based finite element feedback, without model training. This report presents the empirical findings from the diagnosis and mitigation of coarse-mesh overfitting (Phases 3–4), multi-load development cases and budget-matched random controls (Phase 5), load-axis conditioning and cross-model verification (Phase 6), preregistered frozen-strategy transfer (Phase 7), strong non-LLM controls and independent `scikit-fem` cross-verification (Phase 8), and component ablation, generalization to non-cantilever boundary conditions, and budget-matched outer-loop comparisons between LLM and non-LLM algorithm discovery (Phase 9).

The principal research findings are as follows:

1. **Evaluator distortion dominated early failures (Phases 3–4):** On the 1.0 mm coarse mesh, autonomously discovered strategies achieved development improvements of 8.10%–10.38%, but all underperformed the original random heuristic in the 0.5 mm blind evaluation (`+0.52%` to `+0.80%`). Fine-mesh evaluation (`--refinement 2`) corrected the ranking reversal and removed systematic degradation on the uniaxial held-out case (Case A). However, because the development suite lacked multi-load cases, performance on the biaxial held-out case (Case B) still lagged behind the 100-solve SIMP reference (`-5.75%` versus `-11.60%`).
2. **Multi-load development cases and load-axis conditioning addressed the single-/dual-load trade-off (Phases 5–6):** Adding `multi_load_dev` provided evidence against the hypothesis that gains resulted solely from additional solves (the 480-solve random control achieved only `1.7983`, whereas autonomous trajectories achieved `1.5958`–`1.7183` with 234–264 solves), while exposing a cross-sectional trade-off between uniaxial and biaxial bending. After explicitly exposing `load_axes` in `request["problem"]` and using the model-agnostic `exchange-editor`, only five revisions (174 FEM solves) were needed to arrive at a load-axis-aware prior combined with strain-energy-guided BESO. With 25 solves, `phase6-run1` outperformed the 100-solve SIMP reference on both Case A and Case B.
3. **Preregistered transfer, strong non-LLM baselines, and near-machine-precision cross-solver agreement (Phases 7–8):** Under a budget of 24 FEM solves, `phase6-run1` exceeded the preregistered three-percentage-point margin in three of four Phase 7 configurations at both 0.5 mm and 0.333 mm mesh spacings. Phase 8 cross-verified the internal P1 solver against independent third-party `scikit-fem 12.0.2` P1/Q1 implementations (maximum P1 relative discrepancy: **`1.26 × 10⁻¹²`**). It ranked ahead of `reference_beso`, `general_simp`, `parametric_search`, and `hybrid` on four of five rectangular, L-bracket, and holed cantilever cases. On the biaxial rectangle, `general_simp` had a slight Q1 advantage (`+0.63%` compliance for Phase 6), consistent with Phase 7's `Within margin` classification.
4. **Component ablation revealed distinct initialization- and feedback-dominated regimes and explained stagnation (Phase 9 Ablation):** Six variants × five benchmark configurations × 100 solves (a total of **3,000 ablation FEM solves**, with a maximum P1 relative discrepancy of **`4.45 × 10⁻¹²`**) showed that, on regular rectangular cantilevers, approximately 98% of the gain was attributable to the first-call load-aware prior (`ai_prior_only`). On L-brackets and holed domains, the prior alone was not competitive, and subsequent strain-energy-guided BESO iterations provided the principal gains (a `-41.8%` compliance change from Call 1 to Call 100 on the holed cantilever). High-budget stagnation was associated with saturation of `staleness`, resulting in `42–67` duplicate mask proposals.
5. **Cross-boundary-condition overfitting and the peak–mean–cost trade-off in outer-loop discovery (Phase 9 Outer-Loop Controls):** Transferring the cantilever-tuned `phase6` directly to a slender simply supported bridge (`bridge_heldout_long`) increased compliance by **`+23.0%`** relative to `reference_beso`. On a non-cantilever development suite with a strictly matched budget of **144 development FEM solves**, the best LLM trajectory (`llm_codex_run2`) achieved a **`+7.18%`** development improvement (versus `+4.79%` for random genome search and `+2.30%` for evolutionary genome search) and ranked first under P1 evaluation on both unseen simply supported bridges. However, the average LLM development wall-clock time was **`~15.6×`** that of the non-LLM controls (`623.4 s` and `145k–199k` tokens versus `39.9 s` and `0` tokens), and individual trajectories showed substantial variability on the unseen biaxial mounting bracket (`llm_codex_run1` degraded by `+7.0%`). The current small-sample experiments **do not establish systematic superiority of LLMs over non-LLM search in average held-out performance**.

![TopoResearch autonomous evolution curves and comparison of 3D von Mises stress fields](teaser.png)

---

## 1. Problem Definition and the Protected CPU-Based Finite Element Evaluator

TopoResearch separates the problem into four distinct responsibilities (the core depends only on `numpy` and `scipy`, with optional `scikit-fem` for independent verification):

1. **Protected physics layer (`toporesearch/problems.py`, `fem.py`, `cross_solver.py`):**
   - Supports 2D/3D voxel design domains including regular rectangular cantilevers, L-brackets, holed cantilevers (`holed_cantilever_z`), simply supported bridges (`SimplySupportedProblem`), and dual-ear mounting brackets (`MountingBracketProblem`), with explicit `load_axes` and `bc_type` fields.
   - Geometric feasibility checks require preservation of all support and loading pads (`pads`), a single face-connected solid component (4-connectivity in 2D and 6-connectivity in 3D), and a volume fraction satisfying $V / V_0 \le f_{\max}$. An invalid mask consumes one proposal allowance but does not count as a FEM solve.
   - Finite element analysis uses a conforming Freudenthal simplex subdivision and P1 elements for small-strain isotropic linear elasticity, solved directly using `scipy.sparse.linalg.spsolve`. Independent `scikit-fem 12.0.2` P1 tetrahedra (`MeshTet`) and Q1 hexahedra (`MeshHex`) provide cross-verification.
   - When `--refinement 2` is enabled, each design voxel is subdivided into $2^d$ subvoxels for analysis (0.5 mm spacing). Subvoxel strain energies are aggregated back onto the design grid as `cell_energy`, preserving the strategy interface.
2. **Sole mutable strategy (`design.py`):**
   - The isolated `worker.py` subprocess (default `--sandbox process`, optional `--sandbox docker` container isolation) invokes `propose_design(request)`, which receives `step`, `seed`, `domain`, `pads`, `target`, `problem` (including `load_axes` and `bc_type`), and the current best design `best` (including `score`, `mask`, `energy`, and `params`), and returns a binary design mask.
3. **Outer-loop ratchet controller (`toporesearch/engine.py`, `manifest.py`):**
   - Each revision is evaluated on every development `(case, seed)` pair under the same budget. Compliance is normalized against a reference, then averaged.
   - A revision is retained (`keep`) and `accepted.py` is updated only when a feasible solution is obtained for every development case and the mean normalized score decreases strictly by more than $10^{-9}$; otherwise, the revision is rolled back (`discard`). Core files are checked against SHA-256 fingerprints before and after each round, and append-only run directories and `manifest.json` bind input and output hashes for provenance.
4. **Held-out evaluation and baseline controls (`comparison.py`, `simp.py`, `baselines.py`, `outer_baselines.py`):**
   - Inner-loop baselines include filtered SIMP (`simp`), `GeneralSIMP` for masked domains and multiple boundary conditions, Huang & Xie-style sensitivity-filtered BESO (`reference_beso`), derivative-free parameter search (`parametric_search`), and an energy-guided heuristic (`hybrid`).
   - Outer-loop non-LLM controls perform budget-matched evolutionary search (`non_llm_evolution`) and deduplicated random search (`non_llm_random`) in an eight-dimensional boundary-condition-agnostic algorithm genome space.

---

## 2. Experimental Progression and Measured Results Across Phases 3–9

### 2.1 Phase 3 → Phase 4: Diagnosing and Mitigating Coarse-Mesh Overfitting

In [Phase 3](../results/phase3-replication/README.md), three independent Codex trajectories achieved development improvements of 8.10%–10.38% on the 1.0 mm coarse mesh, but all underperformed the original random heuristic on the 0.5 mm blind Case A (`+0.52%` to `+0.80%`).

In [Phase 4](../results/phase4-fine-mesh/README.md), five frozen Phase 3 strategies were rescored at both 1.0 mm and 0.5 mm. The coarse mesh ranked `run2` (`1.2625`) ahead of `run3` (`1.2723`), whereas the 0.5 mm fine mesh reversed the ordering, ranking `run3` (`1.4244`) ahead of `run2` (`1.4399`), in agreement with the blind Case B ranking. Three Codex trajectories were subsequently rerun with `--refinement 2` (15 revisions each). Case A degradation disappeared in two runs (`phase4-run1`: `-0.00%`; `phase4-run2`: `-0.04%`). However, because the development suite contained only uniaxial cases, the best Case B improvement was limited to `-5.75%`, well behind the 100-solve `simp-100` reference (`-11.60%`).

### 2.2 Phase 5: Multi-Load Development Suite and Budget-Matched Random Controls

In [Phase 5](../results/phase5-multiload-dev/README.md), the asymmetric biaxial cantilever `multi_load_dev` `(8, 5, 4)` was added to `DEV`, and two controlled comparisons were introduced:
- **Development-set budget control:** Running the original `random` heuristic continuously for 480 solves (80 per pair) reduced the mean normalized score to only **`1.798267`**. Three Codex trajectories reached **`1.595771`–`1.718329`** using only 234–264 solves.
- **Increased-budget held-out control:** Increasing the `random` budget on Case B from 25 to 80 solves (`initial-80`) yielded only a **`-1.01%`** compliance change, providing evidence against the explanation that the improvement arose solely from more solves.

At the same time, `phase5-run3` achieved `-11.06%` on Case B with 25 solves, essentially matching the 100-solve SIMP reference (`-11.08%`), but regressed by `+33.29%` on Case A. Code inspection revealed that Codex had autonomously devised a **hollow box-beam prior with transverse stiffening ribs** (`radius = max(|y|, |z|)`). Because the interface did not expose the loading direction, the strategy could not switch back to an I-beam cross-section on the uniaxial Case A.

### 2.3 Phase 6: `load_axes` Conditioning and Cross-Model Verification

In [Phase 6](../results/phase6-load-aware/README.md), `load_axes` was explicitly exposed in `Problem`, and three isolated subagent trajectories were executed sequentially through the model-agnostic `toporesearch exchange-editor` (five revisions and 174 FEM solves per trajectory). All three trajectories attained development scores of `1.5794`–`1.6016` (improvements of 16.28%–17.44%) and arrived at deterministic algorithms combining load-axis-aware analytical initialization, connectivity-preserving Dijkstra bridging, and strain-energy-guided BESO local swaps.

### 2.4 Summary of Phase 3–6 A/B Held-Out Evaluations (0.5 mm, Seeds `47/53/67/71/83`)

| Method | Phase characteristics | Solves/pair | Case A (uniaxial bending) | Case B (biaxial bending) | A vs initial-25 | B vs initial-25 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `initial-25` | Original random heuristic | 25 | `0.027439` (det.) | `0.024505 ± 0.000234` | +0.00% | +0.00% |
| `initial-80` | Increased-budget random control | 80 | `0.027439` (det.) | `0.024257 ± 0.000149` | +0.00% | -1.01% |
| `phase4-best` | 0.5 mm, no multi-load cases | 25 | `0.027464 ± 0.000051` | `0.023245 ± 0.000074` | +0.09% | -5.14% |
| `phase5-run2` | 0.5 mm + multi-load, no `load_axes` | 25 | `0.030603 ± 0.000534` | `0.021926 ± 0.000107` | +11.53% | -10.53% |
| `phase5-run3` | 0.5 mm + multi-load, no `load_axes` | 25 | `0.036572 ± 0.002784` | `0.021794 ± 0.000033` | +33.29% | -11.06% |
| **`phase6-run1`** | **0.5 mm + `load_axes` (exchange agent)** | **25** | **`0.028014` (det.)** | **`0.021750` (det.)** | **+2.09%** | **-11.24%** |
| **`phase6-run2`** | **0.5 mm + `load_axes` (exchange agent)** | **25** | **`0.027437` (det.)** | **`0.021894` (det.)** | **-0.01%** | **-10.66%** |
| `phase6-run3` | 0.5 mm + `load_axes` (exchange agent) | 25 | `0.029941` (det.) | `0.021894` (det.) | +9.12% | -10.66% |
| `simp-24` | Filtered SIMP (12 iterations) | 24 | `0.032841` (det.) | `0.021916` (det.) | +19.69% | -10.56% |
| `simp-100` | Filtered SIMP (50 iterations) | 100 | `0.030685` (det.) | `0.021789` (det.) | +11.83% | -11.08% |

### 2.5 Phase 7: Frozen-Strategy Transfer

Phase 7 froze the strategy, baselines, budget, and interpretation rules before selecting the final dimensions. The rectangular beam measured `11 × 5 × 4`, and the L-bracket measured `10 × 6 × 3`; each was tested under uniaxial z loading and biaxial y/z loading. Each method searched on a 1 mm mesh under a budget of 24 FEM solves, after which the same winning mask was reevaluated at two finer mesh spacings. All 14 episodes completed, accounting for 336 search solves and 28 audit solves. [Experimental protocol](../results/phase7-transfer/protocol.md) · [Per-episode data](../results/phase7-transfer/summary.json)

| Configuration | Budget-matched control | Compliance reduction (0.5 mm) | Compliance reduction (approx. 0.333 mm) |
| --- | --- | ---: | ---: |
| Rectangular beam, uniaxial | SIMP-24 | 11.51% | 13.40% |
| Rectangular beam, biaxial | SIMP-24 | 0.75% | 0.13% |
| L-bracket, uniaxial | Hybrid-24 | 12.54% | 13.73% |
| L-bracket, biaxial | Hybrid-24 | 25.26% | 25.79% |

### 2.6 Phase 8: Strong Non-LLM Controls, Independent `scikit-fem` Cross-Verification, and Provenance-Checked Profiling

![Phase 8 budget-matched baseline comparison with 24 FEM solves](figures/phase8_baselines.png)

[Phase 8](../results/phase8-controls/README.md) (provenance-hardened run `run_20261201T231441Z_dd9e6db3`) introduced three strong non-LLM baselines: Huang & Xie-style sensitivity-filtered `reference_beso`, derivative-free `parametric_search` over the same parameter space, and `general_simp` for non-rectangular and holed domains. It also introduced a new holed benchmark, `holed_cantilever_z` (`11×6×3` with a central through-hole), and independently reevaluated all 25 winning masks using P1 tetrahedra and Q1 hexahedra in the third-party open-source library `scikit-fem 12.0.2`:

1. **Independent solver accuracy verification:** Across 25 winning masks, the maximum relative compliance discrepancy between `scikit-fem` P1 and the internal `fem.py` implementation was **`1.26 × 10⁻¹²`** (near machine precision), providing strong evidence against systematic numerical errors in internal stiffness assembly or traction integration for the tested cases.
2. **Strong non-LLM controls and cross-element consistency (24 FEM solves, 0.5 mm):** On `rectangle_z`, `bracket_z`, `bracket_yz`, and `holed_cantilever_z`, `phase6` ranked first under both P1 tetrahedral and independent Q1 hexahedral evaluation (outperforming `reference_beso` by 3.7%–20.6% under P1 and 4.2%–24.6% under Q1, and outperforming budget-matched `general_simp`). On `rectangle_yz`, P1 slightly favored `phase6` (`-0.54%`), whereas Q1 slightly favored `general_simp` (`+0.63%` for Phase 6), independently corroborating the Phase 7 `Within margin` classification.
3. **Provenance-checked profiling and matched wall-clock budgets without an iteration cap (5.0 s in-process):** Step-level timings bound to `manifest.json` indicated that the residual difference between subprocess-isolated and in-process total runtimes accounted for **`93.1%–95.2%`** of subprocess time (`phase6` itself spent only **`0.019 s`** in 24 in-process `propose_design` calls). Under the matched 5.0 s in-process budget with the artificial `general_simp` iteration cap removed, `phase6` plateaued after the **5th** solve on `rectangle_z` (314 total solves) and the **21st** solve on `bracket_z` (670 total solves). In contrast, `reference_beso` (645 solves on `bracket_z`, with improvement still occurring at Call 406) and `general_simp` (724 solves / 362 iterations) continued refining their solutions, narrowing the `bracket_z` gap to `0.6%`.

### 2.7 Phase 9: Component Ablation, Parameter Sensitivity, and Generalization to Non-Cantilever Boundary Conditions

![Phase 9 component ablation and diagnosis of high-budget stagnation](figures/ablation_regime_split.png)

In the [Phase 9 ablation study](../results/phase9-ablation/README.md) (`run_20261201T214202Z_4f580a77`), `phase6` was decomposed into six independent variants: `random`, `ai_prior_only`, `reference_beso`, `ai_prior_plus_ref_beso`, `phase6_iso_no_sym`, and `full_phase6`. Each variant ran for 100 FEM solves on five benchmark configurations (a total of **3,000 ablation FEM solves**, with a maximum `scikit-fem` P1 relative discrepancy of **`4.45 × 10⁻¹²`** across all audited masks):

1. **A clear distinction between prior-dominated and feedback-dominated regimes:**
   - On **regular rectangular cantilevers** (`rectangle_z`, `rectangle_yz`), `ai_prior_only` achieved `0.028895` and `0.024469`, respectively, on the very first solve, accounting for approximately **98%** of the final advantage of `full_phase6`. At Call 1, it already outperformed `reference_beso` after 100 solves (`0.030081`, `0.026366`).
   - On **non-rectangular and holed domains** (`bracket_z`, `bracket_yz`, `holed_cantilever_z`), `ai_prior_only` performed poorly in isolation (Call 100: `0.098837`, `0.071785`, `0.082798`). Instead, strain-energy-guided BESO refinements (`ai_prior_plus_ref_beso` → `phase6_iso_no_sym` → `full_phase6`) accounted for the principal reductions. For example, on `holed_cantilever_z`, compliance fell from `0.108463` at Call 1 to `0.063857` at Call 24 and `0.063073` at Call 100 (`-41.8%`).
2. **Diagnosis of high-budget stagnation:** Across 100 solves on `rectangle_z`, `bracket_z`, and `bracket_yz`, `full_phase6` explored only `33–58` unique masks (`42–67` duplicate proposals). Saturation of the `staleness` counter and decay of `swap_frac` to `0.008` trapped the search in repeated local masks.
3. **`reference_beso` parameter sensitivity and non-cantilever boundary conditions:** In a $3 \times 3$ grid scan over filter radius and swap fraction, even the best `reference_beso` configuration (`r=1.2`) slightly trailed `full_phase6` at 24 solves (`0.030059` versus `0.028755`; `0.067073` versus `0.065736`). After extending `fem.py`, `cross_solver.py`, and `GeneralSIMP` to simply supported bridges (`simply_supported`) and dual-ear mounting brackets (`mounting_bracket`), P1 cross-solver discrepancies remained **`<= 7.48 × 10⁻¹³`**.

### 2.8 Phase 9: Budget-Matched Outer-Loop Controls (LLM vs. Non-LLM Algorithm Discovery)

![Phase 9 outer-loop algorithm discovery: peak potential, average generalization, and cost trade-offs](figures/outer_loop_tradeoff.png)

In the [Phase 9 outer-loop control study](../results/phase9-outer-loop/README.md) (`run_20261201T214911Z_60814f77`), three families of outer-loop search methods started from the identical algorithm `reference_beso` (`score = 1.0000`). They operated on a non-cantilever development suite (`bridge_dev`, `mount_dev`) under a strictly matched budget of **144 development FEM solves** (six rounds × four episodes × six solves). Two independent trajectories were run per family. Their frozen winners were assessed on three held-out non-cantilever cases (`bridge_heldout_long`, `bridge_heldout_deep`, `mount_heldout_biaxial`) using 24 search solves and 0.5 mm audit evaluations (maximum `scikit-fem` P1 discrepancy across all 27 held-out evaluations: **`7.48 × 10⁻¹³`**):

| Discovery family / baseline | Development improvement (best / mean) | Mean development wall-clock time (tokens) | `bridge_long` P1 (best / mean) | `bridge_deep` P1 (best / mean) | `mount_biaxial` P1 (best / mean) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference_beso` *(starting point)* | 0.00% | — | 0.003906 | 0.002193 | 0.043263 |
| `general_simp` *(classical baseline)* | — | — | 0.004069 (`+4.2%`) | 0.002188 (`-0.2%`) | 0.043156 (`-0.2%`) |
| `phase6` *(cantilever prior transfer)* | — | — | 0.004803 (**`+23.0%`**) | 0.002095 (`-4.5%`) | **0.040630** (`-6.1%`) |
| **`LLM Codex (gpt-6.2-sol)`** | **+7.18%** / **+5.90%** | 623.4 s (`172k` tok) | **0.003842** / 0.003930 (`+0.6%`) | **0.002092** / 0.002121 (`-3.3%`) | 0.042685 / 0.044486 (`+2.8%`) |
| `Non-LLM Random Genome` | +4.79% / +4.77% | **31.8 s** (`0` tok) | 0.003910 / 0.004040 (`+3.4%`) | 0.002107 / **0.002114** (`-3.6%`) | 0.042407 / 0.047149 (`+9.0%`) |
| `Non-LLM Evolution Genome` | +2.30% / +1.15% | 48.0 s (`0` tok) | 0.003906 / **0.003925** (`+0.5%`) | 0.002117 / 0.002155 (`-1.7%`) | 0.043263 / **0.043771** (`+1.2%`) |

The central scientific insights are:

1. **Prior overfitting risk:** Transferring the cantilever-tuned `phase6` to the slender simply supported bridge `bridge_heldout_long` caused substantial degradation (**`+23.0%`** compliance), because the root-taper assumption was misaligned with the midspan bending-moment distribution.
2. **Peak capability coexists with trajectory-level variability:** After rerunning the outer loop on non-cantilever development cases, `llm_codex_run2` autonomously synthesized mechanical priors and operators conditioned on `bc_type` (`+7.18%` development improvement and first place on both unseen simply supported bridges under P1 evaluation). However, `llm_codex_run1` regressed by `+7.0%` on the unseen biaxial mounting bracket (`0.046286` versus `0.043263`), while `non_llm_random_run2` outperformed both Codex trajectories on this case (`0.042407`).
3. **Trade-off between cost and average reliability:** LLM outer-loop exploration took **`15.6×`** longer on average than non-LLM genome search (pairwise range: `11.2×–22.7×`, with `145k–199k` tokens consumed). Based on the mean performance of two trajectories per family, the current small-sample experiments **do not justify claiming superior average held-out generalization for LLMs over non-LLM methods**.

---

## 3. Mechanical Interpretation

The progression across Phases 1–9 illustrates **how the fidelity of the physical model and the applicability of structural priors influence the success or failure of autonomous algorithm discovery**:

- **Mesh resolution determines the fidelity of the optimization objective:** Shear locking and diagonal-connectivity artifacts in coarse 1.0 mm P1 discretizations may encourage the agent to overfit numerical mesh errors. Refinement to 0.5 mm improved alignment between strain-energy feedback and fine-mesh compliance, while agreement with independent `scikit-fem` P1 remained near machine precision (`<= 4.45 × 10⁻¹²`).
- **Loading directions and boundary conditions determine appropriate structural topology:** Under uniaxial bending (`load_axes = [1]`), an efficient cross-section concentrates material in the outer flanges and shear-carrying web (an I-beam). Under biaxial bending (`load_axes = [1, 2]`), the cross-section must increase both $I_y$ and $I_z$ (a hollow thin-walled box beam). For a simply supported bridge (`simply_supported`), bending is dominated by the midspan moment rather than the fixed-root moment, so a cantilever-specific prior can fail substantially.
- **Initialization improves sample efficiency, whereas feedback-driven optimization determines performance on complex domains:** On regular domains, an appropriate analytical geometric prior can close approximately 98% of the stiffness gap at Call 1. On domains with holes, corners, or atypical loading, accurate strain-energy feedback (such as BESO) is needed, together with safeguards against stagnation caused by overly rapid decay of the swap step size and repeated proposals.

---

## 4. Limitations and Safety Boundaries

This report concerns **research benchmarks on small linear-elastic voxel structural domains** only. It does not constitute industrial finite element validation or engineering safety certification (see [limitations.md](limitations.md) for details):

1. **Simplified physical model:** The objective is compliance minimization under small-strain, static, isotropic linear elasticity. Yielding, contact, buckling, fatigue, dynamics, and manufacturing constraints (minimum wall thickness, overhang angle, CAD watertightness, etc.) are not considered. The 95th-percentile stress (P95) is a mesh-dependent diagnostic, not a failure criterion.
2. **Geometric scale and sample-size limitations:** Although the benchmarks cover cantilevers, L-brackets, holed cantilevers, simply supported bridges, and dual-ear mounting brackets, all remain small coarse voxel grids (`< 500` cells). Phase 9 outer-loop controls contain only two trajectories per family and are intended to reveal peak potential, overfitting risks, and cost trade-offs rather than establish statistical significance from a large sample.
3. **Execution and security isolation:** The default `--sandbox process` (`python -I worker.py`) mode is intended only for trusted local experiments and mitigates accidental interference. For `design.py` generated by untrusted models, explicitly enable `--sandbox docker` (based on [Dockerfile.sandbox](../Dockerfile.sandbox), enforcing `--network=none`, `--read-only`, `--cap-drop=ALL`, `no-new-privileges`, non-root execution, and fail-closed behavior when Docker is unavailable).
