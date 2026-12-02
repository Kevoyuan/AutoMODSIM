# TopoResearch

**Autonomous Algorithm Discovery for Physics-Constrained Engineering Optimization**

[![Python 3.9–3.12](https://img.shields.io/badge/Python-3.9%E2%80%933.12-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Solver: CPU-based FEM](https://img.shields.io/badge/Solver-CPU--based%20FEM-187d70?style=flat-square)](toporesearch/fem.py)
[![Tests: 82 Passed](https://img.shields.io/badge/Tests-82%20Passed-16a34a?style=flat-square)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a?style=flat-square)](LICENSE)

[Technical Report (ZH)](docs/technical_report.md) · [Evaluation Protocol](docs/protocol.md) · [CLI & LLM Adapters](docs/usage.md) · [Coding-Agent Contract](docs/agent_interface.md) · [Limitations](docs/limitations.md)

---

## 01 · Overview

TopoResearch is a research framework for investigating how large language model (LLM) coding agents discover, evaluate, and refine engineering optimization algorithms through closed-loop physical feedback.

Inspired by [Karpathy's autoresearch](https://github.com/karpathy/autoresearch), TopoResearch replaces model-training experiments with finite element analysis (FEA), enabling agents to iteratively modify optimization algorithms under controlled computational budgets—running entirely on CPU with NumPy and SciPy, with zero model training, no GPU, and no hidden test server.

The framework integrates CPU-based topology optimization, independent FEM cross-verification (`scikit-fem`), classical optimization baselines, component ablation, boundary-condition generalization, and matched-budget comparisons between LLM-driven and non-LLM algorithm discovery.

Rather than claiming universal superiority over classical optimizers, TopoResearch investigates **where autonomous algorithm discovery succeeds, where it fails, and how physical priors, numerical accuracy, computational budgets, and generalization affect its performance**.

---

## 02 · How It Works

![TopoResearch Closed-Loop Autonomous Algorithm Discovery Architecture](docs/figures/architecture.png)

Following `autoresearch`, the framework enforces a strict boundary across four core responsibilities:

- **Protected Physics Layer (`toporesearch/problems.py`, `fem.py`)** — Defines 2D/3D voxel domains (cantilevers, L-brackets, holed domains, simply-supported bridges, and dual-ear mounting brackets), `load_axes`, `bc_type`, geometry feasibility gates (end pads, 4/6-face connectivity, volume cap), and a 0.5 mm P1 simplex FEM solver (`--refinement 2`). SHA-256 fingerprinted before and after every revision.
- **Mutable Algorithm (`design.py`)** — The *only* file edited by the outer agent or search operator. Implements `propose_design(request)` returning a binary material mask from `domain`, `pads`, `target`, `load_axes`, `bc_type`, and `best["energy"]`.
- **Research Brief (`toporesearch/assets/program.md`)** — Human-authored objective, physical constraints, and evaluation rules paired with structured per-case diagnostics (`history.json`, `evidence.json`).
- **Ratchet Controller (`toporesearch/engine.py`)** — Evaluates candidate revisions in isolated proposal workers (`--sandbox process` or `--sandbox docker`), keeps a revision strictly if 100% feasible and normalized compliance drops by `Δ < -1e-9`, otherwise rolls back, and archives `accepted.py`, `results.tsv`, and SHA-256-bound `manifest.json` records.

![TopoResearch autonomous ratchet progress and 3D von Mises stress evolution](docs/teaser.png)

---

## 03 · Research Highlights

| `4.45 × 10⁻¹²` | `+7.18%` | `3,000` | `15.6×` |
| :---: | :---: | :---: | :---: |
| **Max P1 Solver Relative Error**<br>Internal FEM vs. independent `scikit-fem` (Phase 9 ablation) | **Best LLM Outer-Loop Dev Gain**<br>`llm_codex_run2` under matched 144 FEM calls | **Ablation FEM Calls**<br>6 variants × 5 domains × 100 calls (Phase 9) | **Mean LLM vs. Non-LLM Wall Time**<br>`623.4 s` vs. `39.9 s` per outer trajectory |

---

## 04 · Scientific Findings

### Key Research Findings

- **Autonomous algorithm discovery:** LLM coding agents can generate executable structural optimization algorithms and refine them through objective FEM feedback without model training.
- **Numerical verification:** Independent `scikit-fem 12.0.2` verification agrees with the internal P1 FEM solver to within a maximum relative compliance discrepancy of **`4.45 × 10⁻¹²`** in the Phase 9 ablation study (`1.26 × 10⁻¹²` in Phase 8; `7.48 × 10⁻¹³` on non-cantilever outer-loop held-out tests).
- **Physics-informed initialization:** On rectangular cantilever benchmarks, ~98% of the discovered algorithm's (`phase6`) final compliance advantage comes from its load-aware structural initialization on Call 1.
- **Feedback-driven optimization:** On non-rectangular and holed domains (`bracket_z`, `bracket_yz`, `holed_cantilever_z`), initialization alone is uncompetitive; subsequent strain-energy-guided BESO refinements provide substantial improvements beyond initialization (e.g., `-41.8%` from Call 1 to Call 100 on `holed_cantilever_z`).
- **Generalization limits:** Structural priors improve low-budget sample efficiency within their geometry family, but can fail sharply when transferred across boundary conditions—freezing the cantilever-tuned `phase6` algorithm onto a slender simply-supported bridge (`bridge_heldout_long`) incurred a **`+23.0%`** compliance regression relative to `reference_beso`.
- **Outer-loop discovery:** Under matched 144-FEM-call development budgets on non-cantilever boundary conditions, the best LLM trajectory (`llm_codex_run2`) achieved a **`+7.18%`** development improvement (and ranked 1st on both unseen simply-supported bridges), compared with **`+4.79%`** for random genome search and **`+2.30%`** for evolutionary genome search.
- **Cost and reliability trade-offs:** LLM-driven discovery required approximately **`15.6×`** more development wall-clock time on average (`623.4 s` and `145k–199k` tokens vs. `39.9 s` and `0` tokens for non-LLM genome controls; pairwise range `11.2×–22.7×`). Individual trajectories exhibit variance on unseen loading regimes (`llm_codex_run1` regressed `+7.0%` on unseen biaxial bracket loading), and the current small-sample experiments **do not establish superior average held-out performance** over non-LLM alternatives.

> *Scope note: These findings are exploratory and apply to small linear-elastic voxel structural optimization benchmarks (`< 500` cells) rather than industrial-scale engineering validation.*

---

## 05 · Benchmark Results

### 5.1 Classical & Non-LLM Baselines (Phase 8 · 24 FEM Calls · 0.5 mm Audit)

![Phase 8 Matched 24-FEM-Call Comparison Across 5 Geometries](docs/figures/phase8_baselines.png)

All 25 winning binary masks were cross-verified with independent `scikit-fem 12.0.2` P1 tetrahedra (`max rel. err = 1.26 × 10⁻¹²`) and trilinear Q1 hexahedra. Lower compliance is better; bold marks best per row.

| Geometry (Load Axes) | Audit Element | `phase6` (LLM) | `reference_beso` | `general_simp` | `parametric_search` | `hybrid` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `rectangle_z` (`11×5×4`, z) | `P1` / `Q1` | **0.028755** / **0.030882** | 0.030495 / 0.032837 | 0.033115 / 0.037199 | 0.031072 / 0.033104 | 0.030126 / 0.032363 |
| `rectangle_yz` (`11×5×4`, y/z) | `P1` / `Q1` | **0.024436** / 0.026011 | 0.026836 / 0.028846 | 0.024568 / **0.025847** | 0.029785 / 0.032583 | 0.028155 / 0.030958 |
| `bracket_z` (`10×6×3`, z) | `P1` / `Q1` | **0.065736** / **0.073152** | 0.068278 / 0.076371 | 0.076206 / 0.088475 | 0.098976 / 0.113645 | 0.075158 / 0.085439 |
| `bracket_yz` (`10×6×3`, y/z) | `P1` / `Q1` | **0.060073** / **0.068280** | 0.067660 / 0.077529 | 0.082329 / 0.105275 | 0.092668 / 0.107385 | 0.080374 / 0.092577 |
| `holed_cantilever_z` (`11×6×3`, z) | `P1` / `Q1` | **0.063857** / **0.071692** | 0.080389 / 0.095095 | 0.068816 / 0.079446 | 0.069360 / 0.077036 | 0.074452* / 0.085613* |

*\*`hybrid` completed 17/24 calls on `holed_cantilever_z` before hitting the 96-proposal cap due to disconnected masks. On `rectangle_yz`, Q1 hexahedra slightly favor `general_simp` over `phase6` (`+0.63%`), confirming Phase 7's `Within margin` call. Full profiling and 5.0 s wall-clock results: [results/phase8-controls/README.md](results/phase8-controls/README.md).*

### 5.2 Component Ablation & High-Budget Stagnation (Phase 9 · 100 FEM Calls)

![Phase 9 Component Ablation and Stagnation Diagnosis](docs/figures/ablation_regime_split.png)

Decomposing `phase6` across 6 variants × 5 geometries × 100 FEM calls (`3,000` calls total; `max skfem P1 err = 4.45 × 10⁻¹²`) reveals a regime split between prior-dominated rectangles and feedback-driven non-rectangular/holed domains, and diagnoses high-budget stagnation as duplicate proposal saturation (`42–67` duplicates when `staleness` decays `swap_frac` to `0.008`):

| Case (Regime) | Variant | Unique / Dup (/100) | `P1 @ Call 1` | `P1 @ Call 24` | `P1 @ Call 100` |
| --- | --- | ---: | ---: | ---: | ---: |
| `rectangle_z` *(prior-dominated)* | `ai_prior_only` | 19 / 81 | **0.028895** | 0.028929 | 0.028929 |
| | `reference_beso` | 87 / 13 | 0.054750 | 0.030495 | 0.030081 |
| | `full_phase6` | 58 / 42 | **0.028895** | **0.028755** | **0.028755** |
| `bracket_z` *(feedback-driven)* | `ai_prior_only` | 52 / 48 | 0.123359 | 0.105251 | 0.098837 |
| | `reference_beso` | 71 / 29 | **0.095363** | 0.068278 | 0.066845 |
| | `phase6_iso_no_sym` | 52 / 48 | 0.123359 | 0.065742 | **0.064888** |
| | `full_phase6` | 47 / 53 | 0.123359 | **0.065736** | 0.065736 |
| `holed_cantilever_z` *(feedback-driven)* | `ai_prior_only` | 60 / 40 | **0.108463** | 0.089766 | 0.082798 |
| | `reference_beso` | 80 / 20 | 0.276164 | 0.080389 | 0.076440 |
| | `ai_prior_plus_ref_beso` | 92 / 8 | **0.108463** | 0.072976 | 0.072908 |
| | `full_phase6` | 83 / 17 | **0.108463** | **0.063857** | **0.063073** |

*Full 30-run ablation table, `reference_beso` hyperparameter sensitivity, and non-cantilever BC transfer: [results/phase9-ablation/README.md](results/phase9-ablation/README.md).*

### 5.3 Matched-Budget Outer-Loop Discovery: LLM vs. Non-LLM Controls (Phase 9)

![Phase 9 Outer-Loop Discovery Trade-Offs](docs/figures/outer_loop_tradeoff.png)

Starting from the same `reference_beso` baseline (`score = 1.0000`) on non-cantilever development cases (`bridge_dev`, `mount_dev`) under an identical **144-FEM-call** budget (2 trajectories per family), we report both **peak** and **family-mean** performance alongside wall-clock time and token cost (`max skfem P1 err = 7.48 × 10⁻¹³`):

| Discovery Family / Baseline | Dev Gain (Best / Mean) | Mean Wall Time (Tokens) | `bridge_long` P1 (Best / Mean) | `bridge_deep` P1 (Best / Mean) | `mount_biaxial` P1 (Best / Mean) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference_beso` *(start)* | 0.00% | — | 0.003906 | 0.002193 | 0.043263 |
| `general_simp` *(classical)* | — | — | 0.004069 (`+4.2%`) | 0.002188 (`-0.2%`) | 0.043156 (`-0.2%`) |
| `phase6` *(cantilever prior)* | — | — | 0.004803 (**`+23.0%`**) | 0.002095 (`-4.5%`) | **0.040630** (`-6.1%`) |
| **`LLM Codex (gpt-6.2-sol)`** | **+7.18%** / **+5.90%** | 623.4 s (`172k` tok) | **0.003842** / 0.003930 (`+0.6%`) | **0.002092** / 0.002121 (`-3.3%`) | 0.042685 / 0.044486 (`+2.8%`) |
| `Non-LLM Random Genome` | +4.79% / +4.77% | **31.8 s** (`0` tok) | 0.003910 / 0.004040 (`+3.4%`) | 0.002107 / **0.002114** (`-3.6%`) | 0.042407 / 0.047149 (`+9.0%`) |
| `Non-LLM Evolution Genome` | +2.30% / +1.15% | 48.0 s (`0` tok) | 0.003906 / **0.003925** (`+0.5%`) | 0.002117 / 0.002155 (`-1.7%`) | 0.043263 / **0.043771** (`+1.2%`) |

*Percentages in parentheses denote mean held-out P1 compliance change vs. `reference_beso` (negative = stiffer/better). While `llm_codex_run2` achieves the highest peak transfer across bridges, mean held-out performance across 2 trajectories per family shows no consistent average advantage over non-LLM search at ~15.6× higher wall time. Full per-trajectory table & Q1 audit: [results/phase9-outer-loop/README.md](results/phase9-outer-loop/README.md).*

---

## 06 · Quickstart

Run a self-contained deterministic CPU research loop and held-out comparison in under a minute (Python 3.9–3.12; verified on 3.12):

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e '.[visualization]'

# 1. Run a short autonomous heuristic research loop + static report
toporesearch demo --out runs/demo

# 2. Evaluate the frozen accepted winner on the held-out suite
toporesearch compare --research-run runs/demo --suite heldout \
  --mode both --budget 5 --max-proposals 25 --out runs/compare
```

For external LLM coding agents (OpenAI-compatible APIs, local Ollama/vLLM, Codex CLI, `exchange-editor`), the full CLI command table, and Docker sandbox commands, see **[docs/usage.md](docs/usage.md)**.

---

## 07 · Research Timeline

| Phase | Research Question | Key Finding | Report |
| :---: | --- | --- | --- |
| **1–2** | Can a coding agent autonomously improve an optimization algorithm? | Dev score dropped `6.89%`, but coarse-mesh winner trailed initial heuristic on fine-mesh transfer | [Autonomous Study](results/autonomous-study/README.md) |
| **3** | Are autonomous gains reproducible across runs? | 3 Codex runs gained `8.10%–10.38%` on coarse dev, confirming systematic coarse-grid overfitting | [Phase 3](results/phase3-replication/README.md) |
| **4** | Does evaluator mesh accuracy govern discovery quality? | 0.5 mm (`--refinement 2`) fixed ranking inversion and Case A regression; single-load dev still trailed SIMP on Case B | [Phase 4](results/phase4-fine-mesh/README.md) |
| **5** | Does a multi-load dev suite close the gap with SIMP? | Beat 480-solve random control and matched `simp-100` on Case B, revealing a uniaxial vs. biaxial trade-off | [Phase 5](results/phase5-multiload-dev/README.md) |
| **6** | Does exposing physical load axes (`load_axes`) resolve the trade-off? | Model-agnostic `exchange-editor` discovered load-aware prior + BESO, beating `simp-100` on both blind cases in 25 calls | [Phase 6](results/phase6-load-aware/README.md) |
| **7** | Does the frozen algorithm transfer to preregistered unseen sizes? | Cleared the preregistered 3-percentage-point margin at 0.5 mm and 0.333 mm in 3 of 4 configurations | [Phase 7](results/phase7-transfer/README.md) |
| **8** | Are numerical results and classical/non-LLM controls rigorous? | `scikit-fem` P1 verified to `1.26e-12`; `phase6` led 4/5 cases on P1 & Q1; subprocess overhead measured at `93.1%–95.2%` | [Phase 8](results/phase8-controls/README.md) |
| **9** | What drives performance and what is the LLM's independent contribution? | Prior vs. BESO regime split (`4.45e-12` P1 match), cantilever-prior overfitting (`+23.0%`), and LLM peak gain (`+7.18%`) vs. `15.6×` cost & mean variance | [Ablation](results/phase9-ablation/README.md) · [Outer-Loop](results/phase9-outer-loop/README.md) |

---

## 08 · Reproducibility

### Historical Commit & Milestone Reference

Because the evaluator (`problems.py`, `fem.py`, `engine.py`) evolved across phases and `toporesearch compare` enforces SHA-256 hash consistency against historical ledgers, check out the corresponding revision when replaying earlier phases:

| Milestone | Git Commit / Tag | Scope & Archived Artifacts |
| --- | --- | --- |
| **Final Phase 8–9 Study** | `e4e95f4` *(and current `main`)* | Hardened Phase 8 provenance, Phase 9 ablation (`3,000` calls), non-cantilever BCs, outer-loop controls, Docker sandbox |
| **Phase 8 Initial Controls** | `d969ed7` | Initial `scikit-fem` cross-solver, `reference_beso`, `general_simp`, `parametric_search` |
| **Phase 7 Transfer & Report** | `2219873` | Freeze/replay comparison manifests, preregistered Phase 7 transfer study, Chinese technical report |
| **Phase 6 & Core Release** | `512b633` / `v2.0.0` (`06dfdfe`) | `load_axes` conditioning, `exchange-editor`, Phase 6 load-aware study, 3D von Mises teaser |
| **Phase 4–5 Fine-Mesh & Multi-Load** | `f8f00bc` → `86da1a9` | `--refinement 2` evaluator, `multi_load_dev`, 5-seed held-out confidence intervals |
| **Phase 1–3 & v1 Archive** | `eabfeb2` → `archive/v1-multibackend` (`75e35c8`) | Original 20-round Codex study, Phase 3 replication, archived multi-backend prototypes |

### Manifest Provenance & Reference Environment

- **Append-only provenance (`toporesearch/manifest.py`):** Phase 8–9 runners allocate unique timestamped directories (`runs/<study>/run_<utc>_<id>/`) and verify full SHA-256 digests over evaluator sources, strategy code, `config.json`, `trace.json`, `best.json`, `summary.json`, and `best.npz` binary masks.
- **Verified Reference Environment:** `CPython 3.12.13` (`Darwin arm64`), `NumPy 1.26.4`, `SciPy 1.13.1`, `scikit-fem 12.0.2`, single-threaded BLAS (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`), **82 unit & regression tests passing** (`pytest -q`).
- **Reproduce Studies & Figures:** Full reproduction commands for Phase 7, Phase 8, Phase 9, and `scripts/generate_readme_figures.py` are documented in [docs/usage.md](docs/usage.md#reproducing-published-studies--figures).

---

## 09 · Limitations & Security

- **Physical & Scientific Boundaries:** TopoResearch models small-strain, static, isotropic linear-elastic compliance minimization on coarse voxel domains (`< 500` cells). It does **not** model yielding, buckling, contact, fatigue, dynamics, or manufacturing constraints (minimum wall thickness, overhangs, CAD watertightness), and does not certify engineering safety. See [docs/limitations.md](docs/limitations.md).
- **Small-Sample Statistical Scope:** Outer-loop Phase 9 comparisons evaluate 2 trajectories per family over 6 iterations; results highlight peak capability, failure modes, and wall-clock cost rather than asymptotic statistical dominance.
- **Worker Execution Security:** Proposal evaluation defaults to `--sandbox process` (`python -I worker.py`), which protects against accidental interference in trusted-local setups only. For untrusted LLM-generated `design.py` code, use `--sandbox docker` with [Dockerfile.sandbox](Dockerfile.sandbox) (`--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--user 65534:65534`, fail-closed if Docker is unavailable).

---

## 10 · Citation & License

If you build on TopoResearch or reference its benchmarks and findings, please cite:

```bibtex
@software{toporesearch2026,
  title   = {TopoResearch: Autonomous Algorithm Discovery for Physics-Constrained Engineering Optimization},
  author  = {Kevoyuan},
  year    = {2026},
  url     = {https://github.com/Kevoyuan/TopoResearch},
  license = {MIT}
}
```

Earlier multi-backend explorations (OAT, Point-E, PhysicsNeMo implicit geometry, OAT3D preflight, and local Qwen formula discovery) remain preserved on git tag `archive/v1-multibackend` so `main` stays focused on the core CPU research framework.

Released under the [MIT License](LICENSE).
