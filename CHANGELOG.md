# Changelog

## 2.1.0 — Phase 8 fixes, Phase 9 ablation & outer-loop controls, container sandbox & final closeout docs (2026-12-02)

- Refactored root `README.md` into a final research-project homepage with key findings, peak & mean benchmark tables, historical commit reproducibility guide, and data-driven publication figures (`docs/figures/`, `scripts/generate_readme_figures.py`); moved full CLI/adapter/Docker usage to `docs/usage.md` and updated `docs/technical_report.md` through Phase 9 (`v2.1.0`).
- Unified manifest provenance and append-only archiving (`toporesearch/manifest.py`): added strict SHA-256 cache verification (`case`, `strategy`, `evaluator`, `seed`, `budget`, `runtime_seconds > 0`, `best.npz` mask digest) and non-overwriting run directories (`allocate_run_dir`), fixing Phase 8 cache reuse and overwriting bugs.
- Fixed Phase 8 runtime profiling and wall-clock protocol (`toporesearch/engine.py`, `results/phase8-controls/run_study.py`): recorded per-step `worker_seconds`, `fem_seconds`, and `seconds`; reconciled `process_and_controller_overhead_s` directly with archived episodes; removed the 200-iteration cap on `GeneralSIMP` wall-clock runs; standardized `reference_beso` naming with Huang & Xie (2007/2010) attribution.
- Generalized physics, cross-solver, and SIMP to non-cantilever boundary conditions (`toporesearch/problems.py`, `fem.py`, `cross_solver.py`, `baselines.py`): added `SimplySupportedProblem` and `MountingBracketProblem` (`<= 4.45e-12` P1 cross-solver match).
- Added Phase 9 component ablation & BC generalization (`toporesearch/ablation.py`, `results/phase9-ablation/`) and matched-budget outer-loop LLM vs. non-LLM discovery controls (`toporesearch/outer_baselines.py`, `outer_study.py`, `results/phase9-outer-loop/`).
- Added fail-closed Docker worker sandboxing (`Dockerfile.sandbox`, `toporesearch/sandbox.py`, CLI `--sandbox docker`).

## 2.0.0 — TopoResearch minimal CPU core (2026-12-01)

- Renamed project, Python package, and CLI from `AutoMODSIM` (`automodsim`) to `TopoResearch` (`toporesearch`); archived full v1 multi-backend preview at tag `archive/v1-multibackend`.
- Consolidated codebase to a ~1,600-line CPU core (`problems`, `fem`, `strategies`, `worker`, `engine`, `simp`, `comparison`, `codex_editor`, `report`, `cli`) with a single CI workflow and focused protocol/limitations docs.
- Added `--refinement` (1/2/3x mesh refinement with aggregated design-grid `cell_energy`) and enriched `evidence.json` per-case feedback to prevent coarse-grid ranking inversion.
- Expanded `DEV` with `multi_load_dev` `(8, 5, 4)` alongside `cantilever_2d` and `cantilever_3d`, and expanded default held-out `FINAL_SEEDS` to five independent seeds `(47, 53, 67, 71, 83)`.
- Added `Problem.load_axes`, model-agnostic `toporesearch exchange-editor`, Karpathy-style README teaser (`docs/teaser.png`), and Phase 3–6 autonomous studies.

## 1.0.0rc2 — Research Preview candidate (not yet released)

- Harden volume projection, numerical research outcomes, timeout evidence and held-out seed independence.
- Verify current Point-E, CLIP and Qwen checkpoint integrity, record Qwen ancillary hashes and runtime versions, and protect individual JSON ledger records against failed writes.
- Generalize the release audit and require exact-commit fresh flagship evidence plus explicit publication authorization.
- Historical release evidence remains tied to its original revision. The candidate is not a verified release until the final gates pass.

## 1.0.0rc1 — Research Preview candidate

- Unified versioned numerical and native 3D research workflows, stage manifests, offline evidence viewer and independent frozen evaluation.
- Verified optional CPU Point-E native generation, OAT 2D diffusion, differentiable physics guidance, and bounded live Qwen formula and Python-source discovery.
- Added real PhysicsNeMo implicit meshing and volume checks, conventional filtered SIMP, three-level mesh sensitivity and new-problem source transfer.
- Added an experimental official OAT3D GPU adapter and verified CPU conditioning only; actual OAT3D neural inference is unverified.
- Negative results are part of the evidence: no stable LLM performance advantage, and mesh convergence is not established.
- Candidate packaging and release verification; no stable production release or published package is implied.

## 0.2.0

Added volumetric tetrahedral elasticity, distributed-load benchmarks, development and held-out suites, bounded algorithm research, optional adapter probes, field archives and research figures. Preserved the cantilever-v1 CLI and historical tests.

## Initial local prototype

Implemented the two-dimensional plane-stress cantilever, deterministic taper sweep, trial snapshots and JSON evaluation.
