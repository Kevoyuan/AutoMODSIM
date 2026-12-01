# Changelog

## 2.0.0.dev0 — TopoResearch minimal CPU core

- Renamed project, Python package, and CLI from `AutoMODSIM` (`automodsim`) to `TopoResearch` (`toporesearch`); archived full v1 multi-backend preview at tag `archive/v1-multibackend`.
- Consolidated codebase to a ~1,600-line CPU core (`problems`, `fem`, `strategies`, `worker`, `engine`, `simp`, `comparison`, `codex_editor`, `report`, `cli`) with a single CI workflow and focused protocol/limitations docs.
- Added `--refinement` (1/2/3x mesh refinement with aggregated design-grid `cell_energy`) and enriched `evidence.json` per-case feedback to prevent coarse-grid ranking inversion.
- Expanded `DEV` with `multi_load_dev` `(8, 5, 4)` alongside `cantilever_2d` and `cantilever_3d`, and expanded default held-out `FINAL_SEEDS` to five independent seeds `(47, 53, 67, 71, 83)`.
- Published Phase 3, Phase 4 (`--refinement 2` + converged SIMP), and Phase 5 (`multi_load_dev` + matched-budget random control + 5-seed blind evaluation) autonomous Codex CLI studies.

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
