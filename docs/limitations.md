# Scope and limitations

## Physical and numerical limitations

- Small-strain static isotropic linear elasticity only. No yielding, contact, buckling, fatigue, dynamics, multiphysics, or verified manufacturing and strength constraints. Stress P95 is a mesh-dependent diagnostic, not a failure criterion.
- Face connectivity and complete end pads screen gross geometric failures, but do not certify manufacturability, wall thickness, CAD watertightness, or absence of artificial point contacts. Supports are idealized full-face clamps, not detailed fasteners.
- Fixed-geometry re-evaluation of archived selections across 1, 0.5 and 1/3 mm grids showed substantial compliance changes and ranking sensitivity. Mesh convergence is not established on coarse development grids.
- Conventional filtered SIMP is implemented and verified on small rectangular 3D domains (`toporesearch simp`). Short comparison budgets do not establish industrial optimizer superiority, and equal charged stiffness solves do not imply equal wall-clock cost.

## Generalization and study limits

- Development and held-out cases are small related rectangular beam-like domains. Deterministic algorithms repeat across seeds and must not be treated as independent observations.
- In the 20-round autonomous Codex study (`results/autonomous-study/README.md`), 7 edits were retained and the development score fell by 6.89%, yet the frozen final policy performed worse than the original random heuristic on fine-mesh 3D evaluation across all tested budgets. Autonomous algorithm improvement across mesh refinement and new domains remains an open research problem.

## Execution and security

- The trusted-local external editor and proposal process boundary is not a security sandbox. Source fingerprints and deadlines detect or reduce accidental interference but cannot prevent malicious private solver calls or access to same-user resources.
- Arbitrary or untrusted external code must be executed in an isolated container or VM with restricted networking, read-only inputs, no credentials and resource limits.
- POSIX process groups and timers are used; Windows is not a validated target, and peak memory and disk use are not hard-capped.
